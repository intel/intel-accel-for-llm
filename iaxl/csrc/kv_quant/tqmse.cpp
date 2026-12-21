// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// tqmse<B>: TurboQuant-MSE page codec (codec.h). Every row x of head_dim bf16 values becomes
//
//     norm = |x @ P^T|,  y = (x @ P^T) / norm,  idx[c] = bucket of y[c] in the Lloyd-Max codebook
//
// with P a Haar-random rotation shared by encoder and decoder (fixed seed), so the rotated
// coordinates are near-Gaussian whatever the model and one codebook fits all. The decoder
// rebuilds w[c] = norm * centroid[idx[c]] in bf16 and rotates back: xhat = w @ P. Both
// rotations run on at::native::cpublas::brgemm: the oneDNN AMX ukernel with a VNNI-packed P
// where the CPU has AMX, else torch falls back to MKL cblas_gemm_bf16bf16f32 (AVX-512 fp32
// FMAs, roughly 2x slower per page; see the ONEDNN_MAX_CPU_ISA numbers in the commit log).
//
// A page is processed in tiles of BM rows: the rotation of a tile lands in a per-thread fp32
// scratch that stays in L1 and the per-row work (norm, bucketing, bit packing / unpacking,
// bf16 rounding) runs on it with AVX-512, so the fp32 intermediates never round-trip memory.
// fp8 pages are widened to bf16 (exact) into the scratch before the rotation and narrowed
// from fp32 after it; the quantized page is the same either way.
//
// The codebook / rotation math follows kvzip's tq2 kernel (Beta Lloyd-Max on the sphere).

#include "codec.h"

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/native/CPUBlas.h>

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

#include "bits.h"
#include "parallel.h"
#include "simd.h"

namespace iaxl::kv_quant {
namespace {

constexpr int64_t ROTATION_SEED = 42;
constexpr int64_t BM = 32; // rows per brgemm call (AMX tile friendly)

// ---- Regularized incomplete Beta I_x(a,b) and its inverse (Numerical Recipes) ----

double betacf(double a, double b, double x) {
    const int MAXIT = 200;
    const double EPS = 3.0e-12, FPMIN = 1.0e-300;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (std::fabs(d) < FPMIN)
        d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= MAXIT; ++m) {
        int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < FPMIN)
            d = FPMIN;
        c = 1.0 + aa / c;
        if (std::fabs(c) < FPMIN)
            c = FPMIN;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < FPMIN)
            d = FPMIN;
        c = 1.0 + aa / c;
        if (std::fabs(c) < FPMIN)
            c = FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) <= EPS)
            break;
    }
    return h;
}

double betai(double a, double b, double x) {
    if (x <= 0.0)
        return 0.0;
    if (x >= 1.0)
        return 1.0;
    double lbt = std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) +
                 b * std::log(1.0 - x);
    double bt = std::exp(lbt);
    if (x < (a + 1.0) / (a + b + 2.0))
        return bt * betacf(a, b, x) / a;
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

double invbetai(double p, double a, double b) {
    const double EPS = 1.0e-10;
    double a1 = a - 1.0, b1 = b - 1.0, x, t, u, w;
    if (p <= 0.0)
        return 0.0;
    if (p >= 1.0)
        return 1.0;
    if (a >= 1.0 && b >= 1.0) {
        double pp = (p < 0.5) ? p : 1.0 - p;
        t = std::sqrt(-2.0 * std::log(pp));
        x = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if (p < 0.5)
            x = -x;
        double al = (x * x - 3.0) / 6.0;
        double h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        w = (x * std::sqrt(al + h) / h) -
            (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        x = a / (a + b * std::exp(2.0 * w));
    } else {
        double lna = std::log(a / (a + b)), lnb = std::log(b / (a + b));
        t = std::exp(a * lna) / a;
        u = std::exp(b * lnb) / b;
        w = t + u;
        if (p < t / w)
            x = std::pow(a * w * p, 1.0 / a);
        else
            x = 1.0 - std::pow(b * w * (1.0 - p), 1.0 / b);
    }
    double afac = -std::lgamma(a) - std::lgamma(b) + std::lgamma(a + b);
    for (int j = 0; j < 10; ++j) {
        if (x <= 0.0 || x >= 1.0)
            return x;
        double err = betai(a, b, x) - p;
        t = std::exp(a1 * std::log(x) + b1 * std::log(1.0 - x) + afac);
        u = err / t;
        x -= (t = u / (1.0 - 0.5 * std::min(1.0, u * (a1 / x - b1 / (1.0 - x)))));
        if (x <= 0.0)
            x = 0.5 * (x + t);
        if (x >= 1.0)
            x = 0.5 * (x + t + 1.0);
        if (std::fabs(t) < EPS * x && j > 0)
            break;
    }
    return x;
}

// Lloyd-Max codebook for one coordinate of a uniformly random unit vector in dimension d (a
// scaled Beta((d-1)/2, (d-1)/2) law): 2^bits centroids symmetric about 0, ascending, and the
// 2^bits - 1 midpoint decision boundaries.
void compute_codebook(int64_t d, int bits, std::vector<float> &centroids,
                      std::vector<float> &boundaries) {
    const int levels = 1 << bits;
    const double alpha = (d - 1) / 2.0;
    std::vector<double> c(levels);
    for (int i = 0; i < levels; ++i)
        c[i] = 2.0 * invbetai((i + 0.5) / levels, alpha, alpha) - 1.0;
    for (int it = 0; it < 200; ++it) {
        std::vector<double> bnd(levels + 1);
        bnd[0] = -1.0;
        bnd[levels] = 1.0;
        for (int j = 1; j < levels; ++j)
            bnd[j] = (c[j - 1] + c[j]) / 2.0;
        double maxdiff = 0.0;
        std::vector<double> upd(levels);
        for (int j = 0; j < levels; ++j) {
            double lt = (bnd[j] + 1.0) / 2.0, ut = (bnd[j + 1] + 1.0) / 2.0;
            double mass = betai(alpha, alpha, ut) - betai(alpha, alpha, lt);
            double fm = 0.5 * (betai(alpha + 1.0, alpha, ut) - betai(alpha + 1.0, alpha, lt));
            upd[j] = 2.0 * fm / mass - 1.0;
            maxdiff = std::max(maxdiff, std::fabs(upd[j] - c[j]));
        }
        c.swap(upd);
        if (maxdiff < 1e-12)
            break;
    }
    centroids.resize(levels);
    boundaries.resize(levels - 1);
    for (int i = 0; i < levels; ++i)
        centroids[i] = static_cast<float>(c[i]);
    for (int i = 0; i < levels - 1; ++i)
        boundaries[i] = static_cast<float>((c[i] + c[i + 1]) / 2.0);
}

// Haar-random rotation: sign-corrected Q of the QR of a Gaussian matrix, in bf16 (row-major).
at::Tensor compute_rotation(int64_t d) {
    at::Generator gen = at::detail::createCPUGenerator(static_cast<uint64_t>(ROTATION_SEED));
    at::Tensor g = at::randn({d, d}, gen, at::TensorOptions().dtype(at::kFloat));
    auto [q, r] = at::linalg_qr(g, "reduced");
    at::Tensor sign = at::sign(at::diagonal(r));
    return (q * sign.unsqueeze(0)).to(at::kBFloat16).contiguous();
}

// A rotation's right operand for brgemm: B[k][n] row-major, VNNI-packed on AMX machines.
struct Operand {
    at::Tensor tensor; // keeps the memory alive
    const at::BFloat16 *data = nullptr;
    bool vnni = false;

    static Operand of(const at::Tensor &b_rows) { // [K, N] bf16 contiguous
        Operand op;
        const int64_t k = b_rows.size(0), n = b_rows.size(1);
        // cpublas::pack (oneDNN transform) only accepts ld_out in {16,32,48,64}; the AMX
        // brgemm just wants VNNI2 ([K/2, N, 2]) with ld_b = N, which is a plain interleave.
        op.vnni = k % 2 == 0 && at::native::cpublas::could_pack(at::kBFloat16);
        if (op.vnni) {
            op.tensor = at::empty_like(b_rows);
            const auto *src = b_rows.data_ptr<at::BFloat16>();
            auto *dst = op.tensor.data_ptr<at::BFloat16>();
            for (int64_t r = 0; r < k; r += 2)
                for (int64_t c = 0; c < n; c++) {
                    dst[r * n + c * 2] = src[r * n + c];
                    dst[r * n + c * 2 + 1] = src[(r + 1) * n + c];
                }
        } else {
            op.tensor = b_rows;
        }
        op.data = op.tensor.data_ptr<at::BFloat16>();
        return op;
    }
};

// C[m, d] (fp32) = A[m, d] (bf16) @ B for one tile of m <= BM rows.
void rotate(const at::BFloat16 *a, const Operand &b, float *c, int64_t m, int64_t d) {
    at::native::cpublas::brgemm(m, d, d, d, d, d, false, a, b.data, c, b.vnni);
}

// ---- AVX-512 row kernels (codec.cpp admits these codecs only on AVX-512 BW CPUs) ----

// The 16 `bits`-bit values of a chunk live in one 16*bits-bit little-endian word (2*bits
// bytes); lane shifts of its two int64 halves, the value mask and the byte mask of the word.
struct Chunk {
    __m512i shift_lo, shift_hi, value_mask;
    __mmask16 bytes;
    int stride;

    explicit Chunk(int bits)
        : shift_lo(_mm512_mullo_epi64(_mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0), _mm512_set1_epi64(bits))),
          shift_hi(_mm512_add_epi64(shift_lo, _mm512_set1_epi64(8 * bits))),
          value_mask(_mm512_set1_epi64((1 << bits) - 1)), bytes((1u << (2 * bits)) - 1),
          stride(2 * bits) {}

    void pack(__m512i idx, uint8_t *out) const { // 16 int32 values -> the word
        const __m512i lo = _mm512_sllv_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(idx)), shift_lo);
        const __m512i hi = _mm512_sllv_epi64(_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(idx, 1)), shift_hi);
        const uint64_t word = _mm512_reduce_or_epi64(_mm512_or_si512(lo, hi));
        _mm_mask_storeu_epi8(out, bytes, _mm_set_epi64x(0, word));
    }

    __m512i unpack(const uint8_t *in) const { // the word -> 16 int32 values
        const __m512i word = _mm512_set1_epi64(_mm_cvtsi128_si64(_mm_maskz_loadu_epi8(bytes, in)));
        const __m512i lo = _mm512_and_si512(_mm512_srlv_epi64(word, shift_lo), value_mask);
        const __m512i hi = _mm512_and_si512(_mm512_srlv_epi64(word, shift_hi), value_mask);
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(lo)), _mm512_cvtepi64_epi32(hi), 1);
    }
};

// One rotated row z[d] -> packed indices; returns |z|. Buckets by comparing z against the
// boundaries scaled by |z| (same order as y = z / |z| against them, without the division).
float encode_row(const float *z, int64_t d, const float *bnd, int nbnd, const Chunk &chunk, uint8_t *out) {
    __m512 acc = _mm512_setzero_ps();
    for (int64_t c = 0; c < d; c += 16) {
        const __m512 v = _mm512_loadu_ps(z + c);
        acc = _mm512_fmadd_ps(v, v, acc);
    }
    const float norm = std::sqrt(_mm512_reduce_add_ps(acc));
    __m512 scaled[15];
    for (int k = 0; k < nbnd; k++)
        scaled[k] = _mm512_set1_ps(bnd[k] * norm);
    const __m512i one = _mm512_set1_epi32(1);
    for (int64_t c = 0; c < d; c += 16) {
        const __m512 v = _mm512_loadu_ps(z + c);
        __m512i idx = _mm512_setzero_si512();
        for (int k = 0; k < nbnd; k++)
            idx = _mm512_mask_add_epi32(idx, _mm512_cmp_ps_mask(v, scaled[k], _CMP_GT_OQ), idx, one);
        chunk.pack(idx, out + (c / 16) * chunk.stride);
    }
    return norm;
}

// Packed indices + norm -> w[d] = bf16(norm * centroid[idx]); `cent` holds the <= 16 centroids.
void decode_row(const uint8_t *in, float norm, int64_t d, const Chunk &chunk, __m512 cent, uint16_t *w) {
    const __m512 scale = _mm512_set1_ps(norm);
    for (int64_t c = 0; c < d; c += 16) {
        const __m512i idx = chunk.unpack(in + (c / 16) * chunk.stride);
        const __m512 v = _mm512_mul_ps(scale, _mm512_permutexvar_ps(idx, cent));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(w + c), bf16x16(v));
    }
}

// Per-thread tile scratch: BM rows of fp32 (the rotation output) and of bf16 (the rotation
// input when it is not the page itself: decode's w, encode's widened fp8 rows).
struct Scratch {
    std::vector<float> f32;
    std::vector<uint16_t> bf16;

    static Scratch &of(int64_t d) {
        static thread_local Scratch s;
        if (s.f32.size() < static_cast<size_t>(BM * d)) {
            s.f32.resize(BM * d);
            s.bf16.resize(BM * d);
        }
        return s;
    }
};

// Codebook and rotation per (head_dim, bits), computed once per process.
struct Params {
    std::vector<float> centroids, boundaries;
    at::Tensor rotation; // P, [d, d] bf16
    Operand encode_b;    // P^T: z = x @ P^T
    Operand decode_b;    // P:   xhat = w @ P
};

const Params &params(int64_t d, int bits) {
    static std::mutex mutex;
    static std::map<std::pair<int64_t, int>, Params> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto [it, inserted] = cache.try_emplace({d, bits});
    if (inserted) {
        c10::InferenceMode guard;
        Params &p = it->second;
        compute_codebook(d, bits, p.centroids, p.boundaries);
        p.rotation = compute_rotation(d);
        p.encode_b = Operand::of(p.rotation.t().contiguous());
        p.decode_b = Operand::of(p.rotation);
        if (!p.encode_b.vnni) {
            static std::once_flag warned;
            std::call_once(warned, [] {
                fprintf(stderr, "[iaxl] kv_quant tqmse: no AMX bf16 on this CPU, the rotation "
                                "runs on MKL bf16 gemm (about 2x slower)\n");
            });
        }
    }
    return it->second;
}

class TqMseCodec final : public Codec {
  public:
    TqMseCodec(int bits, int64_t rows, int64_t d, int elem_size)
        : bits_(bits), rows_(rows), d_(d), elem_size_(elem_size), idx_bytes_(d * bits / 8),
          payload_bytes_(rows * (idx_bytes_ + sizeof(uint16_t))),
          name_("tqmse" + std::to_string(bits)), params_(params(d, bits)) {}

    const std::string &name() const override { return name_; }
    size_t page_bytes() const override { return rows_ * d_ * elem_size_; }
    // [rows x packed indices || rows x bf16 norm || zero padding to 64 B]
    size_t quant_bytes() const override { return align_page(payload_bytes_); }

    void encode(const uint8_t *src_base, size_t src_stride, uint8_t *dst_base, size_t dst_stride,
                const int64_t *ids, size_t n) const override {
        for_pages(n, params_.encode_b.vnni, [&](size_t i) {
            encode_page(src_base + ids[i] * src_stride, dst_base + ids[i] * dst_stride);
        });
    }

    void decode(const uint8_t *quant_base, size_t quant_stride, uint8_t *out_base,
                size_t out_stride, const int64_t *ids, size_t n) const override {
        for_pages(n, params_.decode_b.vnni, [&](size_t i) {
            decode_page(quant_base + ids[i] * quant_stride, out_base + ids[i] * out_stride);
        });
    }

  private:
    // parallel_for over pages, with each thread releasing its AMX tile config once at the end.
    template <class Body> static void for_pages(size_t n, bool vnni, Body &&body) {
        std::atomic<size_t> next{0};
        const int threads = static_cast<int>(std::min<size_t>(n, envs.IAXL_OMP_THREAD_NUM));
        parallel::run_threads(threads, [&](int) {
            for (size_t i = next++; i < n; i = next++)
                body(i);
            at::native::cpublas::brgemm_release(vnni);
        });
    }

    void encode_page(const uint8_t *page, uint8_t *out) const {
        Scratch &s = Scratch::of(d_);
        float *z = s.f32.data();
        const float *bnd = params_.boundaries.data();
        const int nbnd = static_cast<int>(params_.boundaries.size());
        auto *norms = reinterpret_cast<uint16_t *>(out + rows_ * idx_bytes_);
        const Chunk chunk(bits_);
        for (int64_t m0 = 0; m0 < rows_; m0 += BM) {
            const int64_t m = std::min(BM, rows_ - m0);
            const at::BFloat16 *x;
            if (elem_size_ == 1) {
                for (int64_t i = 0; i < m * d_; i += 32)
                    _mm512_storeu_si512(s.bf16.data() + i,
                                        bf16x32_from_fp8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(page + m0 * d_ + i))));
                x = reinterpret_cast<const at::BFloat16 *>(s.bf16.data());
            } else {
                x = reinterpret_cast<const at::BFloat16 *>(page) + m0 * d_;
            }
            rotate(x, params_.encode_b, z, m, d_);
            for (int64_t r = 0; r < m; r++)
                norms[m0 + r] = float_to_bf16(
                    encode_row(z + r * d_, d_, bnd, nbnd, chunk, out + (m0 + r) * idx_bytes_));
        }
        std::memset(out + payload_bytes_, 0, quant_bytes() - payload_bytes_);
    }

    void decode_page(const uint8_t *quant, uint8_t *out) const {
        Scratch &s = Scratch::of(d_);
        uint16_t *w = s.bf16.data();
        float *xhat = s.f32.data();
        const auto *norms = reinterpret_cast<const uint16_t *>(quant + rows_ * idx_bytes_);
        const Chunk chunk(bits_);
        const __m512 cent = _mm512_maskz_loadu_ps(static_cast<__mmask16>((1u << (1 << bits_)) - 1),
                                                  params_.centroids.data());
        for (int64_t m0 = 0; m0 < rows_; m0 += BM) {
            const int64_t m = std::min(BM, rows_ - m0);
            for (int64_t r = 0; r < m; r++) // the same fp32 product the GPU decoder rounds
                decode_row(quant + (m0 + r) * idx_bytes_, bf16_to_float(norms[m0 + r]), d_, chunk, cent,
                           w + r * d_);
            rotate(reinterpret_cast<const at::BFloat16 *>(w), params_.decode_b, xhat, m, d_);
            uint8_t *o = out + m0 * d_ * elem_size_;
            if (elem_size_ == 1) {
                for (int64_t i = 0; i < m * d_; i += 16)
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(o + i), fp8x16(_mm512_loadu_ps(xhat + i)));
            } else {
                for (int64_t i = 0; i < m * d_; i += 16)
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(o + i * 2), bf16x16(_mm512_loadu_ps(xhat + i)));
            }
        }
    }

    const int bits_;
    const int64_t rows_, d_, elem_size_, idx_bytes_;
    const size_t payload_bytes_;
    const std::string name_;
    const Params &params_;
};

} // namespace

std::vector<float> tqmse_centroids(int head_dim, int bits) { return params(head_dim, bits).centroids; }

std::vector<uint16_t> tqmse_rotation(int head_dim) {
    const at::Tensor &p = params(head_dim, 2).rotation;
    const auto *data = reinterpret_cast<const uint16_t *>(p.data_ptr());
    return {data, data + p.numel()};
}

std::unique_ptr<Codec> make_tqmse(int bits, int64_t rows, int64_t head_dim, int elem_size) {
    if (head_dim % 32 || head_dim > 1024)
        throw std::invalid_argument("tqmse: head_dim must be a multiple of 32 up to 1024");
    return std::make_unique<TqMseCodec>(bits, rows, head_dim, elem_size);
}

} // namespace iaxl::kv_quant
