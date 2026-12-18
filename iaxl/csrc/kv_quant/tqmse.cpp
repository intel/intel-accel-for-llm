// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// tqmse<B>: TurboQuant-MSE page codec (codec.h). Every row x of head_dim bf16 values becomes
//
//     norm = |x @ P^T|,  y = (x @ P^T) / norm,  idx[c] = bucket of y[c] in the Lloyd-Max codebook
//
// with P a Haar-random rotation shared by encoder and decoder (fixed seed), so the rotated
// coordinates are near-Gaussian whatever the model and one codebook fits all. The decoder
// rebuilds w[c] = norm * centroid[idx[c]] in bf16 and rotates back: xhat = w @ P. Both
// rotations run on at::native::cpublas::brgemm: the AMX kernel with a VNNI-packed P where the
// CPU has it, else PyTorch's reference loop (slow; for tests and development machines).
//
// The codebook / rotation math follows kvzip's tq2 kernel (Beta Lloyd-Max on the sphere).

#include "codec.h"

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/native/CPUBlas.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

#include "bits.h"
#include "parallel.h"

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

// C[M, d] (fp32) = A[M, d] (bf16) @ B, in blocks of BM rows.
void rotate(const at::BFloat16 *a, const Operand &b, float *c, int64_t m, int64_t d) {
    for (int64_t m0 = 0; m0 < m; m0 += BM)
        at::native::cpublas::brgemm(std::min(BM, m - m0), d, d, d, d, d, false, a + m0 * d,
                                    b.data, c + m0 * d, b.vnni);
}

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
                                "runs on PyTorch's reference brgemm (slow, fine for tests)\n");
            });
        }
    }
    return it->second;
}

class TqMseCodec final : public Codec {
  public:
    TqMseCodec(int bits, int64_t rows, int64_t d)
        : bits_(bits), rows_(rows), d_(d), idx_bytes_(d * bits / 8),
          payload_bytes_(rows * (idx_bytes_ + sizeof(uint16_t))),
          name_("tqmse" + std::to_string(bits)), params_(params(d, bits)) {}

    const std::string &name() const override { return name_; }
    size_t page_bytes() const override { return rows_ * d_ * sizeof(uint16_t); }
    // [rows x packed indices || rows x bf16 norm || zero padding to 64 B]
    size_t quant_bytes() const override { return align_page(payload_bytes_); }

    void encode(const uint8_t *src_base, size_t src_stride, uint8_t *dst_base, size_t dst_stride,
                const int64_t *ids, size_t n) const override {
        parallel::parallel_for(n, [&](size_t i) {
            // Scratch and the AMX tile release are per page: both are cheap next to the rotation.
            std::vector<float> z(rows_ * d_), y(d_);
            std::vector<uint8_t> idx(d_);
            encode_page(src_base + ids[i] * src_stride, dst_base + ids[i] * dst_stride, z.data(),
                        y.data(), idx.data());
            at::native::cpublas::brgemm_release(params_.encode_b.vnni);
        });
    }

    void decode(const uint8_t *quant_base, size_t quant_stride, uint8_t *out_base,
                size_t out_stride, const int64_t *ids, size_t n) const override {
        parallel::parallel_for(n, [&](size_t i) {
            std::vector<at::BFloat16> w(rows_ * d_);
            std::vector<float> xhat(rows_ * d_);
            std::vector<uint8_t> idx(d_);
            decode_page(quant_base + ids[i] * quant_stride, out_base + ids[i] * out_stride, w.data(),
                        xhat.data(), idx.data());
            at::native::cpublas::brgemm_release(params_.decode_b.vnni);
        });
    }

  private:
    void encode_page(const uint8_t *page, uint8_t *out, float *z, float *y, uint8_t *idx) const {
        rotate(reinterpret_cast<const at::BFloat16 *>(page), params_.encode_b, z, rows_, d_);
        const float *bnd = params_.boundaries.data();
        const int nbnd = static_cast<int>(params_.boundaries.size());
        auto *norms = reinterpret_cast<uint16_t *>(out + rows_ * idx_bytes_);
        for (int64_t r = 0; r < rows_; r++) {
            const float *zr = z + r * d_;
            float sum = 0.f;
            for (int64_t c = 0; c < d_; c++)
                sum += zr[c] * zr[c];
            const float norm = std::sqrt(sum), inv = norm > 0.f ? 1.f / norm : 0.f;
            for (int64_t c = 0; c < d_; c++)
                y[c] = zr[c] * inv;
            // idx = number of boundaries below y: the loops vectorize over c.
            std::fill_n(idx, d_, uint8_t{0});
            for (int k = 0; k < nbnd; k++)
                for (int64_t c = 0; c < d_; c++)
                    idx[c] += y[c] > bnd[k];
            pack_bits(idx, d_, bits_, out + r * idx_bytes_);
            norms[r] = float_to_bf16(norm);
        }
        std::memset(out + payload_bytes_, 0, quant_bytes() - payload_bytes_);
    }

    void decode_page(const uint8_t *quant, uint8_t *out, at::BFloat16 *w, float *xhat,
                     uint8_t *idx) const {
        const float *cent = params_.centroids.data();
        const auto *norms = reinterpret_cast<const uint16_t *>(quant + rows_ * idx_bytes_);
        for (int64_t r = 0; r < rows_; r++) {
            unpack_bits(quant + r * idx_bytes_, d_, bits_, idx);
            const float norm = bf16_to_float(norms[r]);
            for (int64_t c = 0; c < d_; c++) // the same fp32 product the GPU decoder rounds
                w[r * d_ + c] = at::BFloat16(norm * cent[idx[c]]);
        }
        rotate(w, params_.decode_b, xhat, rows_, d_);
        auto *o = reinterpret_cast<uint16_t *>(out);
        for (int64_t i = 0; i < rows_ * d_; i++)
            o[i] = float_to_bf16(xhat[i]);
    }

    const int bits_;
    const int64_t rows_, d_, idx_bytes_;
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

std::unique_ptr<Codec> make_tqmse(int bits, int64_t rows, int64_t head_dim) {
    if (head_dim % 32 || head_dim > 1024)
        throw std::invalid_argument("tqmse: head_dim must be a multiple of 32 up to 1024");
    return std::make_unique<TqMseCodec>(bits, rows, head_dim);
}

} // namespace iaxl::kv_quant
