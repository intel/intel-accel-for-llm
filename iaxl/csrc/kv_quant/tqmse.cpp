// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// tqmse<B>: TurboQuant-MSE page codec (codec.h). Every row x of head_dim bf16 values becomes
//
//     norm = |x @ P^T|,  y = (x @ P^T) / norm,  idx[c] = bucket of y[c] in the Lloyd-Max codebook
//
// with P a Haar-random rotation shared by encoder and decoder (fixed seed), so the rotated
// coordinates are near-Gaussian whatever the model and one codebook fits all. The decoder
// rebuilds w[c] = norm * centroid[idx[c]] in bf16 and rotates back: xhat = w @ P. Both
// rotations are bf16 x bf16 -> fp32 products of 32-row tiles with a VNNI-packed P, on AMX
// where the CPU has it (the oneDNN ukernel behind at::native::cpublas::brgemm, or for encode
// the tile kernel below, see `Rotation`), else on torch's fallback, MKL cblas_gemm_bf16bf16f32
// (AVX-512 fp32 FMAs, roughly 2x slower; see the ONEDNN_MAX_CPU_ISA numbers in the commit log).
//
// A page is processed in tiles of BM rows: the rotation of a tile lands in a per-thread fp32
// scratch that stays in L1 and the per-row work (norm, bucketing, bit packing / unpacking,
// bf16 rounding) runs on it with AVX-512, so the fp32 intermediates never round-trip memory;
// the scratch is two tiles deep and the rotation of one tile is interleaved with the row work
// of its neighbours. fp8 pages are widened to bf16 (exact) into the scratch before the
// rotation and narrowed from fp32 after it; the quantized page is the same either way.
//
// Why the tile kernel is interleaved, and only in encode (measured on a Xeon 6767P):
//
// - Run on its own, the hand-written AMX kernel is no faster than oneDNN's (1.3 vs 1.5 us per
//   32 x 128 x 128 call, against 0.4 us of pure tdpbf16ps throughput). Tile registers are not
//   renamed: a tileloadd into a tile has to wait for the tdpbf16ps still reading it, so one
//   K-step (4 loads, 4 products) costs ~95 cycles whatever the instruction order. The rotation
//   is therefore split into K-steps and issued between rows of AVX-512 work, which fills those
//   bubbles; and the tile stores of a finished block are delayed by one step, because a tile
//   store whose data is not ready yet stalls every later load whose low 12 address bits match
//   (the row work reads the other scratch buffer, 16 KiB away).
// - Interleaving does not pay off in decode. A micro-benchmark shows AMX overlapping with AVX
//   ALU work and loads, but as soon as the AVX side issues a dozen 64 B stores per K-step
//   (decode writes 512 B of w and 512 B of page per row) the two serialize completely. Decode
//   keeps the single oneDNN brgemm call per tile; its gains come from the row kernels alone.
//
// The codebook / rotation math follows kvzip's tq2 kernel (Beta Lloyd-Max on the sphere).
//
// tqmse2x[N] (codec.h): the last N rotated coordinates of a row keep only their sign (the 1-bit
// Lloyd-Max codebook, boundary 0), the first head_dim - N the 2-bit codebook. The rotation makes
// the coordinates exchangeable, so which N is immaterial; N = 16 absorbs exactly the bf16 norm
// and a row is head_dim/4 bytes. Expected distortion per unit of energy: 2 bit 0.1175, 1 bit
// 0.3634, so N = 16 of 256 costs about 13 % more MSE than tqmse2.
// TODO(nvfp4): an nvfp4 page row is head_dim/2 + head_dim/16 bytes (e2m1 pairs + e4m3 block
// scales), 144 B for head_dim 256, which no 64-B multiple divides; fitting k quantized rows into
// one would need N chosen per geometry (or a negative N: 3-bit chunks padding the row up), and
// the encoder / decoder to read and write the data | scale layout. Not supported: codec_by_name
// admits bf16 and fp8 pages only.

#include "codec.h"

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/native/CPUBlas.h>

#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>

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

// 1: encode's rotation runs on the hand-written AMX tile kernel, interleaved with the row work
// (Xeon 6767P, 256 x 128 pages, one thread: tqmse2 encode 21 -> 18 us); 0: it goes through
// at::native::cpublas::brgemm (the oneDNN ukernel) like decode's.
#ifndef IAXL_TQMSE_AMX_KERNEL
#define IAXL_TQMSE_AMX_KERNEL 1
#endif

namespace iaxl::kv_quant {
namespace {

constexpr int64_t ROTATION_SEED = 42;
constexpr int64_t BM = 32; // rows per rotation call (two 16-row AMX tiles)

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

// ---- The rotation: C[m, d] (fp32) = A[m, d] (bf16) @ B[d, d] (bf16), m <= BM, d % 32 == 0 ----

// Tile data needs the kernel's permission once per process (the first tile instruction
// without it is SIGILL); oneDNN asks for the same when its ukernel is used.
bool amx_usable() {
    static const bool usable = [] {
        if (!IAXL_TQMSE_AMX_KERNEL || !__builtin_cpu_supports("amx-bf16") || !__builtin_cpu_supports("amx-tile"))
            return false;
        constexpr long ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18;
        return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
    }();
    return usable;
}

// The thread's tile configuration: tiles 0-3 hold C (16 rows x 16 fp32 each, a 2x2 block of 32
// rows x 32 columns), 4-5 the A rows (16 x 32 bf16), 6-7 the B pairs (16 K-pairs x 16 columns,
// VNNI). Rows above `m` are left out of the A and C tiles, so m = 1..32 reads and writes exactly
// the page's rows.
struct Tiles {
    struct alignas(64) Config {
        uint8_t palette = 1, start_row = 0, reserved[14] = {};
        uint16_t colsb[16] = {};
        uint8_t rows[16] = {};
    };
    int64_t m = -1; // rows configured, -1 = released

    void configure(int64_t rows) {
        if (rows == m)
            return;
        Config cfg;
        const uint8_t m0 = static_cast<uint8_t>(std::min<int64_t>(rows, 16)), m1 = static_cast<uint8_t>(rows - m0);
        for (int t : {0, 1, 4})
            cfg.rows[t] = m0, cfg.colsb[t] = 64;
        for (int t : {2, 3, 5})
            cfg.rows[t] = m1, cfg.colsb[t] = m1 ? 64 : 0;
        for (int t : {6, 7})
            cfg.rows[t] = 16, cfg.colsb[t] = 64;
        _tile_loadconfig(&cfg);
        m = rows;
    }

    void release() {
        if (m >= 0) {
            _tile_release();
            m = -1;
        }
    }

    static Tiles &of_thread() {
        static thread_local Tiles t;
        return t;
    }
};

// One K-step (32 of the d products) of columns [n, n + 32) of C for one (TWO: two) 16-row A
// tile(s), and the store of the finished block; lda / ldc are the row strides in elements. B is
// VNNI2 packed: element (k, n) of the rotation at b[(k / 2) * 2 * d + n * 2 + k % 2].
template <bool TWO>
void amx_kstep(const uint16_t *a, int64_t lda, const uint16_t *b, int64_t d, int64_t n, int64_t k) {
    const size_t sa = lda * 2, sb = d * 4; // bytes
    if (k == 0) {
        _tile_zero(0);
        _tile_zero(1);
        if (TWO) {
            _tile_zero(2);
            _tile_zero(3);
        }
    }
    _tile_loadd(6, b + k * d + n * 2, sb);
    _tile_loadd(7, b + k * d + (n + 16) * 2, sb);
    _tile_loadd(4, a + k, sa);
    _tile_dpbf16ps(0, 4, 6);
    _tile_dpbf16ps(1, 4, 7);
    if (TWO) {
        _tile_loadd(5, a + 16 * lda + k, sa);
        _tile_dpbf16ps(2, 5, 6);
        _tile_dpbf16ps(3, 5, 7);
    }
}

template <bool TWO> void amx_store(float *c, int64_t ldc, int64_t n) {
    const size_t sc = ldc * 4;
    _tile_stored(0, c + n, sc);
    _tile_stored(1, c + n + 16, sc);
    if (TWO) {
        _tile_stored(2, c + 16 * ldc + n, sc);
        _tile_stored(3, c + 16 * ldc + n + 16, sc);
    }
}

// A rotation's right operand: B[k][n] row-major, VNNI-packed where the rotation runs on AMX.
struct Operand {
    at::Tensor tensor; // keeps the memory alive
    const at::BFloat16 *data = nullptr;
    bool vnni = false; // VNNI2 packed: the tile kernel or the oneDNN brgemm ukernel; else MKL
    bool amx = false;  // the tile kernel

    static Operand of(const at::Tensor &b_rows, bool tile_kernel) { // [K, N] bf16 contiguous
        Operand op;
        const int64_t k = b_rows.size(0), n = b_rows.size(1);
        // cpublas::pack (oneDNN transform) only accepts ld_out in {16,32,48,64}; the AMX
        // kernels just want VNNI2 ([K/2, N, 2]) with ld_b = N, which is a plain interleave.
        op.amx = tile_kernel && amx_usable();
        op.vnni = k % 2 == 0 && (op.amx || at::native::cpublas::could_pack(at::kBFloat16));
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

// The rotation of one tile of m <= BM rows. With the tile kernel it is issued one K-step (4
// tile loads, 4 products) at a time between the AVX-512 row work of the neighbouring tile(s):
// the tile instructions are latency bound (a tile cannot be reloaded before the products
// reading it complete; a K-step is about as long as a row's work) and would block retirement
// if issued all at once, interleaved they ride along the row work and part of their latency
// is hidden. The row work's own stores limit that: tile loads wait for older stores, so the
// overlap is worth it for encode (a few small stores per row) and not for decode (512 B of w
// and of the page per row), see `params`. The other backends run the whole product in start().
class Rotation {
  public:
    Rotation(const Operand &b, int64_t d) : b_(b), b16_(reinterpret_cast<const uint16_t *>(b.data)), d_(d) {}

    void start(const at::BFloat16 *a, int64_t lda, float *c, int64_t ldc, int64_t m) {
        a_ = reinterpret_cast<const uint16_t *>(a);
        lda_ = lda;
        c_ = c;
        ldc_ = ldc;
        m_ = m;
        n_ = k_ = 0;
        store_ = false;
        if (b_.amx) {
            Tiles::of_thread().configure(m);
            for (int64_t r = 0; r < m; r++) // the tile loads come too late to hide a miss
                for (int64_t i = 0; i < d_; i += 32)
                    _mm_prefetch(reinterpret_cast<const char *>(a_ + r * lda + i), _MM_HINT_T0);
        } else {
            at::native::cpublas::brgemm(m, d_, d_, lda, d_, ldc, false, a, b_.data, c, b_.vnni);
            n_ = d_;
        }
    }

    // The K-steps left, spread over `rows` rows of work: steps(rows) per row every gap(rows) rows.
    int64_t steps(int64_t rows) const { return (pending() + rows - 1) / rows; }
    int64_t gap(int64_t rows) const { return std::max<int64_t>(1, rows / std::max<int64_t>(pending(), 1)); }

    void step() {
        if (n_ >= d_ && !store_)
            return;
        // The block finished by the previous step is stored now that its products are complete: a
        // tile store issued before its data is ready holds up every later load that matches its
        // low 12 address bits (the row work's loads of the other scratch buffer do).
        if (store_) {
            if (m_ > 16)
                amx_store<true>(c_, ldc_, n_ - 32);
            else
                amx_store<false>(c_, ldc_, n_ - 32);
            store_ = false;
            if (n_ >= d_)
                return;
        }
        if (m_ > 16)
            amx_kstep<true>(a_, lda_, b16_, d_, n_, k_);
        else
            amx_kstep<false>(a_, lda_, b16_, d_, n_, k_);
        if ((k_ += 32) == d_) {
            k_ = 0;
            n_ += 32;
            store_ = true;
        }
    }

    void finish() {
        while (n_ < d_ || store_)
            step();
    }

    // Each thread drops its tile state after a batch of pages (the tile registers are per thread);
    // torch's brgemm caches its tile configuration per thread too, so it is told to reconfigure.
    static void release(const Operand &b) {
        if (b.amx)
            Tiles::of_thread().release();
        at::native::cpublas::brgemm_release(b.vnni);
    }

  private:
    int64_t pending() const { return (d_ - n_) / 32 * (d_ / 32) - k_ / 32; }

    const Operand &b_;
    const uint16_t *b16_;
    const int64_t d_;
    const uint16_t *a_ = nullptr;
    float *c_ = nullptr;
    int64_t lda_ = 0, ldc_ = 0, m_ = 0; // strides, rows of the tile
    int64_t n_ = 0, k_ = 0;             // the next K-step: column block, K offset
    bool store_ = false;                // block n_ - 32 is complete in the tiles, not stored yet
};

// ---- AVX-512 row kernels (codec.cpp admits these codecs only on AVX-512 BW CPUs) ----

// The 16 BITS-bit values of a chunk live in one 16*BITS-bit little-endian word (2*BITS bytes).
template <int BITS> struct Chunk {
    static constexpr int BYTES = 2 * BITS;
    __m512i shifts, mask, bytes; // per value: its bit offset in its dword, the value mask, pshufb control

    Chunk() {
        int32_t s[16], b[16];
        for (int i = 0; i < 16; i++) {
            const int bit = i * BITS, byte = bit >> 3;
            s[i] = BITS == 2 ? bit : bit & 7;
            b[i] = byte | (byte + 1) << 8 | 0x8080 << 16; // dword <- word bytes [byte, byte + 1], 0, 0
        }
        shifts = _mm512_loadu_si512(s);
        bytes = _mm512_loadu_si512(b);
        mask = _mm512_set1_epi32((1 << BITS) - 1);
    }

    // 16 int32 values -> the word. Neighbours merge through widening multiply-adds: bytes ->
    // pairs of 2*BITS bits -> quads of 4*BITS bits, and the four quads are narrowed or joined.
    static void pack(__m512i idx, uint8_t *out) {
        const __m128i v = _mm512_cvtepi32_epi8(idx);
        const __m128i pairs = _mm_maddubs_epi16(v, _mm_set1_epi16(1 | (1 << BITS) << 8));
        const __m128i quads = _mm_madd_epi16(pairs, _mm_set1_epi32(1 | (1 << (2 * BITS)) << 16));
        if constexpr (BITS == 2) {
            const uint32_t word = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_cvtepi32_epi8(quads)));
            std::memcpy(out, &word, 4);
        } else if constexpr (BITS == 4) {
            const uint64_t word = static_cast<uint64_t>(_mm_cvtsi128_si64(_mm_cvtepi32_epi16(quads)));
            std::memcpy(out, &word, 8);
        } else { // 12-bit quads: [q0 | q1 << 32, q2 | q3 << 32] -> [q0 | q1 << 12, q2 | q3 << 12] -> 48 bits
            const __m128i halves = _mm_or_si128(_mm_and_si128(quads, _mm_set1_epi64x(0xFFF)), _mm_srli_epi64(quads, 20));
            const uint64_t word = static_cast<uint64_t>(_mm_cvtsi128_si64(halves)) |
                                  static_cast<uint64_t>(_mm_extract_epi64(halves, 1)) << 24;
            std::memcpy(out, &word, 6);
        }
    }

    // The word -> 16 int32 values: every lane takes the bytes holding its value, shifts and masks.
    __m512i unpack(const uint8_t *in) const {
        __m512i v;
        if constexpr (BITS == 2) {
            int32_t word;
            std::memcpy(&word, in, 4);
            return _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(word), shifts), mask);
        } else if constexpr (BITS == 4) {
            int64_t word;
            std::memcpy(&word, in, 8);
            v = _mm512_set1_epi64(word);
        } else {
            v = _mm512_broadcastq_epi64(_mm_maskz_loadu_epi8(0x3F, in));
        }
        return _mm512_and_si512(_mm512_srlv_epi32(_mm512_shuffle_epi8(v, bytes), shifts), mask);
    }
};

// Rotated rows z[R][d] (stride ldz) -> packed indices (stride ldo) and the norms |z|. Buckets
// by comparing z against the boundaries scaled by |z| (same order as y = z / |z| against them,
// without the division): 2 bits count the 3 boundaries passed, more bits binary-search the
// 2^BITS - 1 boundaries held in one vector. Coordinates from `d2` on (tqmse2x's tail) keep their
// sign bit: the compare mask is the packed chunk. Two rows at a time: each row's norm -> sqrt ->
// compares is a serial chain, two of them interleave.
template <int BITS, int R>
void encode_rows(const float *z, int64_t ldz, int64_t d, int64_t d2, const float *bnd, const Chunk<BITS> &chunk,
                 uint8_t *out, int64_t ldo, uint16_t *norms) {
    constexpr int NBND = (1 << BITS) - 1;
    __m512 acc[R];
    for (int r = 0; r < R; r++)
        acc[r] = _mm512_setzero_ps();
    for (int64_t c = 0; c < d; c += 16)
        for (int r = 0; r < R; r++) {
            const __m512 v = _mm512_loadu_ps(z + r * ldz + c);
            acc[r] = _mm512_fmadd_ps(v, v, acc[r]);
        }
    __m512 scaled[R][BITS == 2 ? 3 : 1]; // the scaled boundaries: one per vector, or all in one
    for (int r = 0; r < R; r++) {
        const float norm = std::sqrt(_mm512_reduce_add_ps(acc[r]));
        norms[r] = float_to_bf16(norm);
        if constexpr (BITS == 2)
            for (int k = 0; k < 3; k++)
                scaled[r][k] = _mm512_set1_ps(bnd[k] * norm);
        else
            scaled[r][0] = _mm512_mul_ps(_mm512_maskz_loadu_ps((1u << NBND) - 1, bnd), _mm512_set1_ps(norm));
    }
    const __m512i one = _mm512_set1_epi32(1);
    for (int64_t c = 0; c < d; c += 16)
        for (int r = 0; r < R; r++) {
            const __m512 v = _mm512_loadu_ps(z + r * ldz + c);
            if (BITS == 2 && c >= d2) {
                const uint16_t signs = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GT_OQ);
                std::memcpy(out + r * ldo + d2 / 4 + (c - d2) / 8, &signs, 2);
                continue;
            }
            __m512i idx = _mm512_setzero_si512();
            if constexpr (BITS == 2) {
                for (int k = 0; k < 3; k++)
                    idx = _mm512_mask_add_epi32(idx, _mm512_cmp_ps_mask(v, scaled[r][k], _CMP_GT_OQ), idx, one);
            } else {
                for (int bit = 1 << (BITS - 1); bit; bit >>= 1) { // boundary j separates buckets j and j + 1
                    const __m512i up = _mm512_add_epi32(idx, _mm512_set1_epi32(bit));
                    const __m512 thr = _mm512_permutexvar_ps(_mm512_sub_epi32(up, one), scaled[r][0]);
                    idx = _mm512_mask_mov_epi32(idx, _mm512_cmp_ps_mask(v, thr, _CMP_GT_OQ), up);
                }
            }
            chunk.pack(idx, out + r * ldo + (c / 16) * Chunk<BITS>::BYTES);
        }
}

// Packed indices + norm -> w[d] = bf16(norm * centroid[idx]); `cent` holds the <= 16 centroids,
// `low` the two of the sign-bit coordinates from `d2` on.
template <int BITS>
void decode_row(const uint8_t *in, float norm, int64_t d, int64_t d2, const Chunk<BITS> &chunk, __m512 cent,
                const float *low, uint16_t *w) {
    const __m512 scale = _mm512_set1_ps(norm);
    const __m512 neg = _mm512_set1_ps(norm * low[0]), pos = _mm512_set1_ps(norm * low[1]);
    auto values = [&](int64_t c) {
        if (BITS == 2 && c >= d2) {
            uint16_t signs;
            std::memcpy(&signs, in + d2 / 4 + (c - d2) / 8, 2);
            return _mm512_mask_blend_ps(signs, neg, pos);
        }
        return _mm512_mul_ps(scale, _mm512_permutexvar_ps(chunk.unpack(in + (c / 16) * Chunk<BITS>::BYTES), cent));
    };
    for (int64_t c = 0; c < d; c += 32)
        _mm512_storeu_si512(w + c, bf16x32(values(c), values(c + 16)));
}

// Per-thread tile scratch, two tiles deep so that a tile's rotation can run while its
// neighbours' rows are worked on: BM rows of fp32 (the rotation output) and of bf16 (the
// rotation input when it is not the page itself: decode's w, encode's widened fp8 rows).
struct Scratch {
    std::vector<float> f32_store;
    std::vector<uint16_t> bf16_store;
    int64_t ld = 0; // row stride, elements

    float *f32(int b) { return f32_store.data() + b * BM * ld; }
    uint16_t *bf16(int b) { return bf16_store.data() + b * BM * ld; }

    static Scratch &of(int64_t d) {
        static thread_local Scratch s;
        if (s.ld != d) {
            s.ld = d;
            s.f32_store.assign(2 * BM * d, 0.f);
            s.bf16_store.assign(2 * BM * d, 0);
        }
        return s;
    }
};

// Codebook and rotation per (head_dim, bits), computed once per process.
struct Params {
    std::vector<float> centroids, boundaries;
    std::vector<float> low_centroids; // the 1-bit codebook (tqmse2x's tail)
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
        std::vector<float> zero;
        compute_codebook(d, 1, p.low_centroids, zero);
        p.rotation = compute_rotation(d);
        // The tile kernel pays off where the row work it is interleaved with leaves the memory
        // pipeline room: encode's (a few small stores per row). Decode's rows store 512 B of w
        // and the page and do not overlap with it, so the ukernel's monolithic call stays there.
        p.encode_b = Operand::of(p.rotation.t().contiguous(), true);
        p.decode_b = Operand::of(p.rotation, false);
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
    // `low` coordinates (the last ones) take 1 bit, the other d - low take `bits`.
    TqMseCodec(int bits, int64_t rows, int64_t d, int elem_size, int64_t low)
        : bits_(bits), rows_(rows), d_(d), d2_(d - low), elem_size_(elem_size), idx_bytes_(d2_ * bits / 8 + low / 8),
          payload_bytes_(rows * (idx_bytes_ + sizeof(uint16_t))),
          name_(low ? "tqmse2x" + (low == 16 ? std::string() : std::to_string(low)) : "tqmse" + std::to_string(bits)),
          params_(params(d, bits)) {}

    const std::string &name() const override { return name_; }
    size_t page_bytes() const override { return rows_ * d_ * elem_size_; }
    // [rows x packed indices || rows x bf16 norm || zero padding to 64 B]
    size_t quant_bytes() const override { return align_page(payload_bytes_); }

    void encode(const uint8_t *src_base, size_t src_stride, uint8_t *dst_base, size_t dst_stride,
                const int64_t *ids, size_t n) const override {
        for_pages(n, params_.encode_b, [&](size_t i) {
            encode_page(src_base + ids[i] * src_stride, dst_base + ids[i] * dst_stride);
        });
    }

    void decode(const uint8_t *quant_base, size_t quant_stride, uint8_t *out_base,
                size_t out_stride, const int64_t *ids, size_t n) const override {
        for_pages(n, params_.decode_b, [&](size_t i) {
            decode_page(quant_base + ids[i] * quant_stride, out_base + ids[i] * out_stride);
        });
    }

  private:
    // parallel_for over pages, with each thread releasing its AMX tile state once at the end.
    template <class Body> static void for_pages(size_t n, const Operand &b, Body &&body) {
        std::atomic<size_t> next{0};
        const int threads = static_cast<int>(std::min<size_t>(n, envs.IAXL_OMP_THREAD_NUM));
        parallel::run_threads(threads, [&](int) {
            for (size_t i = next++; i < n; i = next++)
                body(i);
            Rotation::release(b);
        });
    }

    int64_t tiles() const { return (rows_ + BM - 1) / BM; }
    int64_t tile_rows(int64_t t) const { return std::min(BM, rows_ - t * BM); }

    void encode_page(const uint8_t *page, uint8_t *out) const {
        switch (bits_) {
        case 2:
            return encode_page<2>(page, out);
        case 3:
            return encode_page<3>(page, out);
        default:
            return encode_page<4>(page, out);
        }
    }

    void decode_page(const uint8_t *quant, uint8_t *out) const {
        switch (bits_) {
        case 2:
            return decode_page<2>(quant, out);
        case 3:
            return decode_page<3>(quant, out);
        default:
            return decode_page<4>(quant, out);
        }
    }

    // Tile t's rotation runs while tile t - 1's rows are bucketed.
    template <int BITS> void encode_page(const uint8_t *page, uint8_t *out) const {
        Scratch &s = Scratch::of(d_);
        const int64_t ld = s.ld;
        const Chunk<BITS> chunk;
        const float *bnd = params_.boundaries.data();
        auto *norms = reinterpret_cast<uint16_t *>(out + rows_ * idx_bytes_);
        Rotation rot(params_.encode_b, d_);
        // Tile t as the rotation's input: the page's rows, or fp8 widened (exact) into s.bf16(t & 1).
        auto start = [&](int64_t t) {
            if (elem_size_ != 1)
                return rot.start(reinterpret_cast<const at::BFloat16 *>(page) + t * BM * d_, d_, s.f32(t & 1), ld, tile_rows(t));
            const uint8_t *src = page + t * BM * d_;
            uint16_t *dst = s.bf16(t & 1);
            for (int64_t r = 0; r < tile_rows(t); r++)
                for (int64_t i = 0; i < d_; i += 32)
                    _mm512_storeu_si512(dst + r * ld + i,
                                        bf16x32_from_fp8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + r * d_ + i))));
            rot.start(reinterpret_cast<const at::BFloat16 *>(dst), ld, s.f32(t & 1), ld, tile_rows(t));
        };
        start(0);
        rot.finish();
        for (int64_t t = 0; t < tiles(); t++) {
            const int64_t m = tile_rows(t);
            const bool next = t + 1 < tiles();
            if (next)
                start(t + 1);
            const int64_t pairs = (m + 1) / 2, steps = rot.steps(pairs), gap = rot.gap(pairs);
            const float *z = s.f32(t & 1);
            for (int64_t p = 0; p < pairs; p++) {
                if (next && p % gap == 0)
                    for (int64_t i = 0; i < steps; i++)
                        rot.step();
                const int64_t r = 2 * p, row = t * BM + r;
                if (r + 1 < m)
                    encode_rows<BITS, 2>(z + r * ld, ld, d_, d2_, bnd, chunk, out + row * idx_bytes_, idx_bytes_, norms + row);
                else
                    encode_rows<BITS, 1>(z + r * ld, ld, d_, d2_, bnd, chunk, out + row * idx_bytes_, idx_bytes_, norms + row);
            }
            if (next)
                rot.finish();
        }
        std::memset(out + payload_bytes_, 0, quant_bytes() - payload_bytes_);
    }

    // Tile t's rotation runs while tile t + 1's rows are decoded into w and tile t - 1's rotated
    // rows are narrowed into the page.
    template <int BITS> void decode_page(const uint8_t *quant, uint8_t *out) const {
        Scratch &s = Scratch::of(d_);
        const int64_t ld = s.ld;
        const Chunk<BITS> chunk;
        const auto *norms = reinterpret_cast<const uint16_t *>(quant + rows_ * idx_bytes_);
        const __m512 cent = _mm512_maskz_loadu_ps(static_cast<__mmask16>((1u << (1 << BITS)) - 1),
                                                  params_.centroids.data());
        const float *low = params_.low_centroids.data();
        Rotation rot(params_.decode_b, d_);
        auto decode = [&](int64_t t, int64_t r) { // the same fp32 product the GPU decoder rounds
            const int64_t row = t * BM + r;
            decode_row<BITS>(quant + row * idx_bytes_, bf16_to_float(norms[row]), d_, d2_, chunk, cent, low,
                             s.bf16(t & 1) + r * ld);
        };
        auto narrow = [&](int64_t t, int64_t r) {
            const float *xhat = s.f32(t & 1) + r * ld;
            uint8_t *o = out + (t * BM + r) * d_ * elem_size_;
            if (elem_size_ == 1)
                for (int64_t i = 0; i < d_; i += 32)
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(o + i),
                                        _mm256_inserti128_si256(_mm256_castsi128_si256(fp8x16(_mm512_loadu_ps(xhat + i))),
                                                                fp8x16(_mm512_loadu_ps(xhat + i + 16)), 1));
            else
                for (int64_t i = 0; i < d_; i += 32)
                    _mm512_storeu_si512(o + i * 2, bf16x32(_mm512_loadu_ps(xhat + i), _mm512_loadu_ps(xhat + i + 16)));
        };
        for (int64_t r = 0; r < tile_rows(0); r++)
            decode(0, r);
        for (int64_t t = 0; t < tiles(); t++) {
            const int64_t ahead = t + 1 < tiles() ? tile_rows(t + 1) : 0, behind = t > 0 ? tile_rows(t - 1) : 0;
            rot.start(reinterpret_cast<const at::BFloat16 *>(s.bf16(t & 1)), ld, s.f32(t & 1), ld, tile_rows(t));
            const int64_t rows = std::max(ahead, behind);
            const int64_t steps = rows ? rot.steps(rows) : 0, gap = rows ? rot.gap(rows) : 1;
            for (int64_t r = 0; r < rows; r++) {
                if (r % gap == 0)
                    for (int64_t i = 0; i < steps; i++)
                        rot.step();
                if (r < ahead)
                    decode(t + 1, r);
                if (r < behind)
                    narrow(t - 1, r);
            }
            rot.finish();
        }
        for (int64_t r = 0; r < tile_rows(tiles() - 1); r++)
            narrow(tiles() - 1, r);
    }

    const int bits_;
    const int64_t rows_, d_, d2_, elem_size_, idx_bytes_;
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

std::unique_ptr<Codec> make_tqmse(int bits, int64_t rows, int64_t head_dim, int elem_size, int64_t low) {
    if (head_dim % 32 || head_dim > 1024)
        throw std::invalid_argument("tqmse: head_dim must be a multiple of 32 up to 1024");
    if (low && bits != 2)
        throw std::invalid_argument("tqmse: only tqmse2 takes a 1-bit tail (tqmse2x)");
    if (low < 0 || low % 16 || low >= head_dim)
        throw std::invalid_argument("tqmse2x[N]: N must be a positive multiple of 16 below head_dim");
    return std::make_unique<TqMseCodec>(bits, rows, head_dim, elem_size, low);
}

} // namespace iaxl::kv_quant
