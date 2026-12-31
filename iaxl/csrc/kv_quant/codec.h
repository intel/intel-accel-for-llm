// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Lossy page codecs for KV caches (kvinf's quantized host mirror). A page is `rows` head
// vectors of `head_dim` values laid out back to back, bf16 (elem_size 2) or fp8 e4m3fn (elem_size
// 1, vLLM's `--kv-cache-dtype fp8`); a codec turns it into a fixed-size quantized page and back
// in the same element type. Two families, each parameterized by the bits per value:
//
//   tqmse<B>   TurboQuant-MSE: unit-norm rows, a shared Haar rotation, a Beta Lloyd-Max codebook
//              of 2^B centroids; page = [rows x (head_dim*B/8) packed indices || rows x bf16 norm]
//   tqmse2x[N] tqmse2 whose last N rotated coordinates (a multiple of 16, default 16) take 1 bit
//              (sign) instead of 2, so with N = 16 a row's indices and norm are exactly head_dim/4
//              bytes: 2.00 bit/value, and a quantized page divides a bf16 / fp8 page (tqmse2's
//              2.0625 bit/value leaves 3.87 quantized pages per fp8 page, which kvinf rounds
//              down to 3). Row = [(head_dim-N)/4 bytes of 2-bit chunks || N/8 bytes of sign bits]
//   int<B>     plain asymmetric quantization per group of 32 values with fp16 scale / zero;
//              page = [rows x (head_dim*B/8) packed indices || rows x head_dim/32 x (scale, zero)]
//
// Indices are packed as a little-endian bit stream per row (value c at bit c*B); a quantized
// page is padded to a multiple of 64 bytes (zeros). The CPU decode and kvinf's Triton decode
// (kvinf/quant/) are the same math on the same layout; they differ by at most one ulp of the
// element type (fp32 accumulation order).

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace iaxl::kv_quant {

struct Codec {
    virtual ~Codec() = default;
    virtual const std::string &name() const = 0;
    virtual size_t page_bytes() const = 0;
    virtual size_t quant_bytes() const = 0;
    // n pages: src_base + ids[i]*src_stride -> dst_base + ids[i]*dst_stride; pages are encoded in
    // parallel with parallel::parallel_for (IAXL_OMP_THREAD_NUM threads). Runs on a TaskQueue
    // thread without the GIL.
    virtual void encode(const uint8_t *src_base, size_t src_stride, uint8_t *dst_base,
                        size_t dst_stride, const int64_t *ids, size_t n) const = 0;
    // The inverse, quantized pages -> pages of the element type, for tests, oracles and CPU-only
    // consumers. Runs on the caller's thread, pages in parallel like encode.
    virtual void decode(const uint8_t *quant_base, size_t quant_stride, uint8_t *out_base,
                        size_t out_stride, const int64_t *ids, size_t n) const = 0;
};

// "tqmse2|tqmse2x[N]|tqmse3|tqmse4|int2|int3|int4|copy" for pages of `page_bytes` holding vectors
// of `head_dim` elements of `elem_size` bytes (2: bf16, 1: fp8 e4m3fn); throws std::invalid_argument
// for an unknown name or an unsupported geometry / element type / CPU (the caller turns that
// into a startup error). `copy` is the identity codec for tests.
std::unique_ptr<Codec> codec_by_name(const std::string &name, size_t page_bytes, int head_dim,
                                     int elem_size);

// The tqmse parameters, shared with the GPU decoder: the 2^bits Lloyd-Max centroids for
// `head_dim` and the head_dim x head_dim Haar rotation P (bf16 bit patterns, row-major).
std::vector<float> tqmse_centroids(int head_dim, int bits);
std::vector<uint16_t> tqmse_rotation(int head_dim);

// Family constructors (codec.cpp dispatches to them after the CPU checks). `low` is tqmse2x's N:
// coordinates coded with 1 bit (0 for tqmse<B>).
std::unique_ptr<Codec> make_tqmse(int bits, int64_t rows, int64_t head_dim, int elem_size, int64_t low = 0);
std::unique_ptr<Codec> make_intq(int bits, int64_t rows, int64_t head_dim, int elem_size);

} // namespace iaxl::kv_quant
