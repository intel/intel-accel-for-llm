// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Helpers shared by the codec families: the 16-bit / fp8 float conversions and the packed index rows.

#pragma once

#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <c10/util/Half.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace iaxl::kv_quant {

inline float bf16_to_float(uint16_t bits) { return c10::detail::f32_from_bits(bits); }
// Round to nearest even, like Triton's .to(tl.bfloat16).
inline uint16_t float_to_bf16(float f) { return c10::detail::round_to_nearest_even(f); }
inline float fp16_to_float(uint16_t bits) { return c10::detail::fp16_ieee_to_fp32_value(bits); }
inline uint16_t float_to_fp16(float f) { return c10::detail::fp16_ieee_from_fp32_value(f); }

// fp8 e4m3fn (vLLM's `--kv-cache-dtype fp8`): exact to fp32; from fp32 round to nearest even,
// saturating at +-448 (cvt.rn.satfinite), NaN -> 0x7F.
constexpr float FP8_MAX = 448.f;
inline float fp8_to_float(uint8_t bits) { return c10::detail::fp8e4m3fn_to_fp32_value(bits); }
inline uint8_t float_to_fp8(float f) {
    if (std::isnan(f))
        return 0x7F;
    return c10::detail::fp8e4m3fn_from_fp32_value(std::clamp(f, -FP8_MAX, FP8_MAX));
}

// Quantized pages are padded to whole cache lines: aligned rows for the DSA / CUDA copies.
constexpr size_t PAGE_ALIGN = 64;
inline size_t align_page(size_t bytes) { return (bytes + PAGE_ALIGN - 1) / PAGE_ALIGN * PAGE_ALIGN; }

// Little-endian bit stream of `d` values of `bits` bits: value c occupies bits [c*bits, (c+1)*bits).
inline void pack_bits(const uint8_t *values, int64_t d, int bits, uint8_t *out) {
    std::memset(out, 0, static_cast<size_t>(d * bits / 8));
    for (int64_t c = 0; c < d; c++) {
        const int64_t pos = c * bits;
        const unsigned v = values[c];
        out[pos >> 3] |= static_cast<uint8_t>(v << (pos & 7));
        if ((pos & 7) + bits > 8)
            out[(pos >> 3) + 1] |= static_cast<uint8_t>(v >> (8 - (pos & 7)));
    }
}

inline void unpack_bits(const uint8_t *in, int64_t d, int bits, uint8_t *values) {
    const unsigned mask = (1u << bits) - 1;
    const int64_t bytes = d * bits / 8;
    for (int64_t c = 0; c < d; c++) {
        const int64_t pos = c * bits;
        unsigned word = in[pos >> 3];
        if ((pos >> 3) + 1 < bytes)
            word |= static_cast<unsigned>(in[(pos >> 3) + 1]) << 8;
        values[c] = static_cast<uint8_t>((word >> (pos & 7)) & mask);
    }
}

} // namespace iaxl::kv_quant
