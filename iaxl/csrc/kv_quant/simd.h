// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// AVX-512 element conversions of the codec families (compiled with the AVX-512 flags; codec.cpp
// admits these codecs only on AVX-512 BW CPUs). Bit-identical to the scalar helpers of bits.h.

#pragma once

#include <immintrin.h>

#include <cstdint>

namespace iaxl::kv_quant {

// 16 fp32 -> 16 bf16 bit patterns, round to nearest even, NaN -> 0x7FC0 (float_to_bf16).
inline __m512i bf16x16_epi32(__m512 x) { // the bit patterns in the low halves of int32 lanes
    const __m512i u = _mm512_castps_si512(x);
    const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i r = _mm512_add_epi32(_mm512_add_epi32(u, _mm512_set1_epi32(0x7FFF)), lsb);
    r = _mm512_srli_epi32(r, 16);
    return _mm512_mask_mov_epi32(r, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), _mm512_set1_epi32(0x7FC0));
}

inline __m256i bf16x16(__m512 x) { return _mm512_cvtepi32_epi16(bf16x16_epi32(x)); }

// 32 fp32 (lo, then hi) -> 32 bf16 bit patterns in order: one 64-byte store instead of two.
inline __m512i bf16x32(__m512 lo, __m512 hi) {
    // packus narrows per 128-bit lane: [lo0..3 hi0..3 | lo4..7 hi4..7 | ...]; put the qwords in order.
    const __m512i packed = _mm512_packus_epi32(bf16x16_epi32(lo), bf16x16_epi32(hi));
    return _mm512_permutexvar_epi64(_mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0), packed);
}

// 16 fp32 -> 16 fp8 e4m3fn, round to nearest even, saturating at +-448, NaN -> 0x7F
// (float_to_fp8). Subnormal results (|x| < 2^-6) are round(|x| * 2^9) in the mantissa.
inline __m128i fp8x16(__m512 x) {
    const __mmask16 nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-448.f)), _mm512_set1_ps(448.f));
    const __m512i u = _mm512_castps_si512(x);
    const __m512i sign = _mm512_and_si512(u, _mm512_set1_epi32(INT32_MIN));
    const __m512i mag = _mm512_xor_si512(u, sign);
    const __m512i odd = _mm512_and_si512(_mm512_srli_epi32(mag, 20), _mm512_set1_epi32(1));
    // Rebias 127 -> 7 and round the 23-bit mantissa to 3 bits: the exponent lands at bits 3..6.
    constexpr int32_t rebias = static_cast<int32_t>((uint32_t(7 - 127) << 23) + 0x7FFFF);
    const __m512i normal = _mm512_srli_epi32(_mm512_add_epi32(_mm512_add_epi32(mag, _mm512_set1_epi32(rebias)), odd), 20);
    const __m512i sub = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(mag), _mm512_set1_ps(512.f)));
    __m512i r = _mm512_mask_mov_epi32(normal, _mm512_cmplt_epi32_mask(mag, _mm512_set1_epi32(121 << 23)), sub);
    r = _mm512_or_si512(r, _mm512_srli_epi32(sign, 24));
    r = _mm512_mask_mov_epi32(r, nan, _mm512_set1_epi32(0x7F));
    return _mm512_cvtepi32_epi8(r);
}

// 32 fp8 e4m3fn -> 32 bf16 bit patterns (exact; fp8_to_float then float_to_bf16).
inline __m512i bf16x32_from_fp8(__m256i v8) {
    // bf16 of mantissa * 2^-9, the subnormal values of e4m3.
    static const __m512i subnormal = _mm512_set_epi16(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0x3C60, 0x3C40, 0x3C20, 0x3C00, 0x3BC0, 0x3B80, 0x3B00, 0);
    const __m512i v = _mm512_cvtepu8_epi16(v8);
    const __m512i mag = _mm512_and_si512(v, _mm512_set1_epi16(0x7F));
    const __m512i sign = _mm512_slli_epi16(_mm512_and_si512(v, _mm512_set1_epi16(0x80)), 8);
    // (exp + 120) << 7 | mant << 4
    const __m512i normal = _mm512_add_epi16(_mm512_slli_epi16(mag, 4), _mm512_set1_epi16(120 << 7));
    const __m512i sub = _mm512_permutexvar_epi16(_mm512_and_si512(v, _mm512_set1_epi16(7)), subnormal);
    __m512i r = _mm512_mask_mov_epi16(normal, _mm512_cmplt_epi16_mask(mag, _mm512_set1_epi16(8)), sub);
    r = _mm512_or_si512(r, sign);
    return _mm512_mask_mov_epi16(r, _mm512_cmpeq_epi16_mask(mag, _mm512_set1_epi16(0x7F)), _mm512_set1_epi16(0x7FC0));
}

} // namespace iaxl::kv_quant
