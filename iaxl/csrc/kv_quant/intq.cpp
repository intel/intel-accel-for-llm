// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// int<B>: plain asymmetric quantization, the control codec (codec.h). Each group of 32
// consecutive values of a row gets a fp16 scale and zero point:
//
//     scale = (max - min) / (2^B - 1),  zero = min,  idx = round((x - zero) / scale)
//
// and decodes to idx * scale + zero. Page = [rows x packed indices || rows x groups x (scale, zero)].
// Pages are bf16 or fp8 e4m3fn (elem_size 2 / 1); the quantized page is the same either way.

#include "codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "bits.h"
#include "parallel.h"

namespace iaxl::kv_quant {
namespace {

constexpr int64_t GROUP = 32;

class IntCodec final : public Codec {
  public:
    IntCodec(int bits, int64_t rows, int64_t d, int elem_size)
        : bits_(bits), rows_(rows), d_(d), elem_size_(elem_size), idx_bytes_(d * bits / 8), groups_(d / GROUP),
          payload_bytes_(rows * (idx_bytes_ + groups_ * 2 * sizeof(uint16_t))),
          levels_(static_cast<float>((1 << bits) - 1)), name_("int" + std::to_string(bits)) {}

    const std::string &name() const override { return name_; }
    size_t page_bytes() const override { return rows_ * d_ * elem_size_; }
    // [rows x packed indices || rows x groups x (fp16 scale, fp16 zero) || zero padding to 64 B]
    size_t quant_bytes() const override { return align_page(payload_bytes_); }

    void encode(const uint8_t *src_base, size_t src_stride, uint8_t *dst_base, size_t dst_stride,
                const int64_t *ids, size_t n) const override {
        parallel::parallel_for(n, [&](size_t i) {
            std::vector<uint8_t> idx(d_);
            encode_page(src_base + ids[i] * src_stride, dst_base + ids[i] * dst_stride, idx.data());
        });
    }

    void decode(const uint8_t *quant_base, size_t quant_stride, uint8_t *out_base,
                size_t out_stride, const int64_t *ids, size_t n) const override {
        parallel::parallel_for(n, [&](size_t i) {
            std::vector<uint8_t> idx(d_);
            decode_page(quant_base + ids[i] * quant_stride, out_base + ids[i] * out_stride, idx.data());
        });
    }

  private:
    float load(const uint8_t *page, int64_t i) const {
        return elem_size_ == 1 ? fp8_to_float(page[i]) : bf16_to_float(reinterpret_cast<const uint16_t *>(page)[i]);
    }
    void store(uint8_t *out, int64_t i, float v) const {
        if (elem_size_ == 1)
            out[i] = float_to_fp8(v);
        else
            reinterpret_cast<uint16_t *>(out)[i] = float_to_bf16(v);
    }

    void encode_page(const uint8_t *page, uint8_t *out, uint8_t *idx) const {
        auto *params = reinterpret_cast<uint16_t *>(out + rows_ * idx_bytes_); // (scale, zero) per group
        for (int64_t r = 0; r < rows_; r++) {
            for (int64_t g = 0; g < groups_; g++) {
                const int64_t base = r * d_ + g * GROUP;
                float v[GROUP];
                for (int64_t c = 0; c < GROUP; c++)
                    v[c] = load(page, base + c);
                float lo = v[0], hi = v[0];
                for (int64_t c = 1; c < GROUP; c++) {
                    lo = std::min(lo, v[c]);
                    hi = std::max(hi, v[c]);
                }
                // Stored as fp16 and read back, so encoder and decoder use the same values.
                const uint16_t scale16 = float_to_fp16((hi - lo) / levels_), zero16 = float_to_fp16(lo);
                const float scale = fp16_to_float(scale16), zero = fp16_to_float(zero16);
                const float inv = scale > 0.f ? 1.f / scale : 0.f;
                for (int64_t c = 0; c < GROUP; c++) {
                    const float q = std::nearbyint((v[c] - zero) * inv);
                    idx[g * GROUP + c] = static_cast<uint8_t>(std::clamp(q, 0.f, levels_));
                }
                params[(r * groups_ + g) * 2] = scale16;
                params[(r * groups_ + g) * 2 + 1] = zero16;
            }
            pack_bits(idx, d_, bits_, out + r * idx_bytes_);
        }
        std::memset(out + payload_bytes_, 0, quant_bytes() - payload_bytes_);
    }

    void decode_page(const uint8_t *quant, uint8_t *out, uint8_t *idx) const {
        const auto *params = reinterpret_cast<const uint16_t *>(quant + rows_ * idx_bytes_);
        for (int64_t r = 0; r < rows_; r++) {
            unpack_bits(quant + r * idx_bytes_, d_, bits_, idx);
            for (int64_t g = 0; g < groups_; g++) {
                const float scale = fp16_to_float(params[(r * groups_ + g) * 2]);
                const float zero = fp16_to_float(params[(r * groups_ + g) * 2 + 1]);
                for (int64_t c = 0; c < GROUP; c++) // fma: the GPU decoder contracts it too
                    store(out, r * d_ + g * GROUP + c, std::fma(idx[g * GROUP + c], scale, zero));
            }
        }
    }

    const int bits_;
    const int64_t rows_, d_, elem_size_, idx_bytes_, groups_;
    const size_t payload_bytes_;
    const float levels_;
    const std::string name_;
};

} // namespace

std::unique_ptr<Codec> make_intq(int bits, int64_t rows, int64_t head_dim, int elem_size) {
    if (head_dim % GROUP)
        throw std::invalid_argument("int codecs: head_dim must be a multiple of 32");
    return std::make_unique<IntCodec>(bits, rows, head_dim, elem_size);
}

} // namespace iaxl::kv_quant
