// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// codec_by_name and the identity codec. This file is compiled without the AVX-512 flags of the
// families, so the CPU check below runs before any AVX-512 instruction can.

#include "codec.h"

#include <cstring>
#include <stdexcept>

namespace iaxl::kv_quant {
namespace {

// Pages copied as they are: exercises the pipeline on any CPU and any page geometry.
class CopyCodec final : public Codec {
  public:
    explicit CopyCodec(size_t page_bytes) : page_bytes_(page_bytes) {}
    const std::string &name() const override { return name_; }
    size_t page_bytes() const override { return page_bytes_; }
    size_t quant_bytes() const override { return page_bytes_; }
    void encode(const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
                const int64_t *ids, size_t n) const override {
        for (size_t i = 0; i < n; i++)
            std::memcpy(dst + ids[i] * dst_stride, src + ids[i] * src_stride, page_bytes_);
    }
    void decode(const uint8_t *src, size_t src_stride, uint8_t *dst, size_t dst_stride,
                const int64_t *ids, size_t n) const override {
        encode(src, src_stride, dst, dst_stride, ids, n);
    }

  private:
    const size_t page_bytes_;
    const std::string name_ = "copy";
};

} // namespace

std::unique_ptr<Codec> codec_by_name(const std::string &name, size_t page_bytes, int head_dim,
                                     int elem_size) {
    if (name == "copy")
        return std::make_unique<CopyCodec>(page_bytes);
    const bool tqmse = name.rfind("tqmse", 0) == 0, intq = name.rfind("int", 0) == 0;
    const std::string digits = name.substr(tqmse ? 5 : 3);
    const bool squeezed = tqmse && digits.rfind("2x", 0) == 0;
    int64_t low = 0;
    if (squeezed) { // tqmse2x[N]: N coordinates at 1 bit, 16 when omitted
        const std::string n = digits.substr(2);
        if (n.empty())
            low = 16;
        else if (n.size() <= 4 && n.find_first_not_of("0123456789") == std::string::npos)
            low = std::stoll(n);
        else
            throw std::invalid_argument("kv_quant: unknown codec '" + name + "' (tqmse2x[N], N a multiple of 16)");
    } else if (!(tqmse || intq) || digits.size() != 1 || digits[0] < '2' || digits[0] > '4')
        throw std::invalid_argument("kv_quant: unknown codec '" + name +
                                    "' (tqmse2|tqmse2x[N]|tqmse3|tqmse4|int2|int3|int4|copy)");
    if (elem_size != 1 && elem_size != 2)
        throw std::invalid_argument("kv_quant: " + name + " needs bf16 or fp8 (e4m3) pages");
    if (head_dim <= 0 || page_bytes % (head_dim * elem_size))
        throw std::invalid_argument("kv_quant: page_bytes is not a whole number of head vectors");
    if (!__builtin_cpu_supports("avx512bw"))
        throw std::invalid_argument("kv_quant: " + name + " needs an AVX-512 CPU");
    const int bits = digits[0] - '0';
    const int64_t rows = page_bytes / (head_dim * elem_size);
    return tqmse ? make_tqmse(bits, rows, head_dim, elem_size, low) : make_intq(bits, rows, head_dim, elem_size);
}

} // namespace iaxl::kv_quant
