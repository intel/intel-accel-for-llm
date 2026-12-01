// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

#include <algorithm>
#include <iterator>
#include <sstream>

#include "iaxl_common.h"
#include "env.h"
#include "kv_pool.h"

namespace kv_pool {

ScratchPool::ScratchPool(size_t bytes, bool pin_memory) {
    slot_bytes_ = static_cast<int64_t>(
                          env_int("IAXL_SCRATCH_SLOT_SIZE_KB", SCRATCH_SLOT_BYTES / 1024)) *
                      1024;
    const int64_t num_slots = static_cast<int64_t>(bytes / slot_bytes_);
    IAXL_CHECK(num_slots > 0, "ScratchPool: size is below one slot");
    auto t = torch::empty({num_slots, slot_bytes_},
                          torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(pin_memory));
    IAXL_CHECK(!pin_memory || t.is_pinned(), "ScratchPool: pin_memory=true did not take effect");
    // The registry keeps the tensor alive until close().
    register_kv_pool_cpu_slots(NAME, t);
    num_slots_ = num_slots;
    free_.emplace(0, num_slots);
}

ScratchPool::~ScratchPool() { close(); }

void ScratchPool::close() {
    if (num_slots_ == 0)
        return;
    unregister_kv_pool(NAME);
    num_slots_ = 0;
    free_.clear();
}

std::optional<ScratchAlloc> ScratchPool::allocate(int64_t pages, int64_t page_bytes) {
    IAXL_CHECK(pages >= 0 && page_bytes > 0, "ScratchPool::allocate: bad request");
    const int64_t slots_per_page = (page_bytes + slot_bytes_ - 1) / slot_bytes_;

    // All or nothing: count fitting pages, lowest address first, and stop once enough.
    int64_t fitting_pages = 0;
    for (auto it = free_.begin(); it != free_.end() && fitting_pages < pages; ++it)
        fitting_pages += it->second / slots_per_page;
    if (fitting_pages < pages)
        return std::nullopt;

    // Cut the pages from the same ranges in place; ranges past the last one used stay untouched.
    ScratchAlloc allocation{{}, slots_per_page};
    allocation.indices.reserve(pages);
    for (auto it = free_.begin(); static_cast<int64_t>(allocation.indices.size()) < pages;) {
        const auto [start, length] = *it;
        const int64_t take = std::min(length / slots_per_page,
                                      pages - static_cast<int64_t>(allocation.indices.size()));
        for (int64_t j = 0; j < take; j++)
            allocation.indices.push_back(start + j * slots_per_page);
        if (take == 0) {
            ++it;
            continue;
        }
        it = free_.erase(it);
        if (length > take * slots_per_page)
            it = std::next(free_.emplace_hint(it, start + take * slots_per_page, length - take * slots_per_page));
    }
    used_ += pages * slots_per_page;
    allocate_count_++;
    return allocation;
}

void ScratchPool::release(const ScratchAlloc &allocation) {
    for (int64_t start : allocation.indices) {
        int64_t end = start + allocation.slots_per_page;
        auto next = free_.lower_bound(start);
        if (next != free_.end() && next->first == end) { // merge the right neighbour
            end += next->second;
            next = free_.erase(next);
        }
        if (next != free_.begin()) { // merge the left neighbour
            auto prev = std::prev(next);
            if (prev->first + prev->second == start) {
                prev->second = end - prev->first;
                continue;
            }
        }
        free_.emplace_hint(next, start, end - start);
    }
    used_ -= static_cast<int64_t>(allocation.indices.size()) * allocation.slots_per_page;
    release_count_++;
}

std::string ScratchPool::status() const {
    int64_t largest = 0;
    for (const auto &[_, length] : free_)
        largest = std::max(largest, length);
    std::ostringstream s;
    s << "ScratchPool: " << num_slots_ << " slots x " << slot_bytes_ << " B, " << available()
      << " available in " << free_.size() << " ranges (largest " << largest
      << "), alloc/release=" << allocate_count_ << "/" << release_count_ << ", "
      << total_bytes() / (1 << 20) << " MB";
    return s.str();
}

} // namespace kv_pool
