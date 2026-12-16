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

StagingPool::StagingPool(size_t bytes, bool pin_memory) {
    // Read through the shared envs table, so every knob is parsed in one place.
    slot_bytes_ = static_cast<int64_t>(envs.IAXL_STAGING_SLOT_SIZE_KB) * 1024;
    const int64_t num_slots = static_cast<int64_t>(bytes / slot_bytes_);
    IAXL_CHECK(num_slots > 0, "StagingPool: size is below one slot");
    auto t = torch::empty({num_slots, slot_bytes_},
                          torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(pin_memory));
    IAXL_CHECK(!pin_memory || t.is_pinned(), "StagingPool: pin_memory=true did not take effect");
    // The registry keeps the tensor alive until close().
    register_kv_pool_cpu(NAME, t);
    num_slots_ = num_slots;
    free_.emplace(0, num_slots);
}

StagingPool::~StagingPool() { close(); }

void StagingPool::close() {
    if (num_slots_ == 0)
        return;
    unregister_kv_pool(NAME);
    num_slots_ = 0;
    free_.clear();
}

std::optional<StagingAlloc> StagingPool::allocate(int64_t pages, int64_t page_bytes) {
    IAXL_CHECK(pages >= 0 && page_bytes > 0, "StagingPool::allocate: bad request");
    const int64_t slots_per_page = (page_bytes + slot_bytes_ - 1) / slot_bytes_;

    // All or nothing, lowest address first. The ranges to cut are recorded on the way
    // and reused below, so free_ is walked once instead of twice per allocation.
    struct Slice {
        int64_t start;
        int64_t length;
        int64_t take;
    };
    std::vector<Slice> slices;
    slices.reserve(static_cast<size_t>(pages));
    int64_t fitting_pages = 0;
    for (auto it = free_.begin(); it != free_.end() && fitting_pages < pages; ++it) {
        const int64_t take = std::min(it->second / slots_per_page, pages - fitting_pages);
        if (take == 0)
            continue;
        slices.push_back(Slice{it->first, it->second, take});
        fitting_pages += take;
    }
    if (fitting_pages < pages)
        return std::nullopt;

    // Cut the recorded ranges in place; anything past the last one used stays untouched.
    StagingAlloc allocation{{}, slots_per_page};
    allocation.indices.reserve(static_cast<size_t>(pages));
    for (const Slice &slice : slices) {
        for (int64_t j = 0; j < slice.take; j++)
            allocation.indices.push_back(slice.start + j * slots_per_page);
        auto it = free_.erase(free_.find(slice.start));
        if (slice.length > slice.take * slots_per_page)
            free_.emplace_hint(it, slice.start + slice.take * slots_per_page,
                               slice.length - slice.take * slots_per_page);
    }
    used_ += pages * slots_per_page;
    allocate_count_++;
    return allocation;
}

void StagingPool::release(const StagingAlloc &allocation) {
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

torch::Tensor StagingPool::tensor() const {
    IAXL_CHECK(num_slots_ > 0, "StagingPool is closed");
    return pool_tensor(NAME);
}

std::string StagingPool::status() const {
    int64_t largest = 0;
    for (const auto &[_, length] : free_)
        largest = std::max(largest, length);
    std::ostringstream s;
    s << "StagingPool: " << num_slots_ << " slots x " << slot_bytes_ << " B, " << available()
      << " available in " << free_.size() << " ranges (largest " << largest
      << "), alloc/release=" << allocate_count_ << "/" << release_count_ << ", "
      << total_bytes() / (1 << 20) << " MB";
    return s.str();
}

} // namespace kv_pool
