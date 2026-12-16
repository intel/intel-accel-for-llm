// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "kv_pool.h"
#include "kv_xfer.h"
#include "env.h"
#include "iaxl_common.h"

extern "C" {
#include "dsa_gd.h"
}

extern "C" int64_t dsa_memcpy_batch_async(void *const dest[], const void *const src[],
                                          const size_t n[], size_t count);
extern "C" int dsa_memcpy_batch_wait(uint64_t ticket);
extern "C" int dsa_memcpy_batch_query(uint64_t ticket);

namespace kv_xfer {

using kv_pool::KVPool;
using kv_pool::PoolDevice;

// Serialises batch submission and mapping release; dsa_memcpy_batch_wait() needs no lock.
static std::mutex dsa_context_mutex;
// Latest ticket issued per direction, written under dsa_context_mutex (hence monotonic).
static std::atomic<uint64_t> dsa_last_h2d_ticket{0};
static std::atomic<uint64_t> dsa_last_d2h_ticket{0};

// One GDRCopy mapping per underlying storage: packed layer views share the same allocation.
struct DsaRegion {
    void *bar_base = nullptr;
    size_t bytes = 0;
    int refs = 0;
};
static std::mutex dsa_region_mutex;
static std::unordered_map<uintptr_t, DsaRegion> dsa_regions; // by storage base

// kv_pool hooks: called with the registry lock held, so never call back into kv_pool here.
static void dsa_on_register(const KVPool &p) {
    if (!envs.IAXL_DSA_GD_ENABLE || p.device != PoolDevice::GPU)
        return;
    std::lock_guard<std::mutex> lock(dsa_region_mutex);
    auto [it, inserted] = dsa_regions.try_emplace(p.storage_base);
    it->second.refs++;
    if (!inserted) {
        IAXL_CHECK(it->second.bytes == p.storage_bytes, "DSA storage size changed");
        return;
    }
    void *bar_base = nullptr;
    const bool mapped = dsa_gd_default_register(p.storage_base, p.storage_bytes) == 0 &&
                        dsa_gd_default_gpu_bar_addr(p.storage_base, p.storage_bytes, &bar_base) == 0;
    if (!mapped)
        fprintf(stderr,
                "dsa: GDRCopy cannot map KV storage for pool %s (%zu bytes); the GPU BAR1 may be "
                "smaller than the KV cache. Set IAXL_DSA_GD_ENABLE=0 to copy with CUDA instead.\n",
                p.name.c_str(), p.storage_bytes);
    IAXL_CHECK(mapped, "dsa: KV pool registration failed");
    it->second.bar_base = bar_base;
    it->second.bytes = p.storage_bytes;
}

static void dsa_on_unregister(const KVPool &p) {
    if (!envs.IAXL_DSA_GD_ENABLE || p.device != PoolDevice::GPU)
        return;
    std::lock_guard<std::mutex> lock(dsa_region_mutex);
    auto it = dsa_regions.find(p.storage_base);
    IAXL_CHECK(it != dsa_regions.end(), "dsa: GPU KV storage was not registered");
    if (--it->second.refs > 0)
        return;
    // Wait for in-flight DSA batches before the mapping goes away.
    std::lock_guard<std::mutex> submit_lock(dsa_context_mutex);
    dsa_memcpy_batch_wait(UINT64_MAX);
    IAXL_CHECK(dsa_gd_default_unregister(p.storage_base, p.storage_bytes) == 0,
               "dsa: KV storage mapping not found");
    dsa_regions.erase(it);
}

void dsa_install_pool_hooks() { kv_pool::add_pool_hooks({dsa_on_register, dsa_on_unregister}); }

void *dsa_gpu_bar_base(char *gpu_base) {
    std::lock_guard<std::mutex> lock(dsa_region_mutex);
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(gpu_base);
    for (const auto &[base, region] : dsa_regions)
        if (ptr >= base && ptr - base < region.bytes)
            return static_cast<char *>(region.bar_base) + (ptr - base);
    return nullptr;
}

bool dsa_copy_chunks_batch(char *gpu_bar_base, int64_t chunk_stride, int64_t page_bytes,
                           bool is_h2d, const std::vector<int64_t> &chunk_indices,
                           const std::vector<char *> &cpu_ptrs, uint64_t &ticket) {

    if (gpu_bar_base == nullptr) // IAXL_DSA_GD_ENABLE=0: the KV pool has no BAR mapping
        return false;
    const int64_t crossover_kb =
        is_h2d ? envs.IAXL_DSA_H2D_CROSSOVER_KB : envs.IAXL_DSA_D2H_CROSSOVER_KB;
    if (crossover_kb > 0 && page_bytes >= crossover_kb * 1024) // CUDA batch was measured faster
        return false;

    std::lock_guard<std::mutex> lock(dsa_context_mutex);

    if ((page_bytes % 8) != 0)
        return false;

    const size_t num_chunks = chunk_indices.size();
    if (num_chunks != cpu_ptrs.size())
        return false;
    const size_t count = num_chunks;
    if (count == 0)
        return true;

    std::vector<void *> dest(count), src(count);
    std::vector<size_t> nbytes(count);

    for (size_t i = 0; i < num_chunks; ++i) {
        char *gpu_bar = gpu_bar_base + chunk_indices[i] * chunk_stride;
        if (is_h2d) {
            dest[i] = gpu_bar;
            src[i] = cpu_ptrs[i];
        } else {
            dest[i] = cpu_ptrs[i];
            src[i] = gpu_bar;
        }
        nbytes[i] = static_cast<size_t>(page_bytes);
    }

    const int64_t t = dsa_memcpy_batch_async(
        dest.data(), const_cast<const void *const *>(src.data()), nbytes.data(), count);
    if (t < 0)
        return false;
    // Tickets are monotonic, so remembering the latest one is enough to cover every batch
    // this context has issued.
    ticket = static_cast<uint64_t>(t);
    (is_h2d ? dsa_last_h2d_ticket : dsa_last_d2h_ticket).store(ticket, std::memory_order_release);
    return true;
}

void dsa_wait_ticket(uint64_t ticket) {
    if (!envs.IAXL_DSA_GD_ENABLE || ticket == 0)
        return;
    IAXL_CHECK(dsa_memcpy_batch_wait(ticket) == 0, "dsa_wait_ticket: DSA batch failed");
}

bool dsa_ticket_done(uint64_t ticket) {
    if (!envs.IAXL_DSA_GD_ENABLE || ticket == 0)
        return true;
    const int pending = dsa_memcpy_batch_query(ticket);
    IAXL_CHECK(pending >= 0, "dsa_ticket_done: DSA batch failed");
    return pending == 0;
}

uint64_t dsa_last_ticket(bool is_h2d) {
    return (is_h2d ? dsa_last_h2d_ticket : dsa_last_d2h_ticket).load(std::memory_order_acquire);
}

} // namespace kv_xfer
