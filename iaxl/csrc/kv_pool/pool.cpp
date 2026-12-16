// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>

#include <mutex>
#include <unordered_map>

#include "iaxl_common.h"
#include "kv_pool.h"

namespace kv_pool {

// ---- KVPool ----

void KVPool::check_indices(const std::vector<int64_t> &idx) const {
    for (int64_t i : idx)
        IAXL_CHECK(i >= 0 && i < num_blocks, "block index out of range");
}

KVPool KVPool::staging_view_align_to(const KVPool &kv) const {
    // One formula for both pool kinds: this pool's page_bytes is the staging granularity.
    // A fixed pool's block is already one page (slots_per_page == 1); a slot pool cuts the page
    // into cdiv(page_bytes, slot) slots. The codec picks shuffle / lossy masks by element type,
    // so the view always takes the KV layer's dtype.
    const int64_t slots_per_page = (kv.page_bytes + page_bytes - 1) / page_bytes;
    IAXL_CHECK(slots_per_page <= num_blocks, "KV page is larger than the whole staging pool");
    KVPool view = *this;
    view.page_bytes = kv.page_bytes;
    view.elem_size = kv.elem_size;
    view.dtype = kv.dtype;
    // A page starting at the last valid slot still fits.
    view.num_blocks = num_blocks - slots_per_page + 1;
    return view;
}

std::vector<char *> KVPool::block_ptrs(const std::vector<int64_t> &idx) const {
    std::vector<char *> ptrs(idx.size());
    for (size_t i = 0; i < idx.size(); i++)
        ptrs[i] = block_ptr(idx[i]);
    return ptrs;
}

KVPool make_kv_pool(uintptr_t base, PoolDevice device, int dev_id,
                    const std::vector<int64_t> &shape, int64_t elem_size, int32_t dtype,
                    int64_t chunk_stride) {
    IAXL_CHECK(!shape.empty(), "KVPool shape must not be empty");
    KVPool p;
    p.base = base;
    p.device = device;
    p.dev_id = dev_id;
    p.shape = shape;
    p.elem_size = elem_size;
    p.dtype = dtype;
    p.num_blocks = shape[0];
    p.page_bytes = elem_size;
    for (size_t d = 1; d < shape.size(); d++)
        p.page_bytes *= shape[d];
    p.chunk_stride = chunk_stride > 0 ? chunk_stride : p.page_bytes;
    // A view ends at its last page, not at the following page's start.
    p.total_bytes = p.num_blocks > 0
                        ? static_cast<size_t>((p.num_blocks - 1) * p.chunk_stride + p.page_bytes)
                        : 0;
    p.storage_base = base;
    p.storage_bytes = p.total_bytes;
    return p;
}

// ---- registry ----

namespace {

struct Registry {
    std::mutex mu;
    std::unordered_map<std::string, KVPool> pools;
    std::unordered_map<std::string, torch::Tensor> tensors; // keeps CPU/GPU pools alive
    std::vector<PoolHooks> hooks;
};

Registry &registry() {
    static Registry r;
    return r;
}

bool same_geometry(const KVPool &a, const KVPool &b) {
    return a.base == b.base && a.device == b.device && a.shape == b.shape &&
           a.elem_size == b.elem_size && a.dtype == b.dtype &&
           a.chunk_stride == b.chunk_stride && a.remote_dram == b.remote_dram;
}

const KVPool &register_with_tensor(KVPool pool, const torch::Tensor *t) {
    auto &r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.pools.find(pool.name);
    if (it != r.pools.end()) {
        if (!same_geometry(it->second, pool))
            fprintf(stderr, "kv_pool \"%s\" already registered with a different base/shape\n",
                    pool.name.c_str());
        IAXL_CHECK(same_geometry(it->second, pool), "pool re-registered with a different tensor");
        return it->second;
    }
    // Pools may share one buffer on every device, with different page shapes and element
    // types: that is how a hybrid model overlays the bytes a mamba layer reads as int8 and
    // an attention layer reads as float32, and how a packed block-outermost cache carries
    // several page sizes. Each pool reads its pages through its own base, chunk_stride and
    // page_bytes and picks shuffle and lossy mask from its own dtype, so nothing has to
    // agree across pools sharing a base. What stays checked is the property that makes
    // those offsets meaningful: a page fits inside its stride (except a remote slot-pool view,
    // whose starts are spaced by slot_bytes while multi-slot allocations stay non-overlapping),
    // and every byte the pool addresses belongs to the storage it was registered with.
    if (pool.remote_dram)
        IAXL_CHECK(pool.chunk_stride > 0, "a remote staging pool must have positive slot stride");
    else
        IAXL_CHECK(pool.page_bytes <= pool.chunk_stride, "a page must fit inside its chunk stride");
    if (pool.storage_bytes > 0)
        IAXL_CHECK(pool.base >= pool.storage_base &&
                       pool.base - pool.storage_base + pool.total_bytes <= pool.storage_bytes,
                   "a pool must stay inside the storage it was registered with");
    if (t)
        r.tensors.emplace(pool.name, *t);
    const KVPool &p = r.pools.emplace(pool.name, std::move(pool)).first->second;
    for (const PoolHooks &hooks : r.hooks)
        if (hooks.on_register)
            hooks.on_register(p);
    return p;
}

} // namespace

const KVPool &register_kv_pool(KVPool pool) { return register_with_tensor(std::move(pool), nullptr); }

const KVPool &get_kv_pool(std::string_view name) {
    const KVPool *p = find_kv_pool(name);
    if (!p)
        fprintf(stderr, "KVPool '%.*s' is not registered\n", (int)name.size(), name.data());
    IAXL_CHECK(p, "KVPool not registered");
    return *p;
}

const KVPool *find_kv_pool(std::string_view name) {
    auto &r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.pools.find(std::string(name));
    return it == r.pools.end() ? nullptr : &it->second;
}

const KVPool *find_kv_pool_by_base(uintptr_t base) {
    auto &r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    for (auto &[_, p] : r.pools)
        if (p.base == base)
            return &p;
    return nullptr;
}

void unregister_kv_pool(std::string_view name) {
    auto &r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.pools.find(std::string(name));
    if (it == r.pools.end())
        return;
    for (const PoolHooks &hooks : r.hooks)
        if (hooks.on_unregister)
            hooks.on_unregister(it->second);
    r.pools.erase(it);
    r.tensors.erase(std::string(name));
}

void add_pool_hooks(const PoolHooks &hooks) {
    auto &r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.hooks.push_back(hooks);
}

// ---- torch side ----

int64_t tensor_bytes(const torch::Tensor &t) { return t.numel() * t.element_size(); }

KVPool kv_pool_from_tensor(const torch::Tensor &t, PoolDevice device) {
    IAXL_CHECK(t.dim() >= 1, "a KVPool tensor needs at least one dimension");
    // Pages are contiguous inside themselves; the tensor supplies the page stride.
    int64_t expected = 1;
    for (int d = t.dim() - 1; d > 0; d--) {
        IAXL_CHECK(t.stride(d) == expected, "KVPool tensor inner dims must be contiguous");
        expected *= t.size(d);
    }
    const int64_t chunk_stride = t.stride(0) * t.element_size();
    KVPool p = make_kv_pool(reinterpret_cast<uintptr_t>(t.data_ptr()), device, t.device().index(),
                            t.sizes().vec(), t.element_size(),
                            static_cast<int32_t>(t.scalar_type()), chunk_stride);
    p.pinned = t.is_cpu() && t.is_pinned();
    // C++ Tensor::storage() returns c10::Storage, which is already untyped;
    // only the Python binding produces a deprecated TypedStorage. No warning
    // is emitted here, so keep the reference form.
    const auto &storage = t.storage();
    p.storage_base = reinterpret_cast<uintptr_t>(storage.data_ptr().get());
    p.storage_bytes = storage.nbytes();
    return p;
}

const KVPool &register_kv_pool_cpu(std::string name, const torch::Tensor &t) {
    IAXL_CHECK(t.is_cpu(), "register_kv_pool_cpu: tensor is not on the CPU");
    KVPool p = kv_pool_from_tensor(t, PoolDevice::CPU);
    p.name = std::move(name);
    return register_with_tensor(std::move(p), &t);
}

const KVPool &register_kv_pool_gpu(std::string name, const torch::Tensor &t) {
    IAXL_CHECK(!t.is_cpu(), "register_kv_pool_gpu: tensor is on the CPU");
    KVPool p = kv_pool_from_tensor(t, PoolDevice::GPU);
    p.name = std::move(name);
    return register_with_tensor(std::move(p), &t);
}

const KVPool &register_kv_pool_remote(std::string name, const std::string &peer, uintptr_t base,
                                      const std::vector<int64_t> &shape, int64_t elem_size,
                                      int32_t dtype, int dev_id, int64_t chunk_stride,
                                      bool remote_dram) {
    KVPool p = make_kv_pool(base, PoolDevice::Remote, dev_id, shape, elem_size, dtype,
                            chunk_stride);
    p.name = std::move(name);
    p.peer = peer;
    p.remote_dram = remote_dram;
    return register_kv_pool(std::move(p));
}

torch::Tensor pool_tensor(std::string_view name) {
    auto &r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.tensors.find(std::string(name));
    IAXL_CHECK(it != r.tensors.end(), "pool has no local tensor");
    return it->second;
}

torch::Tensor block_tensor(const torch::Tensor &t, const KVPool &pool, int64_t idx) {
    IAXL_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) == pool.base,
               "tensor is not the one the pool was registered with");
    IAXL_CHECK(idx >= 0 && idx < pool.num_blocks, "block index out of range");
    return t.select(0, idx);
}

std::vector<torch::Tensor> block_tensors(const torch::Tensor &t, const KVPool &pool,
                                         const std::vector<int64_t> &idx) {
    std::vector<torch::Tensor> out;
    out.reserve(idx.size());
    for (int64_t i : idx)
        out.push_back(block_tensor(t, pool, i));
    return out;
}

torch::Tensor block_tensor(const KVPool &pool, int64_t idx) {
    auto &r = registry();
    torch::Tensor t;
    {
        std::lock_guard<std::mutex> lock(r.mu);
        auto it = r.tensors.find(pool.name);
        IAXL_CHECK(it != r.tensors.end(), "pool has no local tensor");
        t = it->second;
    }
    return block_tensor(t, pool, idx);
}

int64_t block_index_of(const KVPool &pool, const torch::Tensor &block) {
    IAXL_CHECK(pool.contains(block.data_ptr()), "tensor is not a block of this pool");
    return pool.block_index(block.data_ptr());
}

std::vector<int64_t> block_indices_of(const KVPool &pool, const std::vector<torch::Tensor> &blocks) {
    std::vector<int64_t> out(blocks.size());
    for (size_t i = 0; i < blocks.size(); i++)
        out[i] = block_index_of(pool, blocks[i]);
    return out;
}

} // namespace kv_pool
