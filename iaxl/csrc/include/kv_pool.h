// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

// The torch-side helpers below only name torch::Tensor; the implementation (pool.cpp)
// and the torch_ext sources include <torch/extension.h> themselves.
namespace at {
class Tensor;
}
namespace torch {
using at::Tensor;
}

namespace kv_pool {

// ---------------------------------------------------------------------------
// KVPool: a registered memory region cut into num_blocks pages along dim 0.
// Page idx starts at base + idx * chunk_stride and spans page_bytes bytes; a packed
// layout leaves chunk_stride > page_bytes so consecutive pages are not adjacent.
// ---------------------------------------------------------------------------

enum class PoolDevice : uint8_t { CPU, GPU, Remote };

struct KVPool {
    std::string name;   // registry key: KV cache layer -> tensor_key, StagingPool -> "staging"
    uintptr_t base = 0;
    PoolDevice device = PoolDevice::CPU;
    int dev_id = -1;    // GPU device index (the client's for Remote)
    std::string peer;   // NIXL agent name (Remote only)
    std::vector<int64_t> shape;
    int64_t elem_size = 0;
    int32_t dtype = -1; // c10::ScalarType as an integer; this header stays torch-free
    bool pinned = false;
    bool remote_dram = false; // Remote pool resides in peer host DRAM (staging) rather than VRAM

    int64_t num_blocks = 0;       // shape[0]
    int64_t page_bytes = 0;       // elem_size * prod(shape[1:])
    int64_t chunk_stride = 0;     // bytes between neighbouring pages (>= page_bytes when packed)
    size_t total_bytes = 0;       // byte extent touched by this view
    // DSA maps the underlying storage once; views into it share that root mapping.
    uintptr_t storage_base = 0;
    size_t storage_bytes = 0;

    // Hot path, no bounds checks.
    char *block_ptr(int64_t idx) const {
        return reinterpret_cast<char *>(base + idx * chunk_stride);
    }
    int64_t block_index(const void *ptr) const {
        return static_cast<int64_t>((reinterpret_cast<uintptr_t>(ptr) - base) / chunk_stride);
    }
    bool contains(const void *ptr) const {
        auto p = reinterpret_cast<uintptr_t>(ptr);
        return p >= base && p < base + total_bytes;
    }
    bool is_contiguous_blocks() const { return chunk_stride == page_bytes; }

    // Entry-point checks (caller thread), done once per call.
    void check_indices(const std::vector<int64_t> &idx) const;

    // This pool as the staging view for pages of `kv`: a view whose page is kv.page_bytes long
    // and starts at any slot of this pool without running past the last one. A pool whose block
    // already equals the page returns an equivalent view.
    KVPool staging_view_align_to(const KVPool &kv) const;

    // ptrs[i] = block_ptr(idx[i]); only at the Ops::copy_chunks_batch boundary.
    std::vector<char *> block_ptrs(const std::vector<int64_t> &idx) const;
};

// The only geometry computation. `chunk_stride` supplies the actual block spacing for packed views.
KVPool make_kv_pool(uintptr_t base, PoolDevice device, int dev_id, const std::vector<int64_t> &shape,
                    int64_t elem_size, int32_t dtype, int64_t chunk_stride = 0);

// Process-wide registry keyed by name. Element addresses are stable, so a Context may
// keep a `const KVPool *`. Re-registering a name requires the same base and geometry and
// returns the existing entry; different names may share one base (hybrid layers).
const KVPool &register_kv_pool(KVPool pool);
const KVPool &get_kv_pool(std::string_view name);   // aborts if not registered
const KVPool *find_kv_pool(std::string_view name);  // nullptr if not registered
const KVPool *find_kv_pool_by_base(uintptr_t base);
void unregister_kv_pool(std::string_view name);

// Transport backend callbacks (RDMA, DSA), called with the registry lock held.
struct PoolHooks {
    void (*on_register)(const KVPool &) = nullptr;
    void (*on_unregister)(const KVPool &) = nullptr;
};
void add_pool_hooks(const PoolHooks &hooks);

// ---- torch side (pool.cpp) ----
// cpu/gpu: validates device and geometry, records pinned, keeps `t` alive until unregistered.
// The tensor supplies its own page stride; its dim 0 is the block index.
const KVPool &register_kv_pool_cpu(std::string name, const torch::Tensor &t);
const KVPool &register_kv_pool_gpu(std::string name, const torch::Tensor &t);
const KVPool &register_kv_pool_remote(std::string name, const std::string &peer, uintptr_t base,
                                      const std::vector<int64_t> &shape, int64_t elem_size,
                                      int32_t dtype, int dev_id, int64_t chunk_stride = 0,
                                      bool remote_dram = false);
torch::Tensor pool_tensor(std::string_view name);

// Block idx as a view of `t` (the tensor the pool was registered with).
torch::Tensor block_tensor(const torch::Tensor &t, const KVPool &pool, int64_t idx);
std::vector<torch::Tensor> block_tensors(const torch::Tensor &t, const KVPool &pool,
                                         const std::vector<int64_t> &idx);
// Same, using the tensor kept at registration (Remote pools have none and abort).
torch::Tensor block_tensor(const KVPool &pool, int64_t idx);
int64_t block_index_of(const KVPool &pool, const torch::Tensor &block);
std::vector<int64_t> block_indices_of(const KVPool &pool, const std::vector<torch::Tensor> &blocks);
int64_t tensor_bytes(const torch::Tensor &t);
KVPool kv_pool_from_tensor(const torch::Tensor &t, PoolDevice device);

inline constexpr char LABEL_SEP = ':';

[[noreturn]] inline void invalid_label(std::string_view value) {
    std::fprintf(stderr, "Invalid KV cache label: %.*s\n", static_cast<int>(value.size()),
                 value.data());
    std::abort();
}

inline void validate_label_component(std::string_view component) {
    if (component.empty() || component == "." || component == ".." ||
        component.find(':') != std::string_view::npos ||
        component.find('/') != std::string_view::npos ||
        component.find('\\') != std::string_view::npos) {
        invalid_label(component);
    }
}

inline std::pair<std::string_view, std::string_view> parse_group_key(std::string_view group_key) {
    const auto separator = group_key.find(LABEL_SEP);
    if (separator == std::string_view::npos ||
        group_key.find(LABEL_SEP, separator + 1) != std::string_view::npos) {
        invalid_label(group_key);
    }

    const auto label = group_key.substr(0, separator);
    const auto chunk_id = group_key.substr(separator + 1);
    validate_label_component(label);
    validate_label_component(chunk_id);
    return {label, chunk_id};
}

inline std::pair<std::string_view, std::string_view> parse_full_label(std::string_view full_label) {
    const auto first_separator = full_label.find(LABEL_SEP);
    const auto last_separator = full_label.rfind(LABEL_SEP);
    if (first_separator == std::string_view::npos || first_separator == last_separator) {
        invalid_label(full_label);
    }

    const auto group_key = full_label.substr(0, last_separator);
    const auto tensor_key = full_label.substr(last_separator + 1);
    parse_group_key(group_key);
    validate_label_component(tensor_key);
    return {group_key, tensor_key};
}

inline std::string make_group_key(const std::string &label, const std::string &chunk_id) {
    validate_label_component(label);
    validate_label_component(chunk_id);
    return label + LABEL_SEP + chunk_id;
}

inline std::vector<std::string> make_group_keys(const std::string &label,
                                                const std::vector<std::string> &chunk_ids) {
    std::vector<std::string> result;
    result.reserve(chunk_ids.size());
    for (const auto &chunk_id : chunk_ids) {
        result.push_back(make_group_key(label, chunk_id));
    }
    return result;
}

inline std::string make_full_label(const std::string &group_key, const std::string &tensor_key) {
    parse_group_key(group_key);
    validate_label_component(tensor_key);
    return group_key + LABEL_SEP + tensor_key;
}

inline std::string make_chunk_label(const std::string &label, const std::string &tensor_key,
                                    const std::string &chunk_id) {
    return make_full_label(make_group_key(label, chunk_id), tensor_key);
}

inline std::vector<std::string> make_chunk_labels(const std::string &label,
                                                  const std::string &tensor_key,
                                                  const std::vector<std::string> &chunk_ids) {
    std::vector<std::string> result;
    result.reserve(chunk_ids.size());
    for (const auto &chunk_id : chunk_ids) {
        result.push_back(make_chunk_label(label, tensor_key, chunk_id));
    }
    return result;
}

inline std::string get_path_from_label(const std::string &full_label) {
    const auto [group_key, tensor_key] = parse_full_label(full_label);
    const auto [label, chunk_id] = parse_group_key(group_key);

    std::filesystem::path path{label};
    for (size_t offset = 0; offset < chunk_id.size(); offset += 2) {
        path /= chunk_id.substr(offset, 2);
    }
    path /= tensor_key;
    return path.string();
}

class Record {
  public:
    explicit Record(const std::string &sqlite_path, bool cleanup_unpersisted = false);

    ~Record();

    Record(const Record &) = delete;
    Record &operator=(const Record &) = delete;

    void submit(const std::string &label, const std::vector<std::string> &chunk_labels);

    void touch(const std::string &label, const std::vector<std::string> &chunk_labels);

    std::pair<std::vector<std::string>, double> evict(double after, double before,
                                                      size_t max_count, size_t min_count = 0);

    void mark_persisted(const std::vector<std::string> &chunk_labels);

    void remove(const std::vector<std::string> &chunk_labels);

    std::vector<bool> is_persisted(const std::vector<std::string> &chunk_labels);

    void sync();

    std::vector<bool> has(const std::string &label, const std::vector<std::string> &chunk_labels);

    void shutdown();

    size_t pending_count() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

class Storage {
  public:
    explicit Storage(const std::string &persist_dir);
    ~Storage();

    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;

    bool save(const std::string &full_label, const char *data, size_t size);

    std::pair<char *, size_t> load(const std::string &full_label);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- staging pool (staging.cpp) ----
// One pinned [num_slots, slot_bytes] uint8 tensor registered as the slot pool NAME.
// Slot size is IAXL_STAGING_SLOT_SIZE_KB (default 16, read via the envs table). A page takes
// cdiv(page_bytes, slot_bytes) consecutive slots and its CPU block index
// is its first slot. Pages of one allocation need not be adjacent: they are cut page by page
// from the free slot ranges, lowest address first, so released space is reusable at once
// whatever order transfers finish in. Not thread-safe: call it from one thread.
struct StagingAlloc {
    std::vector<int64_t> indices; // first slot of every page
    int64_t slots_per_page = 0;
};

class StagingPool {
  public:
    static constexpr const char *NAME = "staging";

    StagingPool(size_t bytes, bool pin_memory);
    ~StagingPool();
    StagingPool(const StagingPool &) = delete;
    StagingPool &operator=(const StagingPool &) = delete;

    // nullopt when the pages do not fit; nothing changes then.
    std::optional<StagingAlloc> allocate(int64_t pages, int64_t page_bytes);
    void release(const StagingAlloc &allocation);
    void close(); // unregisters the pool and frees the tensor

    int64_t num_slots() const { return num_slots_; }
    int64_t slot_bytes() const { return slot_bytes_; }
    int64_t available() const { return num_slots_ - used_; }
    size_t total_bytes() const { return static_cast<size_t>(num_slots_) * slot_bytes_; }
    torch::Tensor tensor() const;
    std::string status() const;

  private:
    int64_t num_slots_ = 0;
    int64_t slot_bytes_ = 0; // set from IAXL_STAGING_SLOT_SIZE_KB in the constructor
    int64_t used_ = 0;
    std::map<int64_t, int64_t> free_; // start -> length; neighbours are always merged
    uint64_t allocate_count_ = 0;
    uint64_t release_count_ = 0;
};

class Mem {
  public:
    explicit Mem(size_t capacity_bytes = 0, Storage *storage = nullptr, Record *record = nullptr);
    ~Mem();

    Mem(const Mem &) = delete;
    Mem &operator=(const Mem &) = delete;

    void put(const std::vector<std::string> &keys, std::vector<char *> &&data_ptrs,
             const std::vector<size_t> &sizes, const std::vector<size_t> &unzip_sizes = {});

    std::vector<std::pair<const char *, size_t>> get(const std::vector<std::string> &keys,
                                                     bool allow_using_omp = false);

    // Looks up label:chunk_id:tensor_key for every chunk_id without building full labels.
    std::vector<std::pair<const char *, size_t>> get(const std::string &label,
                                                     const std::string &tensor_key,
                                                     const std::vector<std::string> &chunk_ids,
                                                     bool allow_using_omp = false);

    std::vector<std::pair<const char *, size_t>> get_unlocked(const std::vector<std::string> &keys,
                                                              bool allow_using_omp = false);

    std::vector<bool> has(const std::vector<std::string> &keys);

    size_t remove(const std::string &key);

    std::vector<std::tuple<std::string, size_t>> persist_groups(size_t max_groups);

    std::vector<std::tuple<std::string, size_t>> evict_groups(size_t max_groups);

    void evict_labels(const std::vector<std::string> &group_keys);

    size_t evict_to_size(size_t target_bytes);
    size_t force_evict_to_size(size_t target_bytes);

    void set_evict_enabled(bool enabled);
    bool is_evict_enabled() const;

    void lock();
    void unlock();

    void acquire_deletion_guard();
    void release_deletion_guard();
    bool is_deletion_guarded() const;

    std::vector<std::tuple<std::string, const char *, size_t>>
    get_unpersisted_unlocked(size_t max_count);

    std::vector<std::tuple<std::string, const char *, size_t>>
    get_lru_oldest_unlocked(size_t max_count);

    void mark_persisted(const std::vector<std::string> &keys);

    size_t size() const;
    size_t group_count() const;
    size_t current_bytes() const;
    size_t capacity_bytes() const;
    void set_capacity_bytes(size_t capacity);

    uint64_t hits() const;
    uint64_t hits_in_storage() const;
    uint64_t misses() const;
    uint64_t puts() const;
    uint64_t evictions() const;
    uint64_t total_unzip_bytes() const;
    uint64_t total_zip_bytes() const;
    double compression_ratio() const;
    size_t unpersisted_count() const;

    void reset_stats();
    void clear();

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kv_pool
