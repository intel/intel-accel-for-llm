// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <torch/extension.h>
#include <vector>
#include <cstdint>
#include <future>
#include <atomic>
#include <queue>
#include <mutex>
#include <omp.h>

#include "task_queue.h"
#include "profiler.h"
#include "env.h"
#include "iaxl_common.h"

using namespace profiler;

#include "kv_pool.h"
#include "kv_xfer.h"
#include "kv_xfer_rdma.h"

enum class GpuTransferDirection { H2D, D2H };

namespace iaxl::kv_quant {
struct Codec;
}

inline TaskQueue &h2d_queue();
inline TaskQueue &d2h_queue();
inline TaskQueue &omp_queue();

struct XferMark; // xfer.cpp, see Context::xfer_mark()

// A point in a context's transfer sequence (Context::xfer_mark()): the event its thread records
// behind the copies issued so far and, with DSA, the direction's latest ticket at that moment
// (an immutable snapshot: later copies do not move it). Any number may be outstanding; the
// event goes back to the pool with the mark.
struct XferMark {
    // What the record task fills in. The task owns a reference to the point, never to the
    // mark: the mark holds the task's future, so capturing the mark would make a cycle that
    // no reference count ever breaks (the event would never go back to the pool).
    struct Point {
        const kv_xfer::Ops *ops = nullptr;
        kv_xfer::event_t event = nullptr;
        bool h2d = false;
        uint64_t ticket = 0; // written by the transfer thread before `recorded` is set

        ~Point() {
            if (ops)
                ops->event_release(event);
        }
    };
    std::shared_ptr<Point> point;
    std::shared_future<void> recorded; // the record task

    const kv_xfer::Ops *ops() const { return point->ops; }
    kv_xfer::event_t event() const { return point->event; }
    // Host-side: the thread has recorded the event and the DSA copies before it are done.
    void wait_issued();
    // Non-blocking: every copy before the mark has completed on every engine.
    bool done();
    // The work submitted to `stream` from now on starts once the copies before the mark are
    // done; the host waits only for the record (and, with DSA, for the copies themselves).
    void stream_wait(kv_xfer::stream_t stream);
    // Blocks the caller until the copies before the mark are done.
    void wait();
};

class Context {
  public:
    // pool_name: the registered GPU / Remote / CPU-in-place KV pool (= tensor_key);
    // cpu_pool_name: the CPU pool its pages are staged in ("staging", or pool_name when in place).
    static Context create(const std::string &pool_name, const std::string &cpu_pool_name,
                          GpuTransferDirection direction = GpuTransferDirection::H2D,
                          const std::string &name = "", kv_xfer::stream_t work_stream = nullptr) {
        using kv_pool::PoolDevice;
        Context ctx;
        ctx.name_ = name;
        ctx.direction_ = direction;
        ctx.pool_ = &kv_pool::get_kv_pool(pool_name);
        const kv_pool::KVPool &cpu_pool = kv_pool::get_kv_pool(cpu_pool_name);
        IAXL_CHECK(cpu_pool.device == PoolDevice::CPU, "cpu_pool is not in CPU memory");
        // A slot pool view keeps the CPU pool's memory and redefines a block with the GPU /
        // Remote layer's page size and dtype.
        ctx.cpu_pool_ = cpu_pool.staging_view_align_to(*ctx.pool_);

        const kv_pool::KVPool &p = *ctx.pool_;
        if (p.device == PoolDevice::Remote) {
#ifdef CPU_SUPPORT
            TORCH_CHECK(false, "RDMA (remote_pool) needs NIXL, which DEVICE=cpu builds do not link");
#else
            ctx.ops_ = &kv_xfer::rdma_ops();
            // Pass the staging view: its num_blocks already counts the starts whose whole page
            // fits, so the descriptor list needs no arithmetic of its own. XferContext keeps a
            // copy, because `ctx` is moved into its holder and this member's address changes.
            ctx.xctx_ = kv_xfer::rdma_context_create(p, ctx.cpu_pool_);
#endif
        } else {
            ctx.ops_ = &kv_xfer::gpu_ops();
            ctx.xctx_ = kv_xfer::context_create((char *)p.base, p.dev_id, p.chunk_stride,
                                                p.page_bytes, work_stream);
        }
        ctx.event_ = ctx.ops_->event_acquire();
        ctx.queue_ = &((direction == GpuTransferDirection::H2D) ? h2d_queue() : d2h_queue());
        ctx.stream_id_ = ctx.ops_->context_stream_id(ctx.xctx_);

        PROFILE_SCOPE_FMT("ctx_create(%s,stream=%llu)", name.c_str(), ctx.stream_id_);
        return ctx;
    }

    // pool_[chunk_indices[i]] <-> cpu_pool_[cpu_block_indices[i]] (async).
    void xfer_chunks_batch(const std::vector<int64_t> &chunk_indices,
                           const std::vector<int64_t> &cpu_block_indices);
    void xfer_finish();
    void xfer_wait();
    bool xfer_is_complete();

    void xfer_wait_cur_stream(bool sync_cur_stream = false);
    void xfer_wait_stream(kv_xfer::event_t wait_event);
    bool xfer_wait_stream(pybind11::object cur_stream);
    // A point in this context's transfer sequence; the host does not wait. The mark's
    // done() / stream_wait() / wait() (XferMark) then tell whether, or make a stream or the
    // caller wait until, every copy submitted to this context's queue before the mark is
    // done, whichever engine runs them (CUDA / XPU events; DSA via a ticket snapshot). Not
    // xfer_finish() / xfer_wait(): those are the engine thread's one-shot pair over the
    // context's single future and event, unlocked fields that xfer_wait() requires valid and
    // then consumes, so they belong to one thread and one waiter. A mark owns its event: any
    // number may be outstanding and the context is untouched.
    std::shared_ptr<XferMark> xfer_mark();
    // The transfers submitted to this context from now on start once the transfers submitted
    // to `other` so far are complete, whichever threads and engines run them. Lets a load into
    // GPU blocks follow a save of them (H2D and D2H run on separate threads and overlap).
    void xfer_after(Context &other);
    // The work submitted to `stream` from now on starts once the transfers submitted to this
    // context so far (xfer_finish() called) are complete, whichever engine runs them. The host
    // waits only for this context's thread to have issued them, not for the GPU.
    void stream_wait_xfer(pybind11::object stream);

    void zip_to_mem(kv_pool::Mem &mem, const std::string &label, const std::string &tensor_key,
                    const std::vector<std::string> &chunk_labels,
                    const std::vector<int64_t> &cpu_block_indices, bool compress = true);

    // priority / bundle_id / sort_key go to TaskQueue::submit() of the decompression task.
    void unzip_from_mem(kv_pool::Mem &mem, const std::string &label, const std::string &tensor_key,
                        const std::vector<std::string> &chunk_labels,
                        const std::vector<int64_t> &chunk_indices,
                        const std::vector<int64_t> &cpu_block_indices,
                        int priority = TaskQueue::PRIORITY_HIGH, uint64_t bundle_id = 0,
                        int64_t sort_key = -1);

    void zip_wait();
    bool zip_is_complete();
    void unzip_wait();
    bool unzip_is_complete();

    // Lossy encoding of this (D2H) context's CPU blocks into `quant_pool` (quant.cpp,
    // kv_quant/codec.h): quant_open() once, then quant_chunks(ids, event) encodes blocks `ids`
    // of the CPU pool into the same indices of the quant pool on the omp_queue() thread (the
    // codec spreads a task over its OpenMP team / IAXL's thread pool, parallel.h), once the
    // transfers submitted to this context so far are complete and `event` (a CUDA event already
    // recorded, or 0) has fired. Encodes run in submission order (one queue, one priority).
    void quant_open(const std::string &quant_pool, const std::string &codec, int head_dim,
                    int elem_size);
    void quant_chunks(const std::vector<int64_t> &ids, uintptr_t event);
    // The transfers submitted to this (H2D) context from now on start once the encodes
    // submitted to `save` so far are done; the host does not wait.
    void xfer_after_quant(Context &save);
    size_t quant_pending() const { return quant_pending_.load(std::memory_order_acquire); }
    void quant_wait();

    void reset_async_state() { event_recorded_.store(false, std::memory_order_release); }

    unsigned long long stream_id() const { return stream_id_; }
    kv_xfer::event_t event() const { return event_; }
    TaskQueue &queue() const { return *queue_; }
    const std::string &name() const { return name_; }
    const kv_pool::KVPool &pool() const { return *pool_; }
    const kv_pool::KVPool &cpu_pool() const { return cpu_pool_; }

    Context() = default;
    ~Context() {
        check_no_pending_work();
        xfer_metrics_end();
        ops_->event_release(event_);
        ops_->context_destroy(xctx_);
    }
    Context(Context &&other) noexcept { *this = std::move(other); }
    Context &operator=(Context &&other) noexcept {
        if (this != &other) {
            check_no_pending_work();
            xfer_metrics_end();
            ops_->event_release(event_);
            ops_->context_destroy(xctx_);

            ops_ = other.ops_;
            xctx_ = other.xctx_;
            stream_id_ = other.stream_id_;
            pool_ = other.pool_;
            cpu_pool_ = std::move(other.cpu_pool_);
            direction_ = other.direction_;
            queue_ = other.queue_;
            event_ = other.event_;
            xfer_last_future_ = std::move(other.xfer_last_future_);
            event_recorded_.store(other.event_recorded_.load(std::memory_order_relaxed),
                                  std::memory_order_relaxed);
            xfer_metrics_active_.store(other.xfer_metrics_active_.exchange(false),
                                       std::memory_order_relaxed);
            name_ = std::move(other.name_);
            zip_future_ = std::move(other.zip_future_);
            unzip_future_ = std::move(other.unzip_future_);
            quant_codec_ = std::move(other.quant_codec_);
            quant_pool_ = other.quant_pool_;
            quant_last_ = std::move(other.quant_last_);
            quant_pending_.store(other.quant_pending_.exchange(0), std::memory_order_relaxed);

            other.xctx_ = nullptr;
            other.event_ = nullptr;
            other.event_recorded_.store(false, std::memory_order_relaxed);
        }
        return *this;
    }
    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

  private:
    void check_no_pending_work() const {
        IAXL_CHECK(!xfer_last_future_.valid(), "Context destroyed before xfer_wait completed");
        IAXL_CHECK(!zip_future_.valid(), "Context destroyed before zip_wait completed");
        IAXL_CHECK(!unzip_future_.valid(), "Context destroyed before unzip_wait completed");
        IAXL_CHECK(quant_pending() == 0, "Context destroyed before quant_wait completed");
    }

    // Called on the H2D/D2H thread as each copy op starts; the first one opens this
    // context's transfer window in g_metrics.
    void xfer_metrics_begin(uint64_t bytes) {
        if (KVCLIP_LIKELY(!g_metrics_enabled))
            return;
        auto &m = g_metrics.xfer(direction_ == GpuTransferDirection::H2D);
        m.bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (!xfer_metrics_active_.exchange(true))
            m.begin();
    }
    void xfer_metrics_end() {
        if (xfer_metrics_active_.exchange(false))
            g_metrics.xfer(direction_ == GpuTransferDirection::H2D).end();
    }

    const kv_xfer::Ops *ops_ = &kv_xfer::gpu_ops();
    kv_xfer::context_t xctx_ = nullptr;
    unsigned long long stream_id_ = 0;
    const kv_pool::KVPool *pool_ = nullptr;
    kv_pool::KVPool cpu_pool_; // staging view of the CPU pool for pool_'s blocks
    GpuTransferDirection direction_ = GpuTransferDirection::H2D;
    TaskQueue *queue_ = nullptr;
    kv_xfer::event_t event_ = nullptr;
    std::future<void> xfer_last_future_;
    std::atomic<bool> event_recorded_{false};
    std::atomic<bool> xfer_metrics_active_{false};
    std::string name_;
    std::future<void> zip_future_;
    std::future<void> unzip_future_;
    std::shared_ptr<const iaxl::kv_quant::Codec> quant_codec_;
    const kv_pool::KVPool *quant_pool_ = nullptr;
    std::shared_future<void> quant_last_; // the latest encode task: FIFO, so it covers the others
    std::atomic<size_t> quant_pending_{0};
};

inline TaskQueue &h2d_queue() {
    static TaskQueue queue("H2D");
    static const bool initialized = []() {
        queue.init();
        return true;
    }();
    (void)initialized;
    return queue;
}

inline TaskQueue &d2h_queue() {
    static TaskQueue queue("D2H");
    static const bool initialized = []() {
        queue.init();
        return true;
    }();
    (void)initialized;
    return queue;
}

inline TaskQueue &omp_queue() {
    static TaskQueue queue("OMP-Main");
    static const bool initialized = []() {
        if (envs.IAXL_USE_OMP) {
            int omp_threads = envs.IAXL_OMP_THREAD_NUM;

#pragma omp parallel num_threads(omp_threads)
            {
                IAXL_CHECK(omp_get_num_threads() == omp_threads,
                           "omp_queue: OpenMP did not create the configured worker team");
                int tid = omp_get_thread_num();
                std::string name = "OMP-" + std::to_string(tid);
                profiler::set_thread_name(name.c_str());
            }
        }

        queue.init();
        return true;
    }();
    (void)initialized;

    return queue;
}
