// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "context.h"

#include <chrono>
#include <memory>
#include <vector>

void Context::xfer_chunks_batch(const std::vector<int64_t> &chunk_indices,
                                const std::vector<int64_t> &cpu_block_indices) {
    PROFILE_SCOPE_FMT("xfer_chunks_batch(%s,stream=%llu,n=%zu,i0=%ld)", name_.c_str(), stream_id_,
                      chunk_indices.size(), chunk_indices[0]);
    IAXL_CHECK(chunk_indices.size() == cpu_block_indices.size(),
               "xfer_chunks_batch: chunk_indices and cpu_block_indices must have the same length");
    pool_->check_indices(chunk_indices);
    cpu_pool_.check_indices(cpu_block_indices);

    const bool h2d = (direction_ == GpuTransferDirection::H2D);
    auto x = xctx_;
    auto ops = ops_;

    queue_->submit([=, this, chunk_indices = chunk_indices, cpu_block_indices = cpu_block_indices]() {
        PROFILE_SCOPE_FMT("xfer_chunks_batch(%s,stream=%llu,n=%zu,i0=%ld)", name_.c_str(),
                          stream_id_, chunk_indices.size(), chunk_indices[0]);
        xfer_metrics_begin(chunk_indices.size() * pool_->page_bytes);
        ops->copy_chunks_batch(x, chunk_indices, cpu_pool_.block_ptrs(cpu_block_indices), h2d);
    });
}

void Context::xfer_finish() {
    PROFILE_SCOPE_FMT("xfer_finish(%s,stream=%llu)", name_.c_str(), stream_id_);
    auto event = event_;
    auto x = xctx_;
    auto ops = ops_;
    auto *ev_flag = &event_recorded_;

    xfer_last_future_ = queue_->submit([=, this]() {
        PROFILE_SCOPE_FMT("xfer_finish(%s,stream=%llu)", name_.c_str(), stream_id_);
        ops->context_record_event(x, event);
        ev_flag->store(true, std::memory_order_release);
    });
}

void Context::xfer_wait() {
    IAXL_CHECK(xfer_last_future_.valid(), "xfer_wait: xfer_finish must be called first");
    const bool h2d = (direction_ == GpuTransferDirection::H2D);
    METRICS_TIMER_START(metrics_wait);
    {
        PROFILE_SCOPE_FMT("xfer_wait(%s,stream=%llu)", name_.c_str(), stream_id_);
        xfer_last_future_.get();
        xfer_last_future_ = std::future<void>();
    }
    if (ops_->copy_wait) {
        PROFILE_SCOPE_FMT("copy_wait(%s,stream=%llu)", name_.c_str(), stream_id_);
        ops_->copy_wait(xctx_);
    }
    {
        PROFILE_SCOPE_FMT("event_wait(%s,stream=%llu)", name_.c_str(), stream_id_);
        ops_->event_synchronize(event_);
        // The data is in place here; the real completion may have been earlier.
        xfer_metrics_end();
        METRICS_ADD_NS(metrics_wait, g_metrics.xfer(h2d).wait_ns);

        if (h2d && !ops_->context_same_stream(xctx_)) {
            ops_->context_cur_wait_event(xctx_, event_);
        }
    }
}

bool Context::xfer_is_complete() {
    if (xfer_last_future_.valid() &&
        xfer_last_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        if (envs.IAXL_DEBUG_LOG)
            fprintf(stderr, "[xfer_is_complete] %s: future not ready\n", name_.c_str());
        return false;
    }
    bool recorded = event_recorded_.load(std::memory_order_acquire);
    if (!recorded && envs.IAXL_DEBUG_LOG)
        fprintf(stderr, "[xfer_is_complete] %s: future=%s but event_recorded=false\n",
                name_.c_str(), xfer_last_future_.valid() ? "valid+ready" : "invalid");
    return recorded;
}

void Context::xfer_wait_cur_stream(bool sync_cur_stream) {
    if (ops_->context_same_stream(xctx_) && !sync_cur_stream)
        return;
    if (sync_cur_stream) {
        PROFILE_SCOPE("sync_cur_stream");

        ops_->context_sync_cur(xctx_);
    }
    auto x = xctx_;
    auto ops = ops_;
    queue_->submit([x, ops]() {
        PROFILE_SCOPE("wait_cur_stream");
        ops->context_work_wait_cur(x);
    });
}

void Context::xfer_wait_stream(kv_xfer::event_t wait_event) {
    auto x = xctx_;
    auto ops = ops_;
    queue_->submit([x, ops, wait_event]() {
        PROFILE_SCOPE("wait_stream");
        ops->context_work_wait_event(x, wait_event);
        kv_xfer::event_destroy(wait_event); // wait_event always comes from the GPU backend
    });
}

bool Context::xfer_wait_stream(pybind11::object cur_stream) {
    PROFILE_SCOPE_FMT("wait_stream(%s)", name_.c_str());
    kv_xfer::event_t wait_event = kv_xfer::wait_stream_from_py(cur_stream);
    if (wait_event) {
        xfer_wait_stream(wait_event);
        return true;
    }
    return false;
}

// XferMark: the event the context's thread records behind the copies issued so far, and the
// direction's DSA ticket at that moment (the thread issues in FIFO order, so the snapshot
// covers every DSA batch it submitted before, from any context of that direction).
#if defined(CUDA_SUPPORT) && defined(DSA_SUPPORT)
static uint64_t mark_ticket(bool h2d) { return kv_xfer::dsa_last_ticket(h2d); }
static bool mark_ticket_done(uint64_t ticket) { return kv_xfer::dsa_ticket_done(ticket); }
static void mark_ticket_wait(uint64_t ticket) { kv_xfer::dsa_wait_ticket(ticket); }
#else
static uint64_t mark_ticket(bool) { return 0; }
static bool mark_ticket_done(uint64_t) { return true; }
static void mark_ticket_wait(uint64_t) {}
#endif

void XferMark::wait_issued() {
    recorded.get();
    mark_ticket_wait(point->ticket); // DSA copies are on no stream: only their ticket says they are done
}

bool XferMark::done() {
    if (recorded.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return false;
    return ops()->event_query(event()) && mark_ticket_done(point->ticket);
}

void XferMark::stream_wait(kv_xfer::stream_t stream) {
    wait_issued();
    ops()->stream_wait_event(stream, event());
}

void XferMark::wait() {
    wait_issued();
    ops()->event_synchronize(event());
}

std::shared_ptr<XferMark> Context::xfer_mark() {
    auto mark = std::make_shared<XferMark>();
    auto point = mark->point = std::make_shared<XferMark::Point>();
    point->ops = ops_;
    point->event = ops_->event_acquire();
    point->h2d = (direction_ == GpuTransferDirection::H2D);
    auto x = xctx_;
    // The task keeps the point alive until it ran; the future is set after the ticket snapshot.
    mark->recorded = queue_->submit([x, point]() {
        point->ops->context_record_event(x, point->event);
        point->ticket = mark_ticket(point->h2d);
    });
    return mark;
}

void Context::xfer_after(Context &other) {
    PROFILE_SCOPE_FMT("xfer_after(%s<-%s)", name_.c_str(), other.name_.c_str());
    IAXL_CHECK(ops_ == other.ops_, "xfer_after: the contexts use different transfer backends");
    auto x = xctx_;
    queue_->submit([x, mark = other.xfer_mark()]() {
        PROFILE_SCOPE("wait_context");
        // The host waits only for other's thread to have issued the copies; the stream waits for them.
        mark->wait_issued();
        mark->ops()->context_work_wait_event(x, mark->event());
    });
}

void Context::stream_wait_xfer(pybind11::object stream) {
    PROFILE_SCOPE_FMT("stream_wait_xfer(%s)", name_.c_str());
    IAXL_CHECK(xfer_last_future_.valid(), "stream_wait_xfer: xfer_finish must be called first");
    // event_ is recorded behind the transfers by this context's thread (xfer_finish), so the
    // host must wait for the thread to get there before a stream can wait on it. With CUDA
    // copies that wait is short: the thread only issues work and never waits for the GPU.
    //
    // A flag polled by the stream (cuStreamWaitValue) would let the thread signal later and
    // spare the host even this wait, but such an ordering is invisible to CUDA (see the API
    // docs): copies that the thread issued after the stream's wait were scheduled behind it
    // in a shared hardware queue, which deadlocked under load. An event keeps the dependency
    // visible to the scheduler.
    xfer_last_future_.wait();
    if (ops_->copy_wait) { // DSA copies are on no stream: only the host can wait for them
        PROFILE_SCOPE_FMT("copy_wait(%s,stream=%llu)", name_.c_str(), stream_id_);
        ops_->copy_wait(xctx_);
    }
    ops_->stream_wait_event(kv_xfer::extract_stream(stream), event_);
}

