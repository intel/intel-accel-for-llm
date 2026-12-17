// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <pybind11/pybind11.h>

namespace kv_xfer {

using stream_t = void *;
using event_t = void *;
using context_t = void *;

event_t event_acquire();
void event_release(event_t event);

event_t event_create();
void event_destroy(event_t event);

void event_synchronize(event_t event);
// Non-blocking: has `event` (already recorded) completed?
bool event_query(event_t event);
// The work submitted to `stream` from now on starts once `event` (already recorded) is done.
void stream_wait_event(stream_t stream, event_t event);

stream_t extract_stream(pybind11::object stream);
event_t wait_stream_from_py(pybind11::object stream);

context_t context_create(char *gpu_base_ptr, int device_index, int64_t chunk_stride,
                         int64_t page_bytes, stream_t work_stream);
void context_destroy(context_t ctx);

unsigned long long context_stream_id(context_t ctx);
bool context_same_stream(context_t ctx);

void copy_chunk(context_t ctx, char *cpu_base, int64_t chunk_index, bool h2d);
void copy_chunks_batch(context_t ctx, const std::vector<int64_t> &chunk_indices,
                       const std::vector<char *> &cpu_ptrs, bool h2d);

void context_record_event(context_t ctx, event_t event);
void context_work_wait_event(context_t ctx, event_t event);
void context_cur_wait_event(context_t ctx, event_t event);
void context_work_wait_cur(context_t ctx);
void context_sync_cur(context_t ctx);

#if defined(CUDA_SUPPORT) && defined(DSA_SUPPORT)

// Adds the kv_pool hooks that map every GPU KV pool through GDRCopy once, at registration.
void dsa_install_pool_hooks();
// BAR address of a registered GPU KV pool base, or nullptr when IAXL_DSA_GD_ENABLE=0.
void *dsa_gpu_bar_base(char *gpu_base);

// Submits the copies asynchronously and updates `ticket` so dsa_wait_ticket() can later
// wait for exactly the batches issued through this context.
bool dsa_copy_chunks_batch(char *gpu_bar_base, int64_t chunk_stride, int64_t page_bytes,
                           bool is_h2d, const std::vector<int64_t> &chunk_indices,
                           const std::vector<char *> &cpu_ptrs, uint64_t &ticket);
// Blocks until every batch up to and including `ticket` has completed.
void dsa_wait_ticket(uint64_t ticket);
// Non-blocking: has every batch up to and including `ticket` completed? (0: nothing to wait for)
bool dsa_ticket_done(uint64_t ticket);
// The latest ticket issued in one direction, 0 if none. Read on the direction's transfer thread
// it covers every batch that thread issued before (tickets are monotonic).
uint64_t dsa_last_ticket(bool is_h2d);
// Ops::copy_wait for the GPU backend: waits for the context's own ticket only.
void dsa_copy_wait(context_t ctx);
#endif

// Per-context backend: the GPU (cuda/xpu) free functions above, or the RDMA
// backend in rdma.cpp (kv_xfer_rdma.h). Selected when a Context is created.
struct Ops {
    event_t (*event_acquire)();
    void (*event_release)(event_t);
    void (*event_synchronize)(event_t);
    bool (*event_query)(event_t);
    void (*stream_wait_event)(stream_t, event_t);
    void (*context_destroy)(context_t);
    unsigned long long (*context_stream_id)(context_t);
    bool (*context_same_stream)(context_t);
    void (*copy_chunk)(context_t, char *, int64_t, bool);
    void (*copy_chunks_batch)(context_t, const std::vector<int64_t> &, const std::vector<char *> &,
                              bool);
    void (*context_record_event)(context_t, event_t);
    void (*context_work_wait_event)(context_t, event_t);
    void (*context_cur_wait_event)(context_t, event_t);
    void (*context_work_wait_cur)(context_t);
    void (*context_sync_cur)(context_t);
    // Waits for copies that complete outside the stream/event (DSA); nullptr if not needed.
    void (*copy_wait)(context_t);
};

inline const Ops &gpu_ops() {
    static const Ops ops{event_acquire,         event_release,          event_synchronize,
                         event_query,           stream_wait_event,      context_destroy,        context_stream_id,
                         context_same_stream,   copy_chunk,             copy_chunks_batch,
                         context_record_event,  context_work_wait_event, context_cur_wait_event,
                         context_work_wait_cur, context_sync_cur,
#if defined(CUDA_SUPPORT) && defined(DSA_SUPPORT)
                         dsa_copy_wait,
#else
                         nullptr,
#endif
    };
    return ops;
}

} // namespace kv_xfer
