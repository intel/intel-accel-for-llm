// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <vector>

#include <pybind11/pybind11.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

#include "env.h"
#include "kv_xfer.h"

namespace py = pybind11;

#define GPU_CHECK(call)                                                                            \
    do {                                                                                           \
        cudaError_t err = (call);                                                                  \
        if (err != cudaSuccess) {                                                                  \
            fprintf(stderr, "CUDA error %s:%d: %s returned %s\n", __FILE__, __LINE__, #call,       \
                    cudaGetErrorString(err));                                                      \
            abort();                                                                               \
        }                                                                                          \
    } while (0)

#define CUDA_CHECK(call) GPU_CHECK(call)

using GpuStream_t = cudaStream_t;
using GpuEvent_t = cudaEvent_t;

class GpuEventPool {
  public:
    static GpuEventPool &instance() {
        static GpuEventPool pool;
        return pool;
    }

    GpuEvent_t acquire() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!pool_.empty()) {
            GpuEvent_t event = pool_.front();
            pool_.pop();
            return event;
        }
        GpuEvent_t event;
        GPU_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        return event;
    }

    void release(GpuEvent_t event) {
        if (event) {
            std::lock_guard<std::mutex> lock(mutex_);
            pool_.push(event);
        }
    }

    ~GpuEventPool() {
        while (!pool_.empty()) {
            cudaEventDestroy(pool_.front());
            pool_.pop();
        }
    }

  private:
    GpuEventPool() = default;
    std::mutex mutex_;
    std::queue<GpuEvent_t> pool_;
};

static inline void gpu_set_device(int device_index) { GPU_CHECK(cudaSetDevice(device_index)); }

static inline GpuStream_t gpu_get_current_stream(int device_index) {
    return at::cuda::getCurrentCUDAStream(device_index).stream();
}

static inline unsigned long long gpu_get_stream_id(GpuStream_t stream) {
    unsigned long long id = 0;
    cudaStreamGetId(stream, &id);
    return id;
}

static inline void gpu_event_record(GpuEvent_t event, GpuStream_t stream) {
    GPU_CHECK(cudaEventRecord(event, stream));
}

static inline void gpu_event_synchronize(GpuEvent_t event) {
    GPU_CHECK(cudaEventSynchronize(event));
}

static inline void gpu_stream_wait_event(GpuStream_t stream, GpuEvent_t event) {
    GPU_CHECK(cudaStreamWaitEvent(stream, event, 0));
}

static inline void gpu_stream_synchronize(GpuStream_t stream) {
    GPU_CHECK(cudaStreamSynchronize(stream));
}

static inline GpuEvent_t gpu_event_create() {
    GpuEvent_t event;
    GPU_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
}

static inline void gpu_event_destroy(GpuEvent_t event) { cudaEventDestroy(event); }

static inline GpuStream_t gpu_extract_stream(py::object work_stream) {
    uintptr_t stream_ptr = work_stream.attr("cuda_stream").cast<uintptr_t>();
    return reinterpret_cast<GpuStream_t>(stream_ptr);
}

static inline GpuEvent_t gpu_wait_stream_from_py(py::object cur_stream) {
    GpuStream_t cuda_stream = gpu_extract_stream(cur_stream);
    GpuEvent_t wait_event = gpu_event_create();
    gpu_event_record(wait_event, cuda_stream);
    return wait_event;
}

// copy_chunks_batch backends, first set wins. A page is one run of bytes, so the plain batch
// API is the default: 64 KiB pages ~21 GB/s vs ~13 GB/s with the 3D batch, 4 KiB 7.6 vs 1.4.
// The 3D batch is kept for pages that become strided (rows of a wider tensor) or a CUDA
// runtime without cudaMemcpyBatchAsync.
#define USE_CUDA_MEMCPY_BATCH 1

#define USE_CUDA_MEMCPY_3D_BATCH 0

#define USE_CUDA_MEMCPY_2D 0

namespace kv_xfer {

struct XferContext {
    int device_index;
    GpuStream_t cur_stream;
    GpuStream_t work_stream;
    unsigned long long stream_id;
    char *gpu_base_ptr;
    int64_t chunk_stride;
    int64_t page_bytes;
#if defined(DSA_SUPPORT)
    // BAR address of gpu_base_ptr, mapped once when the KV pool was registered.
    char *gpu_bar_base = nullptr;
    // Latest DSA ticket issued through this context. Each Context (i.e. each layer in flight)
    // waits for its own ticket instead of draining the whole engine, so the D2H submitter can
    // keep later layers queued while the compressor consumes an earlier one.
    uint64_t dsa_ticket = 0;
#endif
};

static inline XferContext *as_ctx(context_t c) { return static_cast<XferContext *>(c); }

#if defined(DSA_SUPPORT)
void dsa_copy_wait(context_t ctx) { dsa_wait_ticket(as_ctx(ctx)->dsa_ticket); }
#endif

event_t event_acquire() { return GpuEventPool::instance().acquire(); }

void event_release(event_t event) {
    GpuEventPool::instance().release(static_cast<GpuEvent_t>(event));
}

event_t event_create() { return gpu_event_create(); }

void event_destroy(event_t event) { gpu_event_destroy(static_cast<GpuEvent_t>(event)); }

void event_synchronize(event_t event) { gpu_event_synchronize(static_cast<GpuEvent_t>(event)); }

bool event_query(event_t event) {
    cudaError_t err = cudaEventQuery(static_cast<GpuEvent_t>(event));
    if (err == cudaErrorNotReady)
        return false;
    GPU_CHECK(err);
    return true;
}

void stream_wait_event(stream_t stream, event_t event) {
    gpu_stream_wait_event(static_cast<GpuStream_t>(stream), static_cast<GpuEvent_t>(event));
}

stream_t extract_stream(pybind11::object stream) { return gpu_extract_stream(stream); }

event_t wait_stream_from_py(pybind11::object stream) { return gpu_wait_stream_from_py(stream); }

context_t context_create(char *gpu_base_ptr, int device_index, int64_t chunk_stride,
                         int64_t page_bytes, stream_t work_stream) {
    XferContext *x = new XferContext();
    x->device_index = device_index;
    x->cur_stream = gpu_get_current_stream(device_index);
    x->work_stream = work_stream ? static_cast<GpuStream_t>(work_stream) : x->cur_stream;
    x->stream_id = gpu_get_stream_id(x->work_stream);
    x->gpu_base_ptr = gpu_base_ptr;
    x->chunk_stride = chunk_stride;
    x->page_bytes = page_bytes;
#if defined(DSA_SUPPORT)
    x->gpu_bar_base = static_cast<char *>(dsa_gpu_bar_base(gpu_base_ptr));
#endif
    return x;
}

void context_destroy(context_t ctx) {
    if (!ctx)
        return;
    delete as_ctx(ctx);
}

unsigned long long context_stream_id(context_t ctx) { return as_ctx(ctx)->stream_id; }

bool context_same_stream(context_t ctx) {
    XferContext *x = as_ctx(ctx);
    return x->cur_stream == x->work_stream;
}

void context_record_event(context_t ctx, event_t event) {
    XferContext *x = as_ctx(ctx);
    gpu_set_device(x->device_index);
    gpu_event_record(static_cast<GpuEvent_t>(event), x->work_stream);
}

void context_work_wait_event(context_t ctx, event_t event) {
    XferContext *x = as_ctx(ctx);
    gpu_set_device(x->device_index);
    gpu_stream_wait_event(x->work_stream, static_cast<GpuEvent_t>(event));
#if defined(DSA_SUPPORT)
    // DSA copies do not run on work_stream, so the thread that submits them waits instead.
    if (x->gpu_bar_base)
        gpu_event_synchronize(static_cast<GpuEvent_t>(event));
#endif
}

void context_cur_wait_event(context_t ctx, event_t event) {
    gpu_stream_wait_event(as_ctx(ctx)->cur_stream, static_cast<GpuEvent_t>(event));
}

void context_work_wait_cur(context_t ctx) {
    XferContext *x = as_ctx(ctx);
    if (x->cur_stream == x->work_stream)
        return;
    gpu_set_device(x->device_index);
    GpuEvent_t ev = gpu_event_create();
    gpu_event_record(ev, x->cur_stream);
    gpu_stream_wait_event(x->work_stream, ev);
    gpu_event_destroy(ev);
}

void context_sync_cur(context_t ctx) { gpu_stream_synchronize(as_ctx(ctx)->cur_stream); }

void copy_chunk(context_t ctx, char *cpu_base, int64_t chunk_index, bool h2d) {
    XferContext *x = as_ctx(ctx);
    gpu_set_device(x->device_index);
    char *gpu_base = x->gpu_base_ptr + chunk_index * x->chunk_stride;
    GpuStream_t stream = x->work_stream;
    if (h2d) {
        CUDA_CHECK(cudaMemcpyAsync(gpu_base, cpu_base, x->page_bytes, cudaMemcpyHostToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(cpu_base, gpu_base, x->page_bytes, cudaMemcpyDeviceToHost, stream));
    }
}

void copy_chunks_batch(context_t ctx, const std::vector<int64_t> &chunk_indices,
                       const std::vector<char *> &cpu_ptrs, bool h2d) {
    XferContext *x = as_ctx(ctx);
    gpu_set_device(x->device_index);

    char *gpu_base_ptr = x->gpu_base_ptr;
    int64_t chunk_stride = x->chunk_stride;
    int64_t page_bytes = x->page_bytes;
    const char *direction = h2d ? "H2D" : "D2H";

    static std::once_flag layout_noted;
    std::call_once(layout_noted, [&] {
        fprintf(stderr, "[kv_xfer] copy_chunks_batch: page size = %.2f KB, chunks = %zu\n",
                page_bytes / 1024.0, chunk_indices.size());
    });
#if defined(DSA_SUPPORT)
    // IAXL_KV_XFER_FULL_DUPLEX: DSA does H2D while the GPU copy engine does D2H, so the two
    // directions run concurrently instead of sharing the DSA engine.
    const bool use_dsa = h2d || !envs.IAXL_KV_XFER_FULL_DUPLEX;
    if (use_dsa && dsa_copy_chunks_batch(x->gpu_bar_base, chunk_stride, page_bytes, h2d,
                                         chunk_indices, cpu_ptrs, x->dsa_ticket)) {
        static std::once_flag dsa_h2d_noted;
        static std::once_flag dsa_d2h_noted;
        std::call_once(h2d ? dsa_h2d_noted : dsa_d2h_noted, [direction] {
            fprintf(stderr, "[kv_xfer] copy_chunks_batch %s: using Intel DSA backend%s\n",
                    direction, envs.IAXL_KV_XFER_FULL_DUPLEX ? " (D2H via CUDA)" : "");
        });
        return;
    }
#endif

#if USE_CUDA_MEMCPY_BATCH
    static const char *kCudaApi = "cudaMemcpyBatchAsync";
#elif USE_CUDA_MEMCPY_3D_BATCH
    static const char *kCudaApi = "cudaMemcpy3DBatchAsync";
#elif USE_CUDA_MEMCPY_2D
    static const char *kCudaApi = "cudaMemcpy2DAsync";
#else
    static const char *kCudaApi = "cudaMemcpyAsync";
#endif
    static std::once_flag cuda_h2d_noted;
    static std::once_flag cuda_d2h_noted;
    std::call_once(h2d ? cuda_h2d_noted : cuda_d2h_noted, [direction] {
        fprintf(stderr, "[kv_xfer] copy_chunks_batch %s: using CUDA backend (%s)\n", direction,
                kCudaApi);
    });

    GpuStream_t stream = x->work_stream;
#if USE_CUDA_MEMCPY_BATCH

    size_t num_chunks = chunk_indices.size();
    std::vector<void *> dsts(num_chunks), srcs(num_chunks);
    std::vector<size_t> sizes(num_chunks, static_cast<size_t>(page_bytes));
    for (size_t i = 0; i < num_chunks; i++) {
        void *gpu_ptr = gpu_base_ptr + chunk_indices[i] * chunk_stride;
        dsts[i] = h2d ? gpu_ptr : cpu_ptrs[i];
        srcs[i] = h2d ? cpu_ptrs[i] : gpu_ptr;
    }
    cudaMemcpyAttributes attrs = {};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t attrs_index = 0;
#if CUDART_VERSION >= 13000
    CUDA_CHECK(cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), num_chunks, &attrs,
                                    &attrs_index, 1, stream));
#else
    size_t fail_index = SIZE_MAX;
    CUDA_CHECK(cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), num_chunks, &attrs,
                                    &attrs_index, 1, &fail_index, stream));
#endif

#elif USE_CUDA_MEMCPY_3D_BATCH

    size_t num_chunks = chunk_indices.size();
    std::vector<cudaMemcpy3DBatchOp> ops(num_chunks);

    for (size_t i = 0; i < num_chunks; i++) {
        memset(&ops[i], 0, sizeof(cudaMemcpy3DBatchOp));

        char *gpu_base = gpu_base_ptr + chunk_indices[i] * chunk_stride;
        char *cpu_base = cpu_ptrs[i];

        ops[i].src.type = cudaMemcpyOperandTypePointer;

        ops[i].dst.type = cudaMemcpyOperandTypePointer;

        if (h2d) {

            ops[i].src.op.ptr.ptr = cpu_base;
            ops[i].src.op.ptr.rowLength = 0;
            ops[i].src.op.ptr.layerHeight = 0;

            ops[i].dst.op.ptr.ptr = gpu_base;
            ops[i].dst.op.ptr.rowLength = 0;
            ops[i].dst.op.ptr.layerHeight = 0;
        } else {

            ops[i].src.op.ptr.ptr = gpu_base;
            ops[i].src.op.ptr.rowLength = 0;
            ops[i].src.op.ptr.layerHeight = 0;

            ops[i].dst.op.ptr.ptr = cpu_base;
            ops[i].dst.op.ptr.rowLength = 0;
            ops[i].dst.op.ptr.layerHeight = 0;
        }

        ops[i].extent = make_cudaExtent(page_bytes, 1, 1);

        ops[i].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        ops[i].flags = 0;
    }

    size_t failIdx = SIZE_MAX;
#if CUDART_VERSION >= 13000

    (void)failIdx;
    CUDA_CHECK(cudaMemcpy3DBatchAsync(num_chunks, ops.data(), 0, stream));
#else

    CUDA_CHECK(cudaMemcpy3DBatchAsync(num_chunks, ops.data(), &failIdx, 0, stream));
    assert(failIdx == SIZE_MAX && "cudaMemcpy3DBatchAsync: operation failed");
#endif

#elif USE_CUDA_MEMCPY_2D

    for (size_t i = 0; i < chunk_indices.size(); i++) {
        char *gpu_base = gpu_base_ptr + chunk_indices[i] * chunk_stride;
        char *cpu_base = cpu_ptrs[i];

        if (h2d) {

            CUDA_CHECK(cudaMemcpyAsync(gpu_base, cpu_base, page_bytes, cudaMemcpyHostToDevice, stream));
        } else {

            CUDA_CHECK(cudaMemcpyAsync(cpu_base, gpu_base, page_bytes, cudaMemcpyDeviceToHost, stream));
        }
    }

#else

    for (size_t i = 0; i < chunk_indices.size(); i++) {
        char *gpu_base = gpu_base_ptr + chunk_indices[i] * chunk_stride;
        char *cpu_base = cpu_ptrs[i];

        if (h2d) {
            CUDA_CHECK(cudaMemcpyAsync(gpu_base, cpu_base, page_bytes, cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(cpu_base, gpu_base, page_bytes, cudaMemcpyDeviceToHost, stream));
        }
    }
#endif
}

} // namespace kv_xfer
