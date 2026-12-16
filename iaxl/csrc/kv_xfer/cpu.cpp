// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "kv_xfer.h"

#include <torch/extension.h>

#include <cstring>
#include <stdexcept>

namespace kv_xfer {

struct XferContext {
    char *tensor_base;
    int64_t chunk_stride;
    int64_t page_bytes;
};

event_t event_acquire() { return nullptr; }

void event_release(event_t) {}

event_t event_create() { return nullptr; }

void event_destroy(event_t) {}

void event_synchronize(event_t) {}

bool event_query(event_t) { return true; }

void stream_wait_event(stream_t, event_t) {}

stream_t extract_stream(pybind11::object stream) {
    if (!stream.is_none()) {
        throw std::invalid_argument("CPU transfers do not accept accelerator streams");
    }
    return nullptr;
}

event_t wait_stream_from_py(pybind11::object stream) {
    extract_stream(stream);
    return nullptr;
}

context_t context_create(char *tensor_base, int, int64_t chunk_stride, int64_t page_bytes,
                         stream_t work_stream) {
    if (work_stream) {
        throw std::invalid_argument("CPU transfers do not accept accelerator streams");
    }
    return new XferContext{tensor_base, chunk_stride, page_bytes};
}

void context_destroy(context_t ctx) { delete static_cast<XferContext *>(ctx); }

unsigned long long context_stream_id(context_t) { return 0; }

bool context_same_stream(context_t) { return true; }

void context_record_event(context_t, event_t) {}

void context_work_wait_event(context_t, event_t) {}

void context_cur_wait_event(context_t, event_t) {}

void context_work_wait_cur(context_t) {}

void context_sync_cur(context_t) {}

void copy_chunk(context_t ctx, char *cpu_base, int64_t chunk_index, bool h2d) {
    const auto *context = static_cast<const XferContext *>(ctx);
    char *tensor_base = context->tensor_base + chunk_index * context->chunk_stride;
    // The chunk is already in place when the codec was given a view of the tensor.
    if (tensor_base == cpu_base)
        return;
    if (h2d) {
        std::memcpy(tensor_base, cpu_base, context->page_bytes);
    } else {
        std::memcpy(cpu_base, tensor_base, context->page_bytes);
    }
}

void copy_chunks_batch(context_t ctx, const std::vector<int64_t> &chunk_indices,
                       const std::vector<char *> &cpu_ptrs, bool h2d) {
    if (chunk_indices.size() != cpu_ptrs.size()) {
        throw std::invalid_argument("Chunk index and staging buffer counts must match");
    }
    for (size_t chunk = 0; chunk < chunk_indices.size(); chunk++)
        copy_chunk(ctx, cpu_ptrs[chunk], chunk_indices[chunk], h2d);
}

} // namespace kv_xfer
