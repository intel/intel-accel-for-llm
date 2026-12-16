// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "context.h"
#include "kv_pool.h"
#include "kv_zip.h"

using namespace profiler;
using namespace kv_zip;

namespace {

static inline uint64_t metrics_sum_sizes(const std::vector<size_t> &sizes) {
    uint64_t total = 0;
    for (size_t s : sizes)
        total += s;
    return total;
}

struct UnzipFromMemWork : std::enable_shared_from_this<UnzipFromMemWork> {
    Context *ctx;
    kv_pool::Mem *mem;
    std::string label;
    std::string tensor_key;
    std::shared_ptr<const std::vector<std::string>> chunk_ids;
    std::shared_ptr<const std::vector<int64_t>> chunk_indices; // blocks of ctx->pool()
    std::vector<int64_t> cpu_block_indices; // blocks of ctx->cpu_pool()
    std::shared_ptr<std::promise<void>> promise;

    void execute(int retry_count) {
        const auto &chunk_ids = *this->chunk_ids;
        const auto &chunk_indices = *this->chunk_indices;
        PROFILE_SCOPE_FMT("unzip_from_mem_work(%s,retry=%d,l=<%zu,l0=%s:%s:%s>,i=<%zu,i0=%ld>)",
                          ctx->name().c_str(), retry_count, chunk_ids.size(), label.c_str(),
                          chunk_ids[0].c_str(), tensor_key.c_str(), chunk_indices.size(),
                          chunk_indices[0]);

        const size_t n = chunk_ids.size();

        mem->acquire_deletion_guard();

        std::vector<const char *> data_ptrs(n);
        {
            PROFILE_SCOPE("cache_get");
            auto results = mem->get(label, tensor_key, chunk_ids, true);

            for (size_t i = 0; i < n; i++) {
                const auto &[ptr, size] = results[i];
                (void)size;
                if (!ptr) {
                    mem->release_deletion_guard();

                    // Retry 0 re-queues immediately behind any already-enqueued zip_to_mem task;
                    // subsequent bounded retries sleep off-queue so an in-flight async D2H->PUT
                    // from a sibling TP rank can arrive and run on omp_queue without stalling it.
                    if (retry_count < 2000) {
                        if (retry_count == 0) {
                            std::cout << "[KVClip] cache miss on unzip (will retry): "
                                      << kv_pool::make_chunk_label(label, tensor_key, chunk_ids[i])
                                      << "\n";
                        }
                        auto self = shared_from_this();
                        auto resubmit = [self, next_retry = retry_count + 1]() {
                            omp_queue().submit(
                                [self, next_retry]() {
                                    try {
                                        self->execute(next_retry);
                                    } catch (...) {
                                        IAXL_CHECK(false, "unzip_from_mem retry: unexpected "
                                                          "asynchronous exception");
                                    }
                                },
                                TaskQueue::PRIORITY_LOW);
                        };
                        if (retry_count == 0) {
                            resubmit();
                        } else {
                            std::thread([resubmit = std::move(resubmit)]() {
                                std::this_thread::sleep_for(std::chrono::microseconds(500));
                                resubmit();
                            }).detach();
                        }
                        return;
                    }

                    IAXL_CHECK(false, "unzip_from_mem: cache key missing after retry");
                }
                data_ptrs[i] = ptr;
            }
        }

        {
            PROFILE_SCOPE("decompress");
            METRICS_TIMER_START(metrics_decompress);
            const kv_pool::KVPool &cpu_pool = ctx->cpu_pool();
            kv_zip_decompress_batch(data_ptrs, cpu_pool, cpu_block_indices);
            METRICS_ADD_DECOMPRESS(metrics_decompress, n * cpu_pool.page_bytes);
        }

        mem->release_deletion_guard();

        ctx->xfer_chunks_batch(chunk_indices, cpu_block_indices);
        ctx->xfer_finish();

        promise->set_value();
    }
};

} // namespace

void Context::zip_to_mem(kv_pool::Mem &mem, const std::string &label, const std::string &tensor_key,
                         const std::vector<std::string> &chunk_labels,
                         const std::vector<int64_t> &cpu_block_indices, bool compress) {
    PROFILE_SCOPE_FMT("zip_to_mem(%s,l=<%zu,l0=%s>)", name().c_str(), chunk_labels.size(),
                      chunk_labels[0].c_str());

    const size_t n = cpu_block_indices.size();
    IAXL_CHECK(chunk_labels.size() == n, "zip_to_mem: chunk_labels and cpu_block_indices differ");
    cpu_pool_.check_indices(cpu_block_indices);

    auto *cache_ptr = &mem;
    auto *self = this;

    zip_future_ = omp_queue().submit(
        [=, chunk_labels = kv_pool::make_chunk_labels(label, tensor_key, chunk_labels),
         cpu_block_indices = cpu_block_indices]() {
            PROFILE_SCOPE_FMT("zip_to_mem_work(%s,l=<%zu,l0=%s>)", self->name().c_str(),
                              chunk_labels.size(), chunk_labels[0].c_str());

            self->xfer_wait();

            try {
                std::vector<char *> compressed_bufs(n);
                std::vector<size_t> compressed_sizes(n);
                std::vector<size_t> unzip_sizes(n);

                {
                    PROFILE_SCOPE("compress");
                    METRICS_TIMER_START(metrics_compress);
                    kv_zip_compress_batch(self->cpu_pool(), cpu_block_indices, compressed_bufs,
                                          compressed_sizes, unzip_sizes, compress);
                    METRICS_ADD_COMPRESS(metrics_compress, metrics_sum_sizes(unzip_sizes));
                }

                cache_ptr->put(chunk_labels, std::move(compressed_bufs), compressed_sizes,
                               unzip_sizes);
            } catch (...) {
                IAXL_CHECK(false, "zip_to_mem: unexpected asynchronous exception");
            }
        },
        TaskQueue::PRIORITY_LOW);
}

void Context::unzip_from_mem(kv_pool::Mem &mem, const std::string &label,
                             const std::string &tensor_key,
                             std::shared_ptr<const std::vector<std::string>> chunk_labels,
                             std::shared_ptr<const std::vector<int64_t>> chunk_indices,
                             const std::vector<int64_t> &cpu_block_indices, int priority,
                             uint64_t bundle_id, int64_t sort_key) {
    PROFILE_SCOPE_FMT("unzip_from_mem %s/%s", label.c_str(), tensor_key.c_str());
    IAXL_CHECK(chunk_labels->size() == chunk_indices->size() &&
                   chunk_indices->size() == cpu_block_indices.size(),
               "unzip_from_mem: chunk_labels, chunk_indices and cpu_block_indices differ");
    pool_->check_indices(*chunk_indices);
    cpu_pool_.check_indices(cpu_block_indices);

    reset_async_state();

    auto promise = std::make_shared<std::promise<void>>();
    unzip_future_ = promise->get_future();

    auto work = std::make_shared<UnzipFromMemWork>();
    work->ctx = this;
    work->mem = &mem;
    work->label = label;
    work->tensor_key = tensor_key;
    work->chunk_ids = std::move(chunk_labels);
    work->chunk_indices = std::move(chunk_indices);
    work->cpu_block_indices = cpu_block_indices;
    work->promise = promise;

    omp_queue().submit(
        [work]() {
            try {
                work->execute(0);
            } catch (...) {
                IAXL_CHECK(false, "unzip_from_mem: unexpected asynchronous exception");
            }
        },
        priority, bundle_id, sort_key);
}

void Context::zip_wait() {
    IAXL_CHECK(zip_future_.valid(), "zip_wait: zip_to_mem must be called first");
    PROFILE_SCOPE_FMT("zip_wait(%s)", name().c_str());
    zip_future_.get();
    zip_future_ = std::future<void>();
}

bool Context::zip_is_complete() {
    if (zip_future_.valid() &&
        zip_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return false;
    return true;
}

void Context::unzip_wait() {
    IAXL_CHECK(unzip_future_.valid(), "unzip_wait: unzip_from_mem must be called first");
    PROFILE_SCOPE_FMT("unzip_wait(%s)", name().c_str());
    unzip_future_.get();
    unzip_future_ = std::future<void>();
}

bool Context::unzip_is_complete() {
    if (unzip_future_.valid() &&
        unzip_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        if (envs.IAXL_DEBUG_LOG)
            fprintf(stderr, "[unzip_is_complete] %s: future not ready\n", name().c_str());
        return false;
    }
    return true;
}
