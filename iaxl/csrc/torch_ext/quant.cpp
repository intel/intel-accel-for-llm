// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Context::quant_*: the lossy encoding of a D2H context's CPU blocks (kv_quant/codec.h) and
// the H2D side's wait for it. The encode of blocks `ids` may only read them once the saves
// submitted so far have landed, so the task first waits, on the host, for a mark of this
// context's transfers (Context::xfer_mark()) and for the extra event the caller passes (kvinf:
// the GPU mirror's write-through launch). The tasks run on omp_queue(), whose thread owns the
// OpenMP team the codecs fan out on (parallel.h).

#include "context.h"

#include <memory>

#include "kv_quant/codec.h"

void Context::quant_open(const std::string &quant_pool, const std::string &codec, int head_dim,
                         int elem_size) {
    IAXL_CHECK(!quant_codec_, "quant_open: already open");
    quant_pool_ = &kv_pool::get_kv_pool(quant_pool);
    IAXL_CHECK(quant_pool_->device == kv_pool::PoolDevice::CPU, "quant_open: quant pool is not in CPU memory");
    IAXL_CHECK(quant_pool_->num_blocks == cpu_pool_.num_blocks, "quant_open: block counts differ");
    quant_codec_ = iaxl::kv_quant::codec_by_name(codec, cpu_pool_.page_bytes, head_dim, elem_size);
    IAXL_CHECK(static_cast<int64_t>(quant_codec_->quant_bytes()) == quant_pool_->page_bytes,
               "quant_open: the quant pool's page size is not the codec's quant_bytes");
}

void Context::quant_chunks(const std::vector<int64_t> &ids, uintptr_t event) {
    PROFILE_SCOPE_FMT("quant_chunks(%s,n=%zu)", name_.c_str(), ids.size());
    IAXL_CHECK(quant_codec_, "quant_chunks: quant_open must be called first");
    cpu_pool_.check_indices(ids);
    auto ops = ops_;
    auto *self = this;
    quant_pending_.fetch_add(1, std::memory_order_acq_rel);
    // Ahead of the compression tasks (PRIORITY_LOW): loads wait for encodes, not for zips.
    // Encodes share one level, so they stay FIFO: a block re-encoded after a new fill lands
    // after its earlier encode.
    quant_last_ = omp_queue().submit(
        [=, ids = ids, saved = xfer_mark()]() {
            PROFILE_SCOPE_FMT("encode(%s,n=%zu)", self->name_.c_str(), ids.size());
            xfer_mark_wait(saved);
            if (event)
                ops->event_synchronize(reinterpret_cast<kv_xfer::event_t>(event));
            const kv_pool::KVPool &src = self->cpu_pool_, &dst = *self->quant_pool_;
            self->quant_codec_->encode(reinterpret_cast<const uint8_t *>(src.base), src.chunk_stride,
                                       reinterpret_cast<uint8_t *>(dst.base), dst.chunk_stride,
                                       ids.data(), ids.size());
            self->quant_pending_.fetch_sub(1, std::memory_order_acq_rel);
        },
        TaskQueue::PRIORITY_HIGH);
}

void Context::xfer_after_quant(Context &save) {
    PROFILE_SCOPE_FMT("xfer_after_quant(%s<-%s)", name_.c_str(), save.name_.c_str());
    std::shared_future<void> last = save.quant_last_;
    if (!last.valid())
        return;
    queue_->submit([last]() {
        PROFILE_SCOPE("wait_quant");
        last.wait();
    });
}

void Context::quant_wait() {
    if (quant_last_.valid())
        quant_last_.wait();
}
