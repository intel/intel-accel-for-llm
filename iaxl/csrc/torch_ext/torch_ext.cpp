// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "context.h"
#include "env.h"
#include "kv_pool.h"
#include "kv_quant/codec.h"
#include "kv_xfer_rdma.h"
#include "kv_zip.h"

using namespace profiler;

namespace py = pybind11;

// predictor.cpp: the C side of kvinf's top-k predictor (internal/kvinf/kvinf/topk)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
predictor_segstore_select(const torch::Tensor &scores, const torch::Tensor &resident, const torch::Tensor &inflight,
                          const torch::Tensor &table, int64_t spb, int64_t first_seg, double floor, double hysteresis);
torch::Tensor predictor_segstore_apply(torch::Tensor resident, torch::Tensor inflight, torch::Tensor rows, torch::Tensor segs,
                                       torch::Tensor blocks, torch::Tensor count, int64_t invalid_base, int64_t max_segs);

// Block indices given as a tensor skip the per-element Python conversion of a list.
static std::vector<int64_t> index_vector(const torch::Tensor &indices) {
    if (!indices.is_cpu() || indices.dim() != 1 || indices.scalar_type() != torch::kInt64 ||
        !indices.is_contiguous())
        throw std::invalid_argument("block indices must be a contiguous 1-D int64 CPU tensor");
    const int64_t *data = indices.data_ptr<int64_t>();
    return {data, data + indices.numel()};
}

// kv_quant: `pages` as (n, bytes) uint8 CPU rows, checked against the codec's size.
static uint8_t *page_rows(const torch::Tensor &pages, size_t bytes, const char *what) {
    if (!pages.is_cpu() || pages.dim() != 2 || pages.scalar_type() != torch::kUInt8 ||
        !pages.is_contiguous() || static_cast<size_t>(pages.size(1)) != bytes)
        throw std::invalid_argument(std::string("kv_quant: ") + what +
                                    " must be a contiguous (n, " + std::to_string(bytes) +
                                    ") uint8 CPU tensor");
    return pages.data_ptr<uint8_t>();
}

static std::vector<int64_t> iota(int64_t n) {
    std::vector<int64_t> ids(n);
    for (int64_t i = 0; i < n; i++)
        ids[i] = i;
    return ids;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if defined(CUDA_SUPPORT) && defined(DSA_SUPPORT)
    // Before any KV pool is registered, so the DSA hooks see every GPU KV pool.
    kv_xfer::dsa_install_pool_hooks();
#endif

    m.attr("device_type") = IAXL_DEVICE;

    py::enum_<GpuTransferDirection>(m, "GpuTransferDirection")
        .value("H2D", GpuTransferDirection::H2D)
        .value("D2H", GpuTransferDirection::D2H);

    // ---- KVPool registry: every tensor the data path touches is registered once by name ----
    py::class_<kv_pool::KVPool>(m, "KVPool", "A registered memory region cut into blocks")
        .def_readonly("name", &kv_pool::KVPool::name)
        .def_readonly("base", &kv_pool::KVPool::base)
        .def_readonly("shape", &kv_pool::KVPool::shape)
        .def_readonly("elem_size", &kv_pool::KVPool::elem_size)
        .def_readonly("num_blocks", &kv_pool::KVPool::num_blocks)
        .def_readonly("page_bytes", &kv_pool::KVPool::page_bytes)
        .def_readonly("total_bytes", &kv_pool::KVPool::total_bytes)
        .def_property_readonly("dtype",
                               [](const kv_pool::KVPool &p) { return static_cast<at::ScalarType>(p.dtype); })
        .def("block_ptr",
             [](const kv_pool::KVPool &p, int64_t idx) {
                 return reinterpret_cast<uintptr_t>(p.block_ptr(idx));
             },
             py::arg("idx"))
        .def("block_index",
             [](const kv_pool::KVPool &p, uintptr_t ptr) {
                 return p.block_index(reinterpret_cast<const void *>(ptr));
             },
             py::arg("ptr"));

    m.def("register_kv_pool_cpu", &kv_pool::register_kv_pool_cpu, py::arg("name"), py::arg("tensor"),
          py::return_value_policy::reference);
    // The configured slot size, not a compile-time constant: it follows
    // IAXL_STAGING_SLOT_SIZE_KB like the pool itself does.
    m.attr("STAGING_SLOT_BYTES") = static_cast<int64_t>(envs.IAXL_STAGING_SLOT_SIZE_KB) * 1024;
    py::class_<kv_pool::StagingAlloc>(m, "StagingAlloc", "Staging slots of one allocation")
        .def_readonly("indices", &kv_pool::StagingAlloc::indices)
        .def_readonly("slots_per_page", &kv_pool::StagingAlloc::slots_per_page);
    py::class_<kv_pool::StagingPool> staging(m, "StagingPool",
                                             "Pinned staging slots shared by every page size");
    staging.attr("NAME") = kv_pool::StagingPool::NAME;
    staging.def(py::init<size_t, bool>(), py::arg("bytes"), py::arg("pin_memory") = true)
        .def("allocate", &kv_pool::StagingPool::allocate, py::arg("pages"), py::arg("page_bytes"))
        .def("release", &kv_pool::StagingPool::release, py::arg("allocation"))
        .def("close", &kv_pool::StagingPool::close)
        .def_property_readonly("num_slots", &kv_pool::StagingPool::num_slots)
        .def_property_readonly("slot_bytes", &kv_pool::StagingPool::slot_bytes)
        .def("available_count", &kv_pool::StagingPool::available)
        .def("total_bytes", &kv_pool::StagingPool::total_bytes)
        .def("status", &kv_pool::StagingPool::status);
    m.def("register_kv_pool_gpu", &kv_pool::register_kv_pool_gpu, py::arg("name"),
          py::arg("tensor"), py::return_value_policy::reference);
    m.def(
        "register_kv_pool_remote",
        [](std::string name, const std::string &peer, uintptr_t base, const std::vector<int64_t> &shape,
           int64_t elem_size, at::ScalarType dtype, int dev_id,
           int64_t chunk_stride) -> const kv_pool::KVPool & {
            return kv_pool::register_kv_pool_remote(std::move(name), peer, base, shape, elem_size,
                                                    static_cast<int32_t>(dtype), dev_id,
                                                    chunk_stride);
        },
        py::arg("name"), py::arg("peer"), py::arg("base"), py::arg("shape"), py::arg("elem_size"),
        py::arg("dtype"), py::arg("dev_id"), py::arg("chunk_stride") = 0,
        py::return_value_policy::reference);
    m.def("unregister_kv_pool", &kv_pool::unregister_kv_pool, py::arg("name"));
    m.def("get_kv_pool", &kv_pool::get_kv_pool, py::arg("name"), py::return_value_policy::reference);
    m.def("find_kv_pool", &kv_pool::find_kv_pool, py::arg("name"), py::return_value_policy::reference);
    m.def(
        "block_tensor",
        [](const torch::Tensor &t, const std::string &name, int64_t idx) {
            return kv_pool::block_tensor(t, kv_pool::get_kv_pool(name), idx);
        },
        "Block idx of pool `name` as a view of `tensor` (the one it was registered with)",
        py::arg("tensor"), py::arg("name"), py::arg("idx"));
    m.def(
        "block_index_of",
        [](const std::string &name, const torch::Tensor &block) {
            return kv_pool::block_index_of(kv_pool::get_kv_pool(name), block);
        },
        py::arg("name"), py::arg("block"));

    py::class_<XferMark, std::shared_ptr<XferMark>>(m, "XferMark")
        .def("done", &XferMark::done,
             "Non-blocking: have the transfers before the mark completed on every engine?",
             py::call_guard<py::gil_scoped_release>())
        .def(
            "stream_wait",
            [](XferMark &mark, py::object stream) {
                kv_xfer::stream_t s = kv_xfer::extract_stream(stream);
                py::gil_scoped_release release;
                mark.stream_wait(s);
            },
            "The work submitted to `stream` from now on starts once the transfers before the\n"
            "mark are done; the host waits for the transfer thread to record the mark (and, with\n"
            "DSA, for the copies)",
            py::arg("stream"))
        .def("wait", &XferMark::wait, "Block until the transfers before the mark are done",
             py::call_guard<py::gil_scoped_release>());

    py::class_<Context>(m, "Context")
        .def_static(
            "create",
            [](const std::string &pool_name, const std::string &cpu_pool, GpuTransferDirection direction,
               const std::string &name, py::object work_stream) -> Context {
                kv_xfer::stream_t gpu_work_stream = nullptr;
                if (!work_stream.is_none()) {
                    gpu_work_stream = kv_xfer::extract_stream(work_stream);
                }
                return Context::create(pool_name, cpu_pool, direction, name, gpu_work_stream);
            },
            "Create a transfer context between two registered pools.\n"
            "pool_name: GPU / remote / CPU-in-place KV pool (= tensor_key); cpu_pool: the CPU pool\n"
            "its blocks are staged in.\n"
            "work_stream: GPU stream for memcpy (put_stream or get_stream). None = use current "
            "stream.",
            py::arg("pool_name"), py::arg("cpu_pool"),
            py::arg("direction") = GpuTransferDirection::H2D, py::arg("name") = "gpu_xfer",
            py::arg("work_stream") = py::none())
        .def("xfer_wait_cur_stream", &Context::xfer_wait_cur_stream,
             "Make work_stream wait for cur_stream's pending work (GPU-side, async).\n"
             "sync_cur_stream: if True, additionally CPU-blocking wait until cur_stream's\n"
             "  pending work completes (default False).",
             py::arg("sync_cur_stream") = false, py::call_guard<py::gil_scoped_release>())
        .def("xfer_wait_stream",
             static_cast<bool (Context::*)(py::object)>(&Context::xfer_wait_stream),
             "Wait for stream to complete current work before starting transfers.\n"
             "CUDA: async (returns True), XPU: sync blocking (returns False)",
             py::arg("cur_stream"))
        .def("xfer_after", &Context::xfer_after,
             "The transfers submitted to this context from now on start once the transfers\n"
             "submitted to `other` so far are complete, whichever engines run them (async)",
             py::arg("other"), py::call_guard<py::gil_scoped_release>())
        .def("xfer_mark", &Context::xfer_mark,
             "A mark behind the transfers submitted to this context's queue so far (XferMark:\n"
             "done / stream_wait / wait); the host does not wait",
             py::call_guard<py::gil_scoped_release>())
        .def("stream_wait_xfer", &Context::stream_wait_xfer,
             "The work submitted to `stream` from now on starts once the transfers submitted so\n"
             "far (xfer_finish called) are complete, whichever engine runs them; the host only\n"
             "waits for the transfer thread to have issued them",
             py::arg("stream"))
        .def(
            "xfer_chunks_batch",
            [](Context &ctx, const torch::Tensor &chunk_indices,
               const torch::Tensor &cpu_block_indices) {
                const auto chunks = index_vector(chunk_indices);
                const auto cpu_blocks = index_vector(cpu_block_indices);
                py::gil_scoped_release release;
                ctx.xfer_chunks_batch(chunks, cpu_blocks);
            },
            "Transfer pool[chunk_indices[i]] <-> cpu_pool[cpu_block_indices[i]] (async), the\n"
            "indices given as 1-D int64 CPU tensors",
            py::arg("chunk_indices"), py::arg("cpu_block_indices"))
        .def("xfer_chunks_batch", &Context::xfer_chunks_batch,
             "Transfer pool[chunk_indices[i]] <-> cpu_pool[cpu_block_indices[i]] (async)",
             py::arg("chunk_indices"), py::arg("cpu_block_indices"),
             py::call_guard<py::gil_scoped_release>())
        .def("xfer_finish", &Context::xfer_finish, "Record GPU event after all transfers (async)",
             py::call_guard<py::gil_scoped_release>())
        .def("xfer_wait", &Context::xfer_wait, "Wait for raw transfers to complete",
             py::call_guard<py::gil_scoped_release>())
        .def("xfer_is_complete", &Context::xfer_is_complete,
             "Check if raw transfers complete (non-blocking)",
             py::call_guard<py::gil_scoped_release>())
        .def("zip_to_mem", &Context::zip_to_mem,
             "Compress CPU pool blocks and store in cache (async via omp_queue).\n"
             "Call zip_wait() to block until done.",
             py::arg("cache"), py::arg("label"), py::arg("tensor_key"), py::arg("chunk_labels"),
             py::arg("cpu_block_indices"), py::arg("compress") = true,
             py::call_guard<py::gil_scoped_release>())
        .def("unzip_from_mem", &Context::unzip_from_mem,
             "Retrieve from cache, decompress into CPU pool blocks, and H2D transfer (async).\n"
             "priority: OMP-Main level 0..3 (0 = most urgent); bundle_id: for\n"
             "task_queue_set_bundles_priority(), sort_key: for task_queue_sort_priority_level()\n"
             "(0 / -1 = none).\n"
             "Call unzip_wait() + xfer_wait() to block until done.",
             py::arg("cache"), py::arg("label"), py::arg("tensor_key"), py::arg("chunk_labels"),
             py::arg("chunk_indices"), py::arg("cpu_block_indices"),
             py::arg("priority") = static_cast<int>(TaskQueue::PRIORITY_HIGH),
             py::arg("bundle_id") = 0, py::arg("sort_key") = -1,
             py::call_guard<py::gil_scoped_release>())
        .def("zip_wait", &Context::zip_wait, "Wait for zip_to_mem to complete",
             py::call_guard<py::gil_scoped_release>())
        .def("zip_is_complete", &Context::zip_is_complete,
             "Check if zip_to_mem complete (non-blocking)",
             py::call_guard<py::gil_scoped_release>())
        .def("unzip_wait", &Context::unzip_wait, "Wait for unzip OMP work to complete",
             py::call_guard<py::gil_scoped_release>())
        .def("unzip_is_complete", &Context::unzip_is_complete,
             "Check if unzip OMP work complete (non-blocking)",
             py::call_guard<py::gil_scoped_release>())
        .def("quant_open", &Context::quant_open,
             "Encode this (D2H) context's CPU blocks with `codec` into the CPU pool `quant_pool`\n"
             "(same block count, block size = the codec's quant_bytes); head_dim / elem_size\n"
             "describe the bf16 vectors a block holds",
             py::arg("quant_pool"), py::arg("codec"), py::arg("head_dim"), py::arg("elem_size"))
        .def(
            "quant_chunks",
            [](Context &ctx, const torch::Tensor &ids, uintptr_t event) {
                const auto blocks = index_vector(ids);
                py::gil_scoped_release release;
                ctx.quant_chunks(blocks, event);
            },
            "Encode CPU blocks `ids` (1-D int64 CPU tensor) once the transfers submitted so far\n"
            "are done and CUDA event `event` (torch.cuda.Event.cuda_event, 0 for none, already\n"
            "recorded) has fired (async, on IAXL's quant thread)",
            py::arg("ids"), py::arg("event") = 0)
        .def("xfer_after_quant", &Context::xfer_after_quant,
             "The transfers submitted to this context from now on start once the encodes\n"
             "submitted to `save` so far are done (async)",
             py::arg("save"), py::call_guard<py::gil_scoped_release>())
        .def("quant_pending", &Context::quant_pending, "Encode tasks submitted and not yet done")
        .def("quant_wait", &Context::quant_wait, "Wait for the encodes submitted so far",
             py::call_guard<py::gil_scoped_release>());

    // ---- kv_quant: the page codecs on CPU tensors (tests, oracles, CPU-only consumers) ----
    m.def(
        "kv_quant_bytes",
        [](const std::string &codec, int64_t page_bytes, int head_dim, int elem_size) {
            return iaxl::kv_quant::codec_by_name(codec, page_bytes, head_dim, elem_size)->quant_bytes();
        },
        "Bytes of a quantized page of `codec` for pages of page_bytes holding head_dim vectors\n"
        "of elem_size bytes (2: bf16, 1: fp8 e4m3); raises ValueError for an unknown codec or an\n"
        "unsupported geometry",
        py::arg("codec"), py::arg("page_bytes"), py::arg("head_dim"), py::arg("elem_size"));
    m.def(
        "kv_quant_encode",
        [](const std::string &codec, const torch::Tensor &pages, torch::Tensor out, int head_dim, int elem_size) {
            auto c = iaxl::kv_quant::codec_by_name(codec, pages.size(1), head_dim, elem_size);
            const uint8_t *src = page_rows(pages, c->page_bytes(), "pages");
            uint8_t *dst = page_rows(out, c->quant_bytes(), "out");
            const auto ids = iota(pages.size(0));
            py::gil_scoped_release release;
            c->encode(src, c->page_bytes(), dst, c->quant_bytes(), ids.data(), ids.size());
        },
        "Encode (n, page_bytes) uint8 CPU rows of bf16 / fp8 vectors into out (n, quant_bytes)",
        py::arg("codec"), py::arg("pages"), py::arg("out"), py::arg("head_dim"), py::arg("elem_size") = 2);
    m.def(
        "kv_quant_decode",
        [](const std::string &codec, const torch::Tensor &quant, torch::Tensor out, int head_dim, int elem_size) {
            auto c = iaxl::kv_quant::codec_by_name(codec, out.size(1), head_dim, elem_size);
            const uint8_t *src = page_rows(quant, c->quant_bytes(), "quant");
            uint8_t *dst = page_rows(out, c->page_bytes(), "out");
            const auto ids = iota(quant.size(0));
            py::gil_scoped_release release;
            c->decode(src, c->quant_bytes(), dst, c->page_bytes(), ids.data(), ids.size());
        },
        "Decode (n, quant_bytes) uint8 CPU rows into out (n, page_bytes): the CPU twin of the\n"
        "GPU decoder (same math, <= 1 ulp of the element type apart)",
        py::arg("codec"), py::arg("quant"), py::arg("out"), py::arg("head_dim"), py::arg("elem_size") = 2);
    m.def(
        "kv_quant_tqmse_params",
        [](int head_dim, int bits) {
            auto centroids = iaxl::kv_quant::tqmse_centroids(head_dim, bits);
            auto rotation = iaxl::kv_quant::tqmse_rotation(head_dim);
            return std::make_pair(
                torch::tensor(centroids, torch::kFloat),
                torch::from_blob(rotation.data(), {head_dim, head_dim}, torch::kBFloat16).clone());
        },
        "(centroids fp32 [2^bits], rotation P bf16 [head_dim, head_dim]) of tqmse<bits>",
        py::arg("head_dim"), py::arg("bits"));

    // ---- kvinf's top-k predictor (predictor.cpp): the SegStore selection for its ranking thread, the apply for the step ----
    m.def(
        "predictor_segstore_select", &predictor_segstore_select,
        "For every layer of one request: the SegStore rows to refill and the candidate segs that take\n"
        "them. scores (P, n) float32 of the candidate segs (rows contiguous, any row stride), resident\n"
        "(P, M) int64 the request-relative seg each row holds (-1 none), inflight (P, M) bool the rows\n"
        "being written, table the blocks of the candidates' positions (spb segs a block), first_seg\n"
        "the seg of column 0. Returns (rows, segs, blocks (P, M) int64, count (P,)): the first count[p]\n"
        "triples of layer p. Releases the GIL.",
        py::arg("scores"), py::arg("resident"), py::arg("inflight"), py::arg("table"), py::arg("spb"), py::arg("first_seg"),
        py::arg("floor"), py::arg("hysteresis"));
    m.def(
        "predictor_segstore_apply", &predictor_segstore_apply,
        "A predictor_segstore_select choice into the live tables, in place: triples whose row went into\n"
        "flight since are dropped (compacted, count updated), the rows take their segs and go into\n"
        "flight. Returns the flat store_row indices (invalid_base + layer * max_segs + seg) of the segs\n"
        "the rows held, to unmap.",
        py::arg("resident"), py::arg("inflight"), py::arg("rows"), py::arg("segs"), py::arg("blocks"), py::arg("count"),
        py::arg("invalid_base"), py::arg("max_segs"));

    m.def(
        "compress_tensors",
        [](const std::vector<torch::Tensor> &tensors) {
            std::vector<char *> bufs;
            std::vector<size_t> sizes;
            kv_zip::kv_zip_compress_tensors(tensors, bufs, sizes);
            std::vector<torch::Tensor> blocks(bufs.size());
            for (size_t i = 0; i < bufs.size(); i++)
                blocks[i] = torch::from_blob(bufs[i], {static_cast<int64_t>(sizes[i])}, free,
                                             torch::kUInt8);
            return blocks;
        },
        "Compress each tensor (contiguous CPU, all of one dtype and byte size) into a uint8\n"
        "tensor holding its block. Tensors split into segments (IAXL_ZIP_SEGMENT_SIZE_KB) are\n"
        "used as staging and hold garbage afterwards.",
        py::arg("tensors"), py::call_guard<py::gil_scoped_release>());
    m.def(
        "decompress_tensors",
        [](const std::vector<torch::Tensor> &blocks, const std::vector<torch::Tensor> &tensors) {
            std::vector<const char *> bufs(blocks.size());
            for (size_t i = 0; i < blocks.size(); i++) {
                IAXL_CHECK(blocks[i].is_cpu() && blocks[i].is_contiguous(),
                           "decompress_tensors: blocks must be contiguous CPU tensors");
                bufs[i] = static_cast<const char *>(blocks[i].data_ptr());
            }
            kv_zip::kv_zip_decompress_tensors(bufs, tensors);
        },
        "Decompress blocks[i] (from compress_tensors) into tensors[i] in place", py::arg("blocks"),
        py::arg("tensors"), py::call_guard<py::gil_scoped_release>());

    py::class_<kv_pool::Storage>(m, "Storage", "Persistent storage handler")
        .def(py::init<const std::string &>(), "Create storage handler with a persist directory.",
             py::arg("persist_dir"))
        .def(
            "save",
            [](kv_pool::Storage &self, const std::string &full_label, py::bytes data) {
                char *buffer;
                Py_ssize_t length;
                if (PyBytes_AsStringAndSize(data.ptr(), &buffer, &length) == -1) {
                    throw py::error_already_set();
                }
                py::gil_scoped_release release;
                return self.save(full_label, buffer, length);
            },
            "Save a data buffer to disk for the given label.", py::arg("full_label"),
            py::arg("data"))
        .def(
            "load",
            [](kv_pool::Storage &self, const std::string &full_label) {
                auto [buffer, size] = self.load(full_label);
                if (buffer) {
                    py::bytes data(buffer, size);
                    free(buffer);
                    return data;
                } else {
                    return py::bytes();
                }
            },
            "load data from disk for the given label and return the allocated buffer.",
            py::arg("full_label"));

    py::class_<kv_pool::Mem>(m, "Mem",
                             "High-performance cache with GIL-free operations.\n\n"
                             "Designed for millions of entries with O(1) lookup/insert.\n"
                             "Data is stored as raw C pointers, no Python objects involved.\n"
                             "All operations release GIL for maximum concurrency.")
        .def(py::init<size_t, kv_pool::Storage *, kv_pool::Record *>(),
             "Create cache with capacity in bytes (0 = unlimited) and optional storage handler and "
             "record handler",
             py::arg("capacity_bytes") = 0, py::arg("storage") = nullptr,
             py::arg("record") = nullptr)

        .def(
            "put",
            [](kv_pool::Mem &self, const std::vector<std::string> &keys,
               const std::vector<py::bytes> &data_list) {
                PROFILE_SCOPE("put_pyapi");
                IAXL_CHECK(keys.size() == data_list.size(),
                           "Mem.put: keys and data must have the same length");

                try {

                    std::vector<char *> data_ptrs;
                    std::vector<size_t> sizes;
                    data_ptrs.reserve(keys.size());
                    sizes.reserve(keys.size());

                    for (const auto &data : data_list) {
                        char *ptr = nullptr;
                        Py_ssize_t size = 0;
                        IAXL_CHECK(PyBytes_AsStringAndSize(data.ptr(), &ptr, &size) == 0,
                                   "Mem.put: failed to read Python bytes");
                        IAXL_CHECK(size > 0, "Mem.put: data must not be empty");

                        char *copy = (char *)malloc(size);
                        IAXL_CHECK(copy != nullptr, "Mem.put: data allocation failed");
                        memcpy(copy, ptr, size);

                        data_ptrs.push_back(copy);
                        sizes.push_back(size);
                    }

                    {
                        py::gil_scoped_release release;
                        self.put(keys, std::move(data_ptrs), sizes);
                    }
                } catch (...) {
                    IAXL_CHECK(false, "Mem.put: unexpected exception");
                }
            },
            "Put batch of key-value pairs (copies py::bytes to C memory)", py::arg("keys"),
            py::arg("data_list"))

        .def(
            "get",
            [](kv_pool::Mem &self, const std::vector<std::string> &keys) {
                PROFILE_SCOPE("get_pyapi");
                py::list py_results;

                {
                    py::gil_scoped_release release;
                    self.lock();
                }

                try {

                    auto results = self.get_unlocked(keys);
                    for (size_t i = 0; i < keys.size(); i++) {
                        const auto &[ptr, size] = results[i];
                        if (ptr) {
                            py_results.append(py::bytes(ptr, size));
                        } else {

                            throw std::runtime_error("Cache key not found: " + keys[i]);
                        }
                    }
                } catch (...) {
                    self.unlock();
                    throw;
                }

                {
                    py::gil_scoped_release release;
                    self.unlock();
                }

                return py_results;
            },
            "Get batch of values, returns list of bytes. Throws if any key not found.",
            py::arg("keys"))

        .def(
            "has",
            [](kv_pool::Mem &self, const std::vector<std::string> &keys) {
                std::vector<bool> results;
                {
                    py::gil_scoped_release release;
                    results = self.has(keys);
                }
                return results;
            },
            "Check existence of keys", py::arg("keys"))

        .def(
            "remove",
            [](kv_pool::Mem &self, const std::string &key) {
                size_t freed;
                {
                    py::gil_scoped_release release;
                    freed = self.remove(key);
                }
                return freed;
            },
            "Remove single key, returns bytes freed", py::arg("key"))

        .def(
            "evict_to_size",
            [](kv_pool::Mem &self, size_t target_bytes) {
                size_t evicted;
                {
                    py::gil_scoped_release release;
                    evicted = self.evict_to_size(target_bytes);
                }
                return evicted;
            },
            "Evict oldest entries until cache size <= target_bytes (respects evict_enabled)",
            py::arg("target_bytes"))

        .def(
            "force_evict_to_size",
            [](kv_pool::Mem &self, size_t target_bytes) {
                size_t evicted;
                {
                    py::gil_scoped_release release;
                    evicted = self.force_evict_to_size(target_bytes);
                }
                return evicted;
            },
            "Force evict oldest entries (ignores evict_enabled flag)", py::arg("target_bytes"))

        .def(
            "persist_groups",
            [](kv_pool::Mem &self, size_t max_groups) {
                py::gil_scoped_release release;
                return self.persist_groups(max_groups);
            },
            "Persist oldest unpersisted groups, returns list of (group_key, bytes_written)",
            py::arg("max_groups"))

        .def(
            "evict_groups",
            [](kv_pool::Mem &self, size_t max_groups) {
                py::gil_scoped_release release;
                return self.evict_groups(max_groups);
            },
            "Evict oldest LRU groups, returns list of (group_key, bytes_freed) for evicted groups",
            py::arg("max_groups"))

        .def(
            "evict_labels",
            [](kv_pool::Mem &self, const std::vector<std::string> &group_keys) {
                py::gil_scoped_release release;
                self.evict_labels(group_keys);
            },
            "Unlink the given groups and free them in the background", py::arg("group_keys"))

        .def(
            "set_evict_enabled",
            [](kv_pool::Mem &self, bool enabled) { self.set_evict_enabled(enabled); },
            "Enable/disable eviction (for safe pointer access periods)", py::arg("enabled"))
        .def("is_evict_enabled", &kv_pool::Mem::is_evict_enabled, "Check if eviction is enabled")

        .def(
            "lock",
            [](kv_pool::Mem &self) {
                py::gil_scoped_release release;
                self.lock();
            },
            "Acquire cache lock (for thread-safe pointer access)")
        .def(
            "unlock",
            [](kv_pool::Mem &self) {
                py::gil_scoped_release release;
                self.unlock();
            },
            "Release cache lock")

        .def(
            "acquire_deletion_guard",
            [](kv_pool::Mem &self) {
                py::gil_scoped_release release;
                self.acquire_deletion_guard();
            },
            "Acquire deletion guard (blocks eviction/removal, allows concurrent reads)")
        .def(
            "release_deletion_guard",
            [](kv_pool::Mem &self) {
                py::gil_scoped_release release;
                self.release_deletion_guard();
            },
            "Release deletion guard")
        .def("is_deletion_guarded", &kv_pool::Mem::is_deletion_guarded,
             "Check if any deletion guard is held")

        .def_property_readonly("size", &kv_pool::Mem::size, "Number of entries in cache")
        .def_property_readonly("group_count", &kv_pool::Mem::group_count,
                               "Number of groups in cache")
        .def_property_readonly("current_bytes", &kv_pool::Mem::current_bytes,
                               "Current cache size in bytes")
        .def_property_readonly("capacity_bytes", &kv_pool::Mem::capacity_bytes,
                               "Maximum cache capacity in bytes")
        .def("set_capacity_bytes", &kv_pool::Mem::set_capacity_bytes, "Set maximum cache capacity",
             py::arg("capacity"))
        .def_property_readonly("hits", &kv_pool::Mem::hits, "Total cache hits")
        .def_property_readonly("hits_in_storage", &kv_pool::Mem::hits_in_storage,
                               "Total cache hits that were loaded from storage")
        .def_property_readonly("misses", &kv_pool::Mem::misses, "Total cache misses")
        .def_property_readonly("puts", &kv_pool::Mem::puts, "Total put operations")
        .def_property_readonly("evictions", &kv_pool::Mem::evictions, "Total entries evicted")
        .def_property_readonly("total_unzip_bytes", &kv_pool::Mem::total_unzip_bytes,
                               "Total uncompressed (pre-compression) bytes accumulated")
        .def_property_readonly("total_zip_bytes", &kv_pool::Mem::total_zip_bytes,
                               "Total compressed bytes accumulated")
        .def_property_readonly("compression_ratio", &kv_pool::Mem::compression_ratio,
                               "Compression ratio (original / compressed)")
        .def_property_readonly("unpersisted_count", &kv_pool::Mem::unpersisted_count,
                               "Number of entries not yet persisted to disk")
        .def("reset_stats", &kv_pool::Mem::reset_stats, "Reset hit/miss/put/eviction counters")
        .def("clear", &kv_pool::Mem::clear, "Clear all entries")

        .def(
            "get_unpersisted",
            [](kv_pool::Mem &self, size_t max_count) {
                py::gil_scoped_release release;
                PROFILE_SCOPE("get_unpersisted_pyapi");
                self.lock();
                try {
                    auto entries = self.get_unpersisted_unlocked(max_count);

                    py::gil_scoped_acquire acquire;
                    py::list result;
                    for (const auto &[key, data, size] : entries) {
                        if (data && size > 0) {
                            result.append(py::make_tuple(key, py::bytes(data, size)));
                        }
                    }

                    self.unlock();
                    return result;
                } catch (...) {
                    self.unlock();
                    throw;
                }
            },
            "Get oldest unpersisted entries as list of (key, data) tuples", py::arg("max_count"))

        .def(
            "get_lru_oldest",
            [](kv_pool::Mem &self, size_t max_count) {
                py::gil_scoped_release release;
                PROFILE_SCOPE("get_lru_oldest_pyapi");
                self.lock();
                try {
                    auto entries = self.get_lru_oldest_unlocked(max_count);

                    py::gil_scoped_acquire acquire;
                    py::list result;
                    for (const auto &[key, data, size] : entries) {
                        if (data && size > 0) {
                            result.append(py::make_tuple(key, py::bytes(data, size)));
                        }
                    }

                    self.unlock();
                    return result;
                } catch (...) {
                    self.unlock();
                    throw;
                }
            },
            "Get oldest LRU entries as list of (key, data) tuples (for eviction)",
            py::arg("max_count"))

        .def(
            "mark_persisted",
            [](kv_pool::Mem &self, const std::vector<std::string> &keys) {
                py::gil_scoped_release release;
                self.mark_persisted(keys);
            },
            "Mark entries as persisted (remove from unpersisted list)", py::arg("keys"));

    py::class_<kv_pool::Record>(
        m, "Record",
        "Async SQLite record writer using background C++ thread.\n\n"
        "Thread-safe: submit() and sync() can be called from any thread.\n"
        "Uses TaskQueue for async execution (same pattern as GPU transfers).\n"
        "Safe for use in daemon processes where Python multiprocessing fails.\n"
        "Constructor opens database and starts worker thread immediately.")
        .def(py::init<const std::string &, bool>(),
             "Create Record with SQLite database path (opens DB and starts worker)",
             py::arg("sqlite_path"), py::arg("cleanup_unpersisted") = false)
        .def(
            "submit",
            [](kv_pool::Record &self, const std::string &label,
               const std::vector<std::string> &chunk_labels) {
                py::gil_scoped_release release;
                self.submit(label, chunk_labels);
            },
            "Submit group_keys to record (async, thread-safe)", py::arg("label"),
            py::arg("chunk_labels"))
        .def(
            "touch",
            [](kv_pool::Record &self, const std::string &label,
               const std::vector<std::string> &chunk_labels) {
                py::gil_scoped_release release;
                self.touch(label, chunk_labels);
            },
            "Set last_access of the given chunks to now (async)", py::arg("label"),
            py::arg("chunk_labels"))
        .def(
            "evict",
            [](kv_pool::Record &self, double after, double before, size_t max_count,
               size_t min_count) {
                py::gil_scoped_release release;
                return self.evict(after, before, max_count, min_count);
            },
            "Select the oldest DDR-resident groups and drop their unpersisted rows; "
            "ignores `before` for the oldest rows until min_count is reached",
            py::arg("after"), py::arg("before"), py::arg("max_count"), py::arg("min_count") = 0)
        .def(
            "remove",
            [](kv_pool::Record &self, const std::vector<std::string> &chunk_labels) {
                py::gil_scoped_release release;
                self.remove(chunk_labels);
            },
            "Remove chunk records from SQLite (async, batched)", py::arg("chunk_labels"))
        .def(
            "is_persisted",
            [](kv_pool::Record &self, const std::vector<std::string> &chunk_labels) {
                py::gil_scoped_release release;
                return self.is_persisted(chunk_labels);
            },
            "Check if chunks are persisted in SQLite (syncs pending writes first).",
            py::arg("chunk_labels"))
        .def(
            "sync",
            [](kv_pool::Record &self) {
                py::gil_scoped_release release;
                self.sync();
            },
            "Wait for all pending tasks to complete (thread-safe)")
        .def(
            "has",
            [](kv_pool::Record &self, const std::string &label,
               const std::vector<std::string> &chunk_labels) {
                py::gil_scoped_release release;
                return self.has(label, chunk_labels);
            },
            "Check if chunk groups exist in SQLite (syncs pending writes first).\n"
            "Returns one bool per chunk_label.",
            py::arg("label"), py::arg("chunk_labels"))
        .def(
            "mark_persisted",
            [](kv_pool::Record &self, const std::vector<std::string> &chunk_labels) {
                py::gil_scoped_release release;
                self.mark_persisted(chunk_labels);
            },
            "Mark chunks as persisted after successful disk save (async, batched)",
            py::arg("chunk_labels"))
        .def(
            "shutdown",
            [](kv_pool::Record &self) {
                py::gil_scoped_release release;
                self.shutdown();
            },
            "Shutdown worker thread and close database (waits for pending tasks)")
        .def_property_readonly(
            "pending_count", [](kv_pool::Record &self) { return self.pending_count(); },
            "Number of pending record requests");

    m.def(
        "metrics_set_enabled", [](bool enable) { profiler::g_metrics_enabled = enable; },
        "Enable or disable compression/decompression throughput metrics", py::arg("enable") = true);

    m.def(
        "metrics_is_enabled", []() { return profiler::g_metrics_enabled; },
        "Return whether compression/decompression metrics collection is enabled");

    m.def(
        "metrics_reset", []() { profiler::g_metrics.reset(); },
        "Reset accumulated compression/decompression metrics");

    m.def(
        "metrics_read",
        []() {
            py::dict d;
            d["enabled"] = profiler::g_metrics_enabled;
            auto put = [&d](const char *name, const auto &c) {
                d[(std::string(name) + "_bytes").c_str()] = c.bytes.load(std::memory_order_relaxed);
                d[(std::string(name) + "_ns").c_str()] = c.ns.load(std::memory_order_relaxed);
                d[(std::string(name) + "_gbps").c_str()] = c.gbps();
            };
            put("compress", profiler::g_metrics.compress);
            put("decompress", profiler::g_metrics.decompress);
            put("h2d", profiler::g_metrics.h2d);
            put("d2h", profiler::g_metrics.d2h);
            d["h2d_wait_ns"] = profiler::g_metrics.h2d.wait_ns.load(std::memory_order_relaxed);
            d["d2h_wait_ns"] = profiler::g_metrics.d2h.wait_ns.load(std::memory_order_relaxed);
            return d;
        },
        "Read accumulated compression/decompression and H2D/D2H xfer throughput metrics "
        "(GB/s is decimal; *_wait_ns is the total time blocked in xfer_wait)");

    m.def(
        "task_queue_set_bundles_priority",
        [](const std::vector<uint64_t> &bundle_ids, int priority) {
            return omp_queue().set_bundles_priority(bundle_ids, priority);
        },
        "Move waiting OMP-Main tasks of `bundle_ids` from less urgent levels to the tail of `priority`",
        py::arg("bundle_ids"), py::arg("priority"), py::call_guard<py::gil_scoped_release>());

    m.def(
        "task_queue_sort_priority_level",
        [](int priority) { omp_queue().sort_priority_level(priority); },
        "Stable-sort the waiting OMP-Main tasks of level `priority` by sort_key",
        py::arg("priority"), py::call_guard<py::gil_scoped_release>());

#ifndef CPU_SUPPORT // RDMA (remote_pool) runs on NIXL, which DEVICE=cpu builds do not link
    m.def("rdma_init", &kv_xfer::rdma_init, py::arg("name"), py::arg("listen_port"),
          py::call_guard<py::gil_scoped_release>());
    m.def("rdma_wait_peer", &kv_xfer::rdma_wait_peer, py::arg("peer"), py::arg("timeout_s") = 60.0,
          py::call_guard<py::gil_scoped_release>());
    m.def("rdma_remove_peer", &kv_xfer::rdma_remove_peer, py::arg("peer"),
          py::call_guard<py::gil_scoped_release>());
    m.def(
        "rdma_send_notif",
        [](const std::string &peer, const py::bytes &msg) {
            std::string s = msg;
            py::gil_scoped_release release;
            kv_xfer::rdma_send_notif(peer, s);
        },
        py::arg("peer"), py::arg("msg"));
    m.def("rdma_get_notifs", []() {
        std::vector<std::pair<std::string, std::string>> notifs;
        {
            py::gil_scoped_release release;
            notifs = kv_xfer::rdma_get_notifs();
        }
        py::list out;
        for (auto &[peer, msg] : notifs)
            out.append(py::make_tuple(peer, py::bytes(msg)));
        return out;
    });
#endif
}
