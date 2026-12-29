# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
import time
import torch
import logging
from typing import Dict, Optional, List, Any, Union
from dataclasses import dataclass, field

from ..utils.profiler import (
    profile_scope,
    profile_cross_scope,
    profile_func,
    start_profiling,
    stop_profiling,
)
from ..envs import envs
from ..torch_ext import Record
from ..torch_ext import Context, GpuTransferDirection, StagingAlloc
from ..torch_ext import StagingPool
from ..torch_ext import Mem, Storage
from ..torch_ext import task_queue_set_bundles_priority, task_queue_sort_priority_level
from .. import torch_ext as _iqt
from ..utils import cuda_available
from ..remote_pool.remote_tensor import RemoteTensor

logger = logging.getLogger(__name__)

debug_enabled = envs.IAXL_DEBUG
stream_sync_on_get = envs.IAXL_CACHE_STREAM_SYNC_ON_GET


def get_accelerator_device() -> str:
    if _iqt.device_type == "cpu":
        return "cpu"
    if cuda_available():
        return "cuda"
    elif torch.xpu.is_available():
        return "xpu"
    return None


@dataclass
class Task:
    ctx: Any = None
    allocation: Optional[StagingAlloc] = None  # release once done

    label: str = None
    tensor_key: str = None
    chunk_labels: List[str] = None

    def __repr__(self):
        return f"Task(label={self.label!r}, tensor_key={self.tensor_key!r}, chunk_labels={self.chunk_labels})"


class KVFlow:
    def __init__(
        self,
        persist_dir: str,
        cache_size_gb: float = 8.0,
        rank: int = 0,
        kv_caches: Optional[Dict[str, Union[torch.Tensor, RemoteTensor]]] = None,
    ):

        self.enable_compression = envs.IAXL_KV_COMPRESSION
        base_dir = envs.IAXL_CACHE_DIR
        compression_subdir = "compressed" if self.enable_compression else "raw"
        self.persist_dir = os.path.join(base_dir, compression_subdir, persist_dir)
        os.makedirs(self.persist_dir, exist_ok=True)

        self.cache_size_gb = cache_size_gb
        if cache_size_gb == 0:
            self.has_only_mode = True
        else:
            self.has_only_mode = False

        if not self.has_only_mode:
            self.storage = Storage(self.persist_dir)
            logger.info("Cache size %d GB", cache_size_gb)
        else:
            self.storage = None

        self.sqlite_path = os.path.join(self.persist_dir, "chunks.db")
        self.record = Record(
            self.sqlite_path, cleanup_unpersisted=not self.has_only_mode
        )
        logger.info("C++ Record initialized at %s", self.sqlite_path)

        if self.has_only_mode:
            logger.info("Initialized in has-only mode: persist_dir=%s", persist_dir)
            return

        self.device_type = get_accelerator_device()
        if self.device_type is None and not envs.IAXL_RDMA_ENABLE:
            raise RuntimeError(
                "No accelerator available, KVFlow requires GPU support (CUDA or XPU)"
            )

        logger.info("Using accelerator: %s", self.device_type)

        # CPU KV blocks are contiguous rows, so the codec reads and writes them directly unless it
        # rewrites its input (shuffle / lossy truncation).
        self._in_place = self.device_type == "cpu" and not (
            envs.IAXL_KV_DATA_SHUFFLE or envs.IAXL_KV_LOSSY_TRUNC
        )

        self._streams_initialized = False
        self.cur_stream = None
        self.put_stream = None
        self.get_stream = None
        self.put_stream_ctx = None
        self.get_stream_ctx = None

        self.cache_size_bytes = int(cache_size_gb * 1024**3)

        self.chunk_pool: Optional[StagingPool] = None
        self._registered: List[str] = []  # KV pools registered by this instance
        self._pending_puts: Dict[int, Task] = {}
        self._pending_gets: Dict[int, Task] = {}

        self.mem = Mem(
            capacity_bytes=self.cache_size_bytes,
            storage=self.storage,
            record=self.record,
        )

        if kv_caches:
            self._register_kv_caches(kv_caches)

        logger.info(
            "Initialized: persist_dir=%s, cache_size_gb=%.2f, compression=%s",
            persist_dir,
            cache_size_gb,
            self.enable_compression,
        )

        self._persist_count = 0
        self._persist_bytes = 0
        self._evict_count = 0
        self._evict_bytes = 0

    def _ensure_streams(self):
        if self._streams_initialized:
            return
        if self.device_type is None:  # remote_pool daemon: no GPU, RDMA data plane
            self._streams_initialized = True
            return
        if self.device_type == "cuda":
            self.cur_stream = torch.cuda.current_stream()
            self.put_stream = torch.cuda.Stream()
            self.get_stream = torch.cuda.Stream()
            self.put_stream_ctx = lambda: torch.cuda.stream(self.put_stream)
            self.get_stream_ctx = lambda: torch.cuda.stream(self.get_stream)
        elif self.device_type == "xpu":
            self.cur_stream = torch.xpu.current_stream()
            self.put_stream = torch.xpu.Stream()
            self.get_stream = torch.xpu.Stream()
            self.put_stream_ctx = lambda: torch.xpu.stream(self.put_stream)
            self.get_stream_ctx = lambda: torch.xpu.stream(self.get_stream)
        self._streams_initialized = True
        logger.info("CUDA/XPU streams created (lazy init, device=%s)", self.device_type)

    def _register_kv_caches(self, kv_caches: Dict[str, Union[torch.Tensor, RemoteTensor]]):
        """Register every layer as a KV pool keyed by layer name, plus the "staging" slot pool.
        RemoteTensor layers are registered by rpc.py (Remote pools) under the same names."""
        for name, t in kv_caches.items():
            if isinstance(t, RemoteTensor):
                continue
            if t.is_cpu:
                _iqt.register_kv_pool_cpu(name, t)
            else:
                _iqt.register_kv_pool_gpu(name, t)
            self._registered.append(name)
        if not self._in_place:
            # One slot pool for every layer, on the daemon as well as on an accelerator: packed
            # layers stage pages of several sizes, so a fixed-geometry pool cannot serve them.
            # The RDMA path keeps one descriptor list per page geometry, which the slot pool's
            # per-layer staging view supplies.
            # Pinning needs an accelerator's pinned allocator; a CPU-only build has
            # none, and torch raises rather than falling back. device_type is the
            # string "cpu" for that build, not None, so test it explicitly.
            pin = self.device_type not in (None, "cpu")
            self.chunk_pool = StagingPool(int(envs.IAXL_STAGING_POOL_SIZE_GB * 1024**3), pin_memory=pin)
            logger.info("%s", self.chunk_pool.status())

    def close(self):
        if self.chunk_pool is not None:
            self.chunk_pool.close()
            self.chunk_pool = None
        for name in self._registered:
            _iqt.unregister_kv_pool(name)
        self._registered.clear()

    def _allocate(self, count: int, tensor_key: str) -> StagingAlloc:
        # Layers may have different page sizes; the pool was registered by name (here or rpc.py).
        page_bytes = _iqt.get_kv_pool(tensor_key).page_bytes
        rounds, start = 0, 0.0
        while (allocation := self.chunk_pool.allocate(count, page_bytes)) is None:
            if not (self._pending_puts or self._pending_gets):
                raise RuntimeError(f"StagingPool exhausted: need {count}, {self.chunk_pool.status()}")
            if rounds == 1:
                start = time.perf_counter()
            rounds += 1
            for wait_fn, pending in ((self.put_wait, self._pending_puts), (self.get_wait, self._pending_gets)):
                for task in list(pending.values()):
                    wait_fn({task.tensor_key: task}, wait=False)
        if rounds > 1:
            logger.warning("StagingPool exhausted: waited %.3f ms (%d rounds) for %d blocks",
                           (time.perf_counter() - start) * 1e3, rounds, count)
        return allocation

    def _create_ctx(self, tensor_key: str, direction, description, work_stream):
        # tensor_key must be a registered pool (KVFlow.__init__ or rpc.py); C++ aborts otherwise.
        # Both pool kinds register under the same name, so the C++ side needs no branch.
        cpu_pool = tensor_key if self._in_place else self.chunk_pool.NAME
        return Context.create(tensor_key, cpu_pool, direction, description, work_stream=work_stream)

    @profile_func(
        lambda self,
        label,
        tensor_keys,
        chunk_indices,
        chunk_labels,
        description="",
        skip_compression_count=0: (
            f"({description},count={len(chunk_labels)})"
        )
    )
    def put(
        self,
        label: str,
        tensor_keys: List[str],
        chunk_indices: Union[List[int], Dict[str, List[int]]],
        chunk_labels: List[str],
        description: str = "",
        skip_compression_count: int = 0,
    ) -> Dict[str, Task]:
        """tensor_keys: names of registered KV pools (one per layer)."""

        self._ensure_streams()
        assert tensor_keys, "tensor_keys must not be empty"
        assert chunk_labels, "chunk_labels must not be empty"
        per_layer_indices = isinstance(chunk_indices, dict)
        num_chunks = len(chunk_labels)
        if per_layer_indices:
            for tensor_key in tensor_keys:
                if tensor_key not in chunk_indices:
                    raise ValueError(f"chunk_indices is missing tensor key {tensor_key}")
                assert len(chunk_indices[tensor_key]) == num_chunks, (
                    "chunk_indices[tensor_key] and chunk_labels must have the same length"
                )
        else:
            assert chunk_indices, "chunk_indices must not be empty"
            assert len(chunk_indices) == num_chunks, (
                "chunk_indices and chunk_labels must have the same length"
            )

        results = {}
        first_tensor = True

        for tensor_index, tensor_key in enumerate(tensor_keys):
            layer_indices = (
                chunk_indices[tensor_key] if per_layer_indices else chunk_indices
            )
            ctx = self._create_ctx(
                tensor_key, GpuTransferDirection.D2H, description, work_stream=self.put_stream
            )
            if first_tensor:
                if self.device_type is not None:
                    ctx.xfer_wait_cur_stream(sync_cur_stream=True)
                first_tensor = False
            if self._in_place:
                blocks = layer_indices
            else:
                allocation = self._allocate(num_chunks, tensor_key)
                blocks = allocation.indices
                ctx.xfer_chunks_batch(layer_indices, blocks)
            ctx.xfer_finish()

            compress = tensor_index >= skip_compression_count
            ctx.zip_to_mem(self.mem, label, tensor_key, chunk_labels, blocks, compress)

            results[tensor_key] = task = Task(
                ctx=ctx,
                allocation=None if self._in_place else allocation,
                label=label,
                tensor_key=tensor_key,
                chunk_labels=chunk_labels,
            )
            if not self._in_place:
                self._pending_puts[id(task)] = task

        return results

    @profile_func(lambda self, put_results, *_: f"(count={len(put_results)})")
    def put_wait(
        self,
        put_results: Dict[str, Task],
        tensor_dict_keys: List[str] = None,
        wait: bool = True,
    ) -> bool:

        keys_to_wait = (
            tensor_dict_keys if tensor_dict_keys else list(put_results.keys())
        )

        if not wait:
            for key in keys_to_wait:
                assert key in put_results, f"Key {key} not in put_results"
                result = put_results[key]
                if result.ctx is not None and not result.ctx.zip_is_complete():
                    return False

        for key in keys_to_wait:
            assert key in put_results, f"Key {key} not in put_results"

            result = put_results[key]
            if result.ctx is None:
                continue
            result.ctx.zip_wait()
            result.ctx = None

            if result.allocation is not None:
                self.chunk_pool.release(result.allocation)
                result.allocation = None
                del self._pending_puts[id(result)]

        return True

    @profile_func(
        lambda self, label, tensor_keys, chunk_indices, chunk_labels, description, **_: (
            f"({description},count={len(chunk_labels)})"
        )
    )
    def get(
        self,
        label: str,
        tensor_keys: List[str],
        chunk_indices: Union[List[int], Dict[str, List[int]]],
        chunk_labels: List[str],
        description: str = "",
        priorities: Optional[Dict[str, int]] = None,
        bundle_id: int = 0,
        sort_keys: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Task]:
        """tensor_keys: names of registered KV pools (one per layer).
        priorities / sort_keys: OMP-Main level / sort key per tensor key (None: 0 / -1)."""

        self._ensure_streams()
        assert tensor_keys, "tensor_keys must not be empty"
        assert chunk_labels, "chunk_labels must not be empty"
        per_layer_indices = isinstance(chunk_indices, dict)
        num_chunks = len(chunk_labels)
        if per_layer_indices:
            for tensor_key in tensor_keys:
                if tensor_key not in chunk_indices:
                    raise ValueError(f"chunk_indices is missing tensor key {tensor_key}")
                assert len(chunk_indices[tensor_key]) == num_chunks, (
                    "chunk_indices[tensor_key] and chunk_labels must have the same length"
                )
        else:
            assert chunk_indices, "chunk_indices must not be empty"
            assert len(chunk_indices) == num_chunks, (
                "chunk_indices and chunk_labels must have the same length"
            )
        for tensor_key in tensor_keys:
            if priorities is not None and tensor_key not in priorities:
                raise ValueError(f"priorities is missing tensor key {tensor_key}")
            if sort_keys is not None and tensor_key not in sort_keys:
                raise ValueError(f"sort_keys is missing tensor key {tensor_key}")

        results = {}
        contexts: List[Context] = []
        layer_indices_list: List[List[int]] = []
        allocations: List[Optional[StagingAlloc]] = []
        priority_list: List[int] = []
        sort_key_list: List[int] = []

        first_tensor = True
        for tensor_key in tensor_keys:
            layer_indices = (
                chunk_indices[tensor_key] if per_layer_indices else chunk_indices
            )
            ctx = self._create_ctx(
                tensor_key, GpuTransferDirection.H2D, description, work_stream=self.get_stream
            )
            if first_tensor:
                if stream_sync_on_get and self.device_type is not None:
                    ctx.xfer_wait_cur_stream()
                first_tensor = False
            allocation = None
            if not self._in_place:
                page_bytes = _iqt.get_kv_pool(tensor_key).page_bytes
                allocation = self.chunk_pool.allocate(num_chunks, page_bytes)
                if allocation is None:
                    if contexts:
                        Context.unzip_from_mem_batch(
                            self.mem,
                            label,
                            contexts,
                            chunk_labels,
                            layer_indices_list if per_layer_indices else chunk_indices,
                            allocations,
                            priority_list,
                            bundle_id,
                            sort_key_list,
                        )
                        contexts = []
                        layer_indices_list = []
                        allocations = []
                        priority_list = []
                        sort_key_list = []
                    allocation = self._allocate(num_chunks, tensor_key)
            priority = 0 if priorities is None else priorities[tensor_key]
            sort_key = -1 if sort_keys is None else sort_keys[tensor_key]
            contexts.append(ctx)
            if per_layer_indices:
                layer_indices_list.append(layer_indices)
            allocations.append(allocation)
            priority_list.append(priority)
            sort_key_list.append(sort_key)

            results[tensor_key] = task = Task(
                ctx=ctx,
                allocation=None if self._in_place else allocation,
                label=label,
                tensor_key=tensor_key,
                chunk_labels=chunk_labels,
            )
            if not self._in_place:
                self._pending_gets[id(task)] = task

        if contexts:
            Context.unzip_from_mem_batch(
                self.mem,
                label,
                contexts,
                chunk_labels,
                layer_indices_list if per_layer_indices else chunk_indices,
                allocations,
                priority_list,
                bundle_id,
                sort_key_list,
            )
        return results

    def set_bundles_priority(self, bundle_ids: List[int], priority: int) -> int:
        """Moves waiting OMP-Main tasks of ``bundle_ids`` from less urgent levels to ``priority``; returns the count."""
        return task_queue_set_bundles_priority(bundle_ids, priority)

    def sort_priority_level(self, priority: int) -> None:
        """Stable-sorts the waiting OMP-Main tasks of level ``priority`` by sort key."""
        task_queue_sort_priority_level(priority)

    @profile_func(lambda self, get_results, *_: f"(count={len(get_results)})")
    def get_wait(
        self,
        get_results: Dict[str, Task],
        tensor_dict_keys: List[str] = None,
        wait: bool = True,
    ) -> bool:

        keys_to_wait = (
            tensor_dict_keys if tensor_dict_keys else list(get_results.keys())
        )

        for key in keys_to_wait:
            assert key in get_results, f"Key {key} not in get_results"

            result = get_results[key]

            if not wait:
                if result.ctx is None:
                    continue
                if not result.ctx.unzip_is_complete():
                    if debug_enabled:
                        logger.debug(
                            f"get_wait(wait=False): key={key} unzip NOT complete"
                        )
                    return False
                if not result.ctx.xfer_is_complete():
                    if debug_enabled:
                        logger.debug(
                            f"get_wait(wait=False): key={key} xfer NOT complete"
                        )
                    return False

        for key in keys_to_wait:
            result = get_results[key]
            if result.ctx is None:
                continue

            result.ctx.unzip_wait()
            result.ctx.xfer_wait()

            result.ctx = None

            if result.allocation is not None:
                self.chunk_pool.release(result.allocation)
                result.allocation = None
                del self._pending_gets[id(result)]

        return True

    @profile_func()
    def record_flush(self) -> bool:
        assert self.record is not None
        self.record.sync()
        return True

    @profile_func(lambda self, label, chunk_labels: f"(count={len(chunk_labels)})")
    def put_finish(self, label: str, chunk_labels: List[str]) -> None:
        assert self.record is not None
        self.record.submit(label, chunk_labels)

    @profile_func(lambda self, label, chunk_labels: f"(count={len(chunk_labels)})")
    def has(self, label: str, chunk_labels: List[str]) -> List[bool]:

        assert self.record is not None
        return self.record.has(label, chunk_labels)

    def stop(self):
        logger.info("Stopping...")
        assert self.record is not None
        self.record.sync()
        if not self.has_only_mode:
            self.close()
        logger.info("Stopped")

    def status(self) -> dict:
        if self.has_only_mode:
            return {
                "has_only_mode": True,
                "persist_dir": self.persist_dir,
            }

        unpersisted = self.mem.unpersisted_count
        group_count = self.mem.group_count

        pool = self.chunk_pool
        if pool is None:
            pool_total_tensors = pool_total_bytes = pool_available = pool_in_use = 0
            pool_shapes = []
        else:
            pool_total_tensors = pool.num_slots
            pool_total_bytes = pool.total_bytes()
            pool_available = pool.available_count()
            pool_in_use = pool_total_tensors - pool_available
            shape, dtype = [pool.slot_bytes], str(torch.uint8)
            pool_shapes = [
                {
                    "shape": shape,
                    "dtype": dtype,
                    "available": pool_available,
                }
            ]

        return {
            "has_only_mode": False,
            "persist_dir": self.persist_dir,
            "compression": self.enable_compression,
            "cache_size_gb": self.cache_size_gb,
            "group_count": group_count,
            "cache_entries": self.mem.size,
            "current_bytes": self.mem.current_bytes,
            "capacity_bytes": self.mem.capacity_bytes,
            "usage_pct": round(self.mem.current_bytes / self.cache_size_bytes * 100, 2)
            if self.cache_size_bytes > 0
            else 0,
            "hits": self.mem.hits,
            "hits_in_storage": self.mem.hits_in_storage,
            "misses": self.mem.misses,
            "puts": self.mem.puts,
            "evictions": self.mem.evictions,
            "total_unzip_bytes": self.mem.total_unzip_bytes,
            "total_zip_bytes": self.mem.total_zip_bytes,
            "compression_ratio (unzip/zip, higher=better)": round(
                self.mem.compression_ratio, 2
            ),
            "unpersisted_count": unpersisted,
            "persisted_count": group_count - unpersisted,
            "persisted_total": self._persist_count,
            "persisted_bytes_total": self._persist_bytes,
            "evicted_total": self._evict_count,
            "evicted_bytes_total": self._evict_bytes,
            "pool_total_tensors": pool_total_tensors,
            "pool_total_bytes": pool_total_bytes,
            "pool_available": pool_available,
            "pool_in_use": pool_in_use,
            "pool_shapes": pool_shapes,
        }

    def get_persist_candidates(self, max_count: int) -> List[str]:
        if self.has_only_mode:
            return []
        entries = self.mem.get_unpersisted(max_count)

        seen: set = set()
        result: List[str] = []
        for full_label, _ in entries:
            group_key = full_label.rsplit(":", 1)[0]
            if group_key not in seen:
                seen.add(group_key)
                result.append(group_key)
        return result

    def get_evict_candidates(self, max_count: int) -> List[str]:
        if self.has_only_mode:
            return []
        entries = self.mem.get_lru_oldest(max_count)
        seen: set = set()
        result: List[str] = []
        for full_label, _ in entries:
            group_key = full_label.rsplit(":", 1)[0]
            if group_key not in seen:
                seen.add(group_key)
                result.append(group_key)
        return result

    def persist(self, max_count: int) -> dict:
        if self.has_only_mode:
            return {
                "persisted": 0,
                "bytes_written": 0,
                "files": 0,
                "labels": [],
                "error": "has-only mode",
            }

        persisted_groups = self.mem.persist_groups(max_count)

        if not persisted_groups:
            return {"persisted": 0, "bytes_written": 0, "files": 0, "labels": []}

        groups = [entry[0] for entry in persisted_groups]
        total_bytes = sum(entry[1] for entry in persisted_groups)

        self._persist_count += len(groups)
        self._persist_bytes += total_bytes

        logger.info("Persisted %d groups (%d bytes) to disk", len(groups), total_bytes)
        return {
            "persisted": len(groups),
            "bytes_written": total_bytes,
            "labels": sorted(groups),
        }

    def evict(self, max_count: int) -> dict:
        if self.has_only_mode:
            return {
                "evicted": 0,
                "bytes_freed": 0,
                "labels": [],
                "error": "has-only mode",
            }

        evicted_groups = self.mem.evict_groups(max_count)

        if not evicted_groups:
            return {"evicted": 0, "bytes_freed": 0, "labels": []}

        groups = [entry[0] for entry in evicted_groups]
        total_freed = sum(entry[1] for entry in evicted_groups)

        self._evict_count += len(groups)
        self._evict_bytes += total_freed

        logger.info("Evicted %d groups (%d bytes freed)", len(groups), total_freed)
        return {
            "evicted": len(groups),
            "bytes_freed": total_freed,
            "labels": sorted(groups),
        }
