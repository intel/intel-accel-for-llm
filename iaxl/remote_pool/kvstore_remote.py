# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Client-side KVStore shell: same interface as `iaxl.kvstore.KVStoreLocal`, all
work forwarded to the remote_pool daemon over RPC.

Two data-plane modes share the same daemon protocol:
- Default (`IAXL_RDMA_HOST_STAGING=0`, GDR): client registers GPU HBM directly with
  NIXL; daemon RDMA-READs (put) and RDMA-WRITEs (get) worker HBM directly.
- Host-staging (`IAXL_RDMA_HOST_STAGING=1`): client stages KV blocks in a local
  pinned DRAM `StagingPool` via async D2H/H2D (`put_stream`/`get_stream` or DSA) and
  registers only that host buffer with NIXL; daemon RDMA-READs/WRITEs the client's
  staging buffer, forming a 4-stage cross-layer pipeline (GPU <-> Local D2H/H2D <->
  RDMA <-> Remote Zip/Unzip + Cache)."""

import atexit
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from ..envs import envs
from . import rpc
from .nixl_impl import parse_nic_ips, rdma_xfer
from .rpc import RpcChannel, rank_port

logger = logging.getLogger(__name__)

# Leave headroom inside the 4 MiB RPC control buffer for hashes and headers.
_MAX_RPC_PAYLOAD_BUDGET = 3_500_000


@dataclass
class RemoteTask:
    job_id: int
    tensor_key: str
    done: bool = False
    is_put: bool = False
    rdma_done: bool = False
    gpu_block_indices: Optional[List[int]] = None
    staging_alloc: Any = None
    ctx: Any = None


@dataclass
class _PutBatch:
    tasks: List[RemoteTask]
    ctxs: List[Any]
    block_hashs: List[str]
    description: str
    label: Optional[str]


class KVStoreRemote:
    LABEL = "kv"

    def __init__(
        self,
        model_name: str,
        kv_caches: Optional[Dict[str, torch.Tensor]] = None,
        layer_names: Optional[List[str]] = None,
        rank: int = 0,
        tp_size: int = 1,
        daemon_ip: Optional[str] = None,
        daemon_port: Optional[int] = None,
    ):
        if kv_caches is None and layer_names is None:
            raise ValueError("At least one of kv_caches or layer_names must be provided")

        ip = daemon_ip or parse_nic_ips(envs.IAXL_RDMA_DAEMON_NIC_IPS, "IAXL_RDMA_DAEMON_NIC_IPS")[0]
        port = daemon_port or envs.IAXL_RDMA_DAEMON_PORT
        client_ips = parse_nic_ips(envs.IAXL_RDMA_CLIENT_NIC_IPS, "IAXL_RDMA_CLIENT_NIC_IPS")

        self.kv_caches = kv_caches
        self.rank = rank
        self.tp_size = tp_size
        self.has_only_mode = kv_caches is None
        self.host_staging = bool(envs.IAXL_RDMA_HOST_STAGING) and not self.has_only_mode
        self._pending: Dict[int, list] = {}  # job_id -> [tasks_by_layer, remaining_count]
        self._early_done: Dict[int, set] = {}  # done notifications that beat the job_id response
        self._early_xfer_done: Dict[int, set] = {}  # early RDMA-READ notifications (`b"X"`)

        self._rpc_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._staging_cv = threading.Condition(self._state_lock)
        self._done_cv = threading.Condition(self._state_lock)
        self._inflight_ops = 0
        self._async_error: Optional[BaseException] = None
        self._workers_stopped = True
        self._registered_gpu_pools: List[str] = []
        self._staging_pool = None
        self._layer_page_bytes: Dict[str, int] = {}

        if self.has_only_mode:
            name, self.peer = "client_sched", "daemon_sched"
        else:
            name, self.peer = f"client{rank}", f"daemon{rank}"
            port = rank_port(port, rank)

        if self.host_staging:
            from .. import torch_ext

            first = next(iter(kv_caches.values()))
            if first.is_cuda:
                self.device_type = "cuda"
                self.dev_id = first.get_device()
                torch.cuda.set_device(self.dev_id)
                self.put_stream = torch.cuda.Stream(device=self.dev_id)
                self.get_stream = torch.cuda.Stream(device=self.dev_id)
            elif first.is_xpu:
                self.device_type = "xpu"
                self.dev_id = first.get_device()
                self.put_stream = torch.xpu.Stream(device=self.dev_id)
                self.get_stream = torch.xpu.Stream(device=self.dev_id)
            else:
                raise ValueError(
                    f"IAXL_RDMA_HOST_STAGING=1 requires CUDA or XPU kv_caches, got {first.device}"
                )

            for layer_name, tensor in kv_caches.items():
                pool = torch_ext.register_kv_pool_gpu(layer_name, tensor)
                self._registered_gpu_pools.append(layer_name)
                self._layer_page_bytes[layer_name] = pool.page_bytes

            staging_gb = envs.IAXL_RDMA_CLIENT_STAGING_POOL_SIZE_GB
            if staging_gb is None:
                staging_gb = float(envs.IAXL_STAGING_POOL_SIZE_GB)
            self._staging_pool = torch_ext.StagingPool(
                int(staging_gb * 1024**3), pin_memory=True
            )
            logger.info("Client host-staging pool initialized: %s", self._staging_pool.status())

        self.xfer = rdma_xfer(name, client_ips, rank=None if self.has_only_mode else rank)
        self.rpc = RpcChannel(
            self.xfer,
            self.peer,
            self._on_done,
            on_xfer_done=self._on_xfer_done if self.host_staging else None,
        )
        if kv_caches is not None:
            if self.host_staging:
                # Only register the host pinned StagingPool with NIXL; GPU HBM stays local.
                self.xfer.register_memory(self._staging_pool.tensor, "client.staging")
            else:
                # rkeys ride along with our metadata. Hybrid layers of different groups
                # share one buffer: register it once, as the daemon loads each region once.
                # Register the whole storage, not the layer view: on a block-outermost
                # layout a view is strided (its page is one tile of many), so NIXL would
                # reject it as non-contiguous and numel would cover only a slice of the
                # tile. The storage spans every tile; several views share one storage, so
                # dedup by its data_ptr().
                registered = set()
                for t in kv_caches.values():
                    storage = t.untyped_storage()
                    if storage.data_ptr() in registered:
                        continue
                    registered.add(storage.data_ptr())
                    # A flat view over the whole storage is contiguous, so NIXL takes it
                    # as an ordinary tensor and infers the memory type itself.
                    flat = torch.tensor([], dtype=torch.uint8, device=t.device).set_(
                        storage, 0, (storage.nbytes(),), (1,))
                    self.xfer.register_memory(flat)
        self.xfer.connect(self.peer, ip, port, timeout_s=envs.IAXL_API_TIMEOUT)
        self.rpc.handshake()

        if kv_caches is not None:
            layers = {
                n: {"base": 0 if self.host_staging else t.data_ptr(),
                    "shape": list(t.shape),
                    "dtype": str(t.dtype).split(".")[-1],
                    "dev_id": 0 if self.host_staging else t.get_device(),
                    # Packed block-outermost layouts space blocks farther apart than one page;
                    # without this the daemon would address them as if they were contiguous.
                    "chunk_stride": t.stride(0) * t.element_size()}
                for n, t in kv_caches.items()
            }
            reg_req: Dict[str, Any] = {
                "layers": layers,
                "model_name": model_name,
                "rank": rank,
                "tp_size": tp_size,
            }
            if self.host_staging:
                from .. import torch_ext

                staging_kv_pool = torch_ext.get_kv_pool(torch_ext.StagingPool.NAME)
                reg_req["host_staging"] = True
                reg_req["staging"] = {
                    "base": staging_kv_pool.base,
                    "num_slots": self._staging_pool.num_slots,
                    "slot_bytes": self._staging_pool.slot_bytes,
                }
            self.rpc.call(rpc.REGISTER_KV_CACHES, rpc.pack_json(reg_req))
            self.layer_names = list(kv_caches.keys())
            first = next(iter(kv_caches.values()))
            self.kvcache_shape = list(first.shape)
            self.block_shape = tuple(first.shape[1:])
            self._sync = (torch.xpu.synchronize if first.is_xpu
                          else lambda: torch.cuda.current_stream().synchronize())
        else:
            self.rpc.call(rpc.REGISTER_LAYERS, rpc.pack_json({
                "layer_names": layer_names, "model_name": model_name, "tp_size": tp_size}))
            self.layer_names = list(layer_names)
            self.kvcache_shape = None
            self.block_shape = None
        self.layer_idx = {n: i for i, n in enumerate(self.layer_names)}

        if self.host_staging:
            self._stop_event = threading.Event()
            self._work_event = threading.Event()
            self._d2h_wait_queue: "queue.SimpleQueue[Optional[_PutBatch]]" = queue.SimpleQueue()
            self._h2d_wait_queue: "queue.SimpleQueue[Optional[RemoteTask]]" = queue.SimpleQueue()
            self._workers_stopped = False
            self._d2h_thread = threading.Thread(
                target=self._d2h_wait_loop, name=f"iaxl-rdma-d2h-{rank}", daemon=True
            )
            self._h2d_thread = threading.Thread(
                target=self._h2d_wait_loop, name=f"iaxl-rdma-h2d-{rank}", daemon=True
            )
            self._progress_thread = threading.Thread(
                target=self._progress_loop, name=f"iaxl-rdma-prog-{rank}", daemon=True
            )
            self._d2h_thread.start()
            self._h2d_thread.start()
            self._progress_thread.start()
            atexit.register(self._stop_worker_threads)

        logger.info(
            "KVStoreRemote connected: peer=%s@%s:%d model=%s rank=%d has_only=%s layers=%d host_staging=%s",
            self.peer, ip, port, model_name, rank, self.has_only_mode, len(self.layer_names),
            self.host_staging,
        )

    # -- host-staging worker loops & helpers -----------------------------------
    def _set_thread_device(self) -> None:
        if self.device_type == "cuda":
            torch.cuda.set_device(self.dev_id)
        elif self.device_type == "xpu":
            torch.xpu.set_device(self.dev_id)

    def _record_async_error(self, exc: BaseException) -> None:
        logger.exception("KVStoreRemote async host-staging worker failed")
        with self._state_lock:
            if self._async_error is None:
                self._async_error = exc
            self._staging_cv.notify_all()
            self._done_cv.notify_all()

    def _check_async_error(self) -> None:
        if self._async_error is not None:
            raise RuntimeError("KVStoreRemote host-staging worker failed") from self._async_error

    def _max_layers_per_rpc(self, num_blocks: int, max_hash_len: int) -> int:
        hash_bytes = 6 + num_blocks * max(max_hash_len, 1)
        avail = max(4096, _MAX_RPC_PAYLOAD_BUDGET - hash_bytes)
        per_layer_bytes = num_blocks * 4 + 8
        return max(1, avail // per_layer_bytes)

    def _allocate_staging_blocking(self, num_blocks: int, layer_name: str):
        page_bytes = self._layer_page_bytes[layer_name]
        rounds = 0
        start = 0.0
        with self._state_lock:
            while True:
                self._check_async_error()
                alloc = self._staging_pool.allocate(num_blocks, page_bytes)
                if alloc is not None:
                    self._inflight_ops += 1
                    self._work_event.set()
                    if rounds > 1:
                        logger.warning(
                            "Client StagingPool exhausted: waited %.3f ms (%d rounds) for %d blocks",
                            (time.perf_counter() - start) * 1e3, rounds, num_blocks,
                        )
                    return alloc
                if self._inflight_ops == 0:
                    raise RuntimeError(
                        f"Client StagingPool exhausted with no in-flight transfers: "
                        f"need {num_blocks} pages of {page_bytes} B, {self._staging_pool.status()}"
                    )
                if rounds == 1:
                    start = time.perf_counter()
                rounds += 1
                self._staging_cv.wait(timeout=0.001)

    def _progress_loop(self) -> None:
        """Polls daemon notifications while transfers are in flight so GET layers
        immediately enter local H2D and PUT layers recycle staging slots."""
        self._set_thread_device()
        idle = 0
        try:
            while not self._stop_event.is_set():
                if self._inflight_ops <= 0:
                    self._work_event.wait(timeout=0.01)
                    self._work_event.clear()
                    idle = 0
                    continue
                drained = False
                if self._rpc_lock.acquire(blocking=False):
                    try:
                        self.rpc.drain()
                        drained = True
                    finally:
                        self._rpc_lock.release()
                if not drained or idle < 1000:
                    idle += 1
                    if not drained:
                        time.sleep(20e-6)
                else:
                    time.sleep(50e-6)
        except BaseException as exc:
            self._record_async_error(exc)

    def _d2h_wait_loop(self) -> None:
        """Waits for local D2H completion per batch and forwards staged slots to daemon PUT."""
        self._set_thread_device()
        try:
            while True:
                batch = self._d2h_wait_queue.get()
                if batch is None:
                    return
                for ctx in batch.ctxs:
                    ctx.xfer_wait()
                batch.ctxs.clear()

                layer_indices = [self.layer_idx[t.tensor_key] for t in batch.tasks]
                staging_indices = [t.staging_alloc.indices for t in batch.tasks]
                payload = rpc.pack_blocks(
                    staging_indices,
                    batch.block_hashs,
                    layer_indices,
                    batch.description,
                    batch.label or "",
                    per_layer=True,
                )
                with self._rpc_lock:
                    job_id = int.from_bytes(self.rpc.call(rpc.PUT, payload), "little")
                    with self._state_lock:
                        task_map = {}
                        for t in batch.tasks:
                            t.job_id = job_id
                            task_map[t.tensor_key] = t
                        self._pending[job_id] = [task_map, len(task_map)]
                        early_x = self._early_xfer_done.pop(job_id, set())
                        early_d = self._early_done.pop(job_id, set())
                        for l_idx in early_x:
                            self._release_put_staging_locked(job_id, l_idx)
                        for l_idx in early_d:
                            self._complete_put_task_locked(job_id, l_idx)
        except BaseException as exc:
            self._record_async_error(exc)

    def _h2d_wait_loop(self) -> None:
        """Waits for local H2D completion per layer, frees staging slots immediately, and marks done."""
        self._set_thread_device()
        try:
            while True:
                task = self._h2d_wait_queue.get()
                if task is None:
                    return
                task.ctx.xfer_wait()
                task.ctx = None
                with self._state_lock:
                    if task.staging_alloc is not None:
                        self._staging_pool.release(task.staging_alloc)
                        task.staging_alloc = None
                        self._staging_cv.notify_all()
                    if not task.done:
                        task.done = True
                        self._inflight_ops -= 1
                        self._done_cv.notify_all()
        except BaseException as exc:
            self._record_async_error(exc)

    def _stop_worker_threads(self) -> None:
        if self._workers_stopped:
            return
        self._workers_stopped = True
        self._stop_event.set()
        self._work_event.set()
        self._d2h_wait_queue.put(None)
        self._h2d_wait_queue.put(None)
        with self._state_lock:
            self._staging_cv.notify_all()
            self._done_cv.notify_all()
        for t in (self._d2h_thread, self._h2d_thread, self._progress_thread):
            if t.is_alive():
                t.join(timeout=5.0)

    # -- data path -------------------------------------------------------------
    def _xfer_gdr(self, method, block_indices, block_hashs, layer_names, description, what,
                  label=None, priorities=None, bundle_id=0):
        if self.has_only_mode:
            raise RuntimeError(f"{what}() not available in has-only mode (kv_caches not provided)")
        names = layer_names or self.layer_names
        # pack_blocks sends one level per entry of the layer index list.
        layer_priorities = None
        if priorities is not None:
            layer_priorities = []
            for name in names:
                if name not in priorities:
                    raise ValueError(f"priorities is missing layer {name}")
                layer_priorities.append(priorities[name])
        payload = rpc.pack_blocks(block_indices, block_hashs, [self.layer_idx[n] for n in names],
                                  description, label or "", layer_priorities, bundle_id)
        job_id = int.from_bytes(self.rpc.call(method, payload), "little")
        tasks = {n: RemoteTask(job_id, n) for n in names}
        self._pending[job_id] = [tasks, len(tasks)]
        for layer_idx in self._early_done.pop(job_id, set()):
            self._mark_done_gdr(job_id, layer_idx)
        return tasks

    def _put_host_staging(self, block_indices, block_hashs, layer_names, description, label):
        from .. import torch_ext

        self._check_async_error()
        names = list(layer_names) if layer_names is not None else list(self.layer_names)
        assert names, "layer_names must not be empty"
        assert block_indices, "block_indices must not be empty"
        assert len(block_indices) == len(block_hashs), (
            "block_indices and block_hashs must have the same length"
        )

        num_blocks = len(block_indices)
        gpu_indices = list(block_indices)
        hashes = list(block_hashs)
        max_layers = self._max_layers_per_rpc(num_blocks, max((len(h) for h in hashes), default=1))
        results: Dict[str, RemoteTask] = {}

        # Per-layer save_kv_layer calls (len(names) == 1) form 1-layer batches that pipeline
        # D2H(L_{i+1}) with RDMA READ(L_i) and remote Zip(L_{i-1}). Multi-layer calls (such as
        # wait_for_save for hookless or mamba layers) coalesce into one RPC up to max_layers,
        # flushing early if the local StagingPool fills up so in-flight batches can drain.
        first_layer = True
        idx = 0
        total_layers = len(names)
        while idx < total_layers:
            batch_allocs = []
            with self._state_lock:
                self._check_async_error()
                while idx < total_layers and len(batch_allocs) < max_layers:
                    name = names[idx]
                    alloc = self._staging_pool.allocate(num_blocks, self._layer_page_bytes[name])
                    if alloc is None:
                        break
                    self._inflight_ops += 1
                    self._work_event.set()
                    batch_allocs.append((name, alloc))
                    idx += 1

            if not batch_allocs:
                name = names[idx]
                alloc = self._allocate_staging_blocking(num_blocks, name)
                batch_allocs.append((name, alloc))
                idx += 1

            batch_tasks: List[RemoteTask] = []
            batch_ctxs: List[Any] = []
            for name, alloc in batch_allocs:
                ctx = torch_ext.Context.create(
                    name,
                    torch_ext.StagingPool.NAME,
                    torch_ext.GpuTransferDirection.D2H,
                    "rdma_d2h",
                    self.put_stream,
                )
                if first_layer:
                    ctx.xfer_wait_cur_stream(sync_cur_stream=True)
                    first_layer = False
                ctx.xfer_chunks_batch(gpu_indices, alloc.indices)
                ctx.xfer_finish()
                task = RemoteTask(
                    job_id=-1,
                    tensor_key=name,
                    is_put=True,
                    staging_alloc=alloc,
                )
                results[name] = task
                batch_tasks.append(task)
                batch_ctxs.append(ctx)
            self._d2h_wait_queue.put(_PutBatch(batch_tasks, batch_ctxs, hashes, description, label))

        return results

    def _get_host_staging(self, block_indices, block_hashs, layer_names, description,
                          label, priorities, bundle_id):
        self._check_async_error()
        names = list(layer_names) if layer_names is not None else list(self.layer_names)
        assert names, "layer_names must not be empty"
        assert block_indices, "block_indices must not be empty"
        assert len(block_indices) == len(block_hashs), (
            "block_indices and block_hashs must have the same length"
        )
        if priorities is not None:
            for name in names:
                if name not in priorities:
                    raise ValueError(f"priorities is missing layer {name}")

        # Ensure H2D on get_stream does not race ahead of any prior kernel on cur_stream.
        if self.device_type == "cuda":
            cur = torch.cuda.current_stream(self.dev_id)
            if envs.IAXL_CACHE_STREAM_SYNC_ON_GET:
                cur.synchronize()
            self.get_stream.wait_stream(cur)
        elif self.device_type == "xpu":
            cur = torch.xpu.current_stream(self.dev_id)
            if envs.IAXL_CACHE_STREAM_SYNC_ON_GET:
                cur.synchronize()
            self.get_stream.wait_stream(cur)

        num_blocks = len(block_indices)
        gpu_indices = list(block_indices)
        hashes = list(block_hashs)
        max_layers = self._max_layers_per_rpc(num_blocks, max((len(h) for h in hashes), default=1))
        results: Dict[str, RemoteTask] = {}

        idx = 0
        total_layers = len(names)
        while idx < total_layers:
            chunk_tasks: List[RemoteTask] = []
            with self._state_lock:
                self._check_async_error()
                while idx < total_layers and len(chunk_tasks) < max_layers:
                    name = names[idx]
                    alloc = self._staging_pool.allocate(num_blocks, self._layer_page_bytes[name])
                    if alloc is None:
                        break
                    self._inflight_ops += 1
                    self._work_event.set()
                    task = RemoteTask(
                        job_id=-1,
                        tensor_key=name,
                        is_put=False,
                        gpu_block_indices=gpu_indices,
                        staging_alloc=alloc,
                    )
                    results[name] = task
                    chunk_tasks.append(task)
                    idx += 1

            if not chunk_tasks:
                # StagingPool is full right now; block for one layer, then resume batching.
                name = names[idx]
                alloc = self._allocate_staging_blocking(num_blocks, name)
                task = RemoteTask(
                    job_id=-1,
                    tensor_key=name,
                    is_put=False,
                    gpu_block_indices=gpu_indices,
                    staging_alloc=alloc,
                )
                results[name] = task
                chunk_tasks.append(task)
                idx += 1

            chunk_names = [t.tensor_key for t in chunk_tasks]
            chunk_layer_idx = [self.layer_idx[n] for n in chunk_names]
            chunk_priorities = (
                [priorities[n] for n in chunk_names] if priorities is not None else None
            )
            staging_indices = [t.staging_alloc.indices for t in chunk_tasks]
            payload = rpc.pack_blocks(
                staging_indices,
                hashes,
                chunk_layer_idx,
                description,
                label or "",
                chunk_priorities,
                bundle_id,
                per_layer=True,
            )
            with self._rpc_lock:
                job_id = int.from_bytes(self.rpc.call(rpc.GET, payload), "little")
                early_ready: List[RemoteTask] = []
                with self._state_lock:
                    task_map = {}
                    for t in chunk_tasks:
                        t.job_id = job_id
                        task_map[t.tensor_key] = t
                    self._pending[job_id] = [task_map, len(task_map)]
                    for l_idx in self._early_done.pop(job_id, set()):
                        ready_task = self._claim_get_rdma_done_locked(job_id, l_idx)
                        if ready_task is not None:
                            early_ready.append(ready_task)
                for ready_task in early_ready:
                    self._submit_local_h2d(ready_task)

        return results

    def put(self, block_indices, block_hashs, layer_names=None, description="",
            label=None) -> Dict[str, RemoteTask]:
        if self.has_only_mode:
            raise RuntimeError("put() not available in has-only mode (kv_caches not provided)")
        if self.host_staging:
            return self._put_host_staging(block_indices, block_hashs, layer_names, description, label)
        self._sync()  # attention kernels must have written kv_caches before the daemon READs
        return self._xfer_gdr(rpc.PUT, block_indices, block_hashs, layer_names, description, "put", label=label)

    def get(self, block_indices, block_hashs, layer_names=None, description="",
            label=None, priorities=None, bundle_id=0) -> Dict[str, RemoteTask]:
        if self.has_only_mode:
            raise RuntimeError("get() not available in has-only mode (kv_caches not provided)")
        if self.host_staging:
            return self._get_host_staging(block_indices, block_hashs, layer_names, description,
                                          label, priorities, bundle_id)
        return self._xfer_gdr(rpc.GET, block_indices, block_hashs, layer_names, description, "get",
                              label=label, priorities=priorities, bundle_id=bundle_id)

    def set_bundles_priority(self, bundle_ids: List[int], priority: int) -> int:
        """Runs KVStoreLocal.set_bundles_priority on the daemon."""
        return self._json(rpc.SET_BUNDLES_PRIORITY, bundle_ids, priority)

    def sort_priority_level(self, priority: int) -> None:
        """Runs KVStoreLocal.sort_priority_level on the daemon."""
        self._json(rpc.SORT_PRIORITY_LEVEL, priority)

    def _wait(self, results: Dict[str, RemoteTask], layer_names, wait: bool, what: str) -> bool:
        if self.has_only_mode:
            raise RuntimeError(f"{what}() not available in has-only mode (kv_caches not provided)")
        tasks = [results[n] for n in layer_names] if layer_names else list(results.values())
        if not self.host_staging:
            self.rpc.drain()
            while not all(t.done for t in tasks):
                if not wait:
                    return False
                self.rpc.drain()
            return True

        self._check_async_error()
        if all(t.done for t in tasks):
            return True
        if not wait:
            if self._rpc_lock.acquire(blocking=False):
                try:
                    self.rpc.drain()
                finally:
                    self._rpc_lock.release()
            self._check_async_error()
            return all(t.done for t in tasks)

        with self._state_lock:
            while not all(t.done for t in tasks):
                self._check_async_error()
                self._done_cv.wait(timeout=0.001)
        return True

    def put_wait(self, put_results, layer_names=None, wait=True) -> bool:
        return self._wait(put_results, layer_names, wait, "put_wait")

    def get_wait(self, get_results, layer_names=None, wait=True) -> bool:
        return self._wait(get_results, layer_names, wait, "get_wait")

    # -- notification callbacks ------------------------------------------------
    def _release_put_staging_locked(self, job_id: int, layer_idx: int) -> None:
        entry = self._pending.get(job_id)
        if entry is None:
            return
        task = entry[0].get(self.layer_names[layer_idx])
        if task is not None and task.is_put and task.staging_alloc is not None:
            self._staging_pool.release(task.staging_alloc)
            task.staging_alloc = None
            self._staging_cv.notify_all()

    def _complete_put_task_locked(self, job_id: int, layer_idx: int) -> None:
        entry = self._pending.get(job_id)
        if entry is None:
            return
        task = entry[0].get(self.layer_names[layer_idx])
        if task is None or task.done:
            return
        if task.staging_alloc is not None:
            self._staging_pool.release(task.staging_alloc)
            task.staging_alloc = None
            self._staging_cv.notify_all()
        task.done = True
        entry[1] -= 1
        if entry[1] == 0:
            del self._pending[job_id]
        self._inflight_ops -= 1
        self._done_cv.notify_all()

    def _claim_get_rdma_done_locked(self, job_id: int, layer_idx: int) -> Optional[RemoteTask]:
        entry = self._pending.get(job_id)
        if entry is None:
            return None
        task = entry[0].get(self.layer_names[layer_idx])
        if task is None or task.rdma_done:
            return None
        task.rdma_done = True
        entry[1] -= 1
        if entry[1] == 0:
            del self._pending[job_id]
        return task

    def _submit_local_h2d(self, task: RemoteTask) -> None:
        from .. import torch_ext

        ctx = torch_ext.Context.create(
            task.tensor_key,
            torch_ext.StagingPool.NAME,
            torch_ext.GpuTransferDirection.H2D,
            "rdma_h2d",
            self.get_stream,
        )
        ctx.xfer_chunks_batch(task.gpu_block_indices, task.staging_alloc.indices)
        ctx.xfer_finish()
        task.ctx = ctx
        self._h2d_wait_queue.put(task)

    def _on_xfer_done(self, job_id: int, layer_idx: int) -> None:
        with self._state_lock:
            if job_id not in self._pending:
                self._early_xfer_done.setdefault(job_id, set()).add(layer_idx)
                return
            self._release_put_staging_locked(job_id, layer_idx)

    def _on_done(self, job_id: int, layer_idx: int):
        if not self.host_staging:
            entry = self._pending.get(job_id)
            if entry is None:
                self._early_done.setdefault(job_id, set()).add(layer_idx)
                return
            self._mark_done_gdr(job_id, layer_idx)
            return

        ready_get_task: Optional[RemoteTask] = None
        with self._state_lock:
            entry = self._pending.get(job_id)
            if entry is None:
                self._early_done.setdefault(job_id, set()).add(layer_idx)
                return
            sample = next(iter(entry[0].values()))
            if sample.is_put:
                self._complete_put_task_locked(job_id, layer_idx)
            else:
                ready_get_task = self._claim_get_rdma_done_locked(job_id, layer_idx)
        if ready_get_task is not None:
            self._submit_local_h2d(ready_get_task)

    def _mark_done_gdr(self, job_id: int, layer_idx: int):
        entry = self._pending[job_id]
        task = entry[0][self.layer_names[layer_idx]]
        if task.done:
            return
        task.done = True
        entry[1] -= 1
        if entry[1] == 0:
            del self._pending[job_id]

    # -- control path ------------------------------------------------------------
    def _rpc_call(self, method: int, payload: bytes = b"") -> bytes:
        if not self.host_staging:
            return self.rpc.call(method, payload)
        with self._rpc_lock:
            return self.rpc.call(method, payload)

    def has(self, block_hashs: Optional[List[str]] = None,
            label: Optional[str] = None,
            truncate: bool = True) -> List[bool]:
        resp = self._rpc_call(rpc.HAS, rpc.pack_has(block_hashs or [], label or "", truncate))
        return [bool(b) for b in resp]

    def _json(self, method, *args):
        return rpc.unpack_json(self._rpc_call(method, rpc.pack_json(list(args))))

    def stop(self):
        """Stops local host-staging workers (if active) and the daemon-side KVStore."""
        if self.host_staging:
            atexit.unregister(self._stop_worker_threads)
            self._stop_worker_threads()
        self._rpc_call(rpc.STOP)
        self.xfer.disconnect(self.peer)
        if self.host_staging:
            from .. import torch_ext

            if self._staging_pool is not None:
                self._staging_pool.close()
                self._staging_pool = None
            for name in self._registered_gpu_pools:
                torch_ext.unregister_kv_pool(name)
            self._registered_gpu_pools.clear()

    def status(self) -> dict:
        st = self._json(rpc.STATUS)
        if self.host_staging and self._staging_pool is not None:
            st["host_staging"] = True
            with self._state_lock:
                st["client_staging_pool"] = self._staging_pool.status()
        return st

    def metrics(self, params: Optional[dict] = None) -> dict:
        if self.host_staging:
            from ..torch_ext import metrics_read, metrics_reset, metrics_set_enabled

            p = params or {}
            if "enable" in p:
                metrics_set_enabled(
                    str(p["enable"]).lower() in ("1", "true", "yes", "on")
                )
            if str(p.get("reset", "")).lower() in ("1", "true", "yes", "on"):
                metrics_reset()
            local_m = metrics_read()
        res = self._json(rpc.METRICS, params)
        if self.host_staging:
            for op in ("h2d", "d2h"):
                for suffix in ("bytes", "ns", "gbps", "wait_ns"):
                    res[f"client_{op}_{suffix}"] = local_m[f"{op}_{suffix}"]
        return res

    def persist(self, max_count: int) -> dict:
        return self._json(rpc.PERSIST, max_count)

    def evict(self, max_count: int) -> dict:
        return self._json(rpc.EVICT, max_count)

    def get_persist_candidates(self, max_count: int) -> List[str]:
        return self._json(rpc.PERSIST_CANDIDATES, max_count)

    def get_evict_candidates(self, max_count: int) -> List[str]:
        return self._json(rpc.EVICT_CANDIDATES, max_count)
