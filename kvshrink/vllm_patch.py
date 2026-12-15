# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin (entry point group ``vllm.general_plugins``)."""

import sys

from vllm.logger import init_logger

# Under the "vllm" namespace so vLLM's log handler prints it.
logger = init_logger(f"vllm.{__name__}")


_APC_OFF_EXTERNAL_ONLY = "apc_off_external_only"


def _uses_kvshrink(vllm_config) -> bool:
    connector = vllm_config.kv_transfer_config
    return connector is not None and connector.kv_connector == "KVShrinkConnector"


def _patch_hybrid_external_only() -> None:
    """Keep mamba block bookkeeping on while APC-off disables local reads."""
    from vllm.model_executor.models.config import MambaModelConfig

    orig = MambaModelConfig.verify_and_update_config.__func__

    def verify_and_update_config(cls, vllm_config) -> None:
        cache_config = vllm_config.cache_config
        if _uses_kvshrink(vllm_config) and not cache_config.enable_prefix_caching:
            events = vllm_config.kv_events_config
            if events is not None and events.enable_kv_cache_events:
                raise ValueError(
                    "KVShrink APC-off external-only mode does not support "
                    "KV cache events"
                )
            # Boundary snapshots need the normal hash/cache machinery. The
            # external-only marker independently suppresses every local lookup.
            cache_config.enable_prefix_caching = True
            vllm_config.kv_transfer_config.kv_connector_extra_config[
                _APC_OFF_EXTERNAL_ONLY
            ] = True
            logger.info(
                "KVShrink APC-off hybrid: internal block caching enabled, "
                "local prefix lookup disabled"
            )
        orig(cls, vllm_config)

    MambaModelConfig.verify_and_update_config = classmethod(verify_and_update_config)


def _patch_external_only_lookup() -> None:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler

    orig_lookup = KVCacheManager.prefix_cache_lookup_enabled
    orig_scheduler_init = Scheduler.__init__

    def prefix_cache_lookup_enabled(self, request) -> bool:
        if getattr(self, "_kvshrink_external_only", False):
            return False
        return orig_lookup(self, request)

    def scheduler_init(self, vllm_config, *args, **kwargs) -> None:
        orig_scheduler_init(self, vllm_config, *args, **kwargs)
        connector = vllm_config.kv_transfer_config
        external_only = connector is not None and connector.kv_connector_extra_config.get(
            _APC_OFF_EXTERNAL_ONLY, False
        )
        if external_only:
            if not vllm_config.cache_config.enable_prefix_caching:
                raise RuntimeError(
                    "KVShrink external-only mode requires internal block caching"
                )
            self.kv_cache_manager._kvshrink_external_only = True

    KVCacheManager.prefix_cache_lookup_enabled = prefix_cache_lookup_enabled
    Scheduler.__init__ = scheduler_init


def _patch_qsa_per_layer() -> None:
    """Wrap Qwen4Exp QSA attention with the common per-layer decorator."""
    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
        from vllm.model_executor.layers.attention.kv_transfer_utils import (
            maybe_transfer_kv_layer,
        )
    except ImportError:
        return

    module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    if module is None:
        try:
            from vllm.models.qwen4_exp.nvidia import qsa as module  # type: ignore[no-redef]
        except ImportError:
            return

    cls = getattr(module, "Qwen4ExpQSAAttention", None)
    if cls is None or getattr(cls, "_iaxl_qsa_patched", False):
        return
    raw_qsa = getattr(cls._run_qsa, "__wrapped__", cls._run_qsa)

    @maybe_transfer_kv_layer
    def qsa_with_kv_transfer(
        layer, projected_qk, positions, query, key, value, output,
        output_gate, qkv, layer_name
    ) -> None:
        raw_qsa(
            layer, projected_qk, positions, query, key, value, output,
            output_gate, qkv
        )

    def _run_qsa(self, projected_qk, positions, query, key, value, output,
                 output_gate, qkv):
        qsa_with_kv_transfer(
            self, projected_qk, positions, query, key, value, output,
            output_gate, qkv, self.layer_name
        )

    cls._run_qsa = eager_break_during_capture(_run_qsa)
    cls._iaxl_qsa_patched = True
    # This bracket moves only the main attention cache. The compressed indexer
    # cache uses the connector's hookless load/save fallback.
    logger.info("QSA per-layer KV transfer patch installed")


def install_per_layer_patches() -> None:
    """Install model-specific hooks after the model has been built."""
    _patch_qsa_per_layer()
    patch_kimi_k3_mla_kv_transfer()


def _patch_model_load() -> None:
    from vllm.v1.worker.gpu_worker import Worker as GPUWorker

    orig_load_model = GPUWorker.load_model

    def load_model(self, *args, **kwargs):
        result = orig_load_model(self, *args, **kwargs)
        if _uses_kvshrink(self.vllm_config):
            install_per_layer_patches()
        return result

    GPUWorker.load_model = load_model


def patch_kimi_k3_mla_kv_transfer() -> None:
    """Hook Kimi-K3's MLA layers into the KV connector; no-op unless the model loaded them."""
    mla_module = sys.modules.get("vllm.models.kimi_k3.nvidia.mla")
    if mla_module is None:
        return
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.model_executor.layers.attention.kv_transfer_utils import (
        maybe_transfer_kv_layer,
    )

    attention_class = mla_module.MultiHeadLatentAttention
    if getattr(attention_class, "_iaxl_kimi_patched", False):
        return
    # eager_break_during_capture keeps the undecorated function in __wrapped__.
    raw_attention = getattr(
        attention_class._attention,
        "__wrapped__",
        attention_class._attention,
    )

    @maybe_transfer_kv_layer
    def attention_with_kv_transfer(
        layer, positions, q, kv_c_normed, k_pe, attn_out, layer_name
    ) -> None:
        raw_attention(layer, positions, q, kv_c_normed, k_pe, attn_out)

    def _attention(self, positions, q, kv_c_normed, k_pe, attn_out) -> None:
        attention_with_kv_transfer(
            self, positions, q, kv_c_normed, k_pe, attn_out, self.layer_name
        )

    # The hook sits inside the eager break so CUDA graph replay still runs it.
    attention_class._attention = eager_break_during_capture(_attention)
    attention_class._iaxl_kimi_patched = True
    logger.info("Kimi-K3 MLA KV transfer hook registered")


def register() -> None:
    from vllm.model_executor.models.config import MambaModelConfig

    if getattr(MambaModelConfig, "_kvshrink_patches_installed", False):
        return
    _patch_hybrid_external_only()
    _patch_external_only_lookup()
    _patch_model_load()
    MambaModelConfig._kvshrink_patches_installed = True
