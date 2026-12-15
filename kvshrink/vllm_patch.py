# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin (entry point group ``vllm.general_plugins``)."""

import dataclasses
import inspect
import os
import sys

from vllm.logger import init_logger

# Under the "vllm" namespace so vLLM's log handler prints it.
logger = init_logger(f"vllm.{__name__}")


def _prefix_caching_disabled(vllm_config) -> bool:
    # vLLM resolves --enable-prefix-caching / --no-enable-prefix-caching to a
    # bool before any config hook runs.
    return not vllm_config.cache_config.enable_prefix_caching


def _patch_mamba_cache_mode() -> None:
    from vllm.model_executor.models.config import MambaModelConfig

    orig = MambaModelConfig.verify_and_update_config.__func__

    def verify_and_update_config(cls, vllm_config) -> None:
        orig(cls, vllm_config)
        cache_config = vllm_config.cache_config
        if not _prefix_caching_disabled(vllm_config):
            return
        # The platform then aligns mamba_block_size to the attention block size.
        logger.info(
            "Mamba align patch: prefix caching disabled, overriding "
            "mamba_cache_mode %r -> 'align' (mamba_block_size=%s)",
            cache_config.mamba_cache_mode,
            cache_config.mamba_block_size,
        )
        cache_config.mamba_cache_mode = "align"

    MambaModelConfig.verify_and_update_config = classmethod(verify_and_update_config)


def _patch_mamba_block_size_validator() -> None:
    from pydantic.dataclasses import rebuild_dataclass
    from vllm.config import VllmConfig

    validators = VllmConfig.__pydantic_decorators__.model_validators
    decorator = validators["validate_mamba_block_size"]
    orig = decorator.func

    def validate_mamba_block_size(self):
        if (
            self.model_config is not None
            and _prefix_caching_disabled(self)
            and self.cache_config.mamba_cache_mode == "align"
        ):
            logger.info_once(
                "Mamba align patch: prefix caching disabled, skipping "
                "validate_mamba_block_size (mamba_block_size=%s, max_model_len=%d)",
                self.cache_config.mamba_block_size,
                self.model_config.max_model_len,
            )
            return self
        return orig(self)

    # Pydantic compiles validators into the schema, so rebuild it.
    validators["validate_mamba_block_size"] = dataclasses.replace(
        decorator, func=validate_mamba_block_size
    )
    rebuild_dataclass(VllmConfig, force=True)


def _force_external() -> bool:
    """Every KV block must come from the connector, not the local prefix cache."""
    return os.getenv("KVSHRINK_FORCE_EXTERNAL", "0") == "1"


def _takes_max_cache_hit_length(func) -> bool:
    """Whether a vLLM prefix-lookup method accepts the 0.33 `max_cache_hit_length` argument."""
    return "max_cache_hit_length" in inspect.signature(func).parameters


def _patch_force_external() -> None:
    """Zero the local prefix lookup so the connector supplies the whole prefix.

    Prefix caching stays on, so vLLM still hashes blocks and still produces the
    mamba boundary hand-offs the connector saves.
    """
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    orig_connector = KVCacheManager.get_computed_blocks_for_connector
    orig = KVCacheManager.get_computed_blocks
    # vLLM 0.32 and older take only the request; 0.33 added max_cache_hit_length.
    # Forward the extra argument only where the original accepts it.
    connector_takes_length = _takes_max_cache_hit_length(orig_connector)
    plain_takes_length = _takes_max_cache_hit_length(orig)

    def get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
        if _force_external():
            return self.empty_kv_cache_blocks, 0, 0, False
        if connector_takes_length:
            return orig_connector(self, request, max_cache_hit_length)
        return orig_connector(self, request)

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        if _force_external():
            return self.empty_kv_cache_blocks, 0, 0
        if plain_takes_length:
            return orig(self, request, max_cache_hit_length)
        return orig(self, request)

    KVCacheManager.get_computed_blocks_for_connector = get_computed_blocks_for_connector
    KVCacheManager.get_computed_blocks = get_computed_blocks
    logger.info(
        "KVShrink force-external patch registered (active when "
        "KVSHRINK_FORCE_EXTERNAL=1): KVCacheManager local prefix lookup disabled"
    )


def per_layer_hooked_classes() -> frozenset[type]:
    """Classes whose attention forward already carries the per-layer hook."""
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

    classes = {Attention, MLAAttention}
    for module_name, class_name in (
        ("vllm.models.qwen4_exp.nvidia.qsa", "Qwen4ExpQSAAttention"),
        ("vllm.models.kimi_k3.nvidia.mla", "MultiHeadLatentAttention"),
    ):
        module = sys.modules.get(module_name)
        cls = getattr(module, class_name, None)
        if cls is not None:
            classes.add(cls)
    return frozenset(classes)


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
    """Call once the model is built; the worker connector does this."""
    _patch_qsa_per_layer()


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
    logger.info("Kimi-K3 MLA KV transfer hook registered")


def register() -> None:
    from vllm.model_executor.models.config import MambaModelConfig

    if getattr(MambaModelConfig, "_mamba_align_patched", False):
        return
    _patch_mamba_cache_mode()
    _patch_mamba_block_size_validator()
    MambaModelConfig._mamba_align_patched = True
    _patch_force_external()
    logger.info(
        "Mamba align patch registered: MambaModelConfig.verify_and_update_config, "
        "VllmConfig.validate_mamba_block_size"
    )
