# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Configuration policy for KVShrink asynchronous KV loading."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class AsyncLoadConfig:
    """Token budgets and leading-layer count for KV loading."""

    load_token_budget: int
    prefetch_budget_ratio: float
    early_start_layers: int
    put_drain_low_free_ratio: float


def build_async_load_config(
    load_token_budget: int,
    prefetch_budget_ratio: float,
    early_start_layers: int,
    put_drain_low_free_ratio: float,
    num_layers: int,
) -> AsyncLoadConfig:
    """Validate async-load settings and build the config."""
    if load_token_budget <= 0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET must be > 0, got "
            f"{load_token_budget}"
        )
    if not math.isfinite(prefetch_budget_ratio) or prefetch_budget_ratio < 0.0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO must be a finite "
            f"number >= 0, got {prefetch_budget_ratio}"
        )
    if early_start_layers != -1 and not 1 <= early_start_layers < num_layers:
        raise ValueError(
            "KVSHRINK_VLLM_KV_EARLY_START_LAYERS must be -1 or in "
            f"[1, {num_layers}), got {early_start_layers}"
        )
    if not 0.0 <= put_drain_low_free_ratio < 1.0:
        raise ValueError(
            "KVSHRINK_VLLM_KV_PUT_DRAIN_LOW_FREE_RATIO must be in [0, 1), got "
            f"{put_drain_low_free_ratio}"
        )
    return AsyncLoadConfig(
        load_token_budget=load_token_budget,
        prefetch_budget_ratio=prefetch_budget_ratio,
        early_start_layers=early_start_layers,
        put_drain_low_free_ratio=put_drain_low_free_ratio,
    )


def load_async_load_config_from_env(
    num_layers: int,
    environ: Mapping[str, str] | None = None,
) -> AsyncLoadConfig:
    """Load async KV settings exported by ``setvars.sh``.

    No defaults are supplied here. This keeps ``setvars.sh`` as the single
    source of runtime defaults and makes missing configuration explicit.
    """
    source = os.environ if environ is None else environ

    def required(name: str) -> str:
        try:
            value = source[name]
        except KeyError as error:
            raise ValueError(
                f"{name} must be set; source setvars.sh before starting vLLM"
            ) from error
        if not value:
            raise ValueError(f"{name} must not be empty")
        return value

    def required_int(name: str) -> int:
        value = required(name)
        try:
            return int(value)
        except ValueError as error:
            raise ValueError(f"{name} must be an integer, got {value!r}") from error

    def required_float(name: str) -> float:
        value = required(name)
        try:
            return float(value)
        except ValueError as error:
            raise ValueError(f"{name} must be a float, got {value!r}") from error

    return build_async_load_config(
        load_token_budget=required_int("KVSHRINK_VLLM_KV_LOAD_TOKEN_BUDGET"),
        prefetch_budget_ratio=required_float(
            "KVSHRINK_VLLM_KV_PREFETCH_BUDGET_RATIO"
        ),
        early_start_layers=required_int("KVSHRINK_VLLM_KV_EARLY_START_LAYERS"),
        put_drain_low_free_ratio=required_float(
            "KVSHRINK_VLLM_KV_PUT_DRAIN_LOW_FREE_RATIO"
        ),
        num_layers=num_layers,
    )
