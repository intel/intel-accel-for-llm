# SPDX-License-Identifier: Apache-2.0
"""Check that this vLLM build still exposes everything KVShrink depends on.

Run it inside the image whose vLLM you are about to target::

    docker run --rm -v "$PWD:/w" -w /w vllm/vllm-openai:X python3 tests/check_vllm_compat.py

Two kinds of check. The symbol table catches renames and removals, which is how
``KVConnectorBase_V1`` became ``KVConnectorBaseType``. The order checks parse the
model sources and pin the call orders the per-layer patches rely on: a bracket is
only correct if it opens before the first read of the caches it covers, and that
property lives in the model code, not in an interface.

Exit status is 0 when every check passes. Missing symbols are printed with the
names we would accept, so a rename shows up as a concrete fix rather than a
stack trace at runtime.
"""

from __future__ import annotations

import ast
import importlib
import sys
from typing import Iterable

# (module, accepted names). The first name that exists wins: an upstream rename
# is absorbed here instead of at every import site.
SYMBOLS: dict[str, tuple[str, ...]] = {
    "vllm.distributed.kv_transfer": (
        "KVConnectorBase_V1",
        "KVConnectorBaseType",
    ),
    "vllm.v1.kv_cache_interface": (
        "KVCacheSpec",
        "MLAAttentionSpec",
        "MambaSpec",
        "AttentionSpec",
    ),
    "vllm.compilation.breakable_cudagraph": ("eager_break_during_capture",),
    "vllm.model_executor.layers.attention.kv_transfer_utils": (
        "maybe_transfer_kv_layer",
    ),
    "vllm.model_executor.layers.attention.attention": ("get_attention_context",),
    "vllm.config": ("VllmConfig",),
    "vllm.model_executor.layers.attention_layer_base": ("AttentionLayerBase",),
}

# A per-layer hook may only be placed where every read of the caches it covers
# happens inside the bracket. Each entry names a method and two calls whose order
# decides that: `first` must run before `second` for the hook to be correct.
ORDER_CHECKS: tuple[dict[str, str], ...] = (
    {
        "module": "vllm.model_executor.layers.mla",
        "class": "MultiHeadLatentAttentionWrapper",
        "method": "forward",
        "first": "indexer",
        "second": "mla_attn",
        "why": "the attention hook covers the indexer cache only if the indexer "
               "has not read it yet when the bracket opens",
    },
)


def _resolve(module: str, names: Iterable[str]) -> tuple[str | None, str]:
    """Return the first name that exists, or a reason it could not be found."""
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - a broken module is a check result
        return None, f"cannot import ({type(exc).__name__}: {exc})"
    for name in names:
        if hasattr(mod, name):
            return name, ""
    return None, f"none of {list(names)} present"


def _self_calls(method: ast.AST) -> list[tuple[int, str]]:
    """Method calls on ``self`` inside one function, in source order."""
    calls: list[tuple[int, str]] = []
    for node in ast.walk(method):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ):
            calls.append((node.lineno, node.func.attr))
    calls.sort()
    return calls


def _find_method(source: str, class_name: str, method: str) -> ast.AST | None:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method:
                    return item
    return None


def check_symbols() -> list[str]:
    failures = []
    for module, names in SYMBOLS.items():
        found, why = _resolve(module, names)
        if found is None:
            failures.append(f"symbol {module}: {why}")
        else:
            print(f"  ok   {module}.{found}")
    return failures


def check_orders() -> list[str]:
    failures = []
    for spec in ORDER_CHECKS:
        label = f"{spec['module']}:{spec['class']}.{spec['method']}"
        try:
            mod = importlib.import_module(spec["module"])
            source = open(mod.__file__, encoding="utf-8").read()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"order {label}: cannot read source ({type(exc).__name__})")
            continue
        method = _find_method(source, spec["class"], spec["method"])
        if method is None:
            failures.append(f"order {label}: class or method not found")
            continue
        calls = _self_calls(method)
        names = [name for _, name in calls]
        if spec["first"] not in names or spec["second"] not in names:
            failures.append(
                f"order {label}: expected calls to {spec['first']} and "
                f"{spec['second']}, found {names}"
            )
            continue
        first_at = names.index(spec["first"])
        second_at = names.index(spec["second"])
        if first_at > second_at:
            failures.append(
                f"order {label}: {spec['first']} now runs after {spec['second']}; "
                f"{spec['why']}"
            )
        else:
            print(f"  ok   {label}: {spec['first']} before {spec['second']}")
    return failures


def main() -> int:
    print("symbols:")
    failures = check_symbols()
    print("call orders:")
    failures += check_orders()
    if failures:
        print(f"\n{len(failures)} check(s) failed:")
        for line in failures:
            print(f"  FAIL {line}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
