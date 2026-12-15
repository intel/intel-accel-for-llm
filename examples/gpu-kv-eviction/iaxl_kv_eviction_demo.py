#!/usr/bin/env python3
"""Replay a deterministic GPU prefix eviction workload against one vLLM server.

Run once per server configuration, on an idle, freshly started server.
Defaults target Qwen2.5-72B with a 32,768-token GPU KV pool.
"""
import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

METRIC = re.compile(r"^(vllm:[\w:]+)(?:\{.*\})?\s+(\S+)")
COUNTERS = {
    "gpu_hit_tokens": "vllm:prefix_cache_hits_total",
    "external_hit_tokens": "vllm:external_prefix_cache_hits_total",
}
GPU_USAGE = "vllm:kv_cache_usage_perc"


def open_url(url, timeout, payload=None, api_key=None):
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if payload is not None:
        headers.update({"Content-Type": "application/json", "Accept": "text/event-stream"})
        payload = json.dumps(payload).encode()
    return urlopen(Request(url, data=payload, headers=headers), timeout=timeout)


def complete(args, prompt):
    payload = {
        "model": args.model,
        "prompt": prompt,
        "stream": True,
        "max_tokens": args.output_tokens,
        "temperature": 0,
        "ignore_eos": True,
    }
    started = time.perf_counter()
    first_text = None
    request_id = None
    done = False
    with open_url(args.url + "/v1/completions", args.timeout, payload, args.api_key) as stream:
        request_id = stream.headers.get("X-Request-Id")
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            received = time.perf_counter()
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            request_id = event.get("id") or request_id
            if first_text is None and any(choice.get("text") for choice in event.get("choices", [])):
                first_text = received
    if not done or first_text is None:
        raise RuntimeError(f"Incomplete completion stream or no generated text ({request_id})")
    return {"ttft_ms": round((first_text - started) * 1000, 2), "request_id": request_id}


def snapshot(args, name):
    with open_url(args.url + "/metrics", args.timeout, api_key=args.api_key) as response:
        raw = response.read().decode()
    (args.output / f"{name}.prom").write_text(raw, encoding="utf-8")
    values = {}
    for line in raw.splitlines():
        match = METRIC.match(line)
        if match:
            metric, value = match.groups()
            if metric == GPU_USAGE:
                values[metric] = max(values.get(metric, 0), float(value))
            elif metric in COUNTERS.values():
                values[metric] = values.get(metric, 0) + float(value)
    return values


def host_status(args, name):
    if args.host_status_url:
        try:
            with open_url(args.host_status_url, min(args.timeout, 10)) as response:
                raw = response.read().decode()
        except OSError as error:
            print(f"Host status unavailable at {name}: {error}", flush=True)
        else:
            (args.output / f"{name}.host.txt").write_text(raw, encoding="utf-8")


def probe(args, name, prompt):
    before = snapshot(args, f"{name}_before")
    result = complete(args, prompt)
    time.sleep(args.metrics_settle)
    after = snapshot(args, f"{name}_after")
    for label, metric in COUNTERS.items():
        if metric in before and metric in after and after[metric] >= before[metric]:
            result[label] = int(after[metric] - before[metric])
        else:
            result[label] = None
    result["gpu_used_fraction_after"] = after.get(GPU_USAGE)
    print(name, json.dumps(result), flush=True)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--host-status-url", help="IAXL /v1/cache/status URL")
    parser.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-tokens", type=int, default=4096)
    parser.add_argument("--other-users", type=int, default=12)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--metrics-settle", type=float, default=1.0,
                        help="Seconds to allow metrics to update after each probe")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if (args.history_tokens < 32 or not 1 <= args.other_users <= 10_000
            or args.output_tokens < 1 or args.metrics_settle < 0 or args.timeout <= 0):
        parser.error("Need history >=32, 1–10000 other users, positive output/timeout, and settle >=0")
    args.url = args.url.rstrip("/")
    args.api_key = os.getenv("VLLM_API_KEY")
    return args


def run(args):
    args.output.mkdir()
    rng = random.Random(args.seed)
    # Distinct first token per user. IDs are within the Qwen2.5 base vocabulary.
    # Random following tokens model distinct histories without re-tokenization.
    histories = [
        [1000 + user] + [rng.randrange(20000, 30000) for _ in range(args.history_tokens - 1)]
        for user in range(args.other_users + 1)
    ]
    returning_agent = histories[0]
    host_status(args, "before_warmup")
    complete(args, returning_agent + [30000] * 16)
    warm = probe(args, "immediate_return", returning_agent + [30001] * 16)
    print(f"Replaying {args.other_users} other users sequentially", flush=True)
    for history in histories[1:]:
        complete(args, history + [30000] * 16)
    host_status(args, "after_churn")
    cold = probe(args, "return_after_churn", returning_agent + [30002] * 16)
    host_status(args, "after_return")
    summary = {
        "model": args.model,
        "seed": args.seed,
        "history_tokens": args.history_tokens,
        "other_users": args.other_users,
        "other_user_history_tokens": args.history_tokens * args.other_users,
        "output_tokens": args.output_tokens,
        "immediate_return": warm,
        "return_after_churn": cold,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        run(parse_args())
    except HTTPError as error:
        raise SystemExit(f"HTTP {error.code} from {error.url}: {error.read().decode(errors='replace')}")
    except (URLError, OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Demo failed: {error}")
