# GPU KV eviction sample

See how IAXL recovers a user's prefix from host memory after sequential
requests from other users displace it from the GPU cache. Keep **GPU
prefix caching enabled** for both runs.

In one 900-user comparison, **QAT + DSA reduced post-eviction TTFT by
36.5% (1.58× speedup)**.

1. Run the benchmark with QAT and DSA off.
2. **Restart vLLM** with QAT and DSA on, then rerun the same workload and
   seed. [Compare the post-churn host hits and TTFT](#4-run-and-compare-the-benchmark).

## GPU eviction and host recovery

```mermaid
flowchart TD
    Start["Run 1 with QAT and DSA off"]
    Restart["Restart vLLM with QAT and DSA on for run 2"]
    Warm["Warm User A and verify a GPU hit"]
    Churn["Send 900 distinct user histories sequentially"]
    Return["Resend User A's original prefix"]
    GPU{"GPU prefix hit?"}
    Host{"IAXL host prefix hit?"}
    Retained["Prefix still in GPU cache"]
    Recover["Recover from host and record TTFT"]
    Recompute["Recompute missing prefix tokens"]
    Compare["Compare matching host-hit probes"]
    Result["Observed 1.58× post-eviction TTFT speedup"]

    Start --> Warm
    Restart --> Warm
    Warm --> Churn --> Return --> GPU
    GPU -->|"Yes"| Retained
    GPU -->|"No"| Host
    Host -->|"Yes"| Recover
    Host -->|"No"| Recompute
    Recover --> Compare --> Result
```

## 1. Start the Docker container

Complete the [IAXL host setup](../../README.md#host-setup) on your CUDA host.
This example uses Qwen2.5-72B-Instruct on eight NVIDIA B200 GPUs.
From the repository root on the host, run the following. Select the
`IAXL_QATLIB_VERSION` that matches the host's `qatmgr`. This example uses
24.02.0 with the in-tree QAT driver. Check that `nvidia-smi -L` lists the
GPUs and that `docker info` lists the `nvidia` runtime.

```bash
DEVICE=cuda IAXL_QATLIB=intree IAXL_QATLIB_VERSION=24.02.0 \
    IAXL_DEV_DOCKER_IMAGE=vllm-iaxl-dev:1.6.0-qat24.02 \
    CONTAINER_NAME=iaxl.kv-eviction \
    MODEL=Qwen/Qwen2.5-72B-Instruct TP_SIZE=8 \
    ./start.sh
```

Keep the container shell open. `start.sh` uses the checkout's
`_data/hf_home` as the Hugging Face cache. If the model is cached under
`~/.cache/huggingface`, create this local recipe and add
`IAXL_RECIPE=_data/local-hf-cache-recipe` and
`IAXL_HOST_HF_CACHE="$(realpath -e "$HOME/.cache/huggingface")"` to the
host launch command above:

```bash
mkdir -p _data/local-hf-cache-recipe
cat > _data/local-hf-cache-recipe/setvars.post.sh <<'EOF'
if [[ "${IAXL_IN_CONTAINER:-0}" != 1 ]]; then
    DOCKER_RUN_ARGS+=(
        --mount "type=bind,source=${IAXL_HOST_HF_CACHE:?Set the host cache path},target=/_data/hf_home"
    )
fi
EOF
```

## 2. Start vLLM with KVShrink

Inside the container, define the launch helper and run the baseline with
QAT, DSA, and KV compression disabled. Native GPU prefix caching and the
IAXL host cache are enabled in both configurations.

```bash
mkdir -p _data/b200-bench

serve_eviction() {
    local mode="$1" accel="$2"
    env -u VLLM_SERVE_CMDLINE_ARGS \
        DP_SIZE=1 PORT=8000 MAX_MODEL_LEN=16384 BLOCK_SIZE=16 \
        VLLM_ENABLE_PREFIX_CACHING=1 \
        VLLM_SERVE_EXTRA_ARGS='--kv-cache-metrics --kv-cache-metrics-sample 1.0' \
        IAXL_DSA_GD_ENABLE="$accel" IAXL_QAT_ZIP_ENABLE="$accel" \
        IAXL_KV_COMPRESSION="$accel" IAXL_IAA_ZIP_ENABLE=0 IAXL_CPU_ZIP_ENABLE=0 \
        ./examples/kvshrink-vllm-serve.sh 2>&1 |
        tee "_data/b200-bench/${mode}-server.log"
}

serve_eviction no-qat-dsa 0
```

After completing the baseline benchmark in [step 4](#4-run-and-compare-the-benchmark),
**stop vLLM with Ctrl+C and restart it** in the same shell with the accelerated
configuration. Keep the container running:

```bash
serve_eviction qat-dsa 1
```

Check the startup log for the QAT devices and DSA work queues. The launcher
leaves the GPU KV pool uncapped. Use the same eviction metric sampling
settings in both runs when comparing TTFT.

## 3. Open the monitor

From the repository root in a second host terminal, enter the running
container and start the monitor:

```bash
docker exec -it -w "$PWD" iaxl.kv-eviction bash
python3 examples/gpu-kv-eviction/iaxl_kv_cache_monitor.py
```

From your workstation, forward the monitor port to the serving host:

```bash
ssh -N -L 8088:127.0.0.1:8088 user@serving-host
```

Open [http://127.0.0.1:8088](http://127.0.0.1:8088). To access the monitor
directly on a trusted network, start it with `--bind 0.0.0.0` and open
port 8088 on the serving host. The monitor has no authentication. It
reads vLLM metrics on port 8000 and host-cache status on port 18700.

![IAXL monitor during churn with GPU eviction activity and eight host cache ranks](iaxl-kv-cache-monitor.webp)

The screenshot was captured during churn, before the returning user
triggered a host-cache hit. GPU eviction observations follow vLLM's sampling
rate. Host evictions are reported separately for each rank.

## 4. Run and compare the benchmark

Use another container shell. Wait for both endpoints and check the startup
log for `GPU KV cache size`. Before each independent run, restart vLLM and
verify the status endpoint shows zero cache groups on all ranks.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:18700/v1/cache/status
```

For the measured 3,176,672-token GPU KV pool, 900 distinct 4,096-token
histories supply about 16% more history tokens than fit in the pool. For a
different pool size, adjust `--other-users` to send more distinct history
tokens than the reported capacity. Use the same workload and seed for both
configurations.

```bash
mode=no-qat-dsa # Change to qat-dsa after restarting the server with acceleration
run="_data/b200-bench/${mode}-$(date +%Y%m%d-%H%M%S)"
python3 examples/gpu-kv-eviction/iaxl_kv_eviction_demo.py \
    --other-users 900 --seed 42 --output "$run" \
    --host-status-url http://127.0.0.1:18700/v1/cache/status
```

### Compare the two results

Open `summary.json` from each run and check these fields before comparing
latency:

| Probe | `gpu_hit_tokens` | `external_hit_tokens` | What it verifies |
| --- | ---: | ---: | --- |
| `immediate_return` | 4,096 | 0 | The prefix was warm in GPU memory. |
| `return_after_churn` | 0 | 4,096 | IAXL recovered the prefix after GPU eviction. |

Compare `return_after_churn.ttft_ms` only when both runs show the expected
host recovery. Calculate the speedup as **baseline TTFT ÷ accelerated
TTFT**. Calculate the percentage reduction as
**(1 − accelerated TTFT ÷ baseline TTFT) × 100**.

If a run records a GPU hit or a host miss after churn, use its raw metric
snapshots and host-cache status to diagnose the cache path. Restart the
server and rerun the benchmark from an empty cache before comparing again.
The observed speedup comes from one probe per configuration. For repeated
measurements, restart vLLM before each run and compare the median TTFT of
matching host-hit probes.

<details>
<summary>Optional short run with a capped GPU cache</summary>

Use this variant to check the GPU-only and GPU + IAXL paths with a smaller
workload. Run from the repository root inside the development container.
Keep the same vLLM build, model, TP size, KV dtype, and block cap in both
configurations. Stop the active server before switching configurations.

For the GPU-only run, start vLLM directly:

```bash
vllm serve Qwen/Qwen2.5-72B-Instruct \
    --trust-remote-code --tensor-parallel-size 8 --port 8000 \
    --max-model-len 8192 --gpu-memory-utilization 0.8 \
    --enable-prefix-caching --block-size 16 --num-gpu-blocks-override 2048 \
    --kv-cache-metrics --kv-cache-metrics-sample 1.0
```

In another container shell, run the client after vLLM is ready:

```bash
python3 examples/gpu-kv-eviction/iaxl_kv_eviction_demo.py \
    --other-users 12 --seed 42 --output "_data/b200-bench/gpu-only-short-$(date +%Y%m%d-%H%M%S)"
```

For the KVShrink run, use the same cap and disable accelerators for the
initial host recovery comparison:

```bash
env -u VLLM_SERVE_CMDLINE_ARGS \
    MODEL=Qwen/Qwen2.5-72B-Instruct TP_SIZE=8 DP_SIZE=1 PORT=8000 \
    MAX_MODEL_LEN=8192 BLOCK_SIZE=16 VLLM_ENABLE_PREFIX_CACHING=1 \
    VLLM_SERVE_EXTRA_ARGS='--num-gpu-blocks-override 2048 --kv-cache-metrics --kv-cache-metrics-sample 1.0' \
    IAXL_DSA_GD_ENABLE=0 IAXL_QAT_ZIP_ENABLE=0 IAXL_KV_COMPRESSION=0 \
    IAXL_IAA_ZIP_ENABLE=0 IAXL_CPU_ZIP_ENABLE=0 \
    ./examples/kvshrink-vllm-serve.sh
```

```bash
python3 examples/gpu-kv-eviction/iaxl_kv_eviction_demo.py \
    --other-users 12 --seed 42 --output "_data/b200-bench/gpu-plus-iaxl-short-$(date +%Y%m%d-%H%M%S)" \
    --host-status-url http://127.0.0.1:18700/v1/cache/status
```

Confirm both server logs report about 32,768 GPU KV tokens. That is about
1.25 GiB of BF16 KV payload per GPU for this model at TP=8. The 12 users
touch 49,152 distinct history tokens. Compare post-churn TTFT after
confirming GPU misses in both configurations and a host hit in the IAXL run.

A `null` hit count means the client could not calculate a counter delta.
Check the saved `.prom` snapshots and search for the final probe's request
ID in the server log. The GPU usage gauge can fall between requests. Use
the GPU eviction counter for workload-wide eviction activity and the probe
hit counts to verify which cache served the returning user's prefix.

</details>
