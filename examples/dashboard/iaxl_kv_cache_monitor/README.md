# IAXL KV cache monitor

Start vLLM with KVShrink using the [GPU KV eviction example](../../gpu-kv-eviction/README.md#2-start-vllm-with-kvshrink).
From the repository root in a second host terminal, enter the running
container and start the monitor:

```bash
docker exec -it -w "$PWD" iaxl.kv-eviction bash
python3 examples/dashboard/iaxl_kv_cache_monitor/iaxl_kv_cache_monitor.py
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
