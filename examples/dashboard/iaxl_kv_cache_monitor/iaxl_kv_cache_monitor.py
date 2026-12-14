#!/usr/bin/env python3
"""Serve a read-only dashboard for vLLM GPU KV and IAXL host-cache metrics.

Run inside the IAXL container while vLLM is serving:

    python3 examples/dashboard/iaxl_kv_cache_monitor/iaxl_kv_cache_monitor.py

Open http://127.0.0.1:8088 on the serving host. From a workstation, use
`ssh -N -L 8088:127.0.0.1:8088 SYS03` and open the same URL locally.

For GPU eviction counts, append these options to VLLM_SERVE_EXTRA_ARGS
before starting vLLM: --kv-cache-metrics --kv-cache-metrics-sample 1.0
Keep the sampling setting consistent when comparing benchmark runs.
The monitor needs only Python's standard library.
"""

import argparse
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen


GPU_METRICS = {
    "vllm:kv_cache_usage_perc": "usage",
    "vllm:prefix_cache_hits_total": "gpu_hits",
    "vllm:external_prefix_cache_hits_total": "host_hits",
    "vllm:kv_block_lifetime_seconds_count": "evictions",
}
SAMPLE = re.compile(r"^(vllm:[\w:]+)(?:\{.*\})?\s+(\S+)")


def fetch(url):
    with urlopen(url, timeout=3) as response:
        return response.read().decode()


def gpu_metrics(body):
    values = {}
    for line in body.splitlines():
        match = SAMPLE.match(line)
        if match and match[1] in GPU_METRICS:
            key = GPU_METRICS[match[1]]
            value = float(match[2])
            if math.isfinite(value):
                values.setdefault(key, []).append(value)
    if not values:
        raise ValueError("vLLM did not return recognized GPU KV metrics")
    return {key: max(samples) if key == "usage" else sum(samples)
            for key, samples in values.items()}


def host_ranks(value):
    if isinstance(value, list):
        for item in value:
            yield from host_ranks(item)
    elif isinstance(value, dict):
        if "group_count" in value and "evictions" in value:
            yield {key: value.get(key) for key in (
                "rank", "persist_dir", "usage_pct", "group_count", "evictions",
                "current_bytes", "capacity_bytes", "compression",
            )}
        else:
            for item in value.values():
                yield from host_ranks(item)


def host_metrics(body):
    ranks = list(host_ranks(json.loads(body)))
    if not ranks:
        raise ValueError("IAXL status did not contain per-rank cache metrics")
    return ranks


def read_source(url, parse):
    try:
        return {"data": parse(fetch(url))}
    except (OSError, ValueError, RecursionError) as exc:
        return {"error": str(exc)}


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IAXL KV Cache Monitor</title>
<style>
:root{color-scheme:light;font:16px system-ui,sans-serif;color:#182630;background:#eef3f6}
*{box-sizing:border-box}body{margin:0}main{max-width:1160px;margin:auto;padding:36px 24px}
header{display:flex;justify-content:space-between;align-items:baseline;gap:18px;flex-wrap:wrap;margin-bottom:26px}
h1,h2{margin:0;font-weight:650}h1{font-size:clamp(27px,5vw,40px);letter-spacing:-.04em}h2{font-size:19px}
small,.note,#updated{color:#4b6170;font-size:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.card,section{background:white;border:1px solid #d2dee5;border-radius:12px;padding:18px}
.card strong{display:block;font-size:30px;font-variant-numeric:tabular-nums;margin:.3em 0 .12em}
section{margin-top:14px}.note{margin:8px 0 0}.error{color:#a32424}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;margin-top:10px;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e0e8ec;padding:9px;text-align:right}th:first-child,td:first-child{text-align:left}
progress{accent-color:#167366;width:85px;vertical-align:middle;margin-right:8px}
svg{display:block;width:100%;height:116px;margin-top:12px;background:#f5f9fb;border-radius:6px}
</style>
<main>
<header><h1>IAXL KV Cache Monitor</h1><span id="updated" role="status">Connecting…</span></header>
<div class="grid">
  <div class="card"><small>GPU block evictions observed</small><strong id="evictions">—</strong><small id="delta"></small></div>
  <div class="card"><small>GPU KV blocks in use</small><strong id="usage">—</strong><small>Current engine usage</small></div>
  <div class="card"><small>GPU prefix-hit tokens</small><strong id="gpu_hits">—</strong><small>Cumulative</small></div>
  <div class="card"><small>External prefix-hit tokens</small><strong id="host_hits">—</strong><small>Cumulative</small></div>
</div>
<section aria-labelledby="trend-title">
  <h2 id="trend-title">GPU eviction activity</h2>
  <p id="gpu-status" class="note"></p>
  <svg viewBox="0 0 840 116" preserveAspectRatio="none" role="img" aria-label="GPU evictions per second over the last two minutes">
    <path d="M0 108H840" stroke="#bfccd2"/><path id="trend" fill="none" stroke="#167366" stroke-width="2" vector-effect="non-scaling-stroke"/>
  </svg>
  <p id="trend-scale" class="note">Last two minutes</p>
</section>
<section aria-labelledby="host-title">
  <h2 id="host-title">IAXL host cache by rank</h2>
  <p id="host-status" class="note"></p>
  <div class="scroll"><table>
    <thead><tr><th scope="col">Rank</th><th scope="col">Pool used</th><th scope="col">Held / capacity (GiB)</th><th scope="col">Groups</th><th scope="col">Host evictions</th><th scope="col">Compression</th></tr></thead>
    <tbody id="ranks"></tbody>
  </table></div>
</section>
</main>
<script>
const element = id => document.getElementById(id);
const number = new Intl.NumberFormat(undefined, {maximumFractionDigits: 1});
const fmt = value => Number.isFinite(value) ? number.format(value) : '—';
const gib = bytes => Number.isFinite(bytes) ? fmt(bytes / 2 ** 30) : '—';
const history = [];
let previous = null;

function updateGpu(source, now) {
  const data = source.data || {};
  for (const key of ['evictions', 'gpu_hits', 'host_hits'])
    element(key).textContent = fmt(data[key]);
  element('usage').textContent = Number.isFinite(data.usage) ? fmt(100 * data.usage) + '%' : '—';
  const count = data.evictions;
  let delta = null;
  let rate = null;
  if (Number.isFinite(count) && previous) {
    if (count >= previous.count && now > previous.time) {
      delta = count - previous.count;
      rate = delta * 1000 / (now - previous.time);
    } else {
      history.length = 0;
    }
  }
  previous = Number.isFinite(count) ? {count, time: now} : null;
  element('delta').textContent = delta === null ? '' : '+' + fmt(delta) + ' since last sample';
  const status = element('gpu-status');
  status.textContent = source.error || (Number.isFinite(count)
    ? 'GPU eviction count reflects the server’s configured sampling rate.'
    : 'GPU eviction metrics unavailable. Start vLLM with --kv-cache-metrics.');
  status.classList.toggle('error', Boolean(source.error));
  history.push({time: now, rate});
  while (history[0].time < now - 120000) history.shift();
  const max = Math.max(1, ...history.map(point => point.rate ?? 0));
  let connected = false;
  let path = '';
  for (const point of history) {
    if (point.rate === null) { connected = false; continue; }
    const x = 840 * (point.time - now + 120000) / 120000;
    const y = 108 - 100 * point.rate / max;
    path += (connected ? ' L' : ' M') + x + ' ' + y;
    connected = true;
  }
  element('trend').setAttribute('d', path);
  element('trend-scale').textContent = 'Last two minutes · 0–' + fmt(max) + ' observed evictions/s';
}

function updateHost(source) {
  const tbody = element('ranks');
  tbody.replaceChildren();
  const status = element('host-status');
  const ranks = source.data || [];
  status.textContent = source.error || ranks.length + ' ranks reporting';
  status.classList.toggle('error', Boolean(source.error));
  ranks.forEach((data, index) => {
    const row = tbody.insertRow();
    const rank = data.rank ?? data.persist_dir?.match(/rank[_-]?(\d+)$/i)?.[1] ?? index;
    row.insertCell().textContent = 'Rank ' + rank;
    const usage = row.insertCell();
    if (Number.isFinite(data.usage_pct)) {
      const bar = document.createElement('progress');
      bar.max = 100;
      bar.value = data.usage_pct;
      bar.setAttribute('aria-label', 'Rank ' + rank + ' pool usage');
      usage.append(bar, fmt(data.usage_pct) + '%');
    } else {
      usage.textContent = '—';
    }
    row.insertCell().textContent = gib(data.current_bytes) + ' / ' + gib(data.capacity_bytes);
    row.insertCell().textContent = fmt(data.group_count);
    row.insertCell().textContent = fmt(data.evictions);
    row.insertCell().textContent = data.compression === true ? 'On' : data.compression === false ? 'Off' : '—';
  });
}

async function poll() {
  try {
    const response = await fetch('/api/metrics', {cache: 'no-store'});
    if (!response.ok) throw new Error('Monitor returned HTTP ' + response.status);
    const data = await response.json();
    updateGpu(data.gpu, performance.now());
    updateHost(data.host);
    element('updated').textContent = 'Updated ' + new Date().toLocaleTimeString();
  } catch (error) {
    const source = {error: error.message};
    updateGpu(source, performance.now());
    updateHost(source);
    element('updated').textContent = 'Disconnected';
  }
  setTimeout(poll, 2000);
}
poll();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--gpu-url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--host-url", default="http://127.0.0.1:18700/v1/cache/status")
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, content_type, body):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.reply("text/html; charset=utf-8", PAGE.encode())
            elif self.path == "/api/metrics":
                gpu = pool.submit(read_source, args.gpu_url, gpu_metrics)
                host = pool.submit(read_source, args.host_url, host_metrics)
                data = {"gpu": gpu.result(), "host": host.result()}
                self.reply("application/json", json.dumps(data, allow_nan=False).encode())
            else:
                self.send_error(404)

        def log_message(self, format, *values):
            pass

    with ThreadPoolExecutor(max_workers=4) as pool:
        with ThreadingHTTPServer((args.bind, args.port), Handler) as server:
            print(f"IAXL KV Cache Monitor listening on http://{args.bind}:{server.server_port}",
                  flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
