"""
Load test for the OCR API: how many requests per second can this machine handle?

    python bench.py --key YOUR_KEY --file sample.jpg
    python bench.py --key YOUR_KEY --file scan.pdf --concurrency 32 --requests 300

Caching is turned off for the test (use_cache=false) so every request does real OCR.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections import Counter
from pathlib import Path

import httpx


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--file", required=True, type=Path)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--cache", action="store_true", help="allow cached results (measures cache speed)")
    args = ap.parse_args()

    data = args.file.read_bytes()
    url = f"{args.url.rstrip('/')}/v1/ocr"
    params = {"lang": args.lang, "use_cache": str(args.cache).lower()}
    headers = {"X-API-Key": args.key}

    latencies: list[float] = []
    server_ms: list[float] = []
    statuses: Counter = Counter()
    queue: asyncio.Queue = asyncio.Queue()
    for i in range(args.requests):
        queue.put_nowait(i)

    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(headers=headers, timeout=300, limits=limits) as client:
        health = (await client.get(f"{args.url.rstrip('/')}/v1/health")).json()
        print(f"Server: {health.get('workers')} worker(s) x {health.get('cpu_threads')} thread(s)")
        print(f"        {health.get('machine', '')}")
        print(f"Test  : {args.requests} requests, {args.concurrency} at a time, "
              f"file {args.file.name} ({len(data) / 1024:.0f} KB)\n")

        # one warm-up request
        await client.post(url, params=params, files={"file": (args.file.name, data)})

        async def worker() -> None:
            while True:
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                t0 = time.perf_counter()
                try:
                    r = await client.post(url, params=params, files={"file": (args.file.name, data)})
                    statuses[r.status_code] += 1
                    if r.status_code == 200:
                        latencies.append((time.perf_counter() - t0) * 1000)
                        server_ms.append(r.json()["timing"]["processing_ms"])
                except httpx.HTTPError as exc:
                    statuses[type(exc).__name__] += 1

        t_start = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
        elapsed = time.perf_counter() - t_start

    ok = len(latencies)
    print(f"Done in {elapsed:.1f}s   status codes: {dict(statuses)}")
    print(f"Throughput : {ok / elapsed:.2f} requests/second")
    if ok:
        print(f"Latency    : p50 {pct(latencies, 50):.0f} ms | p95 {pct(latencies, 95):.0f} ms | "
              f"p99 {pct(latencies, 99):.0f} ms | max {max(latencies):.0f} ms")
        print(f"OCR time   : {statistics.mean(server_ms):.0f} ms average per file (inside the worker)")
    if statuses.get(503):
        print("\n503 = queue full. Lower --concurrency, or raise OCR_MAX_QUEUE / add CPU.")


if __name__ == "__main__":
    asyncio.run(main())
