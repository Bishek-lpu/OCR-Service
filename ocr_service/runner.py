"""
Async front door to the pool of OCR worker processes.

- result cache (LRU) keyed by file hash + options: repeated files return instantly
- identical requests arriving at the same time are merged into one OCR job
- scanned PDF pages are split across all workers in parallel
- bounded queue (503 when full), per-request timeout, auto-restart on crash
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import multiprocessing as mp
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable

from . import engine
from .config import Settings

log = logging.getLogger("ocr_service")


class BusyError(Exception):
    """Too many requests already waiting for a worker."""


class UnavailableError(Exception):
    """Worker pool crashed (it is restarted automatically)."""


def _cache_key(data: bytes, kind: str, opts: dict) -> str:
    h = hashlib.blake2b(data, digest_size=20)
    h.update(f"|{kind}|{opts['lang']}|{opts['force_ocr']}|{opts['include_lines']}|{opts['min_score']}".encode())
    return h.hexdigest()


class OcrRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pool: ProcessPoolExecutor | None = None
        self._inflight = 0
        self._capacity = settings.workers + settings.max_queue
        self._restart_lock = asyncio.Lock()
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._pending: dict[str, asyncio.Future] = {}
        self.stats = {"requests": 0, "cache_hits": 0, "merged": 0}

    @property
    def inflight(self) -> int:
        return self._inflight

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def ready(self) -> bool:
        return self._pool is not None

    # ------------------------------------------------------------------ pool

    def _new_pool(self) -> ProcessPoolExecutor:
        ctx = mp.get_context("spawn")   # safe on macOS and with threaded libraries
        return ProcessPoolExecutor(
            max_workers=self.settings.workers,
            mp_context=ctx,
            initializer=engine.init_worker,
            initargs=(self.settings.worker_config(), ctx.Value("i", 0)),
        )

    async def start(self) -> None:
        t0 = time.perf_counter()
        s = self.settings
        log.info("Machine: %s", s.tuning)
        log.info("Starting %d OCR worker(s) x %d thread(s), queue %d, cache %d, preloading %s ...",
                 s.workers, s.cpu_threads, s.max_queue, s.cache_size, ",".join(s.preload_langs))
        self._pool = self._new_pool()
        loop = asyncio.get_running_loop()
        # Start every worker now (models load + warm-up), so request #1 is fast.
        pids = await asyncio.gather(*(loop.run_in_executor(self._pool, engine.ping)
                                      for _ in range(s.workers * 2)))
        log.info("OCR ready in %.1fs (worker pids %s)", time.perf_counter() - t0, sorted(set(pids)))

    async def stop(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    async def _restart(self) -> None:
        async with self._restart_lock:
            log.error("OCR worker pool crashed, restarting it")
            old, self._pool = self._pool, self._new_pool()
            if old is not None:
                old.shutdown(wait=False, cancel_futures=True)

    async def _submit(self, fn: Callable, *args: Any) -> Any:
        assert self._pool is not None
        return await asyncio.get_running_loop().run_in_executor(self._pool, fn, *args)

    # ------------------------------------------------------------------ work

    async def _execute(self, data: bytes, kind: str, opts: dict) -> dict:
        if kind != "pdf" or not self.settings.pdf_split_pages or self.settings.workers < 2:
            return await self._submit(engine.process, data, kind, opts)

        t0 = time.perf_counter()
        plan = await self._submit(engine.pdf_plan, data, opts)
        need = plan["need_ocr"]
        chunks = max(1, min(self.settings.workers, len(need)))
        size = -(-len(need) // chunks) if need else 0
        parts = await asyncio.gather(*(self._submit(engine.pdf_ocr_pages, data, need[i:i + size], opts)
                                       for i in range(0, len(need), size or 1)))
        pages = engine.merge_pdf(plan, [p for part in parts for p in part])
        return {"pages": pages, "processing_ms": round((time.perf_counter() - t0) * 1000, 1)}

    async def _run_uncached(self, data: bytes, kind: str, opts: dict) -> dict:
        if self._pool is None:
            raise UnavailableError("OCR engine is not running")
        if self._inflight >= self._capacity:
            raise BusyError
        self._inflight += 1
        try:
            return await asyncio.wait_for(self._execute(data, kind, opts), timeout=self.settings.timeout_s)
        except BrokenProcessPool:
            await self._restart()
            raise UnavailableError("OCR worker crashed while processing this file") from None
        finally:
            self._inflight -= 1

    async def run(self, data: bytes, kind: str, opts: dict, use_cache: bool = True) -> dict:
        self.stats["requests"] += 1
        if not use_cache or self.settings.cache_size <= 0:
            return {**await self._run_uncached(data, kind, opts), "cached": False}

        # Hashing 10 MB takes a few ms: do it off the event loop.
        key = await asyncio.to_thread(_cache_key, data, kind, opts)

        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
            self.stats["cache_hits"] += 1
            return {**hit, "cached": True}

        pending = self._pending.get(key)
        if pending is not None:              # same file already being processed: wait for it
            self.stats["merged"] += 1
            return {**await asyncio.shield(pending), "cached": True}

        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[key] = fut
        try:
            result = await self._run_uncached(data, kind, opts)
        except BaseException as exc:
            # If this request was cancelled (client left), merged waiters get a clean error.
            fut.set_exception(exc if isinstance(exc, Exception) else UnavailableError("Request was cancelled"))
            fut.exception()                  # mark retrieved: no "never retrieved" warning
            raise
        finally:
            self._pending.pop(key, None)
        fut.set_result(result)
        self._cache[key] = result
        if len(self._cache) > self.settings.cache_size:
            self._cache.popitem(last=False)
        return {**result, "cached": False}
