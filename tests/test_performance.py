"""Tuning, PDF page splitting, result cache and request merging (real process pool, dummy OCR)."""

from __future__ import annotations

import asyncio
import dataclasses

from litestar.testing import TestClient

from ocr_service import hardware
from ocr_service.app import create_app
from ocr_service.runner import OcrRunner

from .conftest import API_KEY, make_settings

OPTS = {"lang": "en", "force_ocr": False, "include_lines": False, "min_score": 0.5}


def _hw(cores: int, ram_gb: float, quota: float | None = None) -> hardware.Hardware:
    return dataclasses.replace(hardware.detect(), physical_cpus=cores, logical_cpus=cores,
                               cpu_quota=quota, total_ram_mb=int(ram_gb * 1024),
                               usable_ram_mb=int(ram_gb * 1024 * 0.75), nvidia_gpus=0)


def test_detect_runs():
    hw = hardware.detect()
    assert hw.cores >= 1 and hw.total_ram_mb > 0
    assert "CPUs" in hw.summary()


def test_plan_profiles():
    hw = _hw(10, 16)
    def wt(p):
        return p.workers, p.cpu_threads
    assert wt(hardware.plan(hw, "throughput")) == (10, 1)
    assert wt(hardware.plan(hw, "balanced")) == (5, 2)
    assert wt(hardware.plan(hw, "latency")) == (1, 8)


def test_plan_respects_ram_and_container_limits():
    assert hardware.plan(_hw(32, 4), "throughput").workers == 2          # RAM caps workers
    assert hardware.plan(_hw(16, 64, quota=4), "throughput").workers == 4  # docker --cpus=4


def test_auto_settings_from_env(monkeypatch):
    from ocr_service.config import Settings

    monkeypatch.setenv("OCR_API_KEYS", API_KEY)
    monkeypatch.setenv("OCR_WORKERS", "auto")
    s = Settings.from_env()
    assert s.workers >= 1 and s.cpu_threads >= 1 and s.max_queue >= s.workers * 2
    monkeypatch.setenv("OCR_WORKERS", "3")
    assert Settings.from_env().workers == 3


def test_pdf_pages_split_across_workers_keep_order(samples):
    async def go():
        runner = OcrRunner(make_settings(workers=2, cache_size=0))
        await runner.start()
        try:
            res = await runner.run(samples["multi_scanned_pdf"], "pdf", OPTS)
        finally:
            await runner.stop()
        return res

    res = asyncio.run(go())
    assert [p["page"] for p in res["pages"]] == [1, 2, 3, 4, 5]
    widths = [int(p["text"].split()[-1].split("x")[0]) for p in res["pages"]]
    assert widths == sorted(widths) and len(set(widths)) == 5


def test_mixed_pdf_text_layer_and_split(samples):
    async def go():
        runner = OcrRunner(make_settings(workers=2))
        await runner.start()
        try:
            return await runner.run(samples["text_pdf"], "pdf", OPTS)
        finally:
            await runner.stop()
    assert [p["source"] for p in asyncio.run(go())["pages"]] == ["text_layer", "text_layer"]


def test_cache_and_merging(samples):
    async def go():
        runner = OcrRunner(make_settings(workers=2))
        await runner.start()
        try:
            # 5 identical requests at the same moment -> 1 OCR job, 4 merged
            results = await asyncio.gather(*(runner.run(samples["png"], "png", OPTS) for _ in range(5)))
            again = await runner.run(samples["png"], "png", OPTS)
            fresh = await runner.run(samples["png"], "png", OPTS, use_cache=False)
            other_lang = await runner.run(samples["png"], "png", {**OPTS, "lang": "fr"})
        finally:
            await runner.stop()
        return runner.stats, results, again, fresh, other_lang

    stats, results, again, fresh, other_lang = asyncio.run(go())
    assert sum(not r["cached"] for r in results) == 1
    assert stats["merged"] == 4
    assert again["cached"] is True and stats["cache_hits"] == 1
    assert fresh["cached"] is False
    assert other_lang["cached"] is False          # options are part of the cache key


def test_api_reports_cached_flag(samples):
    settings = make_settings(workers=2)
    with TestClient(create_app(settings)) as c:
        h = {"X-API-Key": API_KEY}
        first = c.post("/v1/ocr", files={"file": ("a.png", samples["png"])}, headers=h).json()
        second = c.post("/v1/ocr", files={"file": ("a.png", samples["png"])}, headers=h).json()
        health = c.get("/v1/health", headers=h).json()
    assert first["cached"] is False and second["cached"] is True
    assert health["stats"]["cache_hits"] == 1 and health["cpu_threads"] == 1
