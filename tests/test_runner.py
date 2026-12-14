"""Exercises the real process pool (spawned workers) with the dummy backend."""

from __future__ import annotations

import asyncio

import pytest
from litestar.testing import TestClient

from ocr_service.app import create_app
from ocr_service.errors import DocumentError
from ocr_service.runner import BusyError, OcrRunner

from .conftest import API_KEY, make_settings

OPTS = {"lang": "en", "force_ocr": False, "include_lines": False, "min_score": 0.5}


def test_real_pool_end_to_end(samples):
    settings = make_settings(workers=2)
    with TestClient(create_app(settings)) as c:
        for key, name in [("png", "a.png"), ("heic", "a.heic"), ("scanned_pdf", "a.pdf")]:
            r = c.post("/v1/ocr", files={"file": (name, samples[key])}, headers={"X-API-Key": API_KEY})
            assert r.status_code == 200, r.text


def test_worker_errors_cross_process(samples):
    async def go():
        runner = OcrRunner(make_settings())
        await runner.start()
        try:
            with pytest.raises(DocumentError):
                await runner.run(samples["png"][:50], "png", OPTS)
        finally:
            await runner.stop()
    asyncio.run(go())


def test_busy_when_queue_full(samples):
    async def go():
        runner = OcrRunner(make_settings(workers=1, max_queue=0))
        await runner.start()
        try:
            first = asyncio.create_task(runner.run(samples["scanned_pdf"], "pdf", OPTS, use_cache=False))
            await asyncio.sleep(0)
            with pytest.raises(BusyError):
                await runner.run(samples["png"], "png", OPTS, use_cache=False)
            await first
        finally:
            await runner.stop()
    asyncio.run(go())
