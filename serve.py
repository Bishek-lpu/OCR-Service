"""
Start the OCR API tuned for this machine.

    python serve.py                 # host/port from OCR_HOST / OCR_PORT (default 0.0.0.0:8000)
    OCR_PROFILE=throughput python serve.py

One web process is all you need: the async server only moves bytes around,
the heavy work runs in the auto-sized OCR worker pool.
"""

from __future__ import annotations

import importlib.util
import os

import uvicorn

from ocr_service.app import create_app
from ocr_service.config import Settings


def main() -> None:
    settings = Settings.from_env()
    fast_loop = importlib.util.find_spec("uvloop") is not None
    fast_http = importlib.util.find_spec("httptools") is not None

    print(f"Machine : {settings.tuning}")
    print(f"OCR pool: {settings.workers} worker(s) x {settings.cpu_threads} thread(s), "
          f"queue {settings.max_queue}, cache {settings.cache_size} results")
    print(f"Server  : loop={'uvloop' if fast_loop else 'asyncio'}, http={'httptools' if fast_http else 'h11'}")

    uvicorn.run(
        create_app(settings),
        host=os.environ.get("OCR_HOST", "0.0.0.0"),
        port=int(os.environ.get("OCR_PORT", "8000")),
        loop="uvloop" if fast_loop else "asyncio",
        http="httptools" if fast_http else "h11",
        backlog=4096,                 # accept bursts of new connections
        timeout_keep_alive=30,        # reuse connections between requests
        access_log=False,             # the app writes its own access log
        log_level=settings.log_level.lower(),
        server_header=False,
    )


if __name__ == "__main__":
    main()
