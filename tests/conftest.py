"""Test fixtures: sample files of every supported type, and a fast in-process runner."""

from __future__ import annotations

import asyncio
import io

import pytest
from PIL import Image, ImageDraw

from ocr_service import engine
from ocr_service.config import Settings

API_KEY = "test-key-0123456789abcdef"


def make_settings(**overrides) -> Settings:
    base = dict(api_keys=(API_KEY,), workers=1, cpu_threads=1, max_queue=2,
                backend="dummy", preload_langs=("en",))
    base.update(overrides)
    return Settings(**base)


class InlineRunner:
    """Same interface as OcrRunner, but runs the engine in a thread (no models)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ready = False
        self.inflight = 0
        self.stats: dict[str, int] = {}

    async def start(self) -> None:
        engine.configure(self.settings.worker_config())
        self.ready = True

    async def stop(self) -> None:
        self.ready = False

    async def run(self, data: bytes, kind: str, opts: dict, use_cache: bool = True) -> dict:
        return await asyncio.to_thread(engine.process, data, kind, opts)


def _image(mode: str = "RGB", size=(400, 120)) -> Image.Image:
    bg = (255, 255, 255, 0) if mode == "RGBA" else "white"
    img = Image.new(mode, size, bg)
    ImageDraw.Draw(img).text((10, 40), "Hello OCR 123", fill="black")
    return img


def _save(img: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.fixture(scope="session")
def samples() -> dict[str, bytes]:
    import pillow_heif
    from reportlab.pdfgen import canvas

    pillow_heif.register_heif_opener()

    # JPEG with EXIF orientation 6 (rotate 90) like a phone photo
    exif = Image.Exif()
    exif[0x0112] = 6
    jpeg = _save(_image(), "JPEG", quality=90, exif=exif.tobytes())

    frames = [_image("P"), _image("P", (400, 120))]
    gif = io.BytesIO()
    frames[0].save(gif, "GIF", save_all=True, append_images=frames[1:], duration=100)

    text_pdf = io.BytesIO()
    c = canvas.Canvas(text_pdf)
    c.drawString(72, 720, "This PDF page already has a real text layer, so OCR is skipped.")
    c.showPage()
    c.drawString(72, 720, "Second page with more selectable text for the text layer path.")
    c.save()

    scanned_pdf = _save(_image(size=(600, 800)), "PDF", resolution=100)

    # 5-page scanned PDF, each page a different width so we can check page order
    pages = [_image(size=(600 + 10 * i, 800)) for i in range(5)]
    multi = io.BytesIO()
    pages[0].save(multi, "PDF", resolution=100, save_all=True, append_images=pages[1:])

    return {
        "png": _save(_image("RGBA"), "PNG"),
        "jpeg": jpeg,
        "gif": gif.getvalue(),
        "heic": _save(_image(), "HEIF", quality=80),
        "text_pdf": text_pdf.getvalue(),
        "scanned_pdf": scanned_pdf,
        "multi_scanned_pdf": multi.getvalue(),
    }
