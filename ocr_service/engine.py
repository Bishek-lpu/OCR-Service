"""
OCR engine. Runs inside worker processes (one PaddleOCR instance per language
per process), so heavy CPU work never blocks the async web server.

Keep top-level imports light: thread-count env vars must be set in
init_worker() before numpy / paddle are imported.
"""

from __future__ import annotations

import io
import os
import time
from typing import Any

from .errors import DocumentError, LanguageError

_cfg: dict[str, Any] = {}
_models: dict[str, Any] = {}
_heif_registered = False


# --------------------------------------------------------------------------- setup

def init_worker(cfg: dict[str, Any], counter: Any = None) -> None:
    """ProcessPoolExecutor initializer: configure threads, load and warm up models once."""
    cfg = dict(cfg)
    threads = str(cfg.get("cpu_threads", 1))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = threads
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    # Spread workers over all GPUs: OCR_DEVICE=gpu -> gpu:0, gpu:1, gpu:0, ...
    if counter is not None and cfg.get("device") == "gpu" and cfg.get("gpu_count", 0) > 1:
        with counter.get_lock():
            index = counter.value
            counter.value += 1
        cfg["device"] = f"gpu:{index % cfg['gpu_count']}"

    configure(cfg)
    # Import the decoders now so the first request doesn't pay for it.
    import numpy  # noqa: F401
    import pypdfium2  # noqa: F401
    from PIL import ImageOps  # noqa: F401
    for lang in cfg.get("preload_langs", []):
        _get_model(lang)
        _warm_up(lang)


def _warm_up(lang: str) -> None:
    """Run one tiny OCR: the first inference is always slow (graph setup, memory pools)."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 160), "white")
    ImageDraw.Draw(img).text((20, 60), "Warm up 0123456789", fill="black")
    _ocr_arrays([_to_bgr(img)], lang, 0.5, False)


def configure(cfg: dict[str, Any]) -> None:
    from PIL import Image

    _cfg.clear()
    _cfg.update(cfg)
    Image.MAX_IMAGE_PIXELS = cfg.get("max_image_pixels", 60_000_000)
    _register_heif()


def ping() -> int:
    return os.getpid()


def _register_heif() -> None:
    global _heif_registered
    if not _heif_registered:
        import pillow_heif

        pillow_heif.register_heif_opener()
        _heif_registered = True


def _get_model(lang: str):
    model = _models.get(lang)
    if model is not None:
        return model
    if _cfg.get("backend") == "dummy":
        _models[lang] = "dummy"
        return "dummy"

    from paddleocr import PaddleOCR

    try:
        from paddleocr._pipelines.ocr import _PPOCRV6_LANGS as v6_langs
    except ImportError:
        v6_langs = {"ch", "en", "chinese_cht", "japan"}

    kwargs: dict[str, Any] = {
        "lang": lang,
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": _cfg.get("textline_orientation", True),
        "cpu_threads": _cfg.get("cpu_threads", 1),
    }
    if lang in v6_langs:
        kwargs["ocr_version"] = "PP-OCRv6"   # PP-OCRv6 Medium
    if _cfg.get("engine"):
        kwargs["engine"] = _cfg["engine"]
    if _cfg.get("device"):
        kwargs["device"] = _cfg["device"]

    try:
        model = PaddleOCR(**kwargs)
    except ValueError as exc:  # unknown language
        raise LanguageError(f"Language '{lang}' is not supported: {exc}") from None
    _models[lang] = model
    return model


# --------------------------------------------------------------------------- decoding

def _to_bgr(img) -> Any:
    """PIL image -> contiguous BGR uint8 array (what PaddleOCR expects)."""
    import numpy as np
    from PIL import Image

    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        # Put transparent images on white, otherwise dark text on a
        # transparent background turns into black-on-black.
        img = img.convert("RGBA")
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.getchannel("A"))
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    side = _cfg.get("max_image_side", 4096)
    if max(img.size) > side:
        img.thumbnail((side, side), Image.Resampling.LANCZOS)

    return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])


def _decode_image(data: bytes, kind: str):
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
        if kind == "gif":
            img.seek(0)                       # first frame of animated GIFs
        img.load()
        img = ImageOps.exif_transpose(img)    # respect phone camera rotation
    except Image.DecompressionBombError:
        raise DocumentError("Image has too many pixels.", "image_too_large") from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise DocumentError(f"Could not decode the {kind.upper()} image ({exc}).") from None
    return _to_bgr(img)


# --------------------------------------------------------------------------- OCR

def _ocr_arrays(arrays: list, lang: str, min_score: float, include_lines: bool) -> list[dict]:
    """OCR a batch of BGR arrays; one result dict per array."""
    if not arrays:
        return []
    model = _get_model(lang)

    if model == "dummy":
        return [{"text": f"dummy text {a.shape[1]}x{a.shape[0]}",
                 "lines": [{"text": f"dummy text {a.shape[1]}x{a.shape[0]}", "confidence": 0.99,
                            "box": [[0, 0], [a.shape[1], 0], [a.shape[1], a.shape[0]], [0, a.shape[0]]]}]
                 if include_lines else None} for a in arrays]

    out = []
    for res in model.predict(arrays):
        texts = res["rec_texts"]
        scores = res["rec_scores"]
        polys = res["rec_polys"] if include_lines else [None] * len(texts)
        lines = []
        for text, score, poly in zip(texts, scores, polys):
            if not text.strip() or score < min_score:
                continue
            line = {"text": text, "confidence": round(float(score), 4), "box": None}
            if poly is not None:
                line["box"] = [[int(x), int(y)] for x, y in poly]
            lines.append(line)
        out.append({"text": "\n".join(l["text"] for l in lines),
                    "lines": lines if include_lines else None})
    return out


def _open_pdf(data: bytes):
    import pypdfium2 as pdfium

    try:
        return pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise DocumentError(f"Could not open the PDF (corrupt or password-protected: {exc}).") from None


def pdf_plan(data: bytes, opts: dict) -> dict:
    """
    Step 1 for PDFs: read the text layer of every page (fast) and list the
    pages that still need OCR. Lets the runner spread those pages over workers.
    """
    pdf = _open_pdf(data)
    pages: list[dict | None] = []
    need_ocr: list[int] = []
    try:
        count = len(pdf)
        if count == 0:
            raise DocumentError("The PDF has no pages.")
        limit = _cfg.get("max_pdf_pages", 30)
        if count > limit:
            raise DocumentError(f"The PDF has {count} pages; the limit is {limit}.", "too_many_pages")
        min_chars = _cfg.get("pdf_text_min_chars", 32)

        for i in range(count):
            text = ""
            if not opts["force_ocr"]:
                page = pdf[i]
                textpage = page.get_textpage()
                text = textpage.get_text_range().replace("\r\n", "\n").replace("\r", "\n").strip()
                textpage.close()
                page.close()
            if len(text) >= min_chars:
                # Digital PDF page: the text is already there, no OCR needed.
                lines = None
                if opts["include_lines"]:
                    lines = [{"text": t, "confidence": None, "box": None} for t in text.split("\n") if t.strip()]
                pages.append({"page": i + 1, "source": "text_layer", "text": text, "lines": lines})
            else:
                pages.append(None)
                need_ocr.append(i)
    finally:
        pdf.close()
    return {"pages": pages, "need_ocr": need_ocr}


def pdf_ocr_pages(data: bytes, indices: list[int], opts: dict) -> list[dict]:
    """Step 2 for PDFs: render the given pages and OCR them as one batch."""
    if not indices:
        return []
    dpi = _cfg.get("pdf_dpi", 200)
    side = _cfg.get("max_image_side", 4096)
    pdf = _open_pdf(data)
    arrays = []
    try:
        for i in indices:
            page = pdf[i]
            w, h = page.get_size()
            scale = min(dpi / 72, side / max(w, h, 1))
            arrays.append(_to_bgr(page.render(scale=scale).to_pil()))
            page.close()
    finally:
        pdf.close()
    results = _ocr_arrays(arrays, opts["lang"], opts["min_score"], opts["include_lines"])
    return [{"page": i + 1, "source": "ocr", **res} for i, res in zip(indices, results)]


def merge_pdf(plan: dict, ocr_pages: list[dict]) -> list[dict]:
    pages = list(plan["pages"])
    for p in ocr_pages:
        pages[p["page"] - 1] = p
    return pages


def _process_pdf(data: bytes, opts: dict) -> list[dict]:
    plan = pdf_plan(data, opts)
    return merge_pdf(plan, pdf_ocr_pages(data, plan["need_ocr"], opts))


def process(data: bytes, kind: str, opts: dict) -> dict:
    """Entry point executed in a worker process."""
    if not _cfg:
        raise RuntimeError("engine not configured")
    t0 = time.perf_counter()
    if kind == "pdf":
        pages = _process_pdf(data, opts)
    else:
        arr = _decode_image(data, kind)
        res = _ocr_arrays([arr], opts["lang"], opts["min_score"], opts["include_lines"])[0]
        pages = [{"page": 1, "source": "ocr", **res}]
    return {"pages": pages, "processing_ms": round((time.perf_counter() - t0) * 1000, 1)}
