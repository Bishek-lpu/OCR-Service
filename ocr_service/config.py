"""Settings, read once from environment variables (or a .env file)."""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
from pathlib import Path

MB = 1024 * 1024


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (KEY=VALUE lines). Real env vars win."""
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), _parse_value(value))


def _parse_value(value: str) -> str:
    """`900   # comment` -> `900`; quoted values keep '#' characters."""
    value = value.strip()
    if value[:1] in ('"', "'"):
        quote = value[0]
        end = value.find(quote, 1)
        return value[1:end] if end != -1 else value[1:]
    hash_pos = value.find(" #")
    if hash_pos == -1:
        hash_pos = value.find("\t#")
    if hash_pos != -1:
        value = value[:hash_pos]
    elif value.startswith("#"):
        value = ""
    return value.strip()


def _env(name: str, default: str) -> str:
    # docker --env-file passes "900   # comment" through literally, so clean every value.
    return _parse_value(os.environ.get(name, default))


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: str = "") -> tuple[str, ...]:
    return tuple(x.strip() for x in _env(name, default).split(",") if x.strip())


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


@dataclass(frozen=True)
class Settings:
    api_keys: tuple[str, ...]
    max_file_bytes: int = 10 * MB
    max_pdf_pages: int = 30
    pdf_dpi: int = 200
    pdf_text_min_chars: int = 32
    max_image_side: int = 4096
    max_image_pixels: int = 60_000_000
    workers: int = 2
    cpu_threads: int = 2
    max_queue: int = 8
    timeout_s: float = 120.0
    default_lang: str = "en"
    preload_langs: tuple[str, ...] = ("en",)
    allowed_langs: tuple[str, ...] = ()
    min_score: float = 0.5
    textline_orientation: bool = True
    engine: str = ""        # "" = PaddlePaddle, or "onnxruntime" / "transformers"
    device: str = ""        # "" = auto, or "cpu" / "gpu:0"
    backend: str = "paddle" # "paddle" or "dummy" (no model, for load/API tests)
    docs_public: bool = False
    cors_origins: tuple[str, ...] = ()
    log_level: str = "INFO"
    cache_size: int = 1000
    pdf_split_pages: bool = True
    gpu_count: int = 0
    tuning: str = "manual"
    _key_digests: tuple[bytes, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if not self.api_keys:
            raise ValueError("OCR_API_KEYS is empty: set at least one API key.")
        for k in self.api_keys:
            if len(k) < 16:
                raise ValueError("Every API key must be at least 16 characters long.")
        object.__setattr__(self, "_key_digests", tuple(_digest(k) for k in self.api_keys))

    @classmethod
    def from_env(cls) -> "Settings":
        from . import hardware

        _load_dotenv()
        default_lang = _env("OCR_DEFAULT_LANG", "en")
        preload = _env_list("OCR_PRELOAD_LANGS", default_lang)
        device = _env("OCR_DEVICE", "")

        # Size the pool to this machine; any value set explicitly in env wins.
        hw = hardware.detect()
        profile = _env("OCR_PROFILE", "balanced").lower()
        auto = hardware.plan(hw, profile, _env_int("OCR_WORKER_MEM_MB", 900), len(preload),
                             gpu=device.startswith("gpu"))

        def pick(name: str, auto_value: int) -> int:
            raw = _env(name, "auto").lower()
            return auto_value if raw in ("", "auto") else int(raw)

        workers = pick("OCR_WORKERS", auto.workers)
        tuning = f"{hw.summary()} -> {auto.reason}"
        return cls(
            api_keys=_env_list("OCR_API_KEYS"),
            max_file_bytes=int(_env_float("OCR_MAX_FILE_MB", 10) * MB),
            max_pdf_pages=_env_int("OCR_MAX_PDF_PAGES", 30),
            pdf_dpi=_env_int("OCR_PDF_DPI", 200),
            pdf_text_min_chars=_env_int("OCR_PDF_TEXT_MIN_CHARS", 32),
            max_image_side=_env_int("OCR_MAX_IMAGE_SIDE", 4096),
            max_image_pixels=_env_int("OCR_MAX_IMAGE_PIXELS", 60_000_000),
            workers=workers,
            cpu_threads=pick("OCR_CPU_THREADS", auto.cpu_threads),
            max_queue=pick("OCR_MAX_QUEUE", hardware.queue_size(
                hw, workers, _env_int("OCR_WORKER_MEM_MB", 900) * max(1, len(preload)))),
            timeout_s=_env_float("OCR_TIMEOUT_S", 120),
            default_lang=default_lang,
            preload_langs=preload,
            allowed_langs=_env_list("OCR_ALLOWED_LANGS"),
            min_score=_env_float("OCR_MIN_SCORE", 0.5),
            textline_orientation=_env_bool("OCR_TEXTLINE_ORIENTATION", True),
            engine=_env("OCR_ENGINE", ""),
            device=device,
            backend=_env("OCR_BACKEND", "paddle"),
            docs_public=_env_bool("OCR_DOCS_PUBLIC", False),
            cors_origins=_env_list("OCR_CORS_ORIGINS"),
            log_level=_env("OCR_LOG_LEVEL", "INFO").upper(),
            cache_size=_env_int("OCR_CACHE_SIZE", 1000),
            pdf_split_pages=_env_bool("OCR_PDF_SPLIT_PAGES", True),
            gpu_count=hw.nvidia_gpus,
            tuning=tuning,
        )

    def is_valid_key(self, key: str) -> bool:
        """Constant-time check against every configured key."""
        candidate = _digest(key)
        ok = False
        for d in self._key_digests:
            ok |= hmac.compare_digest(candidate, d)
        return ok

    def worker_config(self) -> dict:
        """Plain dict sent to each OCR worker process."""
        return {
            "cpu_threads": self.cpu_threads,
            "preload_langs": list(self.preload_langs),
            "max_pdf_pages": self.max_pdf_pages,
            "pdf_dpi": self.pdf_dpi,
            "pdf_text_min_chars": self.pdf_text_min_chars,
            "max_image_side": self.max_image_side,
            "max_image_pixels": self.max_image_pixels,
            "textline_orientation": self.textline_orientation,
            "engine": self.engine,
            "device": self.device,
            "backend": self.backend,
            "gpu_count": self.gpu_count,
        }