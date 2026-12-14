"""
Litestar app: routes, API-key protection, error handling, OpenAPI docs.

Run (one web process; OCR parallelism comes from the worker pool):
    uvicorn --factory ocr_service.app:create_app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Annotated, Any

import msgspec
from litestar import Litestar, MediaType, Request, Response, get, post
from litestar.config.cors import CORSConfig
from litestar.connection import ASGIConnection
from litestar.datastructures import State, UploadFile
from litestar.enums import RequestEncodingType
from litestar.exceptions import HTTPException, ValidationException
from litestar.handlers.base import BaseRouteHandler
from litestar.logging import LoggingConfig
from litestar.openapi import OpenAPIConfig
from litestar.openapi.plugins import SwaggerRenderPlugin
from litestar.openapi.spec import Components, SecurityScheme
from litestar.params import Body, Parameter
from litestar.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__
from .config import Settings
from .errors import DocumentError, LanguageError
from .files import detect_type
from .runner import BusyError, OcrRunner, UnavailableError

log = logging.getLogger("ocr_service")

DOCS_PATH = "/docs"
_LANG_RE = re.compile(r"^[a-z][a-z_]{1,19}$")
_RID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_STATUS_CODES = {
    400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found",
    405: "method_not_allowed", 413: "file_too_large", 415: "unsupported_file_type",
    422: "unprocessable_document", 429: "too_many_requests", 500: "internal_error",
    503: "service_unavailable", 504: "timeout",
}


# --------------------------------------------------------------------------- errors

class ApiError(HTTPException):
    """HTTP error with a stable, machine-readable `code`."""

    def __init__(self, status_code: int, code: str, message: str, headers: dict[str, str] | None = None):
        super().__init__(status_code=status_code, detail=message, headers=headers)
        self.code = code


def _request_id(request: Request) -> str:
    return request.scope.get("state", {}).get("request_id", "")


def _error_response(request: Request, status: int, code: str, message: str,
                    details: Any = None, headers: dict[str, str] | None = None) -> Response:
    error: dict[str, Any] = {"code": code, "message": message}
    if details:
        error["details"] = details
    return Response(
        content={"error": error, "request_id": _request_id(request)},
        status_code=status, media_type=MediaType.JSON, headers=headers,
    )


def _http_exception_handler(request: Request, exc: HTTPException) -> Response:
    status = exc.status_code
    code = getattr(exc, "code", None) or _STATUS_CODES.get(status, "error")
    message = exc.detail
    details = None
    if isinstance(exc, ValidationException):
        code, details = "invalid_request", exc.extra
    elif status == 413 and not isinstance(exc, ApiError):
        message = f"File is too large. Maximum size is {request.app.state.settings.max_file_bytes // (1024 * 1024)} MB."
    return _error_response(request, status, code, message, details, exc.headers)


def _internal_error_handler(request: Request, exc: Exception) -> Response:
    log.exception("Unhandled error (request_id=%s)", _request_id(request))
    return _error_response(request, 500, "internal_error", "Internal server error.")


# --------------------------------------------------------------------------- auth

def require_api_key(connection: ASGIConnection, _: BaseRouteHandler) -> None:
    """Guard on every route. Accepts `X-API-Key: <key>` or `Authorization: Bearer <key>`."""
    settings: Settings = connection.app.state.settings
    if settings.docs_public and connection.url.path.startswith(DOCS_PATH):
        return
    key = connection.headers.get("x-api-key", "").strip()
    if not key:
        scheme, _, token = connection.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "bearer":
            key = token.strip()
    if not key or not settings.is_valid_key(key):
        raise ApiError(401, "unauthorized", "Missing or invalid API key. Send it in the X-API-Key header.",
                       headers={"WWW-Authenticate": 'ApiKey header="X-API-Key"'})


# --------------------------------------------------------------------------- middleware

def request_context_middleware(app: ASGIApp) -> ASGIApp:
    """Adds X-Request-ID and X-Process-Time-Ms headers and writes an access log line."""

    async def middleware(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await app(scope, receive, send)
            return
        incoming = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")
        rid = incoming if _RID_RE.fullmatch(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = rid
        t0 = time.perf_counter()
        status = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                ms = (time.perf_counter() - t0) * 1000
                headers = list(message.get("headers", []))
                headers += [(b"x-request-id", rid.encode()), (b"x-process-time-ms", f"{ms:.1f}".encode())]
                message = {**message, "headers": headers}  # type: ignore[assignment]
            await send(message)

        try:
            await app(scope, receive, send_wrapper)
        finally:
            log.info("%s %s %s %.1fms rid=%s", scope["method"], scope["path"], status,
                     (time.perf_counter() - t0) * 1000, rid)

    return middleware


# --------------------------------------------------------------------------- schemas

class Line(msgspec.Struct, omit_defaults=True):
    text: str
    confidence: float | None = None
    box: list[list[int]] | None = None


class Page(msgspec.Struct, omit_defaults=True):
    page: int
    source: str              # "ocr" or "text_layer" (digital PDF page, no OCR needed)
    text: str
    lines: list[Line] | None = None


class Timing(msgspec.Struct):
    total_ms: float
    processing_ms: float


class OcrResponse(msgspec.Struct):
    request_id: str
    filename: str
    file_type: str
    size_bytes: int
    language: str
    page_count: int
    text: str
    pages: list[Page]
    cached: bool
    timing: Timing


class Health(msgspec.Struct):
    status: str
    version: str
    workers: int
    cpu_threads: int
    inflight: int
    capacity: int
    machine: str
    stats: dict[str, int]


@dataclass
class OcrForm:
    file: UploadFile


# --------------------------------------------------------------------------- routes

@post(
    "/v1/ocr",
    status_code=200,
    tags=["OCR"],
    summary="Extract text from an image or PDF",
    description=(
        "Upload one file as multipart/form-data in the `file` field. "
        "Supported: JPG, JPEG, PNG, GIF (first frame), HEIC, PDF. Max 10 MB."
    ),
)
async def ocr_file(
    request: Request,
    data: Annotated[OcrForm, Body(media_type=RequestEncodingType.MULTI_PART)],
    lang: Annotated[str | None, Parameter(description="OCR language code, e.g. en, hi, fr, ch, japan. Default: server setting.",
                                          max_length=20)] = None,
    force_ocr: Annotated[bool, Parameter(description="PDF only: OCR every page even if it already contains text.")] = False,
    include_lines: Annotated[bool, Parameter(description="Return every line with confidence and bounding box.")] = False,
    min_score: Annotated[float | None, Parameter(ge=0, le=1, description="Drop lines below this confidence.")] = None,
    use_cache: Annotated[bool, Parameter(description="Return a cached result if this exact file was processed before.")] = True,
) -> OcrResponse:
    t0 = time.perf_counter()
    settings: Settings = request.app.state.settings
    runner: OcrRunner = request.app.state.runner

    upload = data.file
    content = await upload.read()
    await upload.close()
    filename = (upload.filename or "upload")[:255]

    if not content:
        raise ApiError(400, "empty_file", "The uploaded file is empty.")
    if len(content) > settings.max_file_bytes:
        raise ApiError(413, "file_too_large",
                       f"File is too large. Maximum size is {settings.max_file_bytes // (1024 * 1024)} MB.")
    kind = detect_type(content)
    if kind is None:
        raise ApiError(415, "unsupported_file_type", "Unsupported file type. Allowed: JPG, JPEG, PNG, GIF, HEIC, PDF.")

    language = (lang or settings.default_lang).strip().lower()
    if not _LANG_RE.fullmatch(language) or (settings.allowed_langs and language not in settings.allowed_langs):
        raise ApiError(400, "unsupported_language", f"Language '{language}' is not allowed on this server.")

    opts = {
        "lang": language,
        "force_ocr": force_ocr,
        "include_lines": include_lines,
        "min_score": settings.min_score if min_score is None else min_score,
    }
    try:
        result = await runner.run(content, kind, opts, use_cache=use_cache)
    except BusyError:
        raise ApiError(503, "server_busy", "Server is busy, please retry shortly.", {"Retry-After": "5"}) from None
    except UnavailableError as exc:
        raise ApiError(503, "ocr_unavailable", str(exc), {"Retry-After": "5"}) from None
    except TimeoutError:
        raise ApiError(504, "ocr_timeout", f"OCR took longer than {settings.timeout_s:.0f}s.") from None
    except DocumentError as exc:
        raise ApiError(422, exc.code, exc.message) from None
    except LanguageError as exc:
        raise ApiError(400, "unsupported_language", exc.message) from None

    pages = msgspec.convert(result["pages"], list[Page])
    return OcrResponse(
        request_id=_request_id(request),
        filename=filename,
        file_type=kind,
        size_bytes=len(content),
        language=language,
        page_count=len(pages),
        text="\n\n".join(p.text for p in pages if p.text),
        pages=pages,
        cached=result.get("cached", False),
        timing=Timing(total_ms=round((time.perf_counter() - t0) * 1000, 1),
                      processing_ms=result["processing_ms"]),
    )


@get("/v1/health", tags=["System"], summary="Service health")
async def health(request: Request) -> Response[Health]:
    runner: OcrRunner = request.app.state.runner
    settings: Settings = request.app.state.settings
    body = Health(
        status="ok" if runner.ready else "starting",
        version=__version__,
        workers=settings.workers,
        cpu_threads=settings.cpu_threads,
        inflight=runner.inflight,
        capacity=settings.workers + settings.max_queue,
        machine=settings.tuning,
        stats=dict(getattr(runner, "stats", {})),
    )
    return Response(body, status_code=200 if runner.ready else 503)


# --------------------------------------------------------------------------- app

def create_app(settings: Settings | None = None, runner: Any = None) -> Litestar:
    settings = settings or Settings.from_env()
    runner = runner or OcrRunner(settings)

    openapi = OpenAPIConfig(
        title="OCR API",
        version=__version__,
        description="Fast OCR for images and PDFs (PaddleOCR PP-OCRv6). All endpoints need an API key.",
        path=DOCS_PATH,
        render_plugins=[SwaggerRenderPlugin()],
        components=Components(security_schemes={
            "ApiKey": SecurityScheme(type="apiKey", name="X-API-Key", security_scheme_in="header"),
        }),
        security=[{"ApiKey": []}],
    )
    cors = None
    if settings.cors_origins:
        cors = CORSConfig(allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"],
                          allow_headers=["X-API-Key", "Authorization", "Content-Type", "X-Request-ID"],
                          expose_headers=["X-Request-ID", "X-Process-Time-Ms"])

    return Litestar(
        route_handlers=[ocr_file, health],
        guards=[require_api_key],
        middleware=[request_context_middleware],
        exception_handlers={HTTPException: _http_exception_handler, Exception: _internal_error_handler},
        openapi_config=openapi,
        cors_config=cors,
        on_startup=[runner.start],
        on_shutdown=[runner.stop],
        state=State({"settings": settings, "runner": runner}),
        # Multipart adds a little overhead around the file itself.
        request_max_body_size=settings.max_file_bytes + 256 * 1024,
        logging_config=LoggingConfig(
            root={"level": settings.log_level, "handlers": ["queue_listener"]},
            loggers={"ocr_service": {"level": settings.log_level, "propagate": True}},
            log_exceptions="never",
        ),
    )
