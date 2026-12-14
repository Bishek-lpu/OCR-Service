"""Detect the real file type from its first bytes (never trust the extension)."""

from __future__ import annotations

SUPPORTED_TYPES = ("jpeg", "png", "gif", "heic", "pdf")
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".heic", ".heif", ".pdf")

_HEIC_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1"}


def detect_type(data: bytes) -> str | None:
    """Return 'jpeg' | 'png' | 'gif' | 'heic' | 'pdf', or None if unsupported."""
    head = data[:32]
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    # Some PDF writers put junk before the header; the spec allows it in the first 1 KB.
    if b"%PDF-" in data[:1024]:
        return "pdf"
    if len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] in _HEIC_BRANDS:
        return "heic"
    return None
