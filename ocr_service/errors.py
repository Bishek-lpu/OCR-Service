"""Errors raised inside the OCR worker processes (picklable, no web imports)."""

from __future__ import annotations


class DocumentError(Exception):
    """The file type is supported but this file can't be processed."""

    def __init__(self, message: str, code: str = "unprocessable_document") -> None:
        super().__init__(message, code)
        self.message = message
        self.code = code

    def __str__(self) -> str:
        return self.message


class LanguageError(Exception):
    """PaddleOCR has no model for the requested language."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:
        return self.message
