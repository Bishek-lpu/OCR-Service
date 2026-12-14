from __future__ import annotations

import pytest
from litestar.testing import TestClient

from ocr_service.app import create_app
from ocr_service.files import detect_type

from .conftest import API_KEY, InlineRunner, make_settings

AUTH = {"X-API-Key": API_KEY}


@pytest.fixture()
def client():
    settings = make_settings()
    with TestClient(create_app(settings, InlineRunner(settings))) as c:
        yield c


def upload(client, name, data, params=None, headers=AUTH):
    return client.post("/v1/ocr", files={"file": (name, data)}, params=params or {}, headers=headers)


# ---------------------------------------------------------------- file types

@pytest.mark.parametrize("key,kind", [("png", "png"), ("jpeg", "jpeg"), ("gif", "gif"),
                                      ("heic", "heic"), ("text_pdf", "pdf"), ("scanned_pdf", "pdf")])
def test_detect_type(samples, key, kind):
    assert detect_type(samples[key]) == kind


@pytest.mark.parametrize("key,name", [("png", "a.png"), ("jpeg", "a.jpg"), ("jpeg", "a.jpeg"),
                                      ("gif", "a.gif"), ("heic", "a.heic")])
def test_images(client, samples, key, name):
    r = upload(client, name, samples[key])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["page_count"] == 1
    assert body["pages"][0]["source"] == "ocr"
    assert body["text"].startswith("dummy text")
    assert r.headers["x-request-id"] == body["request_id"]


def test_jpeg_exif_rotation_applied(client, samples):
    # 400x120 image with "rotate 90" EXIF must reach the OCR as 120x400
    assert upload(client, "a.jpg", samples["jpeg"]).json()["text"] == "dummy text 120x400"


def test_pdf_text_layer_is_used_without_ocr(client, samples):
    body = upload(client, "a.pdf", samples["text_pdf"]).json()
    assert body["page_count"] == 2
    assert [p["source"] for p in body["pages"]] == ["text_layer", "text_layer"]
    assert "real text layer" in body["text"]


def test_pdf_force_ocr(client, samples):
    body = upload(client, "a.pdf", samples["text_pdf"], {"force_ocr": "true"}).json()
    assert [p["source"] for p in body["pages"]] == ["ocr", "ocr"]


def test_scanned_pdf_goes_to_ocr(client, samples):
    body = upload(client, "scan.pdf", samples["scanned_pdf"]).json()
    assert body["pages"][0]["source"] == "ocr"


def test_include_lines(client, samples):
    line = upload(client, "a.png", samples["png"], {"include_lines": "true"}).json()["pages"][0]["lines"][0]
    assert set(line) == {"text", "confidence", "box"}
    assert len(line["box"]) == 4


def test_lines_omitted_by_default(client, samples):
    assert "lines" not in upload(client, "a.png", samples["png"]).json()["pages"][0]


# ---------------------------------------------------------------- validation

def test_unsupported_type(client):
    r = upload(client, "notes.txt", b"just some text, not an image")
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_file_type"


def test_fake_extension_rejected(client):
    r = upload(client, "evil.png", b"MZ\x90\x00 not really a png")
    assert r.status_code == 415


def test_empty_file(client):
    assert upload(client, "a.png", b"").json()["error"]["code"] in {"empty_file", "invalid_request"}


def test_corrupt_image(client, samples):
    r = upload(client, "broken.png", samples["png"][:60])
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "unprocessable_document"


def test_file_over_10mb(client, samples):
    big = samples["png"] + b"\0" * (10 * 1024 * 1024)
    r = upload(client, "big.png", big)
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "file_too_large"


def test_file_exactly_10mb_allowed(client, samples):
    data = samples["png"] + b"\0" * (10 * 1024 * 1024 - len(samples["png"]))
    assert len(data) == 10 * 1024 * 1024
    assert upload(client, "ten.png", data).status_code == 200


def test_bad_language(client, samples):
    r = upload(client, "a.png", samples["png"], {"lang": "../../etc"})
    assert r.status_code == 400


def test_too_many_pdf_pages(samples):
    settings = make_settings(max_pdf_pages=1)
    with TestClient(create_app(settings, InlineRunner(settings))) as c:
        r = upload(c, "a.pdf", samples["text_pdf"])
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "too_many_pages"


def test_missing_file_field(client):
    r = client.post("/v1/ocr", files={"wrong": ("a.png", b"x")}, headers=AUTH)
    assert r.status_code == 400


# ---------------------------------------------------------------- auth

def test_no_key(client, samples):
    r = upload(client, "a.png", samples["png"], headers={})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_wrong_key(client, samples):
    assert upload(client, "a.png", samples["png"], headers={"X-API-Key": "nope" * 5}).status_code == 401


def test_bearer_key(client, samples):
    assert upload(client, "a.png", samples["png"], headers={"Authorization": f"Bearer {API_KEY}"}).status_code == 200


def test_health_requires_key(client):
    assert client.get("/v1/health").status_code == 401
    r = client.get("/v1/health", headers=AUTH)
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_docs_protected_by_default(client):
    assert client.get("/docs/openapi.json").status_code == 401
    spec = client.get("/docs/openapi.json", headers=AUTH).json()
    assert "ApiKey" in spec["components"]["securitySchemes"]


def test_docs_can_be_public(samples):
    settings = make_settings(docs_public=True)
    with TestClient(create_app(settings, InlineRunner(settings))) as c:
        assert c.get("/docs/openapi.json").status_code == 200
        assert upload(c, "a.png", samples["png"], headers={}).status_code == 401


def test_short_api_key_rejected_at_startup():
    with pytest.raises(ValueError):
        make_settings(api_keys=("short",))
