# OCR API

An async OCR web service built with **Litestar** and **PaddleOCR PP-OCRv6 Medium**.

- **Formats:** JPG, JPEG, PNG, GIF (first frame), HEIC, PDF. The type is checked from the file's contents, not its name.
- **Max size:** 10 MB per file. Larger uploads are rejected before they are read fully.
- **Fast, and sized to the machine:**
  - The service detects CPU cores, RAM and Docker/cgroup limits, then picks how many OCR workers and threads to run.
  - OCR runs in worker processes with the models preloaded and warmed up, so the async server is never blocked.
  - The pages of a scanned PDF are spread across all workers at once.
  - Digital PDFs use their built-in text layer, which takes milliseconds.
  - Results are cached: sending the same file again returns instantly, and identical requests that arrive together are merged into one OCR job.
- **Secure:** every endpoint, including `/v1/health`, needs an API key. Keys are compared in constant time.
- **Production details:**
  - Requests over capacity get `503` (no unbounded queueing), and each request has a timeout.
  - A crashed worker pool restarts automatically.
  - Every response has an `X-Request-ID` header, and each request gets one access-log line.
  - Errors are returned as JSON, and Swagger docs are served at `/docs`.

## Setup (macOS / Linux, Python 3.13)

PaddlePaddle supports Python 3.10–3.13 only, so use a 3.13 virtual environment:

```bash
cd ocr-api
python3.13 -m venv .venv313
source .venv313/bin/activate
pip install -U pip -r requirements.txt

cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"   # paste into OCR_API_KEYS in .env
```

## Run

```bash
python serve.py
```
It prints what it detected and the pool size it chose, for example:
```
Machine : Darwin/arm64, 10 physical / 10 logical CPUs, 4 performance cores, RAM 16.0 GB (12.0 GB usable) -> balanced profile on 10 core(s)
OCR pool: 5 worker(s) x 2 thread(s), queue 80, cache 1000 results
Server  : loop=uvloop, http=httptools
```
The first start downloads the models. The server reports ready once every worker has loaded and warmed up its model.
Run **one** server process: parallelism comes from the OCR worker pool, so more web processes would only
duplicate the models in memory.

### Get the most out of your machine

1. Choose a profile in `.env`:
   - `OCR_PROFILE=throughput`: one thread per worker and one worker per core. Handles the most requests per second, which suits many small images.
   - `OCR_PROFILE=balanced` (default): two threads per worker. Good requests per second and good speed per file.
   - `OCR_PROFILE=latency`: one worker with up to 8 threads. Finishes a single big file fastest, but handles fewer requests at once.
2. Measure on your machine, then compare profiles:
   ```bash
   pip install httpx
   python bench.py --key YOUR_KEY --file sample.jpg --concurrency 16 --requests 200
   ```
   It prints requests/second and p50/p95/p99 latency. Caching is off during the test, so every request does real OCR.
3. If the machine swaps or runs out of RAM, lower `OCR_WORKERS`. If the benchmark shows `503`, raise
   `OCR_MAX_QUEUE` or lower the concurrency.
4. Load only the languages you use (`OCR_PRELOAD_LANGS`): each language costs RAM in every worker.
5. Linux server with an NVIDIA GPU: install `paddlepaddle-gpu` and set `OCR_DEVICE=gpu`. The service runs
   two workers per GPU and spreads them across all GPUs.

`GET /v1/health` shows the chosen pool size plus live counters: requests, cache hits and merged requests.

Docker:
```bash
docker build -t ocr-api .
docker run -p 8000:8000 --env-file .env --cpus 8 --memory 8g ocr-api   # the pool sizes itself to these limits
```

## API

Send the key as `X-API-Key: <key>` (or `Authorization: Bearer <key>`).

### `POST /v1/ocr`
Multipart upload in the field `file`.

| Query param | Default | |
|---|---|---|
| `lang` | `en` | `en`, `hi`, `fr`, `ch`, `japan`, `ta`, … (`en` also covers ~45 other Latin-script languages) |
| `include_lines` | `false` | add every line with `confidence` and a 4-point `box` |
| `force_ocr` | `false` | PDFs: OCR every page even if it already has a text layer |
| `min_score` | `0.5` | drop lines below this confidence |
| `use_cache` | `true` | `false` = always run OCR again; the response field `cached` shows whether a cached result was used |

```bash
curl -H "X-API-Key: $KEY" -F "file=@receipt.jpg" http://localhost:8000/v1/ocr
curl -H "X-API-Key: $KEY" -F "file=@scan.pdf" "http://localhost:8000/v1/ocr?lang=hi&include_lines=true"
```

```json
{
  "request_id": "c98346ec098e4f8eb490bc0f2f38af1f",
  "filename": "receipt.jpg",
  "file_type": "jpeg",
  "size_bytes": 482113,
  "language": "en",
  "page_count": 1,
  "text": "TOTAL 1,299.00\nThank you",
  "pages": [{ "page": 1, "source": "ocr", "text": "TOTAL 1,299.00\nThank you" }],
  "cached": false,
  "timing": { "total_ms": 412.3, "processing_ms": 405.9 }
}
```
`source` is `ocr` or `text_layer`. A `text_layer` page came from a digital PDF and needed no OCR.

Python client:
```python
import httpx, asyncio

async def main():
    async with httpx.AsyncClient(headers={"X-API-Key": "YOUR_KEY"}, timeout=120) as client:
        with open("photo.heic", "rb") as f:
            r = await client.post("http://localhost:8000/v1/ocr", files={"file": f})
        r.raise_for_status()
        print(r.json()["text"])

asyncio.run(main())
```

### `GET /v1/health`
`{"status": "ok", "workers": 5, "cpu_threads": 2, "inflight": 0, "capacity": 85, "machine": "...", "stats": {"requests": 120, "cache_hits": 31, "merged": 4}}`

### `GET /docs`
Swagger UI. Click **Authorize** and paste your key. Set `OCR_DOCS_PUBLIC=true` to open the docs without a key
(the API itself stays protected).

### Errors
All errors look like this: `{"error": {"code": "...", "message": "..."}, "request_id": "..."}`

| Status | `code` |
|---|---|
| 400 | `empty_file`, `unsupported_language`, `invalid_request` |
| 401 | `unauthorized` (missing or wrong key) |
| 413 | `file_too_large` |
| 415 | `unsupported_file_type` |
| 422 | `unprocessable_document` (corrupt / password-protected), `too_many_pages`, `image_too_large` |
| 503 | `server_busy` (retry after `Retry-After` seconds), `ocr_unavailable` |
| 504 | `ocr_timeout` |

## Speed tuning

| Setting | Effect |
|---|---|
| `OCR_PROFILE` | `throughput` / `balanced` / `latency` (see above). `OCR_WORKERS`, `OCR_CPU_THREADS` and `OCR_MAX_QUEUE` override the automatic values. |
| `OCR_CACHE_SIZE` | Number of results kept in memory (default 1000; 0 = off). A request can skip the cache with `?use_cache=false`. |
| `OCR_TEXTLINE_ORIENTATION=false` | Noticeably faster; only needed for upside-down text. |
| `OCR_PDF_DPI=150` | Faster scanned PDFs; 200 is a good balance. |
| `OCR_PRELOAD_LANGS=en,hi` | Load the languages you use at startup, so the first request in each is fast. |
| `OCR_ENGINE=onnxruntime` | Alternative CPU backend (`pip install onnxruntime`); benchmark it against the default on your machine. |
| `OCR_DEVICE=gpu:0` | NVIDIA GPU with `paddlepaddle-gpu`. |

To test the API without loading any model (for example, for load testing): `OCR_BACKEND=dummy`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```
The tests cover every file format, EXIF rotation, transparent PNGs, digital vs scanned PDFs, the 10 MB limit,
API-key auth, error codes, the real worker-process pool, hardware tuning, PDF page splitting, caching and request merging. They use the dummy backend, so they run in seconds.

## Layout

```
ocr_service/
  app.py      Litestar app: routes, API-key guard, errors, request IDs, OpenAPI
  runner.py   async bridge to the OCR pool: cache, request merging, PDF page splitting, queue limit, timeout, auto-restart
  hardware.py detects CPU / RAM / container limits / GPUs and sizes the pool
  engine.py   runs in workers: decoding (Pillow, pillow-heif, pypdfium2) + PaddleOCR
  files.py    file-type detection from magic bytes
  config.py   settings from env / .env
  errors.py   errors raised by the workers
serve.py      tuned launcher (uvloop + httptools, auto-sized pool)
bench.py      load test: requests/second and latency percentiles
```
