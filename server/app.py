"""GuardianSwarm studio server: a read-only API over prebuilt research data, plus the web app.

It never loads a checkpoint, runs a simulation or writes a file. Every response comes from
an allow-list built at startup, so request input is only ever used as a dictionary key.
"""
import gzip
import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, get_args

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("GS_DATA_DIR", ROOT / "data/studio"))
WEB = Path(os.getenv("GS_WEB_DIR", ROOT / "web/dist"))
BASE = "/" + os.getenv("GS_BASE_PATH", "").strip("/") if os.getenv("GS_BASE_PATH", "").strip("/") else ""
REVISION = os.getenv("GS_REVISION", "development")
RATE_PER_MINUTE = int(os.getenv("GS_RATE_PER_MINUTE", "240"))
VERSION = "2.0.0"
# The only client-side routes; anything else is a real 404 (with the app's own not-found page).
ROUTES = {"", "replay", "analytics", "evaluation", "models", "lab", "methodology"}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
       "font-src 'self'; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; base-uri 'self'; "
       "form-action 'none'; frame-ancestors 'none'")
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".woff2": "font/woff2", ".woff": "font/woff", ".png": "image/png",
         ".json": "application/json", ".txt": "text/plain; charset=utf-8", ".webmanifest": "application/manifest+json"}
log = logging.getLogger("guardianswarm")


Collection = Literal["runs", "models", "evaluation", "replays", "environment", "lab", "lab_policies", "provenance", "reproduction"]


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    revision: str
    uptime_seconds: int


class Ready(BaseModel):
    ready: bool
    runs: int
    models: int
    replays: int


class Blob:
    """An immutable file held gzip-compressed in memory."""

    def __init__(self, path: Path):
        raw = path.read_bytes()
        if path.suffix == ".gz":
            self.gz, path = raw, path.with_suffix("")
        elif path.suffix in (".woff2", ".woff", ".png"):
            self.gz = None
            self.raw = raw
        else:
            self.gz = gzip.compress(raw, 6, mtime=0)
        self.type = "text/csv; charset=utf-8" if path.suffix == ".csv" else TYPES.get(path.suffix, "application/octet-stream")
        self.etag = f'"{hashlib.sha256(raw).hexdigest()[:20]}"'

    def respond(self, request: Request, cache: str, status=200, filename=None) -> Response:
        headers = {"ETag": self.etag, "Cache-Control": cache, "Vary": "Accept-Encoding"}
        if filename:
            headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        if status == 200 and request.headers.get("if-none-match", "").removeprefix("W/") == self.etag:
            return Response(status_code=304, headers=headers)
        if self.gz is None:
            body = self.raw
        elif "gzip" in request.headers.get("accept-encoding", ""):
            body = self.gz
            headers["Content-Encoding"] = "gzip"
        else:
            body = gzip.decompress(self.gz)
        return Response(body, status, headers, self.type)


class Store:
    def __init__(self):
        self.api: dict[str, Blob] = {}
        self.csv: dict[str, Blob] = {}
        self.web: dict[str, Blob] = {}
        self.counts = {}

    def load(self):
        for name in get_args(Collection):
            self.api[name] = Blob(DATA / f"{name}.json")
        for name in ("runs", "models", "replays"):
            self.counts[name] = len(json.loads((DATA / f"{name}.json").read_text()))
        for path in (DATA / "runs").glob("*.json"):
            self.api[f"runs/{path.stem}"] = Blob(path)
        for path in (DATA / "replays").glob("*.json.gz"):
            self.api[f"replays/{path.name[:-8]}"] = Blob(path)
        for path in (DATA / "csv").glob("*.csv.gz"):
            self.csv[path.name[:-7]] = Blob(path)
        if WEB.is_dir():
            for path in WEB.rglob("*"):
                if path.is_file():
                    self.web[path.relative_to(WEB).as_posix()] = Blob(path)


class RateLimiter:
    """Token bucket per client address; the table itself is bounded."""

    def __init__(self, per_minute: int, clients: int = 2048):
        self.rate, self.capacity, self.clients = per_minute / 60, max(per_minute / 3, 1), clients
        self.table: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def retry_after(self, client: str, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        tokens, last = self.table.pop(client, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        wait = 0.0 if tokens >= 1 else (1 - tokens) / self.rate
        self.table[client] = (tokens - 1 if wait == 0 else tokens, now)
        if len(self.table) > self.clients:
            self.table.popitem(last=False)
        return wait


store = Store()
limiter = RateLimiter(RATE_PER_MINUTE)
started = time.monotonic()


@asynccontextmanager
async def lifespan(_: FastAPI):
    store.load()
    log.info("loaded %s", store.counts)
    yield


app = FastAPI(title="GuardianSwarm", version=VERSION, lifespan=lifespan, redirect_slashes=False,
              docs_url=None, redoc_url=None, openapi_url=f"{BASE}/api/openapi.json")


@app.exception_handler(RequestValidationError)
async def unknown_name(_: Request, __: RequestValidationError):
    """Every parameter is a name from a fixed set, so an invalid one is simply not found."""
    return JSONResponse({"detail": "Not found."}, 404)


@app.middleware("http")
async def guard(request: Request, call_next):
    path = request.url.path
    if request.method not in ("GET", "HEAD"):
        response = JSONResponse({"detail": "This service is read-only."}, 405, {"Allow": "GET, HEAD"})
    elif int(request.headers.get("content-length") or 0) > 0 or "transfer-encoding" in request.headers:
        response = JSONResponse({"detail": "Request bodies are not accepted."}, 413)
    elif len(request.url.query) > 1024:
        response = JSONResponse({"detail": "Query string too long."}, 414)
    else:
        wait = 0.0
        if path.startswith(f"{BASE}/api/") and not path.endswith(("/api/health", "/api/ready")):
            wait = limiter.retry_after(request.client.host if request.client else "unknown")
        if wait:
            response = JSONResponse({"detail": "Too many requests. Please slow down."}, 429,
                                    {"Retry-After": str(int(wait) + 1)})
        else:
            try:
                response = await call_next(request)
            except Exception:
                log.exception("unhandled error")
                response = JSONResponse({"detail": "Something went wrong on the server."}, 500)
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    return response


def send(request: Request, key: str) -> Response:
    blob = store.api.get(key)
    if blob is None:
        raise HTTPException(404, "Not found.")
    return blob.respond(request, "public, max-age=300")


def methods(path, **kw):
    return app.api_route(f"{BASE}/api{path}", methods=["GET", "HEAD"], **kw)


@methods("/health", response_model=Health)
async def health():
    return Health(status="ok", version=VERSION, revision=REVISION, uptime_seconds=int(time.monotonic() - started))


@methods("/ready", response_model=Ready)
async def ready(response: Response):
    ok = bool(store.counts) and "index.html" in store.web
    response.status_code = 200 if ok else 503
    return Ready(ready=ok, runs=store.counts.get("runs", 0), models=store.counts.get("models", 0),
                 replays=store.counts.get("replays", 0))


@methods("/runs/{run_id}")
async def run(request: Request, run_id: str):
    return send(request, f"runs/{run_id}")


@methods("/replays/{replay_id}")
async def replay(request: Request, replay_id: str):
    return send(request, f"replays/{replay_id}")


@methods("/export/{name}.csv")
async def export(request: Request, name: str):
    blob = store.csv.get(name)
    if blob is None:
        raise HTTPException(404, "Not found.")
    return blob.respond(request, "public, max-age=300", filename=f"guardianswarm-{name}.csv")


@methods("/{collection}")
async def collection(request: Request, collection: Collection):
    return send(request, collection)


@app.api_route(BASE + "/api/{rest:path}", methods=["GET", "HEAD"], include_in_schema=False)
async def api_missing(rest: str):
    raise HTTPException(404, "Not found.")


if BASE:
    @app.api_route(BASE, methods=["GET", "HEAD"], include_in_schema=False)
    async def add_slash():
        return RedirectResponse(f"{BASE}/", 308)


@app.api_route(BASE + "/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
async def web(request: Request, path: str):
    blob = store.web.get(path)
    if blob and path != "index.html":
        immutable = path.startswith("assets/")
        return blob.respond(request, "public, max-age=31536000, immutable" if immutable else "public, max-age=3600")
    index = store.web.get("index.html")
    if index is None:
        raise HTTPException(404, "Not found.")
    return index.respond(request, "no-cache", 200 if path.rstrip("/") in ROUTES else 404)
