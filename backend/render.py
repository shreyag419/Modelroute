"""Single-container hosting with public comparisons and optional free answers."""

import logging
import os
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

from .main import create_app
from .operations import secret
from .quota import UpstashQuota

FRONTEND = Path("/app/static")
log = logging.getLogger(__name__)
# Reject spoofed client identifiers by using a small shared budget instead.
COMPARISONS_PER_MINUTE = 60
REQUESTS_PER_SECOND = 30


def render_client(request: Request):
    # The public Render endpoint is behind Cloudflare. Ignore arbitrary X-Route-Client
    # and X-Forwarded-For values supplied by callers.
    addresses = request.headers.getlist("cf-connecting-ip")
    return addresses[0] if len(addresses) == 1 else ""


def render_app(frontend=FRONTEND, app=None):
    mode = os.getenv("RENDER_ACCESS", "demo")
    if mode not in {"demo", "private"}:
        raise ValueError("RENDER_ACCESS must be demo or private")
    api = app
    if api is None:
        quota = None
        if mode == "demo" and os.getenv("PUBLIC_GENERATION") == "1":
            url = os.getenv("UPSTASH_REDIS_REST_URL", "")
            token = secret("UPSTASH_REDIS_REST_TOKEN")
            if url and token and secret("OPENROUTER_API_KEY"):
                try:
                    quota = UpstashQuota(url, token)
                except ValueError:
                    log.warning("Public answers disabled: invalid Upstash endpoint")
        api = create_app(
            mode=mode,
            path="/tmp/modelroute.sqlite3",
            public_generation=quota is not None,
            public_quota=quota,
            public_client_ip=render_client,
            allow_generation=False,
        )

    @asynccontextmanager
    async def lifespan(_app):
        async with api.router.lifespan_context(api):
            yield

    web = Starlette(
        routes=[
            Mount(
                "/assets", StaticFiles(directory=frontend / "assets", check_dir=False)
            ),
            Mount("/", api),
        ],
        lifespan=lifespan,
    )
    comparisons = deque()
    requests = deque()

    def available(bucket, limit, window, now):
        while bucket and bucket[0] <= now - window:
            bucket.popleft()
        if len(bucket) >= limit:
            return False
        bucket.append(now)
        return True

    @web.middleware("http")
    async def public(request, call_next):
        path = request.url.path
        now = monotonic()
        health = path in {"/health", "/live"}
        allowed = health or available(requests, REQUESTS_PER_SECOND, 1, now)
        if allowed and path.startswith("/api/") and request.method == "POST":
            allowed = available(comparisons, COMPARISONS_PER_MINUTE, 60, now)
        if not allowed:
            response = JSONResponse(
                {"detail": "Demo rate limit reached. Try again shortly."},
                status_code=429,
                headers={"Retry-After": "60", "Cache-Control": "no-store"},
            )
        elif (
            request.method in {"GET", "HEAD"}
            and path.split("/")[1]
            not in {"api", "assets", "health", "live", "docs", "redoc", "openapi.json"}
            and "." not in path.rsplit("/", 1)[-1]
        ):
            response = FileResponse(
                frontend / "index.html", headers={"Cache-Control": "no-cache"}
            )
        else:
            response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
                "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            }
        )
        return response

    return web


app = render_app()
