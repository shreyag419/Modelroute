"""Deployment boundaries and aggregate process telemetry. No prompt storage."""

import base64
import hmac
import os
from collections import Counter
from pathlib import Path
from time import monotonic

from fastapi.responses import JSONResponse

PUBLIC = {
    ("GET", "/health"),
    ("GET", "/live"),
    ("GET", "/api/models"),
    ("GET", "/api/policies"),
    ("GET", "/api/research/results"),
    ("GET", "/api/card"),
    ("GET", "/api/versions"),
    ("POST", "/api/compare"),
}


def secret(name):
    path = os.getenv(name + "_FILE")
    return (
        Path(path).read_text(encoding="utf8").strip()
        if path
        else os.getenv(name, "").strip()
    )


class Access:
    def __init__(self, mode, *, public_generation=None):
        if mode not in {"local", "demo", "private"}:
            raise ValueError("Invalid MODELROUTE_MODE")
        self.mode = mode
        if public_generation is None:
            public_generation = os.getenv("PUBLIC_GENERATION") == "1"
        self.public_generation = mode == "demo" and public_generation
        self.allowed = PUBLIC.copy()
        if self.public_generation:
            self.allowed.update({("GET", "/api/generation"), ("POST", "/api/generate")})
        self.started = monotonic()
        self.counts = Counter()
        self.active = 0
        self.limit = int(os.getenv("MAX_INFLIGHT", "4"))
        if self.limit < 1:
            raise ValueError("MAX_INFLIGHT must be positive")
        if mode == "private":
            password = secret("OPERATOR_PASSWORD")
            if len(password) < 32:
                raise ValueError(
                    "Private mode needs a strong operator password (32+ characters)"
                )
            self.expected = b"Basic " + base64.b64encode(
                ("operator:" + password).encode()
            )

    def check(self, request):
        path = request.url.path
        if path in {"/live", "/health"}:
            return None
        if self.mode == "demo" and (request.method, path) not in self.allowed:
            return JSONResponse(
                {"detail": "Unavailable in public demo"}, status_code=403
            )
        if self.mode == "private" and not hmac.compare_digest(
            request.headers.get("authorization", "").encode(), self.expected
        ):
            return JSONResponse(
                {"detail": "Operator sign-in required"},
                status_code=401,
                headers={
                    "WWW-Authenticate": 'Basic realm="ModelRoute", charset="UTF-8"'
                },
            )
        if (
            self.mode != "local"
            and request.method == "POST"
            and (
                request.headers.get("content-type", "").split(";")[0].strip().lower()
                != "application/json"
            )
        ):
            return JSONResponse({"detail": "JSON required"}, status_code=415)
        if self.mode != "local" and self.active >= self.limit:
            return JSONResponse(
                {"detail": "Busy, retry shortly"},
                status_code=429,
                headers={"Retry-After": "2"},
            )
        return None

    def metrics(self):
        return {
            "uptime_seconds": int(monotonic() - self.started),
            "requests_by_status": dict(self.counts),
            "in_flight": self.active,
        }
