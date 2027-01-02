"""Optional OpenRouter execution. No generated text enters the research or ledger."""

import asyncio
import json
import os
import sqlite3
from collections import deque
from time import monotonic
from typing import Annotated

import httpx
from fastapi import Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import StrictBool

from .operations import secret
from .quota import DailyQuota
from .schemas import RequestData

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openrouter/free"


class Generation(RequestData):
    consent: StrictBool


def event(kind, **fields):
    return json.dumps({"type": kind, **fields}, allow_nan=False) + "\n"


async def provider(key, prompt, transport=None):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "max_tokens": 1024,
    }
    start = monotonic()
    model = None
    usage = {}
    length = 0
    finish = None
    async with (
        httpx.AsyncClient(
            timeout=httpx.Timeout(40, connect=8), trust_env=False, transport=transport
        ) as client,
        client.stream(
            "POST", URL, json=payload, headers={"Authorization": "Bearer " + key}
        ) as response,
    ):
        if response.status_code != 200:
            reason = {
                429: "Free provider quota reached. Try again later.",
                401: "OpenRouter rejected the server key.",
                403: "OpenRouter denied this request.",
            }.get(response.status_code, "Free model unavailable. Try again later.")
            yield event("error", message=reason)
            return
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                if not length or finish not in ("stop", "length"):
                    break
                yield event(
                    "done",
                    model=model,
                    usage=usage,
                    truncated=finish == "length",
                    latency_ms=round((monotonic() - start) * 1000),
                )
                return
            chunk = json.loads(raw)
            choices = chunk.get("choices") or [{}]
            choice = choices[0]
            if chunk.get("error") or choice.get("error"):
                break
            reported = chunk.get("model")
            if isinstance(reported, str) and reported and reported != MODEL:
                model = reported[:180]
            for field in ("prompt_tokens", "completion_tokens"):
                value = (chunk.get("usage") or {}).get(field)
                if type(value) is int and value >= 0:
                    usage[field] = value
            finish = choice.get("finish_reason") or finish
            text = (choice.get("delta") or {}).get("content")
            if isinstance(text, str) and text:
                length += len(text)
                if length > 64000:
                    break
                yield event("delta", text=text, model=model)
        yield event("error", message="Free model returned an incomplete answer.")


def visitor(request: Request):
    values = request.headers.getlist("x-route-client")
    return values[0] if len(values) == 1 else ""


def register(
    api,
    workspace,
    recommend,
    *,
    public=False,
    enabled=True,
    quota=None,
    client_ip=visitor,
):
    key = secret("OPENROUTER_API_KEY") if enabled else ""
    attempts = deque()
    active = asyncio.Lock()
    if public and quota is None:
        quota = DailyQuota(os.environ["PUBLIC_QUOTA_DB"])
    identity = client_ip if public else workspace

    @api.get("/api/generation")
    def capability(request: Request):
        if quota and key:
            try:
                _, remaining = quota.check(client_ip(request))
                return {"enabled": True, "quota": remaining}
            except (ValueError, sqlite3.Error, httpx.HTTPError):
                return {"enabled": False}
        return {"enabled": bool(key)}

    @api.post("/api/generate", response_class=StreamingResponse)
    def generate(data: Generation, owner: Annotated[str, Depends(identity)]):
        if not key and not public:
            raise HTTPException(503, "Free generation is disabled.")
        if not data.consent:
            raise HTTPException(403, "External generation requires consent.")
        # Recompute a read-only preview. Never trust a client-provided selection.
        decision = recommend(data, owner, False)

        async def stream():
            yield event("route", decision=decision.model_dump())
            if decision.abstained or decision.selected is None:
                yield event("error", message="Router abstained. No prompt was sent.")
                return
            if not key:
                yield event(
                    "error", message="Free answers unavailable. Recommendation only."
                )
                return
            now = monotonic()
            while attempts and attempts[0] <= now - (60 if public else 86400):
                attempts.popleft()
            if (
                active.locked()
                or (not public and len(attempts) >= 40)
                or (len(attempts) >= 5 and attempts[-5] > now - 60)
            ):
                yield event(
                    "error",
                    message="Generation busy or quota reached. Try again later.",
                )
                return
            async with active:
                if quota:
                    try:
                        permitted, remaining = await asyncio.to_thread(
                            quota.check, owner, reserve=True
                        )
                    except (ValueError, sqlite3.Error, httpx.HTTPError):
                        yield event(
                            "error", message="Quota unavailable. Recommendation only."
                        )
                        return
                    yield event("quota", quota=remaining)
                    if not permitted:
                        yield event(
                            "error",
                            message="Daily free answers used. Recommendation only.",
                        )
                        return
                attempts.append(now)
                try:
                    async with asyncio.timeout(90):
                        async for line in provider(key, data.prompt):
                            yield line
                except (httpx.TimeoutException, TimeoutError):
                    yield event("error", message="Free model timed out.")
                except (
                    httpx.HTTPError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    KeyError,
                    IndexError,
                ):
                    yield event("error", message="Free model connection failed.")

        return StreamingResponse(
            stream(),
            media_type="application/x-ndjson",
            headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"},
        )
