"""Local, public demo and operator recommendation API. Optional free generation."""

import asyncio
import hashlib
import hmac
import json
import logging
import os
from collections import Counter
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from sqlalchemy import select
from starlette.exceptions import HTTPException as StarletteError

from . import research
from . import storage as db
from .generation import register, visitor
from .inference import VERSION, Router
from .operations import Access
from .package import BUNDLE, DIGESTS, ROOT
from .retention import cleanup
from .schemas import (
    Analytics,
    Feedback,
    ModelInfo,
    NewSession,
    RequestData,
    Result,
    SessionView,
)

log = logging.getLogger("uvicorn.error")


def workspace(
    x_workspace: UUID = Header(
        description="Private random UUID, retain as a bearer secret"
    ),
):
    return hashlib.sha256(x_workspace.bytes).hexdigest()


def error(status, message):
    return JSONResponse({"detail": message}, status_code=status)


def create_app(
    path=None,
    bundle=BUNDLE,
    mode=None,
    *,
    public_generation=None,
    public_quota=None,
    public_client_ip=visitor,
    allow_generation=True,
):
    mode = os.getenv("MODELROUTE_MODE", "local") if mode is None else mode
    access = Access(mode, public_generation=public_generation)
    demo = mode == "demo"
    retention = int(os.getenv("RETENTION_DAYS", "0"))
    if retention < 0:
        raise ValueError("Use 0 to disable retention")

    async def maintain(app):
        while True:
            await asyncio.sleep(86400)
            try:
                counts = await asyncio.to_thread(
                    cleanup, app.state.engine, retention, apply=True
                )
                log.info(json.dumps({"event": "cleanup", **counts}))
            except Exception:  # noqa: BLE001 - keep the maintenance loop alive
                log.error('{"event":"cleanup_failed"}')

    @asynccontextmanager
    async def lifespan(app):
        app.state.router = None
        try:
            app.state.router = Router(bundle)
        except Exception as exc:  # noqa: BLE001 - redact errors at the service boundary
            log.error(
                json.dumps({"event": "artifact_failure", "kind": type(exc).__name__})
            )
        app.state.research = JSONResponse(research.results())
        task = None
        if not demo:
            app.state.engine = db.database(
                path or os.getenv("DATABASE_PATH", "modelroute.sqlite3")
            )
            if retention:
                counts = cleanup(app.state.engine, retention, apply=True)
                log.info(json.dumps({"event": "cleanup", **counts}))
                task = asyncio.create_task(maintain(app))
        try:
            yield
        finally:
            if task:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            if not demo:
                app.state.engine.dispose()

    api = FastAPI(
        title="ModelRoute",
        version="10.0",
        openapi_url=None if demo else "/openapi.json",
        lifespan=lifespan,
        description="Optional free generation on explicit request. Candidate costs in historical USD per thousand. Ledger totals in USD.",
    )
    if mode == "local":
        api.add_middleware(
            CORSMiddleware,
            allow_origins=os.getenv(
                "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(","),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Workspace"],
        )

    @api.middleware("http")
    async def guard(request, call_next):
        response = access.check(request)
        if response is None:
            access.active += 1
            try:
                response = await size_limit(request, call_next)
            finally:
                access.active -= 1
        access.counts[str(response.status_code)] += 1
        response.headers["Cache-Control"] = "no-store"
        return response

    async def size_limit(request, call_next):
        if request.method == "POST":
            size = 0
            chunks = []
            async for chunk in request.stream():
                size += len(chunk)
                if size > 65536:
                    return error(413, "Request exceeds 64 KiB")
                chunks.append(chunk)
            request._body = b"".join(chunks)
        try:
            return await call_next(request)
        except Exception as exc:  # noqa: BLE001 - redact errors at the service boundary
            log.error(
                json.dumps({"event": "request_failure", "kind": type(exc).__name__})
            )
            return error(
                500, "Request failed without a confirmed result. Check history."
            )

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        first = exc.errors()[0]
        return error(422, f"{first['loc'][-1]}: {first['msg']}")

    @api.exception_handler(StarletteError)
    async def failed(request, exc):
        return error(exc.status_code, exc.detail)

    def engine():
        return api.state.engine

    def router():
        if not api.state.router:
            raise HTTPException(
                503, "Inference unavailable. Verify the Phase 7 bundle and restart."
            )
        return api.state.router

    @api.get("/live")
    def live():
        return {"status": "alive"}

    @api.get("/api/metrics")
    def metrics():
        return access.metrics()

    @api.get("/health")
    def health() -> dict[str, str]:
        router()
        if not demo:
            with engine().connect() as conn:
                conn.exec_driver_sql("SELECT 1")
        status = {"status": "ready", "version": VERSION, "mode": mode}
        if access.public_generation:
            status["public_generation"] = "limited"
        return status

    @api.get("/api/models")
    def models() -> list[ModelInfo]:
        return research.models()

    @api.get("/api/policies")
    def policies() -> dict[str, str]:
        options = {
            "maximum": "TF-IDF Ridge · unconstrained",
            "balanced": "Mapped forest · Q90 cap",
            "saver": "Fixed quality · estimated pacing",
            "adaptive": "Rejected · offline research only",
        }

        if demo:
            options.pop("saver")
        return options

    @api.get("/api/research/results")
    def results() -> dict[str, list[dict[str, str]]]:
        return api.state.research

    @api.get("/api/card", response_class=PlainTextResponse)
    def card() -> str:
        return (ROOT / "reports/final_model_card.md").read_text(encoding="utf-8-sig")

    @api.get("/api/versions")
    def versions() -> dict[str, str]:
        return DIGESTS

    if demo:

        @api.post("/api/compare")
        def preview(data: RequestData) -> Result:
            if data.session_id or data.policy == "saver":
                raise HTTPException(403, "Sessions disabled in demo")
            start = perf_counter()
            model = router()
            result = model.decide(data, model.predict(data.prompt))
            result.latency_ms = round(1000 * (perf_counter() - start), 3)
            log.info(
                json.dumps(
                    {
                        "event": "preview",
                        "latency_ms": result.latency_ms,
                        "policy": data.policy,
                    }
                )
            )
            return result

        if access.public_generation:
            register(
                api,
                None,
                lambda data, _owner, _record: preview(data),
                public=True,
                quota=public_quota,
                client_ip=public_client_ip,
            )
        return api

    @api.post("/api/sessions", status_code=201)
    def create(data: NewSession, owner=Depends(workspace)) -> SessionView:
        sid, state = str(uuid4()), db.fresh(data)
        with db.transaction(engine()) as conn:
            conn.execute(db.sessions.insert().values(id=sid, owner=owner, state=state))
        return db.view(sid, state)

    @api.get("/api/sessions")
    def sessions(owner=Depends(workspace)) -> list[SessionView]:
        with engine().connect() as conn:
            return [
                db.view(row.id, row.state)
                for row in conn.execute(
                    select(db.sessions).where(db.sessions.c.owner == owner)
                )
            ]

    @api.get("/api/sessions/{session_id}")
    def session(session_id: UUID, owner=Depends(workspace)) -> SessionView:
        with engine().connect() as conn:
            return db.view(str(session_id), db.lookup(conn, owner, str(session_id)))

    @api.post("/api/sessions/{session_id}/reset")
    def reset(session_id: UUID, owner=Depends(workspace)) -> SessionView:
        sid = str(session_id)
        with db.transaction(engine()) as conn:
            old = db.lookup(conn, owner, sid)
            state = db.fresh(NewSession(**{k: old[k] for k in NewSession.model_fields}))
            db.save(conn, sid, state)
        return db.view(sid, state)

    def recommend(data, owner, record):
        start = perf_counter()
        model = router()
        pred = model.predict(data.prompt)
        sid = str(data.session_id) if data.session_id else None
        with db.transaction(engine()) as conn:
            state = db.lookup(conn, owner, sid) if sid else None
            result = model.decide(data, pred, state)
            window = None
            if state:
                if (
                    record
                    and state.get("t", 0) < state["horizon"]
                    and state.get("spend", 0) < 1000 * state["total_usd"]
                ):
                    window = state["window"]
                    db.apply(model, state, result)
                    db.save(conn, sid, state)
                result.session = db.view(sid, state)
            result.latency_ms = round(1000 * (perf_counter() - start), 3)
            if record:
                result.id = str(uuid4())
                conn.execute(
                    db.decisions.insert().values(
                        owner=owner,
                        id=result.id,
                        window=window,
                        record=result.model_dump(),
                    )
                )
        log.info(
            json.dumps(
                {
                    "event": "route" if record else "preview",
                    "policy": data.policy,
                    "latency_ms": result.latency_ms,
                    "abstained": result.abstained,
                }
            )
        )
        return result

    register(api, workspace, recommend, enabled=allow_generation)

    @api.post("/api/route")
    def route(data: RequestData, owner=Depends(workspace)) -> Result:
        return recommend(data, owner, True)

    @api.post("/api/compare", summary="Preview candidates without spending or logging")
    def compare(data: RequestData, owner=Depends(workspace)) -> Result:
        return recommend(data, owner, False)

    @api.post("/api/feedback", summary="Trusted operator cost reconciliation only")
    def feedback(
        data: Feedback, owner=Depends(workspace), authorization: str = Header("")
    ) -> Result:
        if mode == "private":
            raise HTTPException(403, "Feedback is local only")
        secret = os.getenv("FEEDBACK_TOKEN")
        if not secret or not hmac.compare_digest(
            authorization.encode(), ("Bearer " + secret).encode()
        ):
            raise HTTPException(403, "Trusted feedback is disabled or unauthorized")
        with db.transaction(engine()) as conn:
            row = conn.execute(
                select(db.decisions).where(
                    db.decisions.c.owner == owner,
                    db.decisions.c.id == str(data.decision_id),
                )
            ).first()
            if not row:
                raise HTTPException(404, "Decision not found")
            result = Result(**row.record)
            if result.abstained or result.observed_usd is not None:
                raise HTTPException(409, "Decision rejected or already reconciled")
            result.observed_usd = data.cost_usd
            conn.execute(
                db.events.insert().values(
                    decision_id=row.id,
                    event={
                        "cost_usd": data.cost_usd,
                        "at": datetime.now(UTC).isoformat(),
                    },
                )
            )
            conn.execute(
                db.decisions.update()
                .where(db.decisions.c.id == row.id)
                .values(record=result.model_dump())
            )
            if result.session_id:
                state = db.lookup(conn, owner, result.session_id)
                if state["window"] == row.window:
                    new = db.fresh(
                        NewSession(**{k: state[k] for k in NewSession.model_fields})
                    )
                    new["window"] = row.window
                    for item in conn.scalars(
                        select(db.decisions.c.record)
                        .where(
                            db.decisions.c.window == row.window,
                            db.decisions.c.owner == owner,
                        )
                        .order_by(db.decisions.c.seq)
                    ):
                        db.apply(router(), new, Result(**item))
                    db.save(conn, result.session_id, new)
        return result

    @api.get("/api/history")
    def history(
        owner=Depends(workspace),
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> list[Result]:
        with engine().connect() as conn:
            return list(
                conn.scalars(
                    select(db.decisions.c.record)
                    .where(db.decisions.c.owner == owner)
                    .order_by(db.decisions.c.seq.desc())
                    .offset(offset)
                    .limit(limit)
                )
            )

    @api.get("/api/analytics")
    def analytics(owner=Depends(workspace)) -> Analytics:
        counts, usage = Counter(), Counter()
        latency = estimated = observed = 0.0
        n = settled = skipped = 0
        with engine().connect() as conn:
            for item in conn.scalars(
                select(db.decisions.c.record).where(db.decisions.c.owner == owner)
            ):
                n += 1
                usage[item["policy"]] += 1
                latency += item["latency_ms"]
                if item["selected"]:
                    counts[item["selected"]["model"]] += 1
                    estimated += item["selected"]["expected"] / 1000
                else:
                    skipped += 1
                if item["observed_usd"] is not None:
                    observed += item["observed_usd"]
                    settled += 1
        return Analytics(
            count=n,
            estimated=estimated,
            observed=observed if settled else None,
            latency=latency / max(1, n),
            abstention=skipped / max(1, n),
            models=counts,
            policies=usage,
        )

    return api


app = create_app()
