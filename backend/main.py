"""Local, private-by-workspace recommendation API. No provider calls."""

import hashlib
import hmac
import json
import logging
import os
from collections import Counter
from contextlib import asynccontextmanager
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
from .inference import VERSION, Router
from .package import BUNDLE, DIGESTS, ROOT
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


def create_app(path=None, bundle=BUNDLE):
    @asynccontextmanager
    async def lifespan(app):
        app.state.router = None
        try:
            app.state.router = Router(bundle)
        except Exception as exc:
            log.error(
                json.dumps(dict(event="artifact_failure", kind=type(exc).__name__))
            )
        app.state.engine = db.database(
            path or os.getenv("DATABASE_PATH", "modelroute.sqlite3")
        )
        yield
        app.state.engine.dispose()

    api = FastAPI(
        title="ModelRoute",
        version="8.0",
        lifespan=lifespan,
        description="Recommendations only. Candidate costs in historical USD per thousand. Ledger totals in USD.",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Workspace"],
    )

    @api.middleware("http")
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
        except Exception as exc:
            log.error(
                json.dumps(dict(event="request_failure", kind=type(exc).__name__))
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

    @api.get("/health")
    def health() -> dict[str, str]:
        router()
        with engine().connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return {"status": "ready", "version": VERSION}

    @api.get("/api/models")
    def models() -> list[ModelInfo]:
        return research.models()

    @api.get("/api/policies")
    def policies() -> dict[str, str]:
        return dict(
            maximum="TF-IDF Ridge · unconstrained",
            balanced="Mapped forest · Q90 cap",
            saver="Fixed quality · estimated pacing",
            adaptive="Rejected · offline research only",
        )

    @api.get("/api/research/results")
    def results() -> dict[str, list[dict[str, str]]]:
        return research.results()

    @api.get("/api/card", response_class=PlainTextResponse)
    def card() -> str:
        return (ROOT / "reports/final_model_card.md").read_text(encoding="utf-8-sig")

    @api.get("/api/versions")
    def versions() -> dict[str, str]:
        return DIGESTS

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
                dict(
                    event="route" if record else "preview",
                    policy=data.policy,
                    latency_ms=result.latency_ms,
                    abstained=result.abstained,
                )
            )
        )
        return result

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
                    event=dict(
                        cost_usd=data.cost_usd, at=datetime.now(UTC).isoformat()
                    ),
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
