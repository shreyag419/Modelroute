from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import (
    JSON,
    Column,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    select,
)

from .schemas import SessionView

meta = MetaData()
sessions = Table(
    "sessions",
    meta,
    Column("id", String, primary_key=True),
    Column("owner", String, index=True),
    Column("state", JSON),
)
decisions = Table(
    "decisions",
    meta,
    Column("seq", Integer, primary_key=True),
    Column("id", String, unique=True),
    Column("owner", String, index=True),
    Column("window", String, index=True),
    Column("record", JSON),
)
events = Table(
    "feedback",
    meta,
    Column("decision_id", String, primary_key=True),
    Column("event", JSON),
)


def database(path):
    engine = create_engine(
        "sqlite:///" + str(path),
        connect_args={"timeout": 20, "check_same_thread": False},
    )
    meta.create_all(engine)
    return engine


@contextmanager
def transaction(engine):
    with engine.connect() as conn:
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        yield conn
        conn.commit()


def fresh(settings):
    return {
        **settings.model_dump(),
        "window": str(uuid4()),
        "touched": datetime.now(UTC).isoformat(),
        "estimated": 0.0,
        "observed": 0.0,
        "settled": 0,
    }


def view(sid, state):
    return SessionView(
        id=sid,
        horizon=state["horizon"],
        cap=state["cap"],
        total_usd=state["total_usd"],
        count=state.get("t", 0),
        remaining=max(0, state["total_usd"] - state.get("spend", 0) / 1000),
        estimated=state["estimated"],
        observed=state["observed"] if state["settled"] else None,
        settled=state["settled"],
        dual=state.get("dual", 0.0),
        multiplier=state.get("multiplier", 1.0),
    )


def lookup(conn, owner, sid):
    state = conn.scalar(
        select(sessions.c.state).where(sessions.c.id == sid, sessions.c.owner == owner)
    )
    if state is None:
        raise HTTPException(404, "Session not found")
    return state


def save(conn, sid, state):
    state["touched"] = datetime.now(UTC).isoformat()
    conn.execute(sessions.update().where(sessions.c.id == sid).values(state=state))


def apply(router, state, result):
    if state.get("t", 0) >= state["horizon"]:
        return
    chosen = result.selected
    cost = chosen.expected if chosen else 0.0
    state["estimated"] += cost / 1000
    if result.observed_usd is not None:
        state["observed"] += result.observed_usd
        state["settled"] += 1
        cost = result.observed_usd * 1000
    router.advance(state, bool(chosen), cost, chosen.q90 if chosen else 0.0)
