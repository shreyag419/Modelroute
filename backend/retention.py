"""Expire whole inactive windows together to keep reconciliation replayable."""

import argparse
import os
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select

from . import storage as db


def cleanup(engine, days, *, apply=False, now=None):
    if days < 1:
        raise ValueError("Retention must be at least one day")
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(days=days)
    with db.transaction(engine) as conn:
        windows = {}
        live = set()
        for sid, state in conn.execute(select(db.sessions.c.id, db.sessions.c.state)):
            window = state["window"]
            windows[window] = sid
            if "touched" not in state:
                # Legacy sessions start their retention period at first maintenance.
                state["touched"] = now.isoformat()
                if apply:
                    db.save(conn, sid, state)
            if datetime.fromisoformat(state["touched"]) >= cutoff:
                live.add(window)
        expired = [sid for window, sid in windows.items() if window not in live]
        records = []
        for key, window, timestamp in conn.execute(
            select(
                db.decisions.c.id,
                db.decisions.c.window,
                db.decisions.c.record["timestamp"].as_string(),
            )
        ):
            if window not in live and datetime.fromisoformat(timestamp) < cutoff:
                records.append(key)
        if apply:
            for i in range(0, len(records), 500):
                batch = records[i : i + 500]
                conn.execute(
                    delete(db.events).where(db.events.c.decision_id.in_(batch))
                )
                conn.execute(delete(db.decisions).where(db.decisions.c.id.in_(batch)))
            for i in range(0, len(expired), 500):
                conn.execute(
                    delete(db.sessions).where(
                        db.sessions.c.id.in_(expired[i : i + 500])
                    )
                )
    return {"sessions": len(expired), "decisions": len(records), "applied": apply}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    path = os.getenv("DATABASE_PATH", "modelroute.sqlite3")
    if not os.path.isfile(path):
        parser.error("No database at DATABASE_PATH")
    print(cleanup(db.database(path), args.days, apply=args.apply))
