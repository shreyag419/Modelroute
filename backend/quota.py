"""Anonymous public quotas for one deployment with a persistent SQLite volume."""

import hmac
import ipaddress
import secrets
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta

VISITOR = 5
GLOBAL = 40


def network(value):
    """Caddy replaces X-Route-Client. Never use visitor-provided forwarding chains."""
    address = ipaddress.ip_address(value)
    if address.version == 6:
        address = (
            address.ipv4_mapped
            or ipaddress.ip_network((address, 64), strict=False).network_address
        )
    return address.packed


class DailyQuota:
    def __init__(self, path):
        self.path = path

    def check(self, client, *, reserve=False, now=None):
        identity = network(client)
        with closing(sqlite3.connect(self.path, timeout=2)) as conn, conn:
            # Serialize the date rollover, both limit checks and the reservation.
            conn.execute("BEGIN IMMEDIATE")
            day = (now or datetime.now(UTC)).date()
            conn.execute(
                "CREATE TABLE IF NOT EXISTS epoch(day TEXT PRIMARY KEY, salt BLOB NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS usage(visitor BLOB PRIMARY KEY, attempts INTEGER NOT NULL)"
            )
            current = conn.execute("SELECT day, salt FROM epoch").fetchone()
            if not current or day.isoformat() > current[0]:
                salt = secrets.token_bytes(32)
                conn.execute("DELETE FROM usage")
                conn.execute("DELETE FROM epoch")
                conn.execute("INSERT INTO epoch VALUES (?, ?)", (day.isoformat(), salt))
            elif day.isoformat() != current[0]:
                raise ValueError("Clock moved backwards")
            else:
                salt = current[1]
            visitor = hmac.digest(salt, identity, "sha256")
            used, total = conn.execute(
                "SELECT COALESCE(MAX(CASE WHEN visitor=? THEN attempts END),0), COALESCE(SUM(attempts),0) FROM usage",
                (visitor,),
            ).fetchone()
            permitted = used < VISITOR and total < GLOBAL
            if reserve and permitted:
                conn.execute(
                    "INSERT INTO usage VALUES (?,1) ON CONFLICT(visitor) DO UPDATE SET attempts=attempts+1",
                    (visitor,),
                )
                used += 1
                total += 1
            return permitted, {
                "visitor_remaining": max(0, VISITOR - used),
                "global_remaining": max(0, GLOBAL - total),
                "reset_at": (day + timedelta(days=1)).isoformat() + "T00:00:00Z",
            }
