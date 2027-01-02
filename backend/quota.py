"""Persistent daily allowances for anonymous public answers."""

import hmac
import ipaddress
import secrets
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, time, timedelta
from urllib.parse import urlsplit

import httpx

VISITOR = 5
GLOBAL = 40

RESERVE_UPSTASH = """
local expires = tonumber(ARGV[1])
local now = tonumber(redis.call('TIME')[1])
if now >= expires or now < expires - 86400 then
    return redis.error_reply('Quota day changed')
end
local counts = redis.call('HMGET', KEYS[1], ARGV[2], 'total')
local used = tonumber(counts[1] or '0')
local total = tonumber(counts[2] or '0')
local permitted = used < tonumber(ARGV[3]) and total < tonumber(ARGV[4])
if permitted and ARGV[5] == '1' then
    used = redis.call('HINCRBY', KEYS[1], ARGV[2], 1)
    total = redis.call('HINCRBY', KEYS[1], 'total', 1)
    redis.call('EXPIREAT', KEYS[1], expires)
end
return {permitted and 1 or 0, used, total}
"""


def network(value):
    """Normalize the client IP provided by the deployment's trusted ingress."""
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


class UpstashQuota:
    def __init__(self, url, token):
        endpoint = urlsplit(url)
        if (
            endpoint.scheme != "https"
            or not (endpoint.hostname or "").endswith(".upstash.io")
            or endpoint.netloc != endpoint.hostname
            or endpoint.path not in {"", "/"}
            or endpoint.query
            or endpoint.fragment
            or not token
        ):
            raise ValueError("Expected a private Upstash HTTPS REST endpoint and token")
        self.url = url
        self.token = token

    def check(self, client, *, reserve=False):
        identity = network(client)
        day = datetime.now(UTC).date()
        reset = datetime.combine(day + timedelta(days=1), time.min, tzinfo=UTC)
        # Keep raw IPs out of Redis and use a different identifier each UTC day.
        visitor = hmac.digest(
            self.token.encode(),
            f"modelroute-quota:{day}:".encode() + identity,
            "sha256",
        ).hex()
        response = httpx.post(
            self.url,
            headers={"Authorization": f"Bearer {self.token}"},
            json=[
                "EVAL",
                RESERVE_UPSTASH,
                "1",
                f"modelroute:public-quota:{day}",
                str(int(reset.timestamp())),
                visitor,
                str(VISITOR),
                str(GLOBAL),
                "1" if reserve else "0",
            ],
            timeout=4,
            trust_env=False,
        )
        response.raise_for_status()
        payload = response.json()
        result = payload.get("result") if isinstance(payload, dict) else None
        if (
            not isinstance(result, list)
            or len(result) != 3
            or any(type(count) is not int or count < 0 for count in result)
            or result[0] not in (0, 1)
        ):
            raise ValueError("Invalid Upstash quota response")
        permitted, used, total = result
        return bool(permitted), {
            "visitor_remaining": max(0, VISITOR - used),
            "global_remaining": max(0, GLOBAL - total),
            "reset_at": reset.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
