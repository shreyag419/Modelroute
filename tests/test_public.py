"""Anonymous quota tests with fake transport. Never send real provider requests."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from backend import generation
from backend.main import create_app
from backend.package import BUNDLE
from backend.quota import DailyQuota

CLIENT = "192.0.2.1"
BODY = {"prompt": "Explain evaporation", "policy": "maximum", "consent": True}


def test_concurrent_limits_survive_restart(tmp_path):
    path = tmp_path / "quota"

    def reserve(client):
        return DailyQuota(path).check(client, reserve=True)[0]

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(reserve, [CLIENT] * 18)) == 5
        assert sum(pool.map(reserve, [f"192.0.2.{i}" for i in range(2, 55)])) == 35
    permitted, quota = DailyQuota(path).check("203.0.113.8", reserve=True)
    assert not permitted and quota["global_remaining"] == 0
    assert quota["visitor_remaining"] == 5
    assert CLIENT.encode() not in path.read_bytes()


def test_identity_and_rollover(tmp_path):
    db = DailyQuota(tmp_path / "quota")
    now = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    for _ in range(5):
        assert db.check("2001:db8::1", now=now, reserve=True)[0]
    assert not db.check("2001:db8::ff", now=now)[0]
    db.check(CLIENT, now=now, reserve=True)
    assert db.check("::ffff:192.0.2.1", now=now)[1]["visitor_remaining"] == 4
    status = db.check(CLIENT, now=now + timedelta(seconds=1))[1]
    assert status == {
        "visitor_remaining": 5,
        "global_remaining": 40,
        "reset_at": "2027-01-02T00:00:00Z",
    }
    with pytest.raises(ValueError):
        db.check(CLIENT, now=now)
    with pytest.raises(ValueError):
        db.check("invalid")


@pytest.fixture
def public(tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLIC_GENERATION", "1")
    monkeypatch.setenv("PUBLIC_QUOTA_DB", str(tmp_path / "quota"))
    monkeypatch.delenv("OPENROUTER_API_KEY_FILE", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    calls = []

    async def fake(key, prompt):
        calls.append(prompt)
        yield generation.event("error", message="Upstream unavailable")

    monkeypatch.setattr(generation, "provider", fake)
    return calls


def test_capability_and_isolation(public, tmp_path):
    with TestClient(create_app(tmp_path / "no-workspace", tmp_path, "demo")) as c:
        assert c.get("/api/generation", headers={"X-Forwarded-For": CLIENT}).json() == {
            "enabled": False
        }
        c.headers["X-Route-Client"] = CLIENT
        assert c.get("/api/generation").json()["quota"]["visitor_remaining"] == 5
        for url in ("metrics", "sessions", "history", "analytics"):
            assert c.get("/api/" + url).status_code == 403
        for url in ("route", "sessions", "feedback"):
            assert c.post("/api/" + url, json={}).status_code == 403
        for extra, status in [
            ({"consent": False}, 403),
            ({"model": "paid"}, 422),
            (
                {
                    "policy": "saver",
                    "session_id": "e244ac07-4a50-4c93-9780-28b5a96f7b8e",
                },
                403,
            ),
        ]:
            assert c.post("/api/generate", json=BODY | extra).status_code == status
    assert not public and not (tmp_path / "no-workspace").exists()


@pytest.mark.skipif(
    not (BUNDLE / "estimators.joblib").exists(), reason="requires frozen serving bundle"
)
def test_preview_fallback(public, tmp_path):
    db = DailyQuota(tmp_path / "quota")
    with TestClient(create_app(tmp_path / "never", mode="demo")) as c:

        def request(body=BODY):
            r = c.post("/api/generate", json=body)
            assert r.status_code == 200 and "fixture-key" not in r.text
            rows = [json.loads(line) for line in r.iter_lines()]
            assert rows[0]["type"] == "route" and rows[0]["decision"]["id"] is None
            return rows

        assert "unavailable" in request()[-1]["message"]
        c.headers["X-Route-Client"] = CLIENT
        assert request(BODY | {"policy": "balanced", "cap": 0})[0]["decision"][
            "abstained"
        ]
        assert not public
        assert request()[1]["quota"]["visitor_remaining"] == 4
        for _ in range(4):
            db.check(CLIENT, reserve=True)
        assert request()[1]["quota"]["visitor_remaining"] == 0
        for i in range(35):
            db.check(f"198.51.100.{i}", reserve=True)
        c.headers["X-Route-Client"] = "203.0.113.3"
        assert request()[1]["quota"]["global_remaining"] == 0
        assert public == [BODY["prompt"]]
        assert c.post("/api/compare", json={"prompt": "Test"}).status_code == 200
        assert not (tmp_path / "never").exists()
        assert BODY["prompt"].encode() not in (tmp_path / "quota").read_bytes()


@pytest.mark.skipif(
    not (BUNDLE / "estimators.joblib").exists(), reason="requires frozen serving bundle"
)
def test_storage_failure(public, tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLIC_QUOTA_DB", str(tmp_path / "missing" / "db"))
    with TestClient(create_app(mode="demo"), headers={"X-Route-Client": CLIENT}) as c:
        assert not c.get("/api/generation").json()["enabled"]
        res = c.post("/api/generate", json=BODY)
        assert "Recommendation only" in res.text and not public
