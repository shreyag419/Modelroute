"""Deployment boundaries. Use synthetic prompts and isolated SQLite only."""

import hashlib
import io
import zipfile
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend import package
from backend import storage as db
from backend.main import create_app
from backend.retention import cleanup


def test_demo_boundary(tmp_path):
    path = tmp_path / "never.sqlite3"
    with TestClient(create_app(path, tmp_path, "demo")) as c:
        assert c.get("/live").status_code == 200
        assert c.get("/health").status_code == 503
        for url in ["history", "sessions", "analytics", "metrics"]:
            assert c.get("/api/" + url).status_code == 403
        for url in ["feedback", "route", "sessions"]:
            assert c.post("/api/" + url, json={}).status_code == 403
        assert c.get("/openapi.json").status_code == 403
        assert c.get("/api/research/results").json()
        assert "saver" not in c.get("/api/policies").json()
        assert (
            c.post(
                "/api/compare",
                json={"prompt": "x", "policy": "saver", "session_id": str(uuid4())},
            ).status_code
            == 403
        )
        assert c.post("/api/compare", content=b"x").status_code == 415
        assert c.post("/api/compare", json={"prompt": "x" * 66000}).status_code == 413
        assert c.post("/api/compare", json={"prompt": "test"}).status_code == 503
    assert not path.exists()


@pytest.mark.skipif(
    not (package.BUNDLE / "estimators.joblib").exists(),
    reason="private release required",
)
def test_real_preview(tmp_path):
    with TestClient(create_app(tmp_path / "none", mode="demo")) as c:
        assert c.get("/health").json()["mode"] == "demo"
        for policy in ["maximum", "balanced"]:
            response = c.post(
                "/api/compare", json={"prompt": "Explain rainfall.", "policy": policy}
            )
            assert response.headers["cache-control"] == "no-store"
            data = response.json()
            assert len(data["candidates"]) == 11
            assert data["id"] is None and data["session"] is None
    assert not list(tmp_path.iterdir())


def test_operator(tmp_path, monkeypatch):
    monkeypatch.delenv("OPERATOR_PASSWORD_FILE", raising=False)
    monkeypatch.setenv("OPERATOR_PASSWORD", "weak")
    with pytest.raises(ValueError):
        create_app(mode="private")
    with pytest.raises(ValueError):
        create_app(mode="invalid")
    password = uuid4().hex
    secret = tmp_path / "secret"
    secret.write_text(password + "\n")
    monkeypatch.setenv("OPERATOR_PASSWORD_FILE", str(secret))
    monkeypatch.setenv("RETENTION_DAYS", "30")
    with TestClient(create_app(tmp_path / "db", tmp_path, "private")) as c:
        assert c.get("/live").status_code == 200
        assert c.get("/api/metrics").status_code == 401
        assert c.get("/api/models", auth=("operator", "wrong")).status_code == 401
        c.auth = ("operator", password)
        assert c.get("/api/metrics").json()["requests_by_status"]["401"] == 2
        assert c.get("/api/sessions").status_code == 422
        c.headers["X-Workspace"] = str(uuid4())
        assert c.post("/api/sessions", json={}).status_code == 201
        assert len(c.get("/api/sessions").json()) == 1
        c.headers["X-Workspace"] = str(uuid4())
        assert c.get("/api/sessions").json() == []
        assert (
            c.post(
                "/api/feedback", json={"decision_id": str(uuid4()), "cost_usd": 1}
            ).status_code
            == 403
        )


def test_cleanup(tmp_path):
    engine = db.database(tmp_path / "history")
    now = datetime.now(UTC)
    old = (now - timedelta(days=31)).isoformat()
    with db.transaction(engine) as conn:
        for key in ["active", "expired", "legacy", "reset"]:
            if key != "reset":
                state = {"window": key}
                if key != "legacy":
                    state["touched"] = old if key == "expired" else now.isoformat()
                conn.execute(
                    db.sessions.insert().values(id=key, owner="a", state=state)
                )
            conn.execute(
                db.decisions.insert().values(
                    id=key, owner="a", window=key, record={"timestamp": old}
                )
            )
            conn.execute(db.events.insert().values(decision_id=key, event={}))
    assert cleanup(engine, 30, now=now) == {
        "applied": False,
        "sessions": 1,
        "decisions": 2,
    }
    assert cleanup(engine, 30, now=now, apply=True) == {
        "applied": True,
        "sessions": 1,
        "decisions": 2,
    }
    with engine.connect() as conn:
        for column in [db.sessions.c.id, db.decisions.c.id, db.events.c.decision_id]:
            assert set(conn.scalars(select(column))) == {"legacy", "active"}
    assert cleanup(engine, 30, now=now + timedelta(days=32))["sessions"] == 2
    engine.dispose()


def test_installer(tmp_path, monkeypatch):
    dest = tmp_path / "bundle"
    monkeypatch.setattr(
        package, "DIGESTS", {"model": hashlib.sha256(b"trusted").hexdigest()}
    )
    for name, data in [("../model", b"trusted"), ("model", b"invalid")]:
        archive = tmp_path / "bundle.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr(name, data)
        with pytest.raises(ValueError):
            package.ensure(dest, archive)
        assert not dest.exists()
    with pytest.raises(ValueError):
        package.ensure(dest, url="http://example.invalid")
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("model", b"trusted")

    class Opener:
        def open(self, url, timeout):
            return io.BytesIO(archive.read_bytes())

    monkeypatch.setattr(
        package.urllib.request, "build_opener", lambda handler: Opener()
    )
    assert package.ensure(dest, url="https://example.invalid") == "installed"
    assert package.ensure(dest) == "verified"
    (dest / "model").write_bytes(b"bad")
    assert package.ensure(dest, archive) == "restored"
    assert (dest / "model").read_bytes() == b"trusted"


def test_private_github_bundle_download(tmp_path, monkeypatch):
    asset_url = "https://api.github.com/repos/owner/bundles/releases/assets/42"
    download_url = (
        "https://release-assets.githubusercontent.com/bundle.zip?signature=test"
    )
    token = "test-read-token"
    monkeypatch.setattr(
        package, "DIGESTS", {"model": hashlib.sha256(b"trusted").hexdigest()}
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zip_file:
        zip_file.writestr("model", b"trusted")

    class Opener:
        def __init__(self, handler):
            self.handler = handler()

        def open(self, request, timeout):
            assert request.full_url == asset_url
            assert request.get_header("Accept") == "application/octet-stream"
            assert request.get_header("Authorization") == f"Bearer {token}"
            redirected = self.handler.redirect_request(
                request, None, 302, "Found", {}, download_url
            )
            assert redirected.full_url == download_url
            assert not redirected.has_header("Authorization")
            return io.BytesIO(archive.getvalue())

    monkeypatch.setattr(package.urllib.request, "build_opener", Opener)
    dest = tmp_path / "bundle"
    with pytest.raises(ValueError, match="GitHub release asset API URL"):
        package.ensure(dest, url=download_url, github_token=token)
    assert package.ensure(dest, url=asset_url, github_token=token) == "installed"
    assert (dest / "model").read_bytes() == b"trusted"
