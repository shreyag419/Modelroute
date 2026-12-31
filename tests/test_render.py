"""Single-service SPA, public security and rate limit regressions."""

from fastapi.testclient import TestClient

from backend import render


def client(tmp_path, monkeypatch, mode="demo"):
    monkeypatch.setenv("RENDER_ACCESS", mode)
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "app.js").write_text("void 0")
    (tmp_path / "index.html").write_text("<html>ModelRoute</html>")
    return TestClient(render.render_app(tmp_path))


def test_spa_and_private_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLIC_GENERATION", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-fixture")
    with client(tmp_path, monkeypatch) as c:
        for path in ["/", "/explore/deep", "/#Research%20Lab"]:
            response = c.get(path)
            assert "ModelRoute" in response.text
            assert response.headers["x-content-type-options"] == "nosniff"
        assert c.head("/explore/deep").status_code == 200
        assert c.get("/assets/app.js").text == "void 0"
        assert c.get("/assets/missing.js").status_code == 404
        assert c.get("/api/missing").status_code == 403
        assert c.get("/api/history").status_code == 403
        assert c.get("/api/generation").status_code == 403
        assert c.post("/api/generate", json={}).status_code == 403
        assert c.post("/api/compare", content="x").status_code == 415
        assert c.post("/api/compare", json={"prompt": "x" * 65536}).status_code == 413


def test_rate_limit_and_health(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "COMPARISONS_PER_MINUTE", 2)
    with client(tmp_path, monkeypatch) as c:
        for i in range(2):
            r = c.post(
                "/api/compare",
                json={"prompt": ""},
                headers={"X-Forwarded-For": f"192.0.2.{i}"},
            )
            assert r.status_code == 422
        limited = c.post("/api/compare", json={"prompt": "Explain gravity."})
        assert limited.status_code == 429
        assert "retry-after" in limited.headers
        assert c.get("/live").status_code == 200


def test_operator_mode(tmp_path, monkeypatch):
    from backend.main import create_app

    monkeypatch.setenv("OPERATOR_PASSWORD", "z" * 32)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-fixture")
    app = create_app(
        path=tmp_path / "tmp.sqlite3",
        bundle=tmp_path,
        mode="private",
        allow_generation=False,
    )
    monkeypatch.setattr(render, "create_app", lambda **kw: app)
    with client(tmp_path, monkeypatch, "private") as c:
        assert c.get("/api/generation").status_code == 401
        auth = ("operator", "z" * 32)
        assert c.get("/api/generation", auth=auth).json() == {"enabled": False}
        headers = {"X-Workspace": "19d24dbf-8628-4bf3-8262-05e689b0c73a"}
        assert (
            c.post("/api/sessions", json={}, auth=auth, headers=headers).status_code
            == 201
        )
        assert len(c.get("/api/sessions", auth=auth, headers=headers).json()) == 1
