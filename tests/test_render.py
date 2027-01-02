"""Single-service SPA, public security and rate limit regressions."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import generation, quota, render
from backend.package import BUNDLE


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


@pytest.mark.skipif(
    not (BUNDLE / "estimators.joblib").exists(), reason="requires frozen serving bundle"
)
def test_public_answers_with_redis(tmp_path, monkeypatch):
    for key, value in {
        "PUBLIC_GENERATION": "1",
        "UPSTASH_REDIS_REST_URL": "https://fixture.upstash.io",
        "UPSTASH_REDIS_REST_TOKEN": "redis-fixture",
        "OPENROUTER_API_KEY": "provider-fixture",
    }.items():
        monkeypatch.setenv(key, value)
    calls = []
    provider_prompts = []

    def redis(url, *, headers, json, timeout, trust_env):
        assert url == "https://fixture.upstash.io"
        assert headers["Authorization"] == "Bearer redis-fixture"
        assert json[0] == "EVAL"
        assert json[6:8] == ["5", "40"]
        assert "192.0.2.1" not in json
        calls.append(json)
        used = int(json[-1])
        return httpx.Response(
            200, json={"result": [1, used, used]}, request=httpx.Request("POST", url)
        )

    async def provider(key, prompt):
        provider_prompts.append((key, prompt))
        yield generation.event("delta", text="A sample answer.")
        yield generation.event("done", model="fixture-model")

    monkeypatch.setattr(quota.httpx, "post", redis)
    monkeypatch.setattr(generation, "provider", provider)
    body = {"prompt": "Explain gravity.", "policy": "maximum", "consent": True}
    with client(tmp_path, monkeypatch) as c:
        assert c.get(
            "/api/generation", headers={"X-Route-Client": "192.0.2.1"}
        ).json() == {"enabled": False}
        headers = {"CF-Connecting-IP": "192.0.2.1"}
        capability = c.get("/api/generation", headers=headers).json()
        assert capability["enabled"] and capability["quota"]["visitor_remaining"] == 5
        assert (
            c.post(
                "/api/generate", headers=headers, json=body | {"consent": False}
            ).status_code
            == 403
        )
        reply = c.post("/api/generate", headers=headers, json=body)
        events = [json.loads(line) for line in reply.iter_lines()]
        assert [event["type"] for event in events] == [
            "route",
            "quota",
            "delta",
            "done",
        ]
        assert events[1]["quota"]["global_remaining"] == 39
        assert c.get("/api/history").status_code == 403
    assert [call[-1] for call in calls] == ["0", "1"]
    assert calls[0][5] == calls[1][5]
    assert provider_prompts == [("provider-fixture", body["prompt"])]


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
