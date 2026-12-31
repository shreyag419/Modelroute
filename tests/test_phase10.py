"""Synthetic provider streams only, even when real credentials exist."""

import asyncio
import json
from functools import partial
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import generation as gen
from backend.main import create_app
from backend.package import BUNDLE

HEADERS = {"X-Workspace": str(uuid4())}
BODY = {"prompt": "Explain binary search", "consent": True}
SSE = """: keepalive

data: {"model":"example/free","choices":[{"delta":{"reasoning":"internal","content":"OK"}}]}

data: {"choices":[{"finish_reason":"stop","delta":{}}]}

data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}

data: [DONE]

"""


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY_FILE", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def test_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("OPERATOR_PASSWORD", "x" * 40)
    for mode, expected in [("demo", 403), ("private", 401)]:
        with TestClient(
            create_app(tmp_path / "db", tmp_path, mode), headers=HEADERS
        ) as client:
            assert client.get("/api/generation").status_code == expected
            assert client.post("/api/generate", json=BODY).status_code == expected
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with TestClient(create_app(tmp_path / "db", tmp_path), headers=HEADERS) as client:
        assert client.get("/api/generation").json() == {"enabled": False}
        assert client.post("/api/generate", json=BODY).status_code == 503


@pytest.mark.parametrize(
    ("code", "body", "message"),
    [
        (401, "test-key", "key"),
        (429, "private", "quota"),
        (503, "private", "unavailable"),
        (200, 'data: {"error":{"message":"private"}}', "incomplete"),
        (200, SSE.split("[DONE]")[0].rstrip()[:-5], "incomplete"),
        (200, "data: [DONE]", "incomplete"),
    ],
)
def test_provider_failure(code, body, message):
    async def collect():
        transport = httpx.MockTransport(lambda req: httpx.Response(code, text=body))
        return [
            json.loads(line) async for line in gen.provider("test-key", "q", transport)
        ]

    result = asyncio.run(collect())[-1]
    assert result["type"] == "error"
    assert message in result["message"]
    assert "test-key" not in str(result) and "private" not in str(result)


@pytest.mark.skipif(
    not (BUNDLE / "estimators.joblib").exists(), reason="requires serving bundle"
)
def test_free_only(tmp_path, monkeypatch):
    requests = []

    def handler(req):
        requests.append(req)
        assert str(req.url) == gen.URL
        assert req.headers["authorization"] == "Bearer test-key"
        assert json.loads(req.content) == {
            "model": "openrouter/free",
            "messages": [{"role": "user", "content": BODY["prompt"]}],
            "stream": True,
            "max_tokens": 1024,
        }
        if len(requests) == 2:
            raise httpx.ReadTimeout("test-key")
        if len(requests) == 3:
            return httpx.Response(200, text="data: invalid")
        return httpx.Response(200, text=SSE)

    monkeypatch.setattr(
        gen, "provider", partial(gen.provider, transport=httpx.MockTransport(handler))
    )
    with TestClient(create_app(tmp_path / "db"), headers=HEADERS) as c:
        assert c.get("/api/generation").json() == {"enabled": True}
        for extra, status in [
            ({"consent": False}, 403),
            ({"consent": 1}, 422),
            ({"model": "paid"}, 422),
            ({"prompt": " "}, 422),
        ]:
            assert c.post("/api/generate", json=BODY | extra).status_code == status

        def generate(**kwargs):
            res = c.post("/api/generate", json=BODY | kwargs)
            assert res.status_code == 200 and res.headers["x-accel-buffering"] == "no"
            assert not any(
                t in res.text for t in ["internal", "test-key", BODY["prompt"]]
            )
            return [json.loads(line) for line in res.iter_lines()]

        assert generate(cap=0)[0]["decision"]["abstained"]
        assert not requests
        session = c.post("/api/sessions", json={"cap": 10.0, "total_usd": 1.0}).json()
        route, delta, done = generate(policy="saver", session_id=session["id"])
        assert route["decision"]["selected"] and route["decision"]["id"] is None
        assert delta["text"] == "OK"
        assert (
            done["model"] == "example/free" and done["usage"]["completion_tokens"] == 1
        )
        assert c.get("/api/sessions").json() == [session]
        assert "timed out" in generate()[-1]["message"]
        assert "connection failed" in generate()[-1]["message"]
        for _ in range(2):
            assert generate()[-1]["type"] == "done"
        assert "quota" in generate()[-1]["message"]
        assert len(requests) == 5
        assert c.get("/api/history").json() == []
