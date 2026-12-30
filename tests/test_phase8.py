from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.package import BUNDLE, ROOT, verified
from backend.schemas import RequestData

READY = (BUNDLE / "estimators.joblib").exists()
requires_bundle = pytest.mark.skipif(
    not READY, reason="stage trusted deployment bundle first"
)
headers = {"X-Workspace": str(uuid4())}
prompt = "Explain the time complexity of binary search."


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    with TestClient(
        create_app(tmp_path_factory.mktemp("api") / "db.sqlite3"), headers=headers
    ) as c:
        yield c


def test_bad_bundle(tmp_path):
    p = tmp_path / "estimators.joblib"
    p.write_bytes(b"untrusted")
    with pytest.raises(ValueError):
        verified(p)
    with TestClient(create_app(tmp_path / "db", tmp_path)) as c:
        assert c.get("/health").status_code == 503
        assert (
            c.post("/api/route", json={"prompt": prompt}, headers=headers).status_code
            == 503
        )


def test_validation(client):
    for body in [
        dict(prompt=" "),
        dict(prompt="x" * 12001),
        dict(prompt=prompt, policy="adaptive"),
        dict(prompt=prompt, policy="maximum", cap=1),
        dict(prompt=prompt, policy="saver"),
        dict(prompt=prompt, cap=-1),
        dict(prompt=prompt, quality=0.5),
    ]:
        r = client.post("/api/route", json=body)
        assert r.status_code == 422 and prompt not in r.text
    assert client.post("/api/compare", json={"prompt": "a" * 70000}).status_code == 413
    assert client.post("/api/sessions", json={"horizon": 0}).status_code == 422
    assert len(client.get("/api/models").json()) == 11
    assert len(client.get("/api/research/results").json()["tests"]) == 5
    assert "adaptive" in client.get("/api/policies").json()


@requires_bundle
def test_inference(client):
    assert client.get("/health").status_code == 200
    data = {"prompt": prompt}
    before = client.get("/api/analytics").json()["count"]
    p = client.post("/api/compare", json=data).json()
    assert p["selected"]["feasible"] and len(p["candidates"]) == 11 and not p["id"]
    assert client.get("/api/analytics").json()["count"] == before
    assert client.post("/api/route", json=dict(data, cap=0)).json()["abstained"]
    assert prompt not in client.get("/api/history").text


def session(client, n=10):
    return client.post(
        "/api/sessions", json={"horizon": n, "total_usd": 0.01, "cap": 1}
    ).json()["id"]


@requires_bundle
def test_isolated_serial_updates(client):
    sid, other = session(client, 3), session(client)
    url = "/api/sessions/" + sid
    assert client.get(url, headers={"X-Workspace": str(uuid4())}).status_code == 404

    def route(_):
        return client.post(
            "/api/route", json=dict(prompt=prompt, policy="saver", session_id=sid)
        ).json()

    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(route, range(6)))
    assert sum(bool(x["selected"]) for x in records) == 3
    state = client.get(url).json()
    assert state["count"] == 3 and state["remaining"] == pytest.approx(
        0.01 - state["estimated"]
    )
    assert client.get("/api/sessions/" + other).json()["count"] == 0
    assert client.post(url + "/reset").json()["count"] == 0


@requires_bundle
def test_reconcile(client, monkeypatch):
    monkeypatch.setenv("FEEDBACK_TOKEN", "integration-only")
    sid = session(client)
    data = dict(prompt=prompt, policy="saver", session_id=sid)
    x = client.post("/api/route", json=data).json()
    event = {"decision_id": x["id"], "cost_usd": 0.02}
    auth = {"Authorization": "Bearer integration-only"}
    assert client.post("/api/feedback", json=event).status_code == 403
    assert (
        client.post(
            "/api/feedback", headers=auth, json=dict(event, cost_usd=-1)
        ).status_code
        == 422
    )
    assert client.post("/api/feedback", headers=auth, json=event).status_code == 200
    assert client.post("/api/feedback", headers=auth, json=event).status_code == 409
    assert (
        client.post("/api/route", json=data).json()["reason"]
        == "Session budget exhausted"
    )


@pytest.mark.skipif(
    not READY or not (ROOT / "artifacts/phase6/development.npz").exists(),
    reason="local parity check",
)
def test_development_parity(client):
    from src.modelroute.bandits.agents import LinearPolicy, variants
    from src.modelroute.bandits.environment import contexts
    from src.modelroute.bandits.experiment import fixed_actions

    router = client.app.state.router
    with np.load(ROOT / "artifacts/phase6/development.npz") as data:
        p = {k: data[k][:24] for k in data.files}
    rows = pd.read_parquet(
        ROOT / "data/processed/queries.parquet",
        columns=["query_id", "text"],
        filters=[("split", "==", "train")],
    ).set_index("query_id")
    names = router.models
    fixed = fixed_actions(
        p, dict(cheapest=8, strongest=5), 1, np.random.default_rng(17)
    )
    a = LinearPolicy(variants()["fixed_paced"], router.cfg, 17, 24, 24, 0.5, 0.15)
    ctx = contexts(p)
    sid = client.post(
        "/api/sessions", json=dict(horizon=24, total_usd=0.0036, cap=0.5)
    ).json()["id"]
    for i, ident in enumerate(p["ids"]):
        text = rows.loc[ident, "text"]
        pred = router.predict(text)
        for mode, key in [("maximum", "ridge"), ("balanced", "q90")]:
            out = router.decide(RequestData(prompt=text, policy=mode), pred)
            assert out.selected.model == names[fixed[key][i]]
            np.testing.assert_allclose(
                [x.quality for x in out.candidates],
                p["ridge" if mode == "maximum" else "calibrated"][i],
                atol=1e-5,
            )
            np.testing.assert_allclose(
                [x.q90 for x in out.candidates], p["quantile"][i], atol=1e-6
            )
            np.testing.assert_allclose(
                [x.expected for x in out.candidates], p["point"][i], atol=1e-6
            )
        arm = a.decide(ctx[i])[0]
        res = client.post(
            "/api/route", json=dict(prompt=text, policy="saver", session_id=sid)
        ).json()
        assert (res["selected"] or {}).get("model") == (
            names[arm] if arm >= 0 else None
        )
        a.observe((None, p["point"][i, arm]) if arm >= 0 else None)
