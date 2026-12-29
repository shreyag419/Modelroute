import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from threadpoolctl import threadpool_limits

from modelroute.models.data import ART, REPORT, holdout, load, matrix, settings
from modelroute.models.regression import GRID, estimator, predict
from modelroute.routing.metrics import replay
from modelroute.routing.policies import route


def test_development_guard():
    for bad in ("test", "../test", "other"):
        with pytest.raises(ValueError):
            load(bad)


def test_holdout_excludes_category_and_masked_variants():
    frame = pd.DataFrame(dict(text=["add 1", "ADD 2", "hello", "other"],
                              category=["math", "mixed", "misc", "misc"]))
    fit, evaluation = holdout({"rows": frame, "embeddings": np.ones((4, 2)),
                               "tfidf": sparse.eye(4)}, "math")
    assert fit["rows"].index.tolist() == [2, 3]
    assert evaluation["rows"].index.tolist() == [0]
    assert "tfidf" not in fit
    assert set(fit["rows"].category).isdisjoint(evaluation["rows"].category)


def test_policy_ties_caps_and_fallback():
    q = np.array([[.9, .9, .2], [.8, .2, .6], [.7, .6, .5]])
    c = np.array([[.6, .3, .2], [.7, .4, .2], [2., 1., .8]])
    np.testing.assert_array_equal(route(q, c), [1, 0, 0])
    np.testing.assert_array_equal(route(q, c, budget=.3), [1, 2, 2])
    np.testing.assert_array_equal(route(q, c, penalty=1), [1, 2, 2])
    with pytest.raises(ValueError):
        route(c, -q)
    with pytest.raises(ValueError):
        route(q, c, budget=-1)


def test_replay_counts_ties_and_unexpected_overspend():
    q = np.array([[.75, .75], [0., .5]])
    c = np.array([[.4, .2], [.2, .8]])
    est = np.full_like(c, .2)
    metrics = replay(q, c, 1, np.array([0, 1]), est, .5)
    assert metrics["optimal"] == 1 and metrics["regret"] == 0
    assert metrics["realized_violation"] == .5 and metrics["predicted_violation"] == 0
    assert replay(q, c, 1)["optimal"] == .75


@pytest.mark.parametrize("target,kind,feature", [
    (target, kind, feature) for target, variants in GRID.items() for kind, feature in variants
])
@threadpool_limits.wrap(limits=1)
def test_models_and_roundtrip(target, kind, feature, tmp_path):
    rng = np.random.default_rng(123)
    cfg = settings()
    cfg["forest"]["n_estimators"] = cfg["boost"]["max_iter"] = 2
    x = rng.normal(size=(80, 5))
    if feature == "tfidf":
        x = sparse.csr_matrix(x)
    y = rng.random((80, 11))
    model = estimator(kind, feature, cfg).fit(x, y)
    p = predict(model, x[:4], target)
    assert p.shape == (4, 11) and p.min() >= 0
    if target == "quality":
        assert p.max() <= 1
    if kind == "mean":
        np.testing.assert_allclose(p[0], y.mean(axis=0))
    joblib.dump(model, tmp_path / "model.joblib")
    restored = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(p, predict(restored, x[:4], target))


def test_features_ignore_metadata_and_outcomes():
    data = dict(structural=pd.DataFrame({"words": [3], "characters": [12]}),
                embeddings=np.ones((1, 384)), tfidf=sparse.eye(1, format="csr"))
    poisoned = dict(data, rows=pd.DataFrame({"category": ["private"]}),
                    cost=np.nan, quality=np.nan, oracle="private", response="private")
    for feature in ("length", "structural", "combined", "semantic", "constant", "tfidf"):
        x, y = matrix(data, feature), matrix(poisoned, feature)
        if sparse.issparse(x):
            assert (x != y).nnz == 0
        else:
            np.testing.assert_array_equal(x, y)


@pytest.mark.skipif(not (ART / "selection.json").exists(), reason="run Phase 3")
@threadpool_limits.wrap(limits=1)
def test_saved_validation_bundle():
    selection = json.loads((ART / "selection.json").read_text())
    data = load("validation")
    path = ART / "validation"
    with np.load(path / "predictions.npz") as saved:
        np.testing.assert_array_equal(saved["ids"], data["rows"].index)
        for target in ("quality", "cost"):
            key = selection[target]
            model = joblib.load(path / (key + ".joblib"))
            x = matrix(data, key.split("_")[-1])
            np.testing.assert_allclose(predict(model, x[:100], target), saved[key][:100])
            assert saved[key].shape == (len(x), 11)
    results = pd.read_csv(REPORT / "validation_routes.csv").set_index("policy")
    assert results.loc[selection["policy"], "cost"] <= settings()["mean_cost_limit"]



@pytest.mark.skipif(not (ART / "selection.json").exists(), reason="run Phase 3")
def test_selected_batch_without_targets():
    from modelroute.routing.inference import recommend
    from modelroute.features.text import extract

    stats = extract(["Explain why leaves change color.", "Solve 3x + 7 = 22."])
    result = recommend({"structural": stats})
    assert result.index.equals(stats.index)
    assert result.estimated_quality.between(0, 1).all()
    assert result.estimated_usd_per_1000.ge(0).all()
    with pytest.raises(ValueError):
        recommend({"structural": stats.iloc[:, ::-1]})
