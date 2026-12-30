from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from modelroute.models.calibration import (calibrated, cost_bounds, fit_calibration,
                                           quality_bounds, reliability, upper_order)
from modelroute.models.phase5 import config, divide, validate_roles
from modelroute.routing.robust import affordable
from modelroute.routing.reliability import policy_values, metrics


def fixture():
    rng = np.random.default_rng(42)
    x = rng.random((100, 11))
    y = x*.5
    frame = pd.DataFrame(dict(text=[chr(2000+i) for i in range(len(x))],
                              role=["map"]*50+["bound"]*50, q=list(y), c=list(2*x)))
    p = {k: x for k in ["forest", "forest_sd", "cost_rf_sd", "mse_sd", "cost_sd", "point", "quantile"]}
    p.update(neighbor=x[:, 0], mahal=x[:, 1])
    return frame, p


def test_finite_sample_order():
    assert upper_order(np.arange(1, 10), .9) == 9
    assert np.isinf(upper_order(np.arange(8), .95))
    with pytest.raises(ValueError):
        upper_order(np.ones(5), 1.1)


def test_group_isolation():
    rows, p = fixture()
    rows.loc[50, "text"] = rows.loc[0, "text"]
    with pytest.raises(ValueError):
        validate_roles(rows)
    with pytest.raises(ValueError):
        fit_calibration(rows, p, config())
    rows.loc[0, "text"] = "A 10"
    rows.loc[1, "text"] = "a 22"
    a, b = divide(rows, .3, 42)
    assert (0 in a) == (1 in a) and not set(a).intersection(b)


@pytest.mark.parametrize("bad", ["fit", "select", "evaluate", "test"])
def test_calibration_guard(bad):
    frame, p = fixture()
    frame.loc[0, "role"] = bad
    with pytest.raises(ValueError):
        fit_calibration(frame, p, config())


def test_serialization_and_bounds(tmp_path):
    rows, p = fixture()
    cal = fit_calibration(rows, p, config())
    joblib.dump(cal, tmp_path / "cal.joblib")
    loaded = joblib.load(tmp_path / "cal.joblib")
    q = calibrated(p, loaded)
    np.testing.assert_allclose(q, calibrated(p, cal))
    np.testing.assert_allclose(q[:50], np.stack(rows.q)[:50])
    lo, hi = quality_bounds(q, cal, .9)
    assert np.all((0 <= lo) & (lo <= q) & (q <= hi) & (hi <= 1))
    bounds = dict(cost_bounds(p, loaded))
    assert (bounds["simultaneous_0.9"] >= bounds["marginal_0.9"]).all()
    assert (bounds["simultaneous_0.95"] >= bounds["simultaneous_0.9"]).all()
    assert (bounds["marginal_0.8"] >= 0).all()


def test_residual_data_cannot_fit_quality_map():
    rows, p = fixture()
    cal = fit_calibration(rows, p, config())
    rows.at[65, "q"] = np.zeros(11)
    changed = fit_calibration(rows, p, config())
    np.testing.assert_array_equal(calibrated(p, cal), calibrated(p, changed))


def test_fractional_reliability():
    x = np.array([[.25, .75], [.25, .75]])
    _, gap = reliability(x, x)
    assert gap == 0


def test_budget_abstain_and_fallback():
    q = np.array([[.9, .4], [.9, .4], [.9, .4], [.9, .4]])
    c = np.array([[.5, .1], [2., 3.], [1., .3], [1.5, .2]])
    a, used = affordable(q, c, 1., np.array([True, True, False, False]))
    np.testing.assert_array_equal(a, [1, -1, 0, 1])
    np.testing.assert_array_equal(used, [True, False, False, False])
    values = policy_values(q, c, a, used, 1.)
    m = metrics(values, .5)
    assert m["service"] == .75 and m["violation"] == 0
    assert m["cost"] == pytest.approx(1.3/4)
    assert m["quality"] == pytest.approx(1.7/3)
    a, used = affordable(q, c, 0.)
    m = metrics(policy_values(q, c, a, used, 0.), .5)
    assert m["abstain"] == 1 and np.isnan(m["quality"]) and m["cost"] == 0



@pytest.mark.skipif(not Path("artifacts/phase5/development/calibration.joblib").exists(),
                    reason="fit and evaluate Phase 5 first")
def test_live_calibrators_and_locked_actions():
    from modelroute.models.phase5 import STORE, REPORT
    from modelroute.routing.robust import policies
    import json

    choice = json.loads((REPORT / "locked.json").read_text())["policy"]
    for folder in STORE.iterdir():
        if not folder.is_dir():
            continue
        meta = json.loads((folder / "metadata.json").read_text())
        roles = pd.read_csv(folder / "roles.csv", index_col=0)
        assert roles.index.is_unique and set(roles.role) <= {"fit", "map", "bound", "select", "evaluate"}
        assert ("select" in roles.role.values) == (folder.name == "development")
        assert roles.role.value_counts().to_dict() == meta["counts"]
        cal = joblib.load(folder / "calibration.joblib")
        other = roles[roles.role != "fit"]
        with np.load(folder / "predictions.npz") as pred:
            np.testing.assert_array_equal(other.index, pred["ids"])
            p = {k: pred[k][other.role == "evaluate"] for k in pred.files if k != "ids"}
        action = next(a for key, a, _ in policies(p, cal) if key == choice)
        assert action.shape == (meta["counts"]["evaluate"],)
        assert np.all((action >= -1) & (action < 11))
        served = np.flatnonzero(action >= 0)
        bound = dict(cost_bounds(p, cal))[choice.removeprefix("risk_").removeprefix("fallback_")]
        assert (bound[served, action[served]] <= cal["config"]["cap"]).all()
