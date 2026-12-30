import json

import numpy as np
import pandas as pd
import pytest

from modelroute.bandits.agents import LinearPolicy, Spec, variants
from modelroute.bandits.environment import Context, replay, streams
from modelroute.bandits.experiment import recovery, summarize
from modelroute.bandits.prepare import config, OUT, REPORT


def ctx(value=.1, flag=False):
    return Context(np.array([1., .5]), np.array([.65, .25]), np.full(2, .05),
                   np.full(2, value), np.full(2, value*1.5), flag)


def policy(spec=Spec(), n=4, target=.5):
    return LinearPolicy(spec, config(), 42, 2, n, 1., target, arms=2)


def test_feedback_boundary_and_fractional_update():
    agent = policy()
    x = ctx()
    before = agent.inv.copy()
    with pytest.raises(RuntimeError):
        agent.observe(None)
    arm = agent.decide(x)[0]
    with pytest.raises(RuntimeError):
        agent.decide(x)
    agent.observe((.375, .1))
    np.testing.assert_array_equal(agent.inv[1-arm], before[1-arm])
    assert agent.coef[arm, 0] < 0 and not agent.coef[1-arm].any()
    np.testing.assert_allclose(agent.inv[arm], np.linalg.inv(4*np.eye(2)+np.outer(x.x,x.x)))
    assert set(x._fields) == {"x", "risk", "point", "quantile", "joint", "unfamiliar"}


def test_unselected_and_future_feedback_cannot_change_history():
    order = np.arange(15)
    inputs = [ctx() for _ in order]
    q, c = np.full((15, 2), .5), np.full((15, 2), .1)
    original = replay(policy(n=15), order, inputs, q, c)
    unseen = 1-original[0].astype(int)
    q[order, unseen] = 1.
    c[order, unseen] = 50.
    q[-1] = 0.
    c[-1] = 80.
    changed = replay(policy(n=15), order, inputs, q, c)
    np.testing.assert_array_equal(original[:6], changed[:6])


def test_abstention_and_realized_overrun():
    agent = policy(n=3, target=.1)
    assert agent.decide(ctx(.4))[0] == -1
    agent.observe(None)
    assert agent.spend == 0 and not agent.history
    assert agent.decide(ctx(.2))[0] >= 0
    agent.observe((.25, .45))
    assert agent.spend > agent.limit and agent.dual > 0
    assert agent.decide(ctx())[0] == -1
    agent.observe(None)
    assert len(agent.history) == 1


def test_recalibration_uses_past_feedback_only():
    agent = policy(n=30)
    for _ in range(20):
        assert agent.decide(ctx())[4] == 1
        agent.observe((.5,.25))
    out = agent.decide(ctx())
    assert out[2] and out[4] == pytest.approx(2.5)
    assert policy().decide(ctx(flag=True))[2]
    assert not policy(variants()["no_detector"]).decide(ctx(flag=True))[2]


@pytest.mark.parametrize("key", list(variants()))
def test_seeded_and_filtered(key):
    order = np.arange(8)
    q = np.full((8, 2), .5)
    c = np.full((8, 2), .1)
    x = ctx()._replace(point=np.array([3.,.1]), quantile=np.array([3., .1]),
                       joint=np.array([3., .1]))
    traces = [replay(policy(variants()[key], n=8), order, [x]*8, q, c) for _ in range(2)]
    np.testing.assert_array_equal(traces[0][:6], traces[1][:6])
    assert (traces[0][0] == 1).all()


def test_trajectory_integrity():
    cats = np.array(["grade-school-math"]*50+["a"]*60+["b"]*60)
    schedules = streams(cats, 42, 40, True)
    assert set(schedules["gradual"]) == set(schedules["abrupt"])
    for order in schedules.values():
        assert len(np.unique(order)) == len(order)
    for order in streams(cats,42,40,False).values():
        assert sorted(order) == list(range(len(cats)))
    assert np.all(cats[schedules["abrupt"][40:80]] == "grade-school-math")


def test_recovery_requires_service():
    n = np.ones(300, bool)
    assert recovery(n, n, config()) == 100
    assert np.isnan(recovery(~n, ~n, config()))


def test_no_free_reward_for_rejections():
    trace = np.zeros((9, 2))
    trace[0] = [-1, 0]
    q = np.array([[1., .4],[.25,.5]])
    c = np.array([[10., 2.],[.2,.3]])
    m, _ = summarize(trace, {"risk":q,"point":c}, q, c, 1., .5, config(), "tiny")
    assert m["reward"] == pytest.approx(.23)
    assert m["quality"] == .25 and m["regret"] == 1.25 and m["service"] == .5


@pytest.mark.skipif(not (OUT/"metadata.json").exists(), reason="prepare feature caches first")
def test_cache_has_only_inference_data():
    meta = json.loads((OUT/"metadata.json").read_text())
    for name in ["development","grade-school-math"]:
        with np.load(OUT/f"{name}.npz") as data:
            assert set(data.files) == {"ids", "x", "point", "quantile", "joint", "flags",
                                       "risk", "ridge", "huber", "calibrated", "forest"}
            assert data["x"].shape == (meta[name]["replay"], 24)
            assert np.isfinite(data["x"]).all()
            assert data["quantile"].shape == (len(data["x"]),11)


@pytest.mark.skipif(not (OUT/"monitor_17.csv").exists(), reason="run replays first")
def test_saved_runs_reconcile_with_feedback():
    runs = pd.read_csv(REPORT/"runs.csv")
    cfg = config()
    assert not runs.duplicated(["workload", "budget", "policy", "seed"]).any()
    assert len(runs) == 5 * len(cfg["budgets"]) * (9 + len(variants())) * len(cfg["seeds"])
    for seed in cfg["seeds"]:
        rows = runs.query("workload == 'abrupt' and budget == 'standard' and seed == @seed")
        for key in variants():
            row = rows.set_index("policy").loc[key]
            with np.load(OUT / f"abrupt_{seed}_{key}.npz") as trace:
                served = trace["actions"] >= 0
                assert served.mean() == pytest.approx(row.service)
                assert np.all(trace["bound"][served] <= cfg["budgets"]["standard"][0])
                assert np.isnan(trace["bound"][~served]).all()
                assert trace["cost"].sum()/1000 == pytest.approx(row.spend_usd)
                reward = trace["quality"] - cfg["reward_price"] * trace["cost"]
                assert reward.sum() == pytest.approx(row.reward)

