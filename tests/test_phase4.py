import json

import numpy as np
import pandas as pd
import pytest
import torch

from modelroute.features.chunks import windows, CACHE
from modelroute.models.data import load
from modelroute.models.neural import fit, infer, Network, objective, restore, features
from modelroute.models.phase4 import config, REPORT
from modelroute.models.ranking import concordance, pair_loss
from modelroute.routing.comparisons import matched, intervals
from modelroute.routing.neural_eval import decisions
from modelroute.routing.policies import route


def test_rank_gradients_and_symmetry():
    z = torch.zeros((1, 3), requires_grad=True)
    y = torch.tensor([[.75, .75, .25]])
    loss = pair_loss(z, y)
    loss.backward()
    assert z.grad[0, 0] == z.grad[0, 1] < 0 and z.grad[0, 2] > 0
    assert pair_loss(y, y) < loss < pair_loss(-y, y)
    torch.testing.assert_close(pair_loss(y, y), pair_loss(y.flip(1), y.flip(1)))


def test_all_tied():
    z = torch.randn((4, 11), requires_grad=True)
    loss = pair_loss(z, torch.ones_like(z))
    loss.backward()
    assert loss.item() == 0 and z.grad.abs().sum() == 0
    assert np.isnan(concordance(z.detach().numpy(), np.ones((4, 11))))


def test_credit_for_predicted_tie():
    y = np.array([[1., 1., .5]])
    assert concordance(y, y) == 1
    assert concordance(-y, y) == 0
    assert concordance(y * 0, y) == .5
    assert concordance(np.array([[.5, 1., .5]]), y) == .75


@pytest.mark.parametrize("kind", ["rank", "joint", "huber", "mse", "cost"])
def test_network(kind):
    net = Network(15, config())
    x = torch.randn(8, 15)
    z = net(x)
    assert z.shape == (8, 11)
    objective(z, torch.rand_like(z), kind, .1).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    out = infer(net, x, kind)
    np.testing.assert_array_equal(out, infer(net, x, kind))
    if kind != "rank":
        assert out.min() >= 0
        if kind != "cost":
            assert out.max() <= 1


def test_duration_and_normalization():
    cfg = dict(config(), epochs=2)
    x, y = np.eye(11, dtype="f"), np.eye(11, dtype="f")
    with pytest.raises(ValueError):
        fit(x, y, 1, "mse", cfg, (x, y), 2)
    m, _, _, _ = fit(x, y, 1, "mse", cfg, (x*100, y))
    torch.testing.assert_close(m.mean, torch.tensor(x.mean(0)))
    a = fit(x, y, 3, "mse", cfg, fixed_epochs=2)[0]
    b = fit(x, y, 3, "mse", cfg, fixed_epochs=2)[0]
    np.testing.assert_array_equal(infer(a, x, "mse"), infer(b, x, "mse"))


def test_windows_no_dropped_tokens():
    ids = [101, *range(600), 102]
    parts = list(windows(ids))
    assert list(map(len, parts)) == [256, 256, 94]
    assert sum((p[1:-1] for p in parts), []) == ids[1:-1]


def test_mix_and_paired_intervals():
    df = pd.DataFrame({"cost": [1, 3, 2], "quality": [.2, .8, .3]}, index=list("abc"))
    assert matched(df, 2) == (.5, "a", "b", .5)
    ci = intervals(pd.Series(["aa 1", "aa 2", "cc"]), {"x": np.ones(3)}, 20, 2)
    assert ci.low.iloc[0] == ci.high.iloc[0] == 1


def test_rank_is_not_monetized():
    z = np.arange(11)[None, :]
    scores = dict.fromkeys(["forest", "tfidf", "rank", "semantic", "structural", "huber",
                            "combined", "format", "chunks", "joint", "boost_cost"], z)
    actions = decisions(scores)
    assert not any(key.startswith("rank/penalty") for key in actions)
    assert actions["rank/cap_1.0"][0] == 1


@pytest.mark.skipif(not (CACHE / "validation/predictions.npz").exists(), reason="run Phase 4")
def test_serialized_routing():
    data = load("validation")
    policy = json.loads((REPORT / "selection.json").read_text())["maximum"]
    folder = CACHE / "validation"
    model = policy.split("/")[0]
    scores = []
    with np.load(folder / "predictions.npz") as preds:
        for seed in config()["seeds"]:
            key = f"{model}_{seed}"
            net, meta = restore(folder / f"{key}.pt")
            assert meta["candidates"] == data["quality"].columns.tolist()
            x = features(data, meta["feature"])[:50]
            actual = infer(net, x, meta["objective"])
            np.testing.assert_allclose(actual, preds[key][:50], atol=1e-5)
            scores.append(actual)
        assert route(np.mean(scores, axis=0), preds["boost_cost"][:50]).shape == (50,)

