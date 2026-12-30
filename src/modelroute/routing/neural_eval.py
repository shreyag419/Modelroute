"""Replay neural and classical policies on development outcomes only."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..baselines import nondominated, select_fixed
from ..models.phase4 import CACHE, REPORT, EXPERIMENTS, config, development, settings, target
from ..models.ranking import concordance
from ..models.train import errors
from .comparisons import intervals, matched
from .evaluate import variants, masks
from .metrics import replay, take
from .policies import route


def predictions(name, part):
    folder = CACHE / name
    cfg = config()
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["config"] != cfg or meta["candidates"] != part["quality"].columns.tolist():
        raise ValueError("Configuration or target order changed")
    with np.load(folder / "predictions.npz") as saved:
        np.testing.assert_array_equal(saved["ids"], part["rows"].index)
        arrays = {key: saved[key] for key in saved.files if key != "ids"}
    for model in EXPERIMENTS:
        arrays[model] = np.mean([arrays[f"{model}_{s}"] for s in cfg["seeds"]], axis=0)
    return arrays


def regression(preds, q, c, strong):
    result = []
    for key, pred in preds.items():
        model, _, suffix = key.rpartition("_")
        if not suffix.isnumeric():
            model, suffix = key, "aggregate"
        row = dict(model=model, seed=suffix)
        if model in ("cost_mlp", "boost_cost"):
            row.update(target="cost", **errors(c, pred))
        else:
            action = route(pred, preds["boost_cost"])
            row.update(target="quality", pairs=concordance(pred, q),
                       **replay(q, c, strong, action))
            if model != "rank":
                row.update(errors(q, pred))
        result.append(row)
    return pd.DataFrame(result)


def decisions(preds):
    actions = {}
    for model in ["forest", "tfidf", *EXPERIMENTS]:
        if model == "cost_mlp":
            continue
        for policy, kw in variants(settings()).items():
            if model == "rank" and "penalty" in kw:
                continue
            actions[f"{model}/{policy}"] = route(preds[model], preds["boost_cost"], **kw)
    return actions


def policies(a, q, c, s, preds, actions):
    models = a["quality"].columns
    results = {}
    for i, m in enumerate(models):
        results["fixed/" + m] = replay(q, c, s, np.full(len(q), i))
    results["random"] = replay(q, c, s)
    oracle = np.where(q == q.max(axis=1, keepdims=True), c, np.inf).argmin(axis=1)
    results["oracle"] = replay(q, c, s, oracle)
    for key, action in actions.items():
        kw = variants(settings())[key.split("/")[1]]
        results[key] = replay(q, c, s, action, preds["boost_cost"], kw.get("budget"))
    table = pd.DataFrame(results).T
    front = table.drop("oracle")
    table["pareto"] = table.index.isin(front.index[nondominated(front)])
    fixed = table.loc[table.index.str.startswith("fixed/")]
    classical = table.loc[table.index.str.startswith(("forest/", "tfidf/", "fixed/"))]
    for key in actions:
        value, low, high, p = matched(fixed, table.loc[key, "cost"])
        table.loc[key, "fixed_mix"] = value
        table.loc[key, "classical_mix"] = matched(classical, table.loc[key, "cost"])[0]
        table.loc[key, "low"] = low
        table.loc[key, "high"] = high
        table.loc[key, "p_high"] = p
    return table


def choose(table):
    nn = table[table.index.str.split("/").str[0].isin(EXPERIMENTS)]
    eligible = nn[nn.cost <= settings()["mean_cost_limit"]]
    return dict(maximum=nn[nn.index.str.endswith("/max_quality")].quality.idxmax(),
                budget=eligible.quality.idxmax())


def evaluate(name, a, b, choice=None):
    q, c = target(b, "quality"), target(b, "cost")
    preds = predictions(name, b)
    _, cheap, strong = select_fixed(a["quality"], a["cost"])
    s = b["quality"].columns.get_loc(strong)
    actions = decisions(preds)
    report = policies(a, q, c, s, preds, actions)
    if name == "validation":
        choice = choose(report)
        (REPORT / "selection.json").write_text(json.dumps(choice, indent=2))
    elif choice is None:
        raise ValueError("Expected locked validation choices")
    regression(preds, q, c, s).to_csv(REPORT / f"{name}_metrics.csv", index=False)
    report.to_csv(REPORT / f"{name}_routes.csv", index_label="policy")
    print(name, choice, cheap, strong, flush=True)
    best, budget = choice["maximum"], choice["budget"]
    diff = {}
    for key, ref in [(best, "tfidf/max_quality"), (best, "forest/max_quality"),
                     (budget, "forest/cap_1.0"), ("joint/max_quality", "combined/max_quality"),
                     ("rank/max_quality", "combined/max_quality"), ("chunks/max_quality", "semantic/max_quality")]:
        for label, y in [("quality", q), ("cost", c)]:
            diff[f"{key} minus {ref} {label}"] = take(y, actions[key])-take(y, actions[ref])
    diff["maximum minus strongest quality"] = take(q, actions[best]) - q[:, s]
    intervals(b["rows"].text, diff, config()["bootstrap"], 42).to_csv(
        REPORT / f"{name}_intervals.csv", index=False)
    if name == "validation":
        overlap = masks(a["rows"].text, b["rows"].text)
        slices = []
        for label, mask in [("overlap", overlap["any_overlap"]), ("truncated", b["lengths"] > 256)]:
            for flag, ix in [(True, mask), (False, ~mask)]:
                sub = regression({k: v[ix] for k, v in preds.items()
                                  if k in [*EXPERIMENTS, "forest", "tfidf", "boost_cost"]}, q[ix], c[ix], s)
                slices.append(sub.assign(group=label, present=flag, fixed=q[ix, s].mean()))
        pd.concat(slices).to_csv(REPORT / "slices.csv", index=False)
    return choice


@threadpool_limits.wrap(limits=1)
def run():
    choice = None
    for name, a, b in development():
        choice = evaluate(name, a, b, choice)


if __name__ == "__main__":
    run()

