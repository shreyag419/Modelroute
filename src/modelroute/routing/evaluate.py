"""Validation selection followed by a locked training-only benchmark shift check."""
import json
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..baselines import nondominated, select_fixed
from ..features.audit import near_pairs
from ..features.splits import keys
from ..models.data import ART, REPORT, holdout, load, matrix, settings
from ..models.regression import predict
from ..models.train import errors
from .metrics import replay, take
from .policies import route


def masks(train, valid):
    n = len(train)
    text, _ = keys(pd.concat([train, valid], ignore_index=True))
    words = text.str.split()
    near = np.zeros(len(valid), bool)
    for i, j in near_pairs(text.tolist()):
        if i < n <= j:
            near[j - n] = True
    edge = np.zeros_like(near)
    for part in [words.str[:12], words.str[-12:]]:
        key = part.str.join(" ")
        edge |= key.iloc[n:].isin(key.iloc[:n]).to_numpy()
    return {"near": near, "template": edge, "any_overlap": edge | near}


def variants(cfg):
    return {"max_quality": {}, **{f"penalty_{p}": {"penalty": p} for p in cfg["penalties"]},
            **{f"cap_{b}": {"budget": b} for b in cfg["budgets"]}}


def select(cfg):
    scores = pd.read_csv(REPORT / "validation_regression.csv")
    best = scores.loc[scores.groupby("target").rmse.idxmin()].set_index("target")
    chosen = best.key.to_dict()
    val = pd.read_csv(REPORT / "validation_routes.csv")
    eligible = val[val.policy.isin(variants(cfg)) & (val.cost <= cfg["mean_cost_limit"])]
    if eligible.empty:
        raise ValueError("No learned operating point satisfied the mean cost limit")
    chosen["policy"] = eligible.sort_values(["quality", "cost"], ascending=[False, True]).iloc[0].policy
    return chosen


def evaluate(name, train, valid, cfg, chosen=None):
    path = ART / name
    meta = json.loads((path / "metadata.json").read_text())
    if meta["config"] != cfg or meta["models"] != valid["quality"].columns.tolist():
        raise ValueError("Retrain after configuration changes")
    with np.load(path / "predictions.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], valid["rows"].index)
        preds = {k: cache[k] for k in cache.files if k != "ids"}
    if chosen is None:
        if name != "validation":
            raise ValueError("Lock validation choices before benchmark holdout")
        scores = pd.read_csv(REPORT / "validation_regression.csv")
        chosen = scores.loc[scores.groupby("target").rmse.idxmin()].set_index("target").key.to_dict()
    pq, pc = preds[chosen["quality"]], preds[chosen["cost"]]
    q, c = valid["quality"].values, valid["cost"].values * 1000
    _, cheap, strong = select_fixed(train["quality"], train["cost"])
    models = meta["models"]
    s = models.index(strong)
    actions = {f"fixed/{m}": np.full(len(q), i) for i, m in enumerate(models)}
    actions.update(cheapest=actions[f"fixed/{cheap}"], strongest=actions[f"fixed/{strong}"],
                   random=None, oracle=np.where(q == q.max(axis=1, keepdims=True), c, np.inf).argmin(axis=1))
    policies = variants(cfg)
    if name == "ood":
        policies = {k: policies[k] for k in ("max_quality", chosen["policy"])}
    for key, kw in policies.items():
        actions[key] = route(pq, pc, **kw)
    for key, pred in preds.items():
        if key.startswith("quality_"):
            actions["max/" + key] = route(pred, pc)
    results = []
    for key, action in actions.items():
        estimated = pc if key in policies or key.startswith("max/") else None
        info = replay(q, c, s, action, estimated, policies.get(key, {}).get("budget"))
        results.append(dict(policy=key, **info))
    table = pd.DataFrame(results).set_index("policy")
    # Exclude the hindsight oracle and redundant aliases from the feasible frontier.
    subset = table.drop(["oracle", "cheapest", "strongest"])
    table["pareto"] = table.index.isin(subset.index[nondominated(subset)])
    table.to_csv(REPORT / f"{name}_routes.csv")
    print(name, "fixed", cheap, strong)
    if name == "validation":
        return select(cfg)
    return table


def slices(train, valid, chosen, cfg):
    groups = masks(train["rows"].text, valid["rows"].text)
    groups["truncated"] = valid["lengths"] > 256
    q, c = valid["quality"].values, valid["cost"].values * 1000
    _, _, strong = select_fixed(train["quality"], train["cost"])
    s = train["quality"].columns.get_loc(strong)
    result = []
    with np.load(ART / "validation/predictions.npz") as predictions:
        cost = predictions[chosen["cost"]]
        for key in predictions.files:
            if not key.startswith("quality_"):
                continue
            pred = predictions[key]
            for policy in ["max_quality", chosen["policy"]]:
                action = route(pred, cost, **variants(cfg)[policy])
                for label, mask in groups.items():
                    for present, keep in [(True, mask), (False, ~mask)]:
                        if keep.any():
                            result.append(dict(group=label, present=present, predictor=key, policy=policy,
                                               fixed_quality=q[keep, s].mean(),
                                               **errors(q[keep], pred[keep]),
                                               **replay(q[keep], c[keep], s, action[keep])))
    pd.DataFrame(result).to_csv(REPORT / "slices.csv", index=False)


def latency(valid, chosen, cfg):
    models, xs = [], []
    for target in ["quality", "cost"]:
        key = chosen[target]
        model = joblib.load(ART / "validation" / (key + ".joblib"))
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        models.append(model)
        xs.append(matrix(valid, key.split("_")[-1]))
    records = []
    for size, repeats in [(1, 100), (128, 20)]:
        for i in range(repeats + 3):
            start = i * size % (len(valid["rows"]) - size)
            batch = [x[start:start + size] for x in xs]
            before = perf_counter()
            pq = predict(models[0], batch[0], "quality")
            pc = predict(models[1], batch[1], "cost")
            mid = perf_counter()
            route(pq, pc, **variants(cfg)[chosen["policy"]])
            end = perf_counter()
            if i >= 3:
                records.append(dict(batch=size, total_ms=(end-before)*1000, policy_ms=(end-mid)*1000))
    pd.DataFrame(records).to_csv(REPORT / "latency.csv", index=False)


def uncertainty(train, valid, chosen, cfg):
    """Paired prompt-group bootstrap, conditional on fitted models and selection."""
    rng = np.random.default_rng(cfg["seed"])
    q = valid["quality"].values
    _, _, strong = select_fixed(train["quality"], train["cost"])
    baseline = valid["quality"][strong].values
    groups = pd.factorize(keys(valid["rows"].text)[1])[0]
    counts = np.bincount(groups)
    rows = []
    with np.load(ART / "validation/predictions.npz") as preds:
        for policy, key in [("max_quality", chosen["quality"]), ("max_quality", "quality_ridge_tfidf"),
                            (chosen["policy"], chosen["quality"])]:
            action = route(preds[key], preds[chosen["cost"]], **variants(cfg)[policy])
            diff = take(q, action) - baseline
            sums = np.bincount(groups, weights=diff)
            samples = []
            for _ in range(1000):
                idx = rng.integers(len(counts), size=len(counts))
                samples.append(sums[idx].sum() / counts[idx].sum())
            lo, hi = np.quantile(samples, [.025, .975])
            rows.append(dict(policy=policy, quality_model=key, delta=diff.mean(), low=lo, high=hi))
    pd.DataFrame(rows).to_csv(REPORT / "paired.csv", index=False)


def chart(chosen):
    df = pd.read_csv(REPORT / "validation_routes.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    front = df[df.pareto].sort_values("cost")
    ax.plot(front.cost, front.quality, color="#57847b", lw=1.3, label="Discrete frontier")
    for prefix, title, marker in [("fixed/", "Fixed", "o"), ("penalty_", "Penalty", "s"),
                                  ("cap_", "Predicted cap", "^"), ("max/", "Max quality", "D")]:
        group = df[df.index.str.startswith(prefix)]
        ax.scatter(group.cost, group.quality, marker=marker, label=title, s=44)
    for key, label, offset in [("oracle", "Hindsight oracle", (5, -2)), ("random", "Uniform", (6, 2)),
                               (chosen["policy"], "Selected", (-50, 18)), ("strongest", "Strongest", (-62, 12))]:
        row = df.loc[key]
        ax.scatter(row.cost, row.quality, marker="*", color="#1b263b", s=90, zorder=5)
        ax.annotate(label, (row.cost, row.quality), xytext=offset, textcoords="offset points")
    ax.set(xscale="log", xlabel="Recorded USD per 1,000 queries (log scale)",
           ylabel="Mean benchmark score", title="ModelRoute   /   Validation cost and quality")
    ax.margins(y=.1)
    ax.grid(alpha=.2)
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(REPORT / "frontier.png", dpi=150)
    plt.close(fig)


@threadpool_limits.wrap(limits=1)
def run():
    cfg = settings()
    train, valid = load("train"), load("validation")
    chosen = evaluate("validation", train, valid, cfg)
    chosen["parameters"] = variants(cfg)[chosen["policy"]]
    print(chosen)
    (REPORT / "selection.json").write_text(json.dumps(chosen, indent=2))
    (ART / "selection.json").write_text(json.dumps(chosen, indent=2))
    evaluate("ood", *holdout(train, cfg["held_category"]), cfg, chosen)
    uncertainty(train, valid, chosen, cfg)
    chart(chosen)
    slices(train, valid, chosen, cfg)
    latency(valid, chosen, cfg)


if __name__ == "__main__":
    run()

