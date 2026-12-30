"""Offline accounting. Quality and regret condition on service, spend includes abstentions."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..baselines import nondominated
from ..models.calibration import (calibrated, cost_bounds, detectors, quality_bounds,
                                  reliability, risk_score)
from ..features.splits import keys
from .robust import policies, affordable


def ratio(n, d):
    return n/d if d else np.nan


def policy_values(q, c, action, fallback, cap):
    weights = np.zeros_like(q, dtype=float)
    if np.ndim(action) == 1:
        if np.any((action < -1) | (action >= q.shape[1])):
            raise ValueError("Invalid model index")
        ix = np.flatnonzero(action >= 0)
        weights[ix, action[ix]] = 1.
    else:
        weights[:] = action
    best = q.max(1, keepdims=True)
    return np.column_stack([weights.sum(1), (weights*q).sum(1), (weights*c).sum(1),
                            (weights*(c > cap)).sum(1), (weights*np.maximum(c-cap, 0)).sum(1),
                            (weights*(best-q)).sum(1), fallback])


def metrics(values, target):
    served, quality, spend, violations, excess, regret, fallback = values.mean(0)
    return dict(n=len(values), service=served, abstain=1-served,
                quality=ratio(quality, served), cost=spend, served_cost=ratio(spend, served),
                deviation=spend-target, violation=ratio(violations, served),
                severity=ratio(excess, violations), excess=excess, regret=ratio(regret, served),
                fallback=fallback)


def replay(rows, p, cal, fit):
    cfg = cal["config"]
    q, c = np.stack(rows.q), np.stack(rows.c)
    data = {name: policy_values(q, c, act, fb, cfg["cap"]) for name, act, fb in policies(p, cal)}
    fq, fc = np.stack(fit.q).mean(0), np.stack(fit.c).mean(0)
    cheap, strong = fc.argmin(), fq.argmax()
    # Lottery weights determined on fitting data alone.
    alt = np.where(fc <= cfg["mean_target"], fq, -np.inf).argmax()
    mix = np.clip((cfg["mean_target"]-fc[alt])/max(1e-10, fc[strong]-fc[alt]), 0, 1)
    eye = np.eye(len(fq))
    for name, prob in [("cheap", eye[cheap]), ("strong", eye[strong]), ("mid", eye[alt]),
                       ("uniform", eye.mean(0)), ("mixture", eye[alt]*(1-mix)+eye[strong]*mix)]:
        data[name] = policy_values(q, c, prob[None, :], np.zeros(len(q)), cfg["cap"])
    oracle = np.where(q == q.max(1, keepdims=True), c, np.inf).argmin(1)
    data["oracle"] = policy_values(q, c, oracle, np.zeros(len(q)), cfg["cap"])
    table = pd.DataFrame({k: metrics(v, cfg["mean_target"]) for k, v in data.items()}).T
    # Like-for-like frontier only among policies serving every query.
    eligible = table.drop("oracle").query("service >= 0.999999")
    table["pareto"] = table.index.isin(eligible.index[nondominated(eligible)])
    return table, data


def choose(table, cfg):
    pool = table.loc[table.index.str.startswith(("point", "quantile", "marginal_", "simultaneous_",
                                                 "risk_", "fallback_"))]
    feasible = pool[(pool.service >= cfg["min_service"]) & (pool.cost <= cfg["mean_target"])
                    & (pool.violation <= cfg["max_violation"])]
    if feasible.empty:
        raise ValueError("No policy meets selection criteria")
    return feasible.sort_values(["quality", "excess"], ascending=[False, True]).index[0]


def cost_stats(c, upper):
    gap = np.maximum(c-upper, 0)
    return dict(coverage=(c <= upper).mean(), width=upper.mean(), under=(gap > 0).mean(),
                severity=ratio(gap.sum(), (gap > 0).sum()), excess=gap.mean())


def diagnostics(rows, p, cal, reference, candidates):
    cfg = cal["config"]
    q, c = np.stack(rows.q), np.stack(rows.c)
    y = calibrated(p, cal)
    reliability_rows, quality, coverage, flags, curve = [], [], [], [], []
    for key, pred in [("raw", p["forest"]), ("isotonic", y)]:
        bins, ece = reliability(q, pred)
        reliability_rows.append(bins.assign(method=key))
        quality.append(dict(method=key, ece=ece, mae=np.abs(q-pred).mean(),
                            rmse=np.sqrt(((q-pred)**2).mean())))
    for level in cfg["levels"]:
        lo, hi = quality_bounds(y, cal, level)
        quality.append(dict(method=f"interval_{level}", coverage=((lo <= q)&(q <= hi)).mean(),
                            width=(hi-lo).mean()))
    for key, upper in cost_bounds(p, cal):
        act, _ = affordable(y, upper, cfg["cap"])
        served = np.flatnonzero(act >= 0)
        pair = (served, act[served])
        coverage.append(dict(method=key, scope="marginal", **cost_stats(c, upper)))
        coverage.append(dict(method=key, scope="all_11", coverage=(c <= upper).all(1).mean()))
        if len(served):
            coverage.append(dict(method=key, scope="selected", service=len(served)/len(q),
                                 **cost_stats(c[pair], upper[pair])))
        for i, model in enumerate(candidates):
            coverage.append(dict(method=key, scope=model, **cost_stats(c[:, i], upper[:, i])))
    # Evaluate the locked structural risk score separately at tighter caps.
    stress = []
    lower, _ = quality_bounds(y, cal, .9)
    adjusted = y - cfg["risk_weight"] * (y - lower)
    for key, upper in cost_bounds(p, cal):
        if key not in ("point", "quantile", "simultaneous_0.9"):
            continue
        for cap in (.1, .25, .5, cfg["cap"]):
            act, used = affordable(adjusted, upper, cap)
            served = np.flatnonzero(act >= 0)
            pair = (served, act[served])
            stats = cost_stats(c[pair], upper[pair]) if len(served) else {}
            stress.append(dict(method=key, cap=cap, bound_coverage=stats.get("coverage"),
                               **metrics(policy_values(q, c, act, used, cap), cfg["mean_target"])))
    ref = detectors(reference)
    for k, values in detectors(p).items():
        flagged = values > cal["thresholds"][k]
        auc = roc_auc_score(np.r_[np.zeros(len(ref[k])), np.ones(len(q))], np.r_[ref[k], values])
        for state in [False, True]:
            ix = flagged == state
            if ix.any():
                flags.append(dict(detector=k, flagged=state, n=ix.sum(), flag_rate=flagged.mean(),
                                  auc=auc, quality_mae=abs(q[ix]-y[ix]).mean(),
                                  **cost_stats(c[ix], p["point"][ix])))
    risk = risk_score(p, cal)
    act, _ = affordable(y, p["point"], cfg["cap"])
    for level, cut in cal["cuts"].items():
        taken = np.where(risk <= cut, act, -1)
        vals = policy_values(q, c, taken, np.zeros(len(q)), cfg["cap"])
        curve.append(dict(calibration_percentile=level, **metrics(vals, cfg["mean_target"])))
    return dict(stress=pd.DataFrame(stress), reliability=pd.concat(reliability_rows), quality=pd.DataFrame(quality),
                bounds=pd.DataFrame(coverage), shift=pd.DataFrame(flags), risk=pd.DataFrame(curve))


def bootstrap(rows, data, choice, cfg):
    groups = pd.factorize(keys(rows.text)[1])[0]
    refs = ["forest_cap", "huber_soft", "mixture"]
    sums = np.stack([np.column_stack([np.bincount(groups, weights=v) for v in data[k].T[:4]])
                     for k in [choice, *refs]], axis=1)
    counts = np.bincount(groups)

    def contrast(x, n):
        serve, quality, cost, over = x.T
        means = np.column_stack([serve/n, quality/serve, cost/n, over/serve])
        return means[:1]-means[1:]

    rng = np.random.default_rng(cfg["seed"])
    samples = []
    for _ in range(cfg["bootstrap"]):
        ix = rng.integers(len(counts), size=len(counts))
        samples.append(contrast(sums[ix].sum(0), counts[ix].sum()))
    low, high = np.quantile(samples, [.025, .975], axis=0)
    delta = contrast(sums.sum(0), len(rows))
    return pd.DataFrame([dict(reference=k, metric=m, delta=delta[i,j], low=low[i,j], high=high[i,j])
                         for i,k in enumerate(refs)
                         for j,m in enumerate(["service", "quality", "cost", "violation"])])

