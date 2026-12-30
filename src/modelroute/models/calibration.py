"""Fractional mean calibration and group-level split conformal corrections."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from ..features.splits import keys


def subset(p, ix):
    return {k: v[ix] for k, v in p.items()}


def upper_order(scores, level):
    if not 0 < level < 1 or not len(scores):
        raise ValueError("Need nonempty scores and a probability")
    rank = int(np.ceil((len(scores)+1)*level))
    if rank > len(scores):
        return np.full(np.shape(scores)[1:], np.inf)
    return np.partition(scores, rank-1, axis=0)[rank-1]


def detectors(p):
    return {"nearest": p["neighbor"], "mahal": p["mahal"],
            **{k: p[k].mean(1) for k in ("forest_sd", "mse_sd", "cost_rf_sd", "cost_sd")}}


def calibrated(p, cal):
    return np.column_stack([iso.predict(p["forest"][:, i]) for i, iso in enumerate(cal["iso"])])


def fit_calibration(rows, p, cfg):
    if set(rows.role) != {"map", "bound"} or not rows.index.is_unique:
        raise ValueError("Calibration roles only")
    groups = keys(rows.text)[1]
    if rows.groupby(groups).role.nunique().max() != 1:
        raise ValueError("Calibration groups overlap")
    a = rows.role.eq("map").to_numpy()
    b = ~a
    y = np.stack(rows.q)
    iso = [IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x, t)
           for x, t in zip(p["forest"][a].T, y[a].T)]
    thresholds = {k: np.quantile(v[a], cfg["flag_quantile"]) for k, v in detectors(p).items()}
    cal = dict(iso=iso, thresholds=thresholds, corrections={}, config=cfg)
    risk = risk_score(subset(p, a), cal)
    cal["cuts"] = {r: np.quantile(risk, r) for r in cfg["coverage_grid"]}
    # One maximum per normalized group avoids giving repeated prompts extra mass.
    def grouped(scores):
        return pd.DataFrame(scores).groupby(groups[b].to_numpy()).max().to_numpy()

    qr = grouped(abs(y[b] - calibrated(subset(p, b), cal)))
    c = np.stack(rows.c)[b]
    scale = p["point"][b] + cfg["cost_floor"]
    resid = grouped((c - p["quantile"][b]) / scale)
    for level in cfg["levels"]:
        cal["corrections"][level] = dict(
            quality=upper_order(qr, level),
            marginal=np.maximum(upper_order(resid, level), 0),
            simultaneous=max(0., float(upper_order(resid.max(1), level))))
    return cal


def risk_score(p, cal):
    return np.max([v / max(cal["thresholds"][k], 1e-8) for k, v in detectors(p).items()], axis=0)


def cost_bounds(p, cal):
    yield "point", p["point"]
    yield "quantile", p["quantile"]
    scale = p["point"] + cal["config"]["cost_floor"]
    for level, adjustment in cal["corrections"].items():
        for kind in ("marginal", "simultaneous"):
            yield f"{kind}_{level}", p["quantile"] + scale * adjustment[kind]


def quality_bounds(mean, cal, level):
    delta = cal["corrections"][level]["quality"]
    return np.maximum(mean - delta, 0), np.minimum(mean + delta, 1)


def reliability(q, p, bins=10):
    """Equal-width fractional calibration with separate candidate bins."""
    records = []
    for i in range(q.shape[1]):
        bucket = np.minimum((p[:, i]*bins).astype(int), bins-1)
        for j in np.unique(bucket):
            ix = bucket == j
            records.append(dict(candidate=i, bin=j, n=int(ix.sum()),
                                prediction=p[ix, i].mean(), observed=q[ix, i].mean()))
    frame = pd.DataFrame(records)
    return frame, np.average(abs(frame.prediction-frame.observed), weights=frame.n)

