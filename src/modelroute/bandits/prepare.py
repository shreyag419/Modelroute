"""Construct feature-only caches using the two fixed Phase 5 fitting regimes."""
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ..features.splits import keys
from ..models.calibration import calibrated, cost_bounds, quality_bounds
from ..models.data import ROOT, load
from ..models.neural import restore
from ..models.phase5 import STORE, predict_all

OUT = ROOT / "artifacts/phase6"
REPORT = ROOT / "reports/phase6"
MATH = "grade-school-math"


def config():
    return json.loads((ROOT / "configs/phase6.json").read_text())


def roles(name):
    if name not in ("development", MATH):
        raise ValueError(name)
    return pd.read_csv(STORE / name / "roles.csv", index_col=0).role


def row_positions(part, ids):
    idx = part["rows"].index.get_indexer(ids)
    if (idx < 0).any():
        raise ValueError("Unexpected development IDs")
    return idx


def build(name, train, validation, cfg):
    folder = STORE / name
    meta = json.loads((folder / "metadata.json").read_text())
    cal = joblib.load(folder / "calibration.joblib")
    assignment = roles(name)
    fit_ids = assignment.index[assignment == "fit"]
    fit = row_positions(train, fit_ids)
    models = train["quality"].columns.tolist()
    if models != meta["candidates"] or models != validation["quality"].columns.tolist():
        raise ValueError("Candidate order changed")
    projection = PCA(cfg["pca"], svd_solver="randomized", random_state=cfg["projection_seed"])
    projection.fit(train["embeddings"][fit])

    def raw(part, ix):
        return np.column_stack([part["structural"].values[ix],
                                projection.transform(part["embeddings"][ix])])

    scaler = StandardScaler().fit(raw(train, fit))
    joblib.dump((projection, scaler), OUT / f"{name}_transform.joblib")
    ids = assignment.index[assignment == "evaluate"]
    part = validation if name == "development" else train
    idx = row_positions(part, ids)
    x = raw(part, idx)
    with np.load(folder / "predictions.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], assignment.index[assignment != "fit"])
        mask = assignment[assignment != "fit"].values == "evaluate"
        p = {k: cache[k][mask] for k in cache.files if k != "ids"}
    if name == MATH:
        # Both sides of the transition must use exactly the same math-excluded estimators.
        dev = roles("development")
        ref = validation["rows"].loc[dev.index[dev == "evaluate"]]
        extra = ref.index[ref.category != MATH]
        pos = row_positions(validation, extra)
        nets = {kind: [restore(folder / f"{kind}_{s}.pt")[0] for s in meta["neural"]["seeds"]]
                for kind in meta["config"]["epochs"]}
        more = predict_all(joblib.load(folder / "estimators.joblib"), nets,
                           validation["structural"].values[pos], validation["embeddings"][pos],
                           ref.loc[extra].text)
        p = {k: np.concatenate([p[k], more[k]]) for k in p}
        x = np.vstack([x, raw(validation, pos)])
        ids = ids.append(extra)
    all_rows = pd.concat([train["rows"], validation["rows"]])
    prior = assignment.index[assignment != "evaluate"]
    groups = keys(all_rows.text)[1]
    if not ids.is_unique or set(groups.loc[prior]).intersection(groups.loc[ids]):
        raise ValueError("Replay overlaps fit, calibration or selection")
    scaled = scaler.transform(x).clip(-4, 4)
    context = np.column_stack([np.ones(len(x)), scaled / np.sqrt(scaled.shape[1])])
    y = calibrated(p, cal)
    lower, _ = quality_bounds(y, cal, .9)
    risk = y - cal["config"]["risk_weight"]*(y-lower)
    flags = np.column_stack([p["forest_sd"].mean(1) > cal["thresholds"]["forest_sd"],
                             p["neighbor"] > cal["thresholds"]["nearest"]])
    np.savez(OUT / f"{name}.npz", ids=ids.to_numpy(dtype=str), x=context, risk=risk, calibrated=y,
             flags=flags, joint=dict(cost_bounds(p, cal))["simultaneous_0.9"],
             **{k: p[k] for k in ["point", "quantile", "ridge", "forest", "huber"]})
    return dict(fit=len(fit), replay=len(ids), models=models, dimensions=context.shape[1],
                cheapest=int(train["cost"].iloc[fit].mean().argmin()),
                strongest=int(train["quality"].iloc[fit].mean().argmax()))


@threadpool_limits.wrap(limits=2)
def run():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    train, validation = load("train"), load("validation")
    cfg = config()
    meta = {"config": cfg}
    for name in ["development", MATH]:
        meta[name] = build(name, train, validation, cfg)
        print(name, meta[name], flush=True)
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    run()


