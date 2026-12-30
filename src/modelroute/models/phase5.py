"""Disjoint development roles and fresh Phase 5 predictors."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from threadpoolctl import threadpool_limits

from ..features.splits import keys
from ..features.text import fit_tfidf
from .data import ROOT, load, holdout, settings
from .neural import fit, infer
from .phase4 import config as neural_config
from .regression import estimator, predict

STORE = ROOT / "artifacts/phase5"
REPORT = ROOT / "reports/phase5"


def config():
    return json.loads((ROOT / "configs/phase5.json").read_text())


def divide(rows, fraction, seed):
    groups = keys(rows.text)[1]
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
                .split(rows, groups=groups))
    return rows.index[a], rows.index[b]


def frame(data):
    rows = data["rows"].copy()
    rows["embedding"] = list(data["embeddings"])
    rows["stats"] = list(data["structural"].values)
    rows["q"] = list(data["quality"].values)
    rows["c"] = list(data["cost"].values * 1000)
    rows["long"] = data["lengths"] > 256
    return rows


def validate_roles(rows):
    if not rows.index.is_unique or rows.role.isna().any():
        raise ValueError("Missing roles or duplicate IDs")
    if rows.groupby(keys(rows.text)[1]).role.nunique().max() != 1:
        raise ValueError("Prompt group crossed partitions")


def cohorts():
    cfg = config()
    train = load("train")
    for name in ["development", *neural_config()["holdouts"]]:
        main = name == "development"
        a, b = (train, load("validation")) if main else holdout(train, name)
        left, right = frame(a), frame(b)
        fitting, cal = divide(left, cfg["calibration_fraction"], cfg["seed"])
        mapping, residual = divide(left.loc[cal], .5, cfg["seed"]+1)
        for role, ids in [("fit", fitting), ("map", mapping), ("bound", residual)]:
            left.loc[ids, "role"] = role
        right["role"] = "evaluate"
        if main:
            _, select = divide(right, cfg["selection_fraction"], cfg["seed"]+2)
            right.loc[select, "role"] = "select"
        rows = pd.concat([left, right])
        validate_roles(rows)
        yield name, rows, a["quality"].columns.tolist(), a["structural"].columns.tolist()


def arrays(rows):
    return (np.stack(rows.stats), np.stack(rows.embedding))


def train_models(rows, folder, cfg):
    if set(rows.role) != {"fit"}:
        raise ValueError("Only fitting rows permitted")
    x, e = arrays(rows)
    q, c = np.stack(rows.q), np.stack(rows.c)
    params = settings()
    vec = fit_tfidf(rows.text)
    models = {"vectorizer": vec, "reference": e, "mahal": LedoitWolf().fit(e),
              "ridge": estimator("ridge", "tfidf", params).fit(vec.transform(rows.text), q)}
    for key, kind, target in [("forest", "forest", q), ("cost_rf", "forest", c),
                              ("boost", "boost", c)]:
        models[key] = estimator(kind, "structural", params).fit(x, target)
        models[key].n_jobs = 1
    models["quantile"] = MultiOutputRegressor(HistGradientBoostingRegressor(
        loss="quantile", quantile=cfg["quantile"], random_state=cfg["seed"],
        **params["boost"])).fit(x, c)
    joblib.dump(models, folder / "estimators.joblib")
    print("Classical fits complete", flush=True)
    nets = {}
    for kind, epochs in cfg["epochs"].items():
        nets[kind] = []
        z = x if kind == "cost" else np.column_stack([e, x])
        for seed in neural_config()["seeds"]:
            net = fit(z, c if kind == "cost" else q, seed, kind, neural_config(),
                      fixed_epochs=epochs)[0]
            nets[kind].append(net)
            torch.save(dict(weights=net.state_dict(), config=neural_config(), dim=z.shape[1],
                            objective=kind, seed=seed), folder / f"{kind}_{seed}.pt")
    return models, nets


def distance(x, ref):
    # Both matrices are normalized Phase 2 MiniLM embeddings.
    return np.concatenate([1 - (x[i:i+128] @ ref.T).max(1) for i in range(0, len(x), 128)])


def predict_all(models, nets, x, e, texts):
    pred = dict(ridge=predict(models["ridge"], models["vectorizer"].transform(texts), "quality"),
                point=predict(models["boost"], x, "cost"),
                quantile=predict(models["quantile"], x, "cost"),
                neighbor=distance(e, models["reference"]),
                mahal=np.sqrt(np.maximum(models["mahal"].mahalanobis(e), 0)))
    for key in ["forest", "cost_rf"]:
        votes = np.stack([tree.predict(x) for tree in models[key].estimators_])
        pred[key], pred[key+"_sd"] = votes.mean(0), votes.std(0)
    for kind, ensemble in nets.items():
        features = x if kind == "cost" else np.column_stack([e, x])
        votes = np.stack([infer(net, features, kind) for net in ensemble])
        pred[kind], pred[kind+"_sd"] = votes.mean(0), votes.std(0)
    return pred


@threadpool_limits.wrap(limits=1)
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = config()
    REPORT.mkdir(parents=True, exist_ok=True)
    for name, rows, candidates, columns in cohorts():
        folder = STORE / name
        folder.mkdir(parents=True, exist_ok=True)
        print(name, rows.role.value_counts().to_dict(), flush=True)
        rows[["role"]].to_csv(folder / "roles.csv")
        start = perf_counter()
        models, nets = train_models(rows[rows.role == "fit"], folder, cfg)
        fit_s = perf_counter() - start
        other = rows[rows.role != "fit"]
        pred = predict_all(models, nets, *arrays(other), other.text)
        if not all(np.isfinite(v).all() for v in pred.values()):
            raise ValueError("Nonfinite predictions")
        np.savez(folder / "predictions.npz", ids=other.index.to_numpy(dtype=str), **pred)
        meta = dict(config=cfg, classical=settings(), neural=neural_config(), candidates=candidates,
                    features=columns, counts=rows.role.value_counts().to_dict(),
                    fit_s=fit_s, prediction_s=perf_counter()-start-fit_s)
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
        print("Saved", name, round(fit_s, 1), flush=True)


if __name__ == "__main__":
    run()

