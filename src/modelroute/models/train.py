"""Fit development models and persist the full comparison, including weak runs."""
import json
import shutil
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from ..features.text import fit_tfidf
from .data import ART, FEATURES, REPORT, holdout, load, matrix, settings
from .regression import GRID, estimator, predict


def errors(y, pred):
    diff = np.asarray(y) - pred
    return {"mae": np.abs(diff).mean(), "rmse": np.sqrt(np.mean(diff ** 2))}


@threadpool_limits.wrap(limits=2)
def fit_run(name, train, valid, cfg):
    path = ART / name
    path.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    q = train["quality"]
    if not q.columns.equals(valid["quality"].columns) or len(q.index.intersection(valid["quality"].index)):
        raise ValueError("Invalid development split")
    start = perf_counter()
    if name == "ood":
        vec = fit_tfidf(train["rows"].text)
        for data in (train, valid):
            data["tfidf"] = vec.transform(data["rows"].text)
        joblib.dump(vec, path / "tfidf.joblib")
    else:
        shutil.copyfile(FEATURES / "tfidf.joblib", path / "tfidf.joblib")
    meta = dict(config=cfg, sklearn=sklearn.__version__, models=q.columns.tolist(),
                structural=train["structural"].columns.tolist(), train=len(q),
                evaluation=len(valid["rows"]), vectorizer_seconds=perf_counter() - start,
                vectorizer_bytes=(path / "tfidf.joblib").stat().st_size,
                encoder=json.loads((FEATURES / "train/embedding.json").read_text())["config"])
    (path / "metadata.json").write_text(json.dumps(meta, indent=2))
    results, predictions, per_model = [], {}, []
    for target, variants in GRID.items():
        # Scale dollars/query to USD per thousand before fitting, including log1p.
        scale = 1000 if target == "cost" else 1
        y, truth = [part[target].to_numpy() * scale for part in (train, valid)]
        for kind, feature in variants:
            key = f"{target}_{kind}_{feature}"
            model = estimator(kind, feature, cfg)
            x = matrix(train, feature)
            start = perf_counter()
            model.fit(x, y)
            elapsed = perf_counter() - start
            file = path / f"{key}.joblib"
            joblib.dump(model, file)
            pred = predict(model, matrix(valid, feature), target)
            predictions[key] = pred
            results.append(dict(key=key, target=target, feature=feature, fit_s=elapsed,
                                bytes=file.stat().st_size, **errors(truth, pred)))
            for j, model_name in enumerate(q.columns):
                per_model.append(dict(key=key, model=model_name, **errors(truth[:, j], pred[:, j])))
            print(name, key, round(elapsed, 2), flush=True)
    np.savez(path / "predictions.npz", ids=valid["rows"].index.to_numpy(dtype=str), **predictions)
    pd.DataFrame(results).to_csv(REPORT / f"{name}_regression.csv", index=False)
    pd.DataFrame(per_model).to_csv(REPORT / f"{name}_per_model.csv", index=False)


def run():
    cfg = settings()
    train = load("train")
    fit_run("validation", train, load("validation"), cfg)
    fit_run("ood", *holdout(train, cfg["held_category"]), cfg)


if __name__ == "__main__":
    run()

