"""Train the fixed Phase 4 grid on development data only."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ..features.chunks import CACHE, chunk_features
from ..features.text import fit_tfidf
from .data import ROOT, ART, load, holdout, settings, matrix
from .neural import EXPERIMENTS, features, fit, infer
from .regression import estimator, predict

REPORT = ROOT / "reports/phase4"
CLASSICAL = {"forest": ("forest", "structural", "quality"),
             "tfidf": ("ridge", "tfidf", "quality"),
             "boost_cost": ("boost", "structural", "cost")}


def config():
    return json.loads((ROOT / "configs/phase4.json").read_text())


def development():
    train, valid = load("train"), load("validation")
    for split, part in [("train", train), ("validation", valid)]:
        part["chunks"] = chunk_features(part, split)
    yield "validation", train, valid
    for category in config()["holdouts"]:
        yield category, *holdout(train, category)


def target(part, label):
    return part[label].values * (1000 if label == "cost" else 1)


def classical(name, a, b, folder, rows):
    preds = {}
    cfg = settings()
    if name != "validation":
        start = perf_counter()
        vec = fit_tfidf(a["rows"].text)
        for part in (a, b):
            part["tfidf"] = vec.transform(part["rows"].text)
        joblib.dump(vec, folder / "vectorizer.joblib")
        rows.append(dict(model="vectorizer", seconds=perf_counter()-start,
                         size=(folder / "vectorizer.joblib").stat().st_size))
    for key, (kind, feature, label) in CLASSICAL.items():
        if name == "validation":
            path = ART / "validation" / f"{label}_{kind}_{feature}.joblib"
            model = joblib.load(path)
            seconds = 0.
        else:
            path = folder / f"{key}.joblib"
            model = estimator(kind, feature, cfg)
            start = perf_counter()
            model.fit(matrix(a, feature), target(a, label))
            seconds = perf_counter()-start
            joblib.dump(model, path)
        preds[key] = predict(model, matrix(b, feature), label)
        rows.append(dict(model=key, seconds=seconds, size=path.stat().st_size))
    return preds


@threadpool_limits.wrap(limits=1)
def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = config()
    REPORT.mkdir(exist_ok=True, parents=True)
    epochs = {}
    for name, a, b in development():
        folder = CACHE / name
        folder.mkdir(parents=True, exist_ok=True)
        timings, curves = [], []
        print(name, len(a["rows"]), len(b["rows"]), flush=True)
        preds = classical(name, a, b, folder, timings)
        for key, (feature, kind) in EXPERIMENTS.items():
            x, v = features(a, feature), features(b, feature)
            label = "cost" if kind == "cost" else "quality"
            y = target(a, label)
            for seed in cfg["seeds"]:
                tag = f"{key}_{seed}"
                stop = (v, target(b, label)) if name == "validation" else None
                net, history, epoch, seconds = fit(x, y, seed, kind, cfg, stop, epochs.get(tag))
                epochs[tag] = epoch
                preds[tag] = infer(net, v, kind)
                if not np.isfinite(preds[tag]).all():
                    raise ValueError(tag)
                path = folder / f"{tag}.pt"
                torch.save(dict(weights=net.state_dict(), feature=feature, objective=kind,
                                config=cfg, seed=seed, dim=x.shape[1], epoch=epoch,
                                candidates=a["quality"].columns.tolist(),
                                structural=a["structural"].columns.tolist()), path)
                timings.append(dict(model=key, seed=seed, best_epoch=epoch, epochs=len(history),
                                    seconds=seconds, size=path.stat().st_size))
                curves.extend(dict(model=key, seed=seed, **row) for row in history)
            print(key, round(sum(t["seconds"] for t in timings[-3:]), 2), flush=True)
        np.savez(folder / "predictions.npz", ids=b["rows"].index.to_numpy(dtype=str), **preds)
        meta = dict(config=cfg, classical=settings(), train=len(a["rows"]), validation=len(b["rows"]),
                    torch=str(torch.__version__), candidates=a["quality"].columns.tolist())
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
        pd.DataFrame(timings).to_csv(REPORT / f"{name}_training.csv", index=False)
        pd.DataFrame(curves).to_csv(REPORT / f"{name}_curves.csv", index=False)


if __name__ == "__main__":
    run()

