"""Warm CPU timing from a single query string, excluding artifact I/O and LLM calls."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ..features.chunks import Windows, CACHE
from ..features.text import extract
from ..models.data import ART, FEATURES, load, settings
from ..models.neural import features, restore, infer, EXPERIMENTS
from ..models.phase4 import REPORT, config
from .evaluate import variants
from .policies import route


@threadpool_limits.wrap(limits=1)
def run():
    torch.set_num_threads(1)
    cfg = config()
    chosen = json.loads((REPORT / "selection.json").read_text())
    encoder = Windows(json.loads((FEATURES / "validation/embedding.json").read_text())["config"])
    folder = ART / "validation"
    booster = joblib.load(folder / "cost_boost_structural.joblib")
    forest = joblib.load(folder / "quality_forest_structural.joblib")
    forest.n_jobs = 1
    ridge = joblib.load(folder / "quality_ridge_tfidf.joblib")
    vectorizer = joblib.load(folder / "tfidf.joblib")
    texts = load("validation")["rows"].text.sample(33, random_state=42).tolist()
    timings = []
    for policy in dict.fromkeys([*chosen.values(), "structural/max_quality", "chunks/max_quality",
                                 "forest/cap_1.0", "tfidf/max_quality"]):
        model, rule = policy.split("/")
        kw = variants(settings())[rule]
        if model in EXPERIMENTS:
            kind, loss = EXPERIMENTS[model]
            nets = [restore(CACHE / "validation" / f"{model}_{s}.pt")[0] for s in cfg["seeds"]]
        for i, text in enumerate(texts):
            t0 = perf_counter()
            stats = extract([text])
            data = {"structural": stats}
            if model == "tfidf":
                x = vectorizer.transform([text])
            elif model == "forest":
                x = stats.values
            else:
                if kind in ("combined", "semantic", "chunks"):
                    data["chunks" if kind == "chunks" else "embeddings"] = encoder.encode_one(
                        text, kind == "chunks")[None, :]
                x = features(data, kind)
            t1 = perf_counter()
            if model in EXPERIMENTS:
                q = np.mean([infer(net, x, loss) for net in nets], axis=0)
            else:
                q = np.clip((ridge if model == "tfidf" else forest).predict(x), 0, 1)
            t2 = perf_counter()
            cost = np.maximum(booster.predict(stats.values), 0)
            route(q, cost, **kw)
            t3 = perf_counter()
            if i >= 3:
                timings.append(dict(policy=policy, features_ms=1000*(t1-t0),
                                    quality_ms=1000*(t2-t1), full_ms=1000*(t3-t0)))
    pd.DataFrame(timings).to_csv(REPORT / "latency.csv", index=False)


if __name__ == "__main__":
    run()

