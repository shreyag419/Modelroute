"""CPU single-query timings, including feature extraction and safety checks."""
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ..features.chunks import Windows
from ..features.text import extract
from ..models.calibration import calibrated, quality_bounds, risk_score
from ..models.data import FEATURES, load
from ..models.neural import infer, restore
from ..models.phase5 import STORE, REPORT, distance
from .robust import affordable


def recommend(text, models, cal, mode, encoder=None, nets=None):
    """Return a model index (-1 for abstention) and fallback flag without any outcomes."""
    stats = extract([text]).to_numpy()
    cfg = cal["config"]
    forest = models["forest"].predict(stats)
    if mode == "forest_cap":
        score, upper = forest, np.maximum(models["boost"].predict(stats), 0)
    else:
        score = calibrated({"forest": forest}, cal)
        upper = np.maximum(models["quantile"].predict(stats), 0)
    flag = None
    if mode == "risk_quantile":
        lower, _ = quality_bounds(score, cal, .9)
        score = score - cfg["risk_weight"] * (score-lower)
    elif mode == "fallback_quantile":
        e = encoder.encode_one(text, False)[None, :]
        p = dict(neighbor=distance(e, models["reference"]),
                 mahal=np.sqrt(np.maximum(models["mahal"].mahalanobis(e), 0)))
        for k in ("forest", "cost_rf"):
            p[k+"_sd"] = np.std([t.predict(stats) for t in models[k].estimators_], axis=0)
        for k in ("cost", "mse"):
            x = stats if k == "cost" else np.column_stack([e, stats])
            p[k+"_sd"] = np.std([infer(net, x, k) for net in nets[k]], axis=0)
        flag = risk_score(p, cal) > 1
    elif mode not in ("forest_cap", "quantile"):
        raise ValueError(mode)
    action, used = affordable(score, upper, cfg["cap"], flag)
    return int(action[0]), bool(used[0])


@threadpool_limits.wrap(limits=1)
def run():
    torch.set_num_threads(1)
    path = STORE / "development"
    models = joblib.load(path / "estimators.joblib")
    cal = joblib.load(path / "calibration.joblib")
    seeds = json.loads((path / "metadata.json").read_text())["neural"]["seeds"]
    nets = {k: [restore(path / f"{k}_{s}.pt")[0] for s in seeds] for k in ("cost", "mse")}
    encoder = Windows(json.loads((FEATURES / "validation/embedding.json").read_text())["config"])
    roles = pd.read_csv(path / "roles.csv", index_col=0)
    texts = load("validation")["rows"].loc[roles.index[roles.role == "evaluate"], "text"]
    timings = []
    for i, text in enumerate(texts.sample(33, random_state=57)):
        for mode in ["forest_cap", "quantile", "risk_quantile", "fallback_quantile"]:
            start = perf_counter()
            recommend(text, models, cal, mode, encoder, nets)
            if i >= 3:
                timings.append(dict(mode=mode, ms=1000*(perf_counter()-start)))
    pd.DataFrame(timings).to_csv(REPORT / "latency.csv", index=False)


if __name__ == "__main__":
    run()

