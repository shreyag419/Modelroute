"""Replay the selected Phase 3 policy from query features alone."""
import json

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from ..models.data import ART, matrix
from ..models.regression import predict
from .metrics import take
from .policies import route


@threadpool_limits.wrap(limits=1)
def recommend(features, directory=ART):
    """Load trusted local artifacts once per batch. Targets are never required."""
    chosen = json.loads((directory / "selection.json").read_text())
    folder = directory / "validation"
    meta = json.loads((folder / "metadata.json").read_text())
    if list(features["structural"].columns) != meta["structural"]:
        raise ValueError("Unexpected structural feature order")
    outputs = {}
    for target in ["quality", "cost"]:
        key = chosen[target]
        x = matrix(features, key.split("_")[-1])
        model = joblib.load(folder / f"{key}.joblib")
        outputs[target] = predict(model, x, target)
    q, c = outputs["quality"], outputs["cost"]
    idx = route(q, c, **chosen["parameters"])
    return pd.DataFrame({"model": [meta["models"][i] for i in idx],
                         "estimated_quality": take(q, idx), "estimated_usd_per_1000": take(c, idx)},
                        index=features["structural"].index)

