"""Read only the Phase 2 development partitions."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ..features.splits import keys

ROOT = Path(__file__).resolve().parents[3]
FEATURES = ROOT / "data/features"
ART = ROOT / "artifacts/phase3"
REPORT = ROOT / "reports/phase3"


def settings():
    return json.loads((ROOT / "configs/phase3.json").read_text())


def load(split):
    if split not in ("train", "validation"):
        raise ValueError("Only development data are permitted")
    folder = FEATURES / split
    ids = np.load(folder / "ids.npy")
    manifest = pd.read_csv(FEATURES / "splits.csv")
    if not manifest.query_id.is_unique:
        raise ValueError("Duplicate split IDs")
    np.testing.assert_array_equal(ids, manifest.loc[manifest.split == split, "query_id"])
    cols = ["query_id", "text", "category", "split"]
    rows = pd.read_parquet(ROOT / "data/processed/queries.parquet", columns=cols,
                           filters=[("split", "==", "train")]).set_index("query_id").loc[ids]
    result = {"rows": rows}
    for key in ("structural", "quality", "cost"):
        frame = pd.read_parquet(folder / f"{key}.parquet")
        np.testing.assert_array_equal(frame.index, ids)
        if not np.isfinite(frame.values).all():
            raise ValueError("Nonfinite matrix")
        result[key] = frame
    q, c = result["quality"], result["cost"]
    if (len(q.columns.unique()) != 11 or q.shape[1] != 11 or not q.columns.equals(c.columns)
            or (c.values < 0).any() or not ((q.values >= 0) & (q.values <= 1)).all()):
        raise ValueError("Invalid targets")
    meta = json.loads((folder / "embedding.json").read_text())
    encoded = rows.reset_index()[["query_id", "text"]].to_json(orient="values").encode()
    if hashlib.sha256(encoded).hexdigest() != meta["config"]["inputs"]:
        raise ValueError("Stale embedding inputs")
    for key, digest in [("embeddings", "sha256"), ("lengths", "length_sha256")]:
        path = folder / f"{key}.npy"
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[digest]:
            raise ValueError("Damaged feature cache")
        result[key] = np.load(path)
    result["tfidf"] = sparse.load_npz(folder / "tfidf.npz")
    if any(v.shape[0] != len(ids) for v in result.values()):
        raise ValueError("Row count mismatch")
    return result


def holdout(train, category):
    rows = train["rows"]
    valid = rows.category.eq(category)
    groups = keys(rows.text)[1]
    fit = ~valid & ~groups.isin(groups[valid])
    if not fit.any() or not valid.any():
        raise ValueError("Empty development split")

    def subset(mask):
        return {k: v.loc[mask] if isinstance(v, pd.DataFrame) else v[mask.to_numpy()]
                for k, v in train.items() if k != "tfidf"}

    return subset(fit), subset(valid)


def matrix(data, name):
    if name == "tfidf":
        return data["tfidf"]
    if name == "semantic":
        return data["embeddings"]
    if name == "combined":
        return np.column_stack([data["embeddings"], data["structural"]])
    if name == "length":
        return data["structural"][["words"]].to_numpy()
    if name == "constant":
        return np.ones((len(data["structural"]), 1))
    if name == "structural":
        return data["structural"].to_numpy()
    raise ValueError(name)

