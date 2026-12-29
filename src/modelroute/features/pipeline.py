"""Generate split-local features and retain targets in separate files."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from .audit import overlap
from .embeddings import cached_embeddings
from .splits import partition
from .text import extract, fit_tfidf

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
OUT = DATA / "features"
REPORTS = ROOT / "reports"


def inputs():
    config = json.loads((ROOT / "configs/phase2.json").read_text())
    rows = pd.read_parquet(DATA / "processed/queries.parquet", columns=["query_id", "text", "split"])
    rows["split"] = partition(rows, config["seed"], config["validation_fraction"])
    return rows, config


def targets(pairs, ids):
    if pairs.model.nunique() != 11 or pairs.model.isna().any():
        raise ValueError("Expected eleven candidates")
    result = []
    for field in ("quality", "cost"):
        table = pairs.pivot(index="query_id", columns="model", values=field).sort_index(axis=1)
        if set(table.index) != set(ids) or not np.isfinite(table.values).all():
            raise ValueError("Incomplete target matrix")
        if (table.values < 0).any() or (field == "quality" and (table.values > 1).any()):
            raise ValueError("Invalid target")
        result.append(table.loc[ids])
    return result


def prepare(rows):
    OUT.mkdir(exist_ok=True, parents=True)
    REPORTS.mkdir(exist_ok=True)
    rows[["query_id", "split"]].to_csv(OUT / "splits.csv", index=False)
    audit = overlap(rows)
    audit.to_csv(REPORTS / "phase2_overlap.csv", index=False)
    print(audit.to_string(index=False), flush=True)
    pairs = pd.read_parquet(DATA / "processed/evaluations.parquet")
    quality, cost = targets(pairs, rows.query_id)
    vectorizer = fit_tfidf(rows.loc[rows.split == "train", "text"])
    joblib.dump(vectorizer, OUT / "tfidf.joblib")
    for name, part in rows.groupby("split"):
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        ids = part.query_id.to_numpy(dtype=str)
        np.save(folder / "ids.npy", ids)
        for key, frame in [("quality", quality), ("cost", cost)]:
            frame.loc[ids].to_parquet(folder / f"{key}.parquet")
        stats = extract(part.text)
        stats.index = pd.Index(ids, name="query_id")
        stats.to_parquet(folder / "structural.parquet")
        x = vectorizer.transform(part.text)
        sparse.save_npz(folder / "tfidf.npz", x)
        print(name, stats.shape, x.shape, flush=True)


def embed(rows, config):
    summary = []
    for name in ["train", "validation", "test"]:
        part = rows.loc[rows.split == name, ["query_id", "text"]]
        folder = OUT / name
        np.testing.assert_array_equal(np.load(folder / "ids.npy"), part.query_id)
        _, lengths, meta = cached_embeddings(part, folder, config["device"], config["batch_size"])
        summary.append(dict(split=name, rows=len(part), dimensions=meta["config"]["dimension"],
                            truncated=int((lengths > meta["config"]["limit"]).sum()),
                            seconds=meta["seconds"], bytes=meta["bytes"],
                            device=meta["config"]["device"], revision=meta["config"]["revision"]))
    pd.DataFrame(summary).to_csv(REPORTS / "phase2_embeddings.csv", index=False)


def run():
    rows, config = inputs()
    prepare(rows)
    embed(rows, config)
    from .analysis import analyze
    analyze(DATA, OUT, REPORTS, config["seed"])


if __name__ == "__main__":
    run()
