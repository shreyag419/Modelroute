import ast
import hashlib
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REV = "784021482c3f320c6619ed4b3bb3b41a21424fcb"
SHA = "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d"

def acquire(path):
    url = f"https://huggingface.co/datasets/withmartian/routerbench/resolve/{REV}/{path.name}"
    candidate = path if path.exists() else path.with_suffix(".part")
    if candidate != path:
        urlretrieve(url, candidate)
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != SHA:
        raise ValueError(f"Checksum mismatch. Inspect and remove {candidate} before retrying.")
    if candidate != path:
        candidate.replace(path)
    return pd.read_pickle(path)



def audit(raw):
    metadata = {"sample_id", "prompt", "eval_name", "oracle_model_to_route_to"}
    models = sorted(c.removesuffix("|total_cost") for c in raw if c.endswith("|total_cost"))
    responses = [m + "|model_response" for m in models]
    costs = [m + "|total_cost" for m in models]
    assert raw.columns.is_unique and len(models) == 11
    assert set(raw) == metadata.union(models, costs, responses)
    print("Null cells", raw.isna().sum().sum(), "duplicate rows", raw.duplicated().sum())
    print("Repeated IDs", raw.sample_id.duplicated().sum(), "repeated prompts", raw.prompt.duplicated().sum())
    empty = raw[responses].apply(lambda s: s.str.strip().isin(["", "[]", "['']", "[None]", "None"]))
    print("Missing or empty response markers", (empty | raw[responses].isna()).sum().sum())
    Q = raw[models].apply(pd.to_numeric, errors="coerce")
    C = raw[costs].apply(pd.to_numeric, errors="coerce")
    C.columns = models
    invalid = ~np.isfinite(Q) | ~np.isfinite(C) | (Q < 0) | (Q > 1) | (C < 0)
    print("Invalid score/cost pairs", invalid.sum().sum(), "affected queries", invalid.any(axis=1).sum())
    assert not invalid.any().any() and raw.sample_id.is_unique and raw.index.is_unique
    print("Score frequencies")
    print(Q.stack().value_counts().sort_index())
    return models, Q, C


def prepare(raw, models, Q, C, seed=42):
    queries = raw[["sample_id", "eval_name"]].rename(
        columns={"sample_id": "query_id", "eval_name": "category"}).copy()
    for col in queries:
        queries[col] = queries[col].str.strip()
        assert queries[col].notna().all() and queries[col].ne("").all()
    assert queries.query_id.is_unique
    queries["parts"] = raw.prompt.map(ast.literal_eval)
    assert queries.parts.map(lambda p: isinstance(p, list) and bool(p)
                             and all(isinstance(t, str) for t in p)).all()
    print("Prompt parts", queries.parts.map(len).value_counts().to_dict())
    queries["text"] = queries.parts.str.join("\n\n")
    groups = queries.text.str.casefold().str.split().str.join(" ")
    assert groups.ne("").all()
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
                       .split(queries, groups=groups))
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    queries["split"] = np.where(np.isin(np.arange(len(raw)), test), "test", "train")
    print("Unique normalized prompts", groups.nunique())
    print(queries.split.value_counts())

    pairs = pd.concat([
        pd.DataFrame({"query_id": queries.query_id, "model": m, "quality": Q[m], "cost": C[m]})
        for m in models], ignore_index=True)
    assert len(pairs) == len(queries) * len(models)
    assert not pairs.duplicated(["query_id", "model"]).any()
    assert pairs.groupby("query_id").size().eq(len(models)).all()
    for field, original in [("quality", Q), ("cost", C)]:
        restored = pairs.pivot(index="query_id", columns="model", values=field)
        np.testing.assert_array_equal(restored.loc[queries.query_id, models].values, original.values)
    return queries, pairs, train, test
