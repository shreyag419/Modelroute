"""Outcome-free checks and immutable file inventory."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ..features.splits import keys, partition
from ..models.phase5 import cohorts, STORE
from ..bandits.prepare import OUT, MATH, ROOT
from .development import R, A

LOCK = ROOT/"configs/phase7_locked.json"
MANIFEST = R/"sha256.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit():
    q = pd.read_parquet(ROOT/"data/processed/queries.parquet", columns=["query_id","text","category","split"])
    s = pd.read_csv(ROOT/"data/features/splits.csv")
    norm, masked = keys(q.text)
    test = q.split.eq("test")
    _, ix = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(q,groups=norm))
    np.testing.assert_array_equal(np.sort(ix),np.flatnonzero(test))
    np.testing.assert_array_equal(q.query_id,s.query_id)
    np.testing.assert_array_equal(partition(q),s.split)
    if s.split.groupby(norm).nunique().max()!=1:
        raise ValueError("Exact prompt leakage")
    for name, rows, models, _ in cohorts():
        saved = pd.read_csv(STORE/name/"roles.csv",index_col=0)
        pd.testing.assert_frame_equal(saved,rows[["role"]])
        if set(saved.index) & set(q.query_id[test]):
            raise ValueError("Frozen IDs in development")
        if name in ("development",MATH):
            with np.load(OUT/f"{name}.npz") as data:
                ids = data["ids"]
                group = pd.Series(masked.values,index=q.query_id)
                if set(group.loc[ids]) & set(group.loc[saved.index[saved.role!="evaluate"]]):
                    raise ValueError("Replay overlap")
                if set(ids) & set(q.query_id[test]):
                    raise ValueError("Frozen ID in replay")
    print("Verified roles and split. Digit overlap rows:",sum(test & masked.isin(masked[~test])))


def files():
    paths = [LOCK,R/"evaluation_protocol.md",R/"development.csv",ROOT/"requirements.txt",
             ROOT/"data/features/splits.csv",OUT/"metadata.json"]
    for glob in ["src/modelroute/**/*.py","configs/phase[2-6].json","data/minilm/*",
                 "data/features/test/embedding.json","data/features/test/ids.npy",
                 "data/features/test/embeddings.npy"]:
        paths.extend(ROOT.glob(glob))
    for name in ["development",MATH]:
        paths.extend((STORE/name).glob("*"))
        paths.extend([OUT/f"{name}_transform.joblib",OUT/f"{name}.npz"])
    return sorted(p for p in paths if p.is_file())


def verify():
    for name, expected in json.loads(MANIFEST.read_text()).items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f"Lock mismatch: {name}")


if __name__=="__main__":
    if "--lock" in sys.argv:
        audit()
        with MANIFEST.open("x") as f:
            json.dump({p.relative_to(ROOT).as_posix():digest(p) for p in files()},f,indent=2)
        (A/"lock.sha256").write_text(digest(MANIFEST))
    elif "--verify" in sys.argv:
        verify()
    else:
        audit()
