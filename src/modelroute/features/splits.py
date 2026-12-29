"""Split using text only. Never change membership of the original test set."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit


def keys(text):
    normalized = text.str.casefold().str.split().str.join(" ")
    if normalized.isna().any() or normalized.eq("").any():
        raise ValueError("Missing or empty query")
    return normalized, normalized.str.replace(r"\d+", "#", regex=True)


def partition(rows, seed=42, fraction=.2):
    if not rows.query_id.is_unique or set(rows.split) != {"train", "test"}:
        raise ValueError("Expected unique Phase 1 rows")
    normalized, groups = keys(rows.text)
    test = rows.split.eq("test")
    if set(normalized[test]).intersection(normalized[~test]):
        raise ValueError("Exact prompt overlap in frozen split")
    pool = np.flatnonzero(~test)
    split = rows.split.copy()
    _, valid = next(GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
                    .split(pool, groups=groups.iloc[pool]))
    split.iloc[pool[valid]] = "validation"
    return split
