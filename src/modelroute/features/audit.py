"""Text-only overlap diagnostics. These never change the frozen holdout."""
from collections import defaultdict
from itertools import combinations

import pandas as pd

from .splits import keys


def near_pairs(texts):
    # Block on short spans at the edges and middle. Skip high-frequency buckets.
    buckets = defaultdict(list)
    tokens = [t.split() for t in texts]
    for i, words in enumerate(tokens):
        if len(words) >= 12:
            for start in (0, len(words) // 2, len(words) - 6):
                buckets[start == 0, tuple(words[start:start + 6])].append(i)
    candidates = set()
    for ids in buckets.values():
        if 2 <= len(ids) <= 100:
            candidates.update(combinations(sorted(set(ids)), 2))
    shingles = {}

    def grams(i):
        if i not in shingles:
            w = tokens[i]
            shingles[i] = set(zip(w, w[1:], w[2:]))
        return shingles[i]

    for i, j in sorted(candidates):
        if texts[i] == texts[j]:
            continue
        a, b = grams(i), grams(j)
        if min(len(a), len(b)) >= .85 * max(len(a), len(b)):
            common = len(a & b)
            if common >= .85 * (len(a) + len(b) - common):
                yield i, j


def overlap(rows):
    normalized, skeleton = keys(rows.text)
    words = normalized.str.split()
    labels = rows.split.tolist()
    pairs = list(near_pairs(normalized.tolist()))
    result = []
    for a, b in combinations(["train", "validation", "test"], 2):
        left, right = rows.split.eq(a), rows.split.eq(b)
        counts = {"left": a, "right": b}
        for name, key in [("exact", normalized), ("masked_digits", skeleton),
                          ("prefix12", words.str[:12].str.join(" ")),
                          ("suffix12", words.str[-12:].str.join(" "))]:
            counts[name] = int(key[right].isin(key[left]).sum())
        cross = [(i, j) for i, j in pairs if {labels[i], labels[j]} == {a, b}]
        counts["near_pairs"] = len(cross)
        counts["near_right_rows"] = len({k for pair in cross for k in pair if labels[k] == b})
        result.append(counts)
    return pd.DataFrame(result)
