"""Offline comparisons. Interpolations are descriptive and never feed the router."""
import numpy as np
import pandas as pd

from ..features.splits import keys


def matched(table, budget):
    """Best expected score from a query-independent lottery at the given mean cost."""
    x = table.cost.to_numpy()
    y = table.quality.to_numpy()
    if budget < x.min() - 1e-10:
        return np.nan, "", "", np.nan
    candidates = [(y[i], i, i, 0.) for i in np.flatnonzero(x <= budget + 1e-10)]
    for i in np.flatnonzero(x < budget):
        for j in np.flatnonzero(x > budget):
            p = (budget - x[i]) / (x[j] - x[i])
            candidates.append(((1-p)*y[i] + p*y[j], i, j, p))
    value, i, j, p = max(candidates)
    return value, table.index[i], table.index[j], p


def intervals(texts, deltas, draws, seed):
    group = pd.factorize(keys(texts)[1])[0]
    counts = np.bincount(group)
    sums = np.stack([np.bincount(group, weights=v) for v in deltas.values()], axis=1)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        idx = rng.integers(len(counts), size=len(counts))
        samples.append(sums[idx].sum(0) / counts[idx].sum())
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame(dict(comparison=list(deltas), delta=sums.sum(0)/len(group), low=lo, high=hi))

