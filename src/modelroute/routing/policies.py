"""Policies see only predicted scores and USD per thousand, never actual outcomes."""
import numpy as np


def route(quality, cost, penalty=0., budget=None):
    q, c = np.asarray(quality), np.asarray(cost)
    if (q.shape != c.shape or q.ndim != 2 or not np.isfinite(q).all()
            or not np.isfinite(c).all() or np.any(c < 0) or penalty < 0
            or (budget is not None and budget < 0)):
        raise ValueError("Invalid predictions or operating point")
    allowed = np.ones_like(q, dtype=bool) if budget is None else c <= budget
    # Infeasible rows fall back to minimum predicted cost. Count these as violations.
    allowed[~allowed.any(axis=1)] = True
    score = q - penalty * c
    if budget is not None:
        score = np.where((c > budget).all(axis=1, keepdims=True), -c, score)
    best = np.where(allowed, score, -np.inf).max(axis=1, keepdims=True)
    return np.where(allowed & (score == best), c, np.inf).argmin(axis=1)

