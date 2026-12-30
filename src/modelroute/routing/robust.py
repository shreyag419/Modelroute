"""Affordability checks operate on predictions. -1 always means no model call."""
import numpy as np

from ..models.calibration import calibrated, cost_bounds, risk_score, quality_bounds
from .policies import route


def affordable(score, bound, cap, fallback=None):
    if (not np.isfinite(score).all() or np.isnan(bound).any() or np.any(bound < 0)
            or score.shape != bound.shape or cap < 0):
        raise ValueError("Invalid policy inputs")
    ok = bound <= cap
    best = np.where(ok, score, -np.inf).max(1, keepdims=True)
    action = np.where(ok & (score == best), bound, np.inf).argmin(1)
    served = ok.any(1)
    used = np.zeros(len(score), bool)
    if fallback is not None:
        used = fallback & served
        action[used] = bound[used].argmin(1)
    action[~served] = -1
    return action, used


def policies(p, cal):
    cfg = cal["config"]
    y = calibrated(p, cal)
    risk = risk_score(p, cal)
    for name, score, penalty in [("forest_max", p["forest"], 0), ("ridge_max", p["ridge"], 0),
                                 ("rank_max", p["rank"], 0), ("forest_soft", p["forest"], .1),
                                 ("huber_soft", p["huber"], .1), ("calibrated_max", y, 0)]:
        yield name, route(score, p["point"], penalty=penalty), np.zeros(len(y), bool)
    # Reproduce the Phase 3 cap decision when feasible. Abstain on infeasible rows.
    yield "forest_cap", *affordable(p["forest"], p["point"], cfg["cap"])
    bounds = dict(cost_bounds(p, cal))
    for key, upper in bounds.items():
        yield key, *affordable(y, upper, cfg["cap"])
    lower, _ = quality_bounds(y, cal, .9)
    adjusted = y - cfg["risk_weight"] * (y-lower)
    for key in ("point", "quantile", "simultaneous_0.9"):
        yield "risk_"+key, *affordable(adjusted, bounds[key], cfg["cap"])
        yield "fallback_"+key, *affordable(y, bounds[key], cfg["cap"], risk > 1)

