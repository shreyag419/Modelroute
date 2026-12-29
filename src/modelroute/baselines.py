import numpy as np
import pandas as pd


def summarize(q, c):
    return pd.DataFrame({"quality": q.mean(), "cost": c.mean(), "p95_cost": c.quantile(.95)})


def select_fixed(Q, C):
    stats = summarize(Q, C)
    cheap = stats.sort_values(["cost", "quality"], ascending=[True, False]).index[0]
    strong = stats.sort_values(["quality", "cost"], ascending=[False, True]).index[0]
    return stats, cheap, strong


def evaluate(q, c, cheap, strong):
    best = q.max(axis=1)
    winners = q.eq(best, axis=0)
    oracle_cost = c.where(winners).min(axis=1)
    points = summarize(q, c)[["quality", "cost"]]
    baselines = points.loc[[cheap, strong]].copy()
    baselines.index = ["Cheapest", "Strongest"]
    baselines.loc["Uniform random"] = [q.mean(axis=1).mean(), c.mean(axis=1).mean()]
    baselines.loc["Oracle"] = [best.mean(), oracle_cost.mean()]
    assert best.ge(q[strong]).all() and oracle_cost.le(c.max(axis=1)).all()
    assert np.isclose(points.quality.mean(), baselines.loc["Uniform random", "quality"])
    diagnostics = pd.DataFrame({
        "score_gain": best - q[strong],
        "strongest_beaten": best > q[strong],
        "cheapest_matches_strongest_or_better": q[cheap] >= q[strong],
        "tied_at_top": winners.sum(axis=1) > 1,
        "all_zero": best == 0,
        "any_difference": best > q.min(axis=1),
    })
    return points, baselines, diagnostics


def nondominated(frame):
    x = frame.cost.to_numpy()
    y = frame.quality.to_numpy()
    dominates = ((x[:, None] <= x) & (y[:, None] >= y)
                 & ((x[:, None] < x) | (y[:, None] > y)))
    return ~dominates.any(axis=0)
