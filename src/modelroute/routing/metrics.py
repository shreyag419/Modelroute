"""Offline replay. All cost arrays are in USD per thousand queries."""
import numpy as np


def take(x, action):
    return x[np.arange(len(x)), action]


def replay(q, c, strong, action=None, estimated=None, budget=None):
    best = q.max(axis=1)
    if action is None:  # exact uniform expectation
        score, spend = q.mean(axis=1), c.mean(axis=1)
        hit = (q == best[:, None]).mean()
    else:
        score, spend = take(q, action), take(c, action)
        hit = (score == best).mean()
    result = dict(n=len(q), quality=score.mean(), cost=spend.mean(),
                  savings=1 - spend.mean() / c[:, strong].mean(),
                  regret=(best - score).mean(), optimal=hit)
    if estimated is not None:
        projected = take(estimated, action)
        result["estimated"] = projected.mean()
        if budget is not None:
            result.update(budget=budget, predicted_violation=(projected > budget).mean(),
                          realized_violation=(spend > budget).mean())
    return result

