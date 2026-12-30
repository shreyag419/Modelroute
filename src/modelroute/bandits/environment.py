"""Bandit contexts contain predictions and features only. Outcomes live in the replay engine."""
from typing import NamedTuple
from time import perf_counter_ns

import numpy as np


class Context(NamedTuple):
    x: np.ndarray
    risk: np.ndarray
    point: np.ndarray
    quantile: np.ndarray
    joint: np.ndarray
    unfamiliar: bool


def contexts(features):
    # Copies prevent a view into the rest of the stream.
    return [Context(*(features[k][i].copy() for k in ("x", "risk", "point", "quantile", "joint")),
                    bool(features["flags"][i].any())) for i in range(len(features["x"]))]


def streams(categories, seed, segment, math_pool):
    rng = np.random.default_rng(seed)
    if not math_pool:
        order = rng.permutation(len(categories))
        labels = rng.permutation(np.unique(categories))
        return {"stationary": order,
                "grouped": np.concatenate([order[categories[order] == key] for key in labels])}
    math = categories == "grade-school-math"
    shifted, ordinary = [rng.permutation(np.flatnonzero(mask)) for mask in (math, ~math)]
    if min(len(ordinary)//2, len(shifted)) < segment:
        raise ValueError("Insufficient non-repeating observations")
    a, b, c = ordinary[:segment], shifted[:segment], ordinary[segment:2*segment]
    # Gradual schedule uses the same rows as abrupt. Triangular ramp, exact counts.
    ramp = np.r_[np.linspace(0, 1, segment), np.linspace(1, 0, segment)]
    indicator = np.zeros(2*segment, bool)
    indicator[rng.choice(2*segment, segment, replace=False, p=ramp/ramp.sum())] = True
    middle = np.empty(len(indicator), int)
    middle[indicator] = b
    half = segment//2
    middle[~indicator] = np.r_[a[half:], c[:half]]
    return {"math": shifted, "abrupt": np.r_[a,b,c],
            "gradual": np.r_[a[:half],middle,c[half:]]}


def replay(agent, order, inputs, quality, costs):
    trace = np.empty((len(order), 9), dtype=float)
    for t, i in enumerate(order):
        ctx = inputs[i]
        start = perf_counter_ns()
        arm, explore, drift, upper, factor, dual = agent.decide(ctx)
        decision_us = (perf_counter_ns()-start)/1000
        if not -1 <= arm < quality.shape[1]:
            raise ValueError("Invalid arm")
        feedback = None if arm == -1 else (float(quality[i, arm]), float(costs[i, arm]))
        start = perf_counter_ns()
        agent.observe(feedback)
        update_us = (perf_counter_ns()-start)/1000
        trace[t] = arm, explore, drift, upper, factor, dual, decision_us, update_us, (
            ctx.quantile[arm] if feedback is not None else np.nan)
    return trace.T

