"""Disjoint linear models with optional supervised offsets and feedback-only cost control."""
from collections import deque
from dataclasses import dataclass, replace
from math import ceil

import numpy as np


@dataclass(frozen=True)
class Spec:
    algorithm: str = "ucb"
    warm: bool = True
    explore: bool = True
    manage: bool = True
    calibration: str = "adaptive"
    detect: bool = True


def variants():
    full = Spec()
    simple = Spec(manage=False, calibration="q90", detect=False)
    return {
        "epsilon": replace(simple, warm=False, algorithm="epsilon"),
        "linucb": replace(simple, warm=False),
        "thompson": replace(simple, warm=False, algorithm="thompson"),
        "warm_ucb": simple,
        "warm_fixed": replace(simple, algorithm="fixed", explore=False),
        "budget": full,
        "fixed_paced": replace(full, algorithm="fixed", explore=False),
        "cold": replace(full, warm=False),
        "greedy": replace(full, explore=False),
        "point_only": replace(full, calibration="point"),
        "unmanaged": replace(full, manage=False),
        "raw_q90": replace(full, calibration="q90"),
        "static_joint": replace(full, calibration="joint"),
        "no_detector": replace(full, detect=False),
    }


class LinearPolicy:
    """Only decide(context) and observe(chosen feedback) cross the policy boundary."""
    def __init__(self, spec, cfg, seed, dim, horizon, cap, target, arms=11):
        self.spec, self.cfg = spec, cfg
        self.rng = np.random.default_rng(seed)
        self.inv = np.repeat((np.eye(dim)/cfg["ridge"])[None], arms, axis=0)
        self.coef = np.zeros((arms, dim))
        self.horizon, self.cap, self.target = horizon, cap, target
        self.limit = horizon*target
        self.spend = self.dual = self.t = self.misses = 0
        self.history = deque(maxlen=cfg["window"])
        self.multiplier = 1.
        self.pending = None

    def decide(self, ctx):
        if self.pending is not None or self.t >= self.horizon:
            raise RuntimeError("One decision must precede each observation")
        cfg, spec = self.cfg, self.spec
        remaining = self.limit-self.spend
        scale = self.multiplier if spec.calibration == "adaptive" else 1.
        bound = {"point": ctx.point, "joint": ctx.joint}.get(spec.calibration, ctx.quantile)
        if scale != 1:
            bound = bound*scale
        limit = min(self.cap, remaining) if spec.manage else self.cap
        allowed = bound <= limit
        alarm = spec.detect and (ctx.unfamiliar or (len(self.history) >= cfg["minimum_feedback"]
                                  and self.misses > len(self.history)*cfg["drift_miss"]))
        strength = cfg["drift_factor"] if alarm else 1.
        if spec.manage:
            strength *= max(0., min(1., remaining/((self.horizon-self.t)*self.target)))
        offset = ctx.risk if spec.warm else np.full(len(bound), .5)
        mean = offset + self.coef @ ctx.x
        value = mean - (cfg["reward_price"] + self.dual)*ctx.point
        score = np.where(allowed, value, -np.inf)
        best = int(score.argmax())
        arm = best if allowed[best] else -1
        if arm >= 0 and spec.explore:
            if spec.algorithm == "epsilon":
                if self.rng.random() < cfg["epsilon"]*strength:
                    arm = int(self.rng.choice(np.flatnonzero(allowed)))
            else:
                sd = np.sqrt(np.maximum((self.inv @ ctx.x) @ ctx.x, 0))
                bonus = cfg["ucb"] if spec.algorithm == "ucb" else (
                    cfg["thompson"] * self.rng.standard_normal(len(score)))
                arm = int((score + strength*bonus*sd).argmax())
        self.pending = (ctx, arm, offset[arm] if arm >= 0 else None)
        return arm, bool(arm >= 0 and arm != best), bool(alarm), (
            float(bound[arm]) if arm >= 0 else np.nan), scale, self.dual

    def observe(self, feedback):
        if self.pending is None:
            raise RuntimeError("Missing decision")
        ctx, arm, offset = self.pending
        if (arm < 0) != (feedback is None):
            raise ValueError("Abstentions receive no label")
        cost = 0.
        if arm >= 0:
            quality, cost = feedback
            if self.spec.algorithm != "fixed":
                # Recursive ridge via Sherman-Morrison. No other arm is updated.
                inv = self.inv[arm]
                v = inv @ ctx.x
                gain = v / (1 + ctx.x @ v)
                self.coef[arm] += gain*(quality-offset-self.coef[arm] @ ctx.x)
                inv -= np.outer(gain, v)
            ratio = cost / max(ctx.quantile[arm], 1e-8)
            if len(self.history) == self.history.maxlen:
                self.misses -= int(self.history[0] > 1)
            self.history.append(ratio)
            self.misses += int(ratio > 1)
            if self.spec.calibration == "adaptive" and len(self.history) >= self.cfg["minimum_feedback"]:
                k = ceil(.9*len(self.history))-1
                self.multiplier = min(4., max(1., float(np.partition(list(self.history), k)[k])))
        self.spend += cost
        if self.spec.manage:
            self.dual = max(0., self.dual + self.cfg["dual_step"]*(cost-self.target))
        self.t += 1
        self.pending = None

