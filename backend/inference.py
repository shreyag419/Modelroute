"""Historical cost units are USD per thousand except explicit ledger fields."""

import io
import json
from datetime import UTC, datetime

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from src.modelroute.bandits.agents import LinearPolicy, variants
from src.modelroute.bandits.environment import Context
from src.modelroute.features.text import extract
from src.modelroute.models.calibration import calibrated, quality_bounds
from src.modelroute.models.regression import predict
from src.modelroute.routing.robust import affordable

from .package import BUNDLE, DIGESTS, verified
from .schemas import Candidate, Result

VERSION = (
    "P7/" + DIGESTS["estimators.joblib"][:12] + "/" + DIGESTS["phase7_locked.json"][:12]
)


class Router:
    def __init__(self, folder=BUNDLE):
        files = {k: verified(folder / k) for k in DIGESTS}
        self.cfg = json.loads(files["phase7_locked.json"])
        self.meta = json.loads(files["metadata.json"])
        self.models = self.meta["candidates"]
        self.m = joblib.load(io.BytesIO(files["estimators.joblib"]))
        self.cal = joblib.load(io.BytesIO(files["calibration.joblib"]))
        self.limits = threadpool_limits(limits=1)
        self.predict("Check inference compatibility")

    def predict(self, text):
        stats = extract([text])
        if list(stats) != self.meta["features"] or len(self.models) != 11:
            raise ValueError("Feature schema mismatch")
        x = stats.values
        forest = np.stack([tree.predict(x) for tree in self.m["forest"].estimators_])
        q = calibrated({"forest": forest.mean(0)}, self.cal)
        lower, _ = quality_bounds(q, self.cal, 0.9)
        risk = q - self.cfg["risk_weight"] * (q - lower)
        point, upper = [
            predict(self.m[key], x, "cost")[0] for key in ("boost", "quantile")
        ]
        ridge = predict(
            self.m["ridge"], self.m["vectorizer"].transform([text]), "quality"
        )[0]
        flag = forest.std(0).mean() > self.cal["thresholds"]["forest_sd"]
        # The frozen quality controller has no linear update or exploration.
        ctx = Context(np.empty(0), risk[0], point, upper, upper, bool(flag))
        return q[0], ridge, ctx

    def controller(self, state):
        a = LinearPolicy(
            variants()["fixed_paced"],
            self.cfg,
            17,
            0,
            state["horizon"],
            state["cap"],
            1000 * state["total_usd"] / state["horizon"],
        )
        for k in ("t", "spend", "dual", "multiplier", "misses"):
            if k in state:
                setattr(a, k, state[k])
        a.history.extend(state.get("history", []))
        return a

    def advance(self, state, arm, cost, q90):
        # Replay ledger entries with corrected costs. Fixed policy ignores quality.
        a = self.controller(state)
        ctx = Context(None, None, None, np.array([q90]), None, False)
        a.pending = (ctx, 0 if arm else -1, None)
        a.observe((None, cost) if arm else None)
        for k in ("t", "spend", "dual", "multiplier", "misses"):
            state[k] = getattr(a, k)
        state["history"] = list(a.history)

    def decide(self, req, pred, state=None):
        q, ridge, ctx = pred
        cap = req.cap if req.cap is not None else 1.0
        score, bound = q, ctx.quantile
        reason = "No candidate fits the estimated cap"
        warnings = [
            "Historical RouterBench estimates, not provider charges. Q90 can understate cost."
        ]
        if ctx.unfamiliar:
            warnings.append(
                "Quality forest disagreement exceeds the development threshold."
            )
        if req.policy == "maximum":
            q = score = ridge
            cap = None
            arm = int(score.argmax())
            factors = ["Highest TF-IDF Ridge prediction across all 11 candidates."]
            warnings.append("Unconstrained selection. No spending limit applies.")
        elif req.policy == "balanced":
            arm = int(affordable(q[None, :], bound[None, :], cap)[0][0])
            factors = [
                "Highest calibrated forest quality among candidates within the Q90 cap."
            ]
        else:
            a = self.controller(state)
            cap = max(0.0, min(a.cap, a.limit - a.spend))
            bound = a.multiplier * ctx.quantile
            score = ctx.risk - (self.cfg["reward_price"] + a.dual) * ctx.point
            if a.t >= a.horizon or a.spend >= a.limit:
                arm = -1
                reason = (
                    "Session horizon reached"
                    if a.t >= a.horizon
                    else "Session budget exhausted"
                )
                cap = 0.0
            else:
                arm = a.decide(ctx)[0]
            factors = [
                f"Risk-adjusted quality minus {self.cfg['reward_price'] + a.dual:.4f} × expected cost.",
                f"Q90 multiplier {a.multiplier:.3f} · {a.horizon - a.t} arrivals left before decision.",
            ]
            warnings.append(
                "Pacing uses estimated costs until trusted feedback arrives."
            )
        eligible = None if cap is None else bound <= cap
        if req.policy == "saver" and cap == 0:
            eligible[:] = False
        candidates = [
            Candidate(
                model=name,
                quality=q[i],
                expected=ctx.point[i],
                q90=ctx.quantile[i],
                bound=bound[i],
                score=score[i],
                feasible=None if eligible is None else bool(eligible[i]),
            )
            for i, name in enumerate(self.models)
        ]
        if eligible is not None:
            factors.append(
                f"{sum(eligible)} of 11 within the effective limit of ${cap:.6f} per 1,000."
            )
        return Result(
            timestamp=datetime.now(UTC).isoformat(),
            policy=req.policy,
            version=VERSION,
            selected=candidates[arm] if arm >= 0 else None,
            candidates=candidates,
            abstained=arm < 0,
            reason=reason if arm < 0 else None,
            factors=factors,
            warnings=warnings,
            latency_ms=0,
            session_id=str(req.session_id) if req.session_id else None,
            cap=cap,
        )
