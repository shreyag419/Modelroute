"""Run independent paired replays. Oracle and counterfactual scoring are evaluator-only."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from ..models.data import load
from .agents import LinearPolicy, variants
from .environment import contexts, replay, streams
from .prepare import OUT, REPORT, MATH, config


def fixed_actions(p, meta, cap, rng):
    def pick(score, estimate=None):
        if estimate is None:
            return score.argmax(1)
        ok = estimate <= cap
        best = np.where(ok, score, -np.inf).max(1, keepdims=True)
        return np.where(ok.any(1), np.where(ok & (score == best), estimate, np.inf).argmin(1), -1)

    n = len(p["x"])
    return {"cheapest": np.full(n, meta["cheapest"]), "strongest": np.full(n, meta["strongest"]),
            "uniform": rng.integers(11, size=n), "ridge": pick(p["ridge"]),
            "forest_cap": pick(p["forest"], p["point"]),
            "huber_penalty": pick(p["huber"]-.1*p["point"]),
            "q90": pick(p["calibrated"], p["quantile"]),
            "risk_q90": pick(p["risk"], p["quantile"])}


def recovery(covered, served, cfg):
    """End of the first qualifying post-change window sustained for 50 endpoints."""
    w = cfg["window"]
    def totals(v):
        c = np.r_[0, v.cumsum()]
        return c[w:]-c[:-w]
    counts = totals(served)
    good = (counts >= w*cfg["recovery_service"]) & (totals(covered) >= cfg["recovery_coverage"]*counts)
    sustained = np.flatnonzero(np.convolve(good.astype(int), np.ones(50), "valid") == 50)
    return int(sustained[0]+w) if len(sustained) else np.nan


def summarize(trace, p, q, c, cap, target, cfg, workload):
    arm = trace[0].astype(int)
    n = len(arm)
    served = arm >= 0
    rows = np.flatnonzero(served)
    pair = (rows, arm[rows])
    y, cost, error, q_error = np.zeros((4, n))
    y[rows], cost[rows] = q[pair], c[pair]
    error[rows] = cost[rows]-p["point"][pair]
    q_error[rows] = abs(y[rows]-p["risk"][pair])
    reward = y-cfg["reward_price"]*cost
    regret = q.max(1)-y
    covered = served & (cost <= trace[3])
    cumulative = cost.cumsum()
    total = n*target
    def frac(v):
        return v.sum()/len(rows) if len(rows) else np.nan
    violations = cost > cap
    metrics = dict(n=n, reward=reward.sum(), reward_per_request=reward.mean(),
                   quality=frac(y), quality_per_request=y.mean(), spend_usd=cost.sum()/1000,
                   usd_per_1000=cost.mean(), service=served.mean(), abstain=1-served.mean(),
                   cap_violations=violations.sum(), cap_rate=frac(violations),
                   cap_excess_usd=np.maximum(cost-cap, 0).sum()/1000,
                   final_overrun_usd=max(0, cumulative[-1]-total)/1000,
                   breach=float(cumulative[-1] > total+1e-9),
                   prefix_over_rate=(cumulative > target*np.arange(1, n+1)+1e-9).mean(),
                   max_pace_debt_usd=max(0, (cumulative-target*np.arange(1,n+1)).max())/1000,
                   exploration=trace[1].mean(), drift=trace[2].mean(),
                   regret=regret.sum(), regret_per_request=regret.mean(),
                   coverage=frac(covered), raw_coverage=frac(served & (cost <= trace[8])),
                   predicted_cap_failures=(trace[3] > cap).sum(),
                   decision_us=trace[6].mean(), update_us=trace[7].mean())
    if workload == "abrupt":
        for key, ix in [("into_math", slice(n//3,2*n//3)), ("return", slice(2*n//3,n))]:
            metrics[key] = recovery(covered[ix], served[ix], cfg)
    step = np.column_stack([arm, served, y, cost, reward, regret, covered, trace[1], trace[2],
                            trace[4], trace[5], error, q_error, served & (cost <= trace[8])])
    return metrics, step


def run():
    cfg = config()
    meta = json.loads((OUT / "metadata.json").read_text())
    if meta["config"] != cfg:
        raise ValueError("Rebuild contexts for this configuration")
    parts = [load("train"), load("validation")]
    combined = {k: pd.concat([part[k] for part in parts]) for k in ("rows","quality","cost")}
    del parts
    for name in ["development", MATH]:
        with np.load(OUT / f"{name}.npz") as data:
            pool = dict(data)
        ids = pool.pop("ids")
        cats = combined["rows"].loc[ids].category.to_numpy()
        models = meta[name]["models"]
        if combined["quality"].columns.tolist() != models:
            raise ValueError("Candidate order changed")
        q0, c0 = (combined[k].loc[ids].values * scale for k, scale in [("quality",1),("cost",1000)])
        inputs = contexts(pool)
        for seed in cfg["seeds"]:
            start = perf_counter()
            result, windows, monitoring = [], [], []
            for workload, order in streams(cats, seed, cfg["segment"], name == MATH).items():
                np.save(OUT / f"{workload}_{seed}.npy", order)
                p = {k:v[order] for k,v in pool.items()}
                q, c = q0[order], c0[order]
                n = len(order)
                for budget, (cap, target) in cfg["budgets"].items():
                    fixed = fixed_actions(p, meta[name], cap, np.random.default_rng(seed+1))
                    fixed["oracle"] = np.where(q == q.max(1,keepdims=True), c, np.inf).argmin(1)
                    for key, spec in {**dict.fromkeys(fixed), **variants()}.items():
                        if spec is None:
                            action = fixed[key]
                            trace = np.zeros((9,n))
                            trace[0] = action
                            trace[4] = 1
                            trace[6:8] = np.nan
                            trace[8] = np.where(action >= 0, p["quantile"][np.arange(n),action], np.nan)
                            trace[3] = trace[8] if key != "forest_cap" else np.where(
                                action >= 0, p["point"][np.arange(n),action], np.nan)
                        else:
                            agent = LinearPolicy(spec, cfg, seed, pool["x"].shape[1], n, cap, target)
                            trace = replay(agent, order, inputs, q0, c0)
                        values, step = summarize(trace, p, q, c, cap, target, cfg, workload)
                        label = dict(workload=workload, seed=seed, budget=budget, policy=key)
                        result.append(dict(**label, **values))
                        if budget == "standard":
                            for t in range(0, n, cfg["window"]):
                                block = step[t:t+cfg["window"]]
                                counts = np.bincount(block[:,0].astype(int)+1, minlength=12)
                                sums = dict(zip(["served","quality","cost","reward","regret","covered",
                                    "explore","alert","factor","dual","cost_error","quality_error","raw_hit"],
                                    block[:,1:].sum(axis=0)))
                                windows.append(dict(**label, end=t+len(block), n=len(block), **sums,
                                                    **dict(zip(["skip", *models], counts))))
                        if spec is not None and workload == "abrupt" and budget == "standard":
                            # Diagnostic trailing errors use selected feedback through t only.
                            chosen = trace[0].astype(int)
                            expected = p["point"][np.arange(n), chosen]
                            observed = step[:,1].astype(bool)
                            frame = pd.DataFrame({"cost_bias":step[:,3]-expected,
                                                  "quality_mae":step[:,12],
                                                  "miss":1-step[:,6]})
                            frame.loc[~observed] = np.nan
                            rolling = frame.rolling(cfg["window"], min_periods=1).mean()
                            monitoring.append(rolling.iloc[9::10].assign(
                                end=np.arange(10,n+1,10), policy=key, seed=seed))
                            np.savez_compressed(OUT / f"{workload}_{seed}_{key}.npz",
                                actions=trace[0].astype("i1"), quality=step[:,2], cost=step[:,3],
                                bound=trace[3], factor=trace[4], dual=trace[5], alert=trace[2].astype(bool))
            pd.DataFrame(result).to_csv(OUT / f"{name}_{seed}_runs.csv",index=False)
            pd.DataFrame(windows).to_csv(OUT / f"{name}_{seed}_windows.csv",index=False)
            if monitoring:
                pd.concat(monitoring).to_csv(OUT / f"monitor_{seed}.csv",index=False)
            print(name, seed, len(result), round(perf_counter()-start,1), flush=True)
    pd.concat([pd.read_csv(OUT/f"monitor_{seed}.csv") for seed in cfg["seeds"]]).to_csv(
        REPORT/"rolling.csv", index=False)
    for kind in ["runs", "windows"]:
        pd.concat([pd.read_csv(OUT/f"{name}_{seed}_{kind}.csv") for name in ["development",MATH]
                   for seed in cfg["seeds"]]).to_csv(REPORT/f"{kind}.csv",index=False)


if __name__ == "__main__":
    run()

