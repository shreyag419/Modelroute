"""Development sweep. Only the existing train and validation partitions are read."""
import json
import numpy as np
import pandas as pd
from ..bandits.prepare import ROOT, OUT, config, MATH
from ..bandits.environment import contexts, replay
from ..bandits.agents import LinearPolicy, variants
from ..bandits.experiment import fixed_actions, summarize
from ..models.data import load

R = ROOT / "reports/phase7"
A = ROOT / "artifacts/phase7"
TARGETS = [.15, .21, .25, .306, .343, .4, .5]
CAPS = [.2, .3, .4, .5, .7, 1., 1.5]
LEARNERS = ["fixed_paced", "greedy", "budget"]


def evaluate(p, q, c, meta, order, seed, cap, target, policies, cfg, workload, inputs):
    pred = {k:v[order] for k,v in p.items()}
    y, cost = q[order], c[order]
    fixed = fixed_actions(pred, meta, cap, np.random.default_rng(seed+1))
    fixed["oracle"] = np.where(y == y.max(1, keepdims=True), cost, np.inf).argmin(1)
    n = len(order)
    for key in policies:
        if key in fixed:
            arm = fixed[key]
            trace = np.zeros((9,n))
            trace[0], trace[4], trace[6:8] = arm, 1, np.nan
            for i, field in [(8,"quantile"),(3,"point" if key=="forest_cap" else "quantile")]:
                trace[i] = np.where(arm>=0,pred[field][np.arange(n),arm],np.nan)
        else:
            agent = LinearPolicy(variants()[key], cfg, seed, p["x"].shape[1], n, cap, target)
            trace = replay(agent, order, inputs, q, c)
        metrics, step = summarize(trace,pred,y,cost,cap,target,cfg,workload)
        yield key, dict(metrics,seed=seed,policy=key,workload=workload,cap=cap,target=target), step, trace


def run():
    R.mkdir(exist_ok=True,parents=True)
    A.mkdir(exist_ok=True,parents=True)
    cfg = config()
    meta = json.loads((OUT/"metadata.json").read_text())
    rows = []
    for name, split in [("development","validation"),(MATH,"train")]:
        data = load(split)
        with np.load(OUT/f"{name}.npz") as cache:
            p = dict(cache)
        ids = p.pop("ids")
        mask = np.isin(ids,data["rows"].index)
        p = {k:v[mask] for k,v in p.items()}
        q,c = (data[k].loc[ids[mask]].values*scale for k,scale in [("quality",1),("cost",1000)])
        inputs = contexts(p)
        for seed in cfg["seeds"]:
            order = np.random.default_rng(seed).permutation(len(q))
            for cap,target,keys in ([(x,.5,["risk_q90","q90"]) for x in CAPS] +
                                    [(1.,x,LEARNERS) for x in TARGETS]):
                for _, m, _, _ in evaluate(p,q,c,meta[name],order,seed,cap,target,keys,cfg,name,inputs):
                    rows.append(m)
            print(name,seed,flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(R/"development_runs.csv",index=False)
    df.groupby(["workload","policy","cap","target"]).mean().drop(columns="seed").to_csv(R/"development.csv")


if __name__ == "__main__":
    run()
