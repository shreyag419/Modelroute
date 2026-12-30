"""Conditional paired prompt bootstrap and seed-level shift comparisons."""
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from .development import R,A
from .integrity import LOCK


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1,np.maximum.accumulate(np.asarray(values)[order]*np.arange(len(order),0,-1)))
    return adjusted


def bootstrap(groups, diff, margin, draws, seed):
    _, codes = np.unique(groups,return_inverse=True)
    totals = np.bincount(codes,weights=diff)
    counts = np.bincount(codes)
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0,draws,64):
        ix = rng.integers(len(counts),size=(min(64,draws-i),len(counts)))
        samples.extend(totals[ix].sum(1)/counts[ix].sum(1))
    low,high = np.quantile(samples,[.025,.975])
    p = (1+np.count_nonzero(np.array(samples)-np.mean(diff)>=np.mean(diff)-margin))/(draws+1)
    return low,high,p


def read(workload,limit,seed,key):
    return pd.read_parquet(A/f"{workload}_{limit}_{seed}_{key}.parquet")


def run():
    cfg = json.loads(LOCK.read_text())
    results = []
    for work,limit,left,right,margin in cfg["tests"]:
        pairs = []
        for seed in cfg["seeds"]:
            a,b = [read(work,limit,seed,key) for key in (left,right)]
            np.testing.assert_array_equal(a.row,b.row)
            pairs.append(pd.DataFrame(dict(group=a.group,diff=a.y-b.y,seed=seed,cost=a.cost-b.cost)))
        frame = pd.concat(pairs)
        low,high,p = bootstrap(frame.group,frame["diff"],margin,cfg["draws"],cfg["bootstrap_seed"])
        deltas = frame.groupby("seed")["diff"].mean()
        width = t.ppf(.975,len(deltas)-1)*deltas.sem()
        if work=="abrupt":
            p = t.sf((deltas.mean()-margin)/deltas.sem(),len(deltas)-1) if deltas.sem()>0 else 1.
        results.append(dict(workload=work,limit=limit,left=left,right=right,margin=margin,
            effect=deltas.mean(),low=low,high=high,seed_low=deltas.mean()-width,
            seed_high=deltas.mean()+width,spending_delta=frame.cost.mean(),p=p))
    table = pd.DataFrame(results)
    table["holm"] = holm(table.p)
    table.to_csv(R/"comparisons.csv",index=False)
    print(table.round(5).to_string(index=False))


if __name__=="__main__":
    run()
