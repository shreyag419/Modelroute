"""Run locked trajectories once. No training, calibration fits or selection."""
import json
import hashlib
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ..features.splits import keys
from ..features.text import extract
from ..models.calibration import calibrated, quality_bounds, cost_bounds
from ..models.phase5 import STORE, predict_all
from ..models.neural import restore
from ..bandits.prepare import MATH, ROOT, OUT
from ..bandits.environment import contexts, streams
from .integrity import verify, LOCK, digest, MANIFEST
from .development import R, A, evaluate


def features(rows, e, name):
    folder = STORE/name
    meta = json.loads((folder/"metadata.json").read_text())
    cal = joblib.load(folder/"calibration.joblib")
    models = joblib.load(folder/"estimators.joblib")
    nets = {"huber":[restore(folder/f"huber_{s}.pt")[0] for s in meta["neural"]["seeds"]]}
    x = extract(rows.text)
    if list(x)!=meta["features"]:
        raise ValueError("Structural schema mismatch")
    p = predict_all(models,nets,x.values,e,rows.text)
    pca, scaler = joblib.load(OUT/f"{name}_transform.joblib")
    z = scaler.transform(np.column_stack([x.values,pca.transform(e)])).clip(-4,4)
    y = calibrated(p,cal)
    lo,_ = quality_bounds(y,cal,.9)
    flags = np.column_stack([p["forest_sd"].mean(1)>cal["thresholds"]["forest_sd"],
                             p["neighbor"]>cal["thresholds"]["nearest"]])
    values = dict(x=np.column_stack([np.ones(len(z)),z/np.sqrt(z.shape[1])]),
                  risk=y-cal["config"]["risk_weight"]*(y-lo),flags=flags,calibrated=y,
                  joint=dict(cost_bounds(p,cal))["simultaneous_0.9"],
                  **{k:p[k] for k in ["point","quantile","ridge","forest","huber"]})
    if not all(np.isfinite(a).all() for a in values.values()):
        raise ValueError("Invalid predictors")
    return values


def inputs():
    rows = pd.read_parquet(ROOT/"data/processed/queries.parquet",columns=["query_id","text","category","split"])
    groups = keys(rows.text)[1]
    test = rows.split=="test"
    rows["group"] = pd.factorize(groups)[0]
    rows["overlap"] = groups.isin(groups[~test])
    rows = rows[test].set_index("query_id")
    f = ROOT/"data/features/test"
    np.testing.assert_array_equal(rows.index,np.load(f/"ids.npy"))
    encoded = rows.reset_index()[["query_id","text"]].to_json(orient="values").encode()
    if hashlib.sha256(encoded).hexdigest()!=json.loads((f/"embedding.json").read_text())["config"]["inputs"]:
        raise ValueError("Changed texts")
    return rows, np.load(f/"embeddings.npy")


def targets(rows,models):
    arrays = []
    for field in ["quality","cost"]:
        a = pd.read_parquet(ROOT/f"data/features/test/{field}.parquet")
        np.testing.assert_array_equal(a.index,rows.index)
        if list(a)!=models or not np.isfinite(a.values).all() or (a.values<0).any():
            raise ValueError("Invalid frozen matrix")
        arrays.append(a.values)
    if arrays[0].max()>1:
        raise ValueError("Invalid credit")
    return arrays[0],arrays[1]*1000


@threadpool_limits.wrap(limits=2)
def run():
    verify()
    torch.set_num_threads(1)
    cfg = json.loads(LOCK.read_text())
    meta = json.loads((OUT/"metadata.json").read_text())
    rows,e = inputs()
    caches = {name:features(rows,e,name) for name in ["development",MATH]}
    A.mkdir(exist_ok=True,parents=True)
    with (A/"opened.txt").open("x") as f:
        f.write(digest(MANIFEST))
    q,c = targets(rows,meta["development"]["models"])
    runs, diagnostic = [], []
    for name,p in caches.items():
        ctx = contexts(p)
        for seed in cfg["seeds"]:
            workload = "stationary" if name=="development" else "abrupt"
            order = streams(rows.category.values,seed,cfg["segment"],name==MATH)[workload]
            for limit,(cap,target) in cfg["budgets"].items():
                print(workload,seed,limit,flush=True)
                for key,m,step,trace in evaluate(p,q,c,meta[name],order,seed,cap,target,
                                                 cfg["policies"],cfg,workload,ctx):
                    arm = trace[0].astype(int)
                    chosen = (order,arm)
                    cost = step[:,3]
                    extra = np.maximum(cost-cap,0)
                    m.update(limit=limit,max_excess_usd=extra.max()/1000,
                             mean_excess_usd=extra.sum()/max(1,(extra>0).sum())/1000,
                             joint_coverage=(c[order]<=p["joint"][order]).all(1).mean())
                    runs.append(m)
                    df = pd.DataFrame(dict(row=order,arm=arm,y=step[:,2],cost=cost,reward=step[:,4],
                        regret=step[:,5],covered=step[:,6],explore=step[:,7],alarm=step[:,8],
                        bound=trace[3],point=np.where(arm>=0,p["point"][chosen],np.nan),
                        simultaneous=(c[order]<=p["joint"][order]).all(1),
                        category=rows.category.values[order],group=rows.group.values[order],
                        overlap=rows.overlap.values[order],length=rows.text.str.len().values[order]))
                    df.to_parquet(A/f"{workload}_{limit}_{seed}_{key}.parquet",index=False)
    pd.DataFrame(runs).to_csv(R/"runs.csv",index=False)


if __name__=="__main__":
    run()
