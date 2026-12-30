"""Local CPU timing, including unbatched text processing. Uses development labels only."""
from time import perf_counter
import json
import joblib
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from ..models.phase5 import STORE, distance
from ..models.data import FEATURES,ROOT
from ..models.calibration import calibrated,quality_bounds,cost_bounds
from ..features.text import extract
from ..features.chunks import Windows
from ..routing.robust import affordable
from ..bandits.environment import Context
from ..bandits.agents import LinearPolicy,variants
from ..bandits.prepare import OUT,roles
from .development import R
from .integrity import LOCK


@threadpool_limits.wrap(limits=1)
def run():
    cfg=json.loads(LOCK.read_text())
    folder=STORE/"development"
    proc=psutil.Process()
    rss=lambda:proc.memory_info().rss/2**20
    base=rss()
    start=perf_counter()
    models=joblib.load(folder/"estimators.joblib")
    cal=joblib.load(folder/"calibration.joblib")
    classical=perf_counter()
    after=rss()
    pca,scaler=joblib.load(OUT/"development_transform.joblib")
    encoder=Windows(json.loads((FEATURES/"validation/embedding.json").read_text())["config"])
    stop=perf_counter()
    loaded=rss()
    paths=[folder/"estimators.joblib",folder/"calibration.joblib",OUT/"development_transform.joblib",
           *list((ROOT/"data/minilm").glob("*"))]
    sizes={p.name:p.stat().st_size for p in paths}
    data=roles("development")
    ids=data[data=="evaluate"].sample(105,random_state=57).index
    text=pd.read_parquet(ROOT/"data/processed/queries.parquet",columns=["query_id","text"]).set_index("query_id").loc[ids].text
    q,c=[pd.read_parquet(FEATURES/f"validation/{f}.parquet").loc[ids].values for f in ("quality","cost")]
    rows=[]
    for key in ["ridge","q90","fixed_paced","budget"]:
        seq=key in ("fixed_paced","budget")
        agent=LinearPolicy(variants()[key],cfg,17,24,len(ids),1.,.5) if seq else None
        for i,query in enumerate(text):
            t0=perf_counter()
            x=models["vectorizer"].transform([query]) if key=="ridge" else extract([query]).values
            if seq:
                e=encoder.encode_one(query,False)[None,:]
                z=scaler.transform(np.column_stack([x,pca.transform(e)])).clip(-4,4)
                vector=np.r_[1.,z[0]/np.sqrt(23)]
            t1=perf_counter()
            if key=="ridge":
                score=models["ridge"].predict(x).clip(0,1)
            else:
                votes=np.stack([tree.predict(x) for tree in models["forest"].estimators_])
                score=calibrated({"forest":votes.mean(0)},cal)
            t2=perf_counter()
            if seq:
                point=models["boost"].predict(x).clip(0)
            t3=perf_counter()
            if key!="ridge":
                upper=models["quantile"].predict(x).clip(0)
            if seq:
                lo,_=quality_bounds(score,cal,.9)
                flag=distance(e,models["reference"])[0]>cal["thresholds"]["nearest"] or votes.std(0).mean()>cal["thresholds"]["forest_sd"]
                joint=dict(cost_bounds(dict(point=point,quantile=upper),cal))["simultaneous_0.9"]
                ctx=Context(vector,(score-.25*(score-lo))[0],point[0],upper[0],joint[0],flag)
            t4=perf_counter()
            if seq:
                arm=agent.decide(ctx)[0]
            elif key=="ridge":
                arm=score.argmax()
            else:
                arm=affordable(score,upper,1.)[0][0]
            t5=perf_counter()
            if seq:
                agent.observe(None if arm<0 else (q[i,arm],1000*c[i,arm]))
            t6=perf_counter()
            if i>=5:
                rows.append(dict(policy=key,features=t1-t0,quality=t2-t1,point_cost=t3-t2 if seq else 0,
                    uncertainty=t4-t3 if key!="ridge" else 0,decision=t5-t4,update=t6-t5 if seq else 0,
                    end_to_end=t5-t0,with_update=t6-t0))
    result=(pd.DataFrame(rows).groupby("policy").quantile([.5,.95,.99])*1000)
    result.to_csv(R/"latency_ms.csv",index_label=["policy","percentile"])
    (R/"resources.json").write_text(json.dumps(dict(classical_s=classical-start,total_s=stop-start,
        initial_mib=base,classical_mib=after,loaded_mib=loaded,end_mib=rss(),bytes=sizes),indent=2))


if __name__=="__main__":
    run()
