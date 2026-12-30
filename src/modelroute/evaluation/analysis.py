"""Reporting only. Read fixed trajectories without changing actions."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ..baselines import nondominated
from .statistics import read
from .integrity import LOCK
from .development import R

NAMES=["q90","risk_q90","fixed_paced","greedy","budget"]
COLORS=["#29648b","#b66c13","#77439a","#228370","#c64a4a"]


def gates(runs,tests,cfg):
    rows=[]
    for mode,key in cfg["modes"].items():
        test=tests[tests.left==key]
        work,limit=test.iloc[0][["workload","limit"]]
        selected=runs.query("workload==@work and limit==@limit")
        g=selected[selected.policy==key]
        ref=selected.groupby("policy").usd_per_1000.mean()
        ratios=ref[key]/ref.loc[test.right]
        compliance=mode=="maximum" or (g.service.min()>=cfg["service_floor"] and
            g.cap_rate.max()<=cfg["cap_rate_ceiling"] and g.breach.sum()==0)
        spend={"maximum":ratios.max()<=.95,"balanced":ratios.max()<=1.03,
               "sensitive":True,"adaptive":(ratios-1).abs().max()<=.03}[mode]
        evidence=len(test)==(2 if mode=="adaptive" else 1) and test.holm.max()<.05
        rows.append(dict(mode=mode,policy=key,compliance=compliance,spend=spend,
                         evidence=evidence,accepted=compliance and spend and evidence))
    return pd.DataFrame(rows)


def diagnostics(cfg):
    groups,windows,slices,errors=[],[],[],[]
    for key in cfg["policies"]:
        for seed in cfg["seeds"]:
            f=read("stationary","standard",seed,key)
            f["served"]=f.arm>=0
            g=f.groupby("category").agg(n=("y","size"),credit=("y","sum"),served=("served","sum"),
                spend=("cost","sum"),joint=("simultaneous","sum"),hits=("covered","sum"))
            groups.append(g.assign(policy=key))
            if key not in NAMES:
                continue
            for limit in cfg["budgets"]:
                a=read("stationary",limit,seed,key)
                cap,target=cfg["budgets"][limit]
                for label,part in {"short":a[a.length<=100],"long":a[a.length>=1000],
                    "unseen_pattern":a[~a.overlap],"overlap":a[a.overlap],"first100":a.head(100),
                    "last100":a.tail(100),"abstain":a[a.arm<0],"highest_cost":a.nlargest(20,"cost")}.items():
                    slices.append(dict(policy=key,seed=seed,limit=limit,slice=label,n=len(part),
                        quality=part.y.mean(),service=(part.arm>=0).mean(),spending=part.cost.mean(),
                        cap_rate=(part.cost>cap).mean(),point_bias=(part.cost-part.point).mean(),
                        coverage=part.loc[part.arm>=0,"covered"].mean()))
                if seed==17:
                    for reason,idx in [("point_underestimate",(a.cost-a.point).idxmax()),
                                       ("bound_miss",(a.cost-a.bound).idxmax()),
                                       ("first_skip",next(iter(a.index[a.arm<0]),None))]:
                        if idx is not None:
                            v=a.loc[idx]
                            errors.append(dict(reason=reason,policy=key,limit=limit,arrival=idx+1,
                                category=v.category,chars=v.length,arm=v.arm,credit=v.y,paid=v.cost,
                                point=v.point,bound=v.bound,remaining_before=len(a)*target-a.cost.iloc[:idx].sum()))
            b=read("abrupt","standard",seed,key)
            for start in range(0,len(b),100):
                u=b.iloc[start:start+100]
                windows.append(dict(policy=key,seed=seed,end=start+100,quality=u.y.mean(),
                    coverage=u.loc[u.arm>=0,"covered"].mean(),joint=u.simultaneous.mean(),
                    cost=u.cost.mean(),alarm=u.alarm.mean(),explore=u.explore.mean()))
    totals=pd.concat(groups).reset_index().groupby(["policy","category"]).sum()/len(cfg["seeds"])
    totals.assign(quality=totals.credit/totals.n,served_quality=totals.credit/totals.served,
        usd_per_1000=totals.spend/totals.n,coverage=totals.hits/totals.served,
        joint_rate=totals.joint/totals.n).to_csv(R/"benchmarks.csv")
    pd.DataFrame(windows).groupby(["policy","end"]).mean().drop(columns="seed").to_csv(R/"windows.csv")
    pd.DataFrame(slices).groupby(["policy","limit","slice"]).mean().drop(columns="seed").to_csv(R/"slices.csv")
    pd.DataFrame(errors).to_csv(R/"cases.csv",index=False)


def save(fig,name):
    fig.savefig(R/f"{name}.png",dpi=135,bbox_inches="tight")
    plt.close(fig)


def plots(s,tests):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    dev=pd.read_csv(R/"development.csv")
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,(work,g) in zip(axes,dev.groupby("workload")):
        for key,color in zip(NAMES,COLORS):
            h=g[g.policy==key].sort_values("usd_per_1000")
            ax.plot(h.usd_per_1000,h.quality_per_request,"o-",ms=4,label=key,color=color)
        ax.set(title=work,xlabel="USD per 1,000",ylabel="Credit per arrival")
    axes[0].legend(fontsize=7)
    ax=axes[2]
    g=s.query("workload=='stationary' and limit=='standard' and policy!='oracle'").sort_values("usd_per_1000")
    line=g[g.frontier]
    ax.plot(line.usd_per_1000,line.quality_per_request,color="#769191")
    ax.scatter(g.usd_per_1000,g.quality_per_request)
    for k,offset in [("q90",(6,5)),("budget",(-20,-15)),("ridge",(-25,6)),("cheapest",(6,3))]:
        v=g[g.policy==k].iloc[0]
        ax.annotate(k,(v.usd_per_1000,v.quality_per_request),offset,textcoords="offset points")
    ax.set(xscale="log",xlabel="USD per 1,000 (log)",ylabel="Credit per arrival",title="Frozen stationary · standard")
    save(fig,"frontiers")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for limit,color in [("standard",COLORS[0]),("tight",COLORS[1])]:
        h=s.query("workload=='stationary' and limit==@limit").set_index("policy").loc[NAMES]
        axes[0].plot(h.cap_rate*100,h.index,"o",label=limit,color=color)
        axes[1].plot(h.usd_per_1000/h.target,h.index,"o",color=color)
    for ax,title in zip(axes,["Cap violations (% served)","Actual spend / target"]):
        ax.axvline(1,ls=":",color="black")
        ax.set_title(title)
    axes[0].legend()
    save(fig,"compliance")
    b=pd.read_csv(R/"benchmarks.csv")
    top=b.groupby("category").n.mean().nlargest(12).index
    mat=b.pivot(index="category",columns="policy",values="quality").loc[top,["ridge",*NAMES]]
    fig,ax=plt.subplots(figsize=(8,5))
    ax.imshow(mat,cmap="Blues",aspect="auto",vmin=0,vmax=1)
    ax.set_xticks(range(len(mat.columns)),mat.columns)
    ax.set_yticks(range(len(top)),top)
    for (i,j),v in np.ndenumerate(mat.values):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v>.6 else "black")
    ax.set_title("Credit per arrival · 12 largest frozen benchmarks · standard")
    save(fig,"benchmarks")
    rates=b[b.policy=="q90"].set_index("category").loc[top,["coverage","joint_rate"]]
    rates.columns=["Chosen Q90","All 11 under simultaneous bound"]
    fig,ax=plt.subplots(figsize=(9,5))
    rates.plot.barh(ax=ax,color=COLORS[:2])
    ax.axvline(.9,ls=":",color="black")
    ax.set(xlim=(0,1),title="Frozen stationary coverage · development estimators",ylabel="")
    ax.legend(loc="lower left",bbox_to_anchor=(0,-.19),ncol=2)
    save(fig,"coverage")
    w=pd.read_csv(R/"windows.csv")
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,layout="constrained")
    for ax,col,title in zip(axes,["coverage","quality"],["Selected cost coverage","Credit per arrival"]):
        ax.axvspan(900,1800,color="#eeeeee")
        for key,color in zip(NAMES,COLORS):
            h=w[w.policy==key]
            ax.plot(h.end,h[col],label=key,color=color)
        ax.set_ylabel(title)
    axes[0].plot(h.end,h.joint,"k--",label="Simultaneous 90% bound")
    axes[0].legend(ncol=3,fontsize=8)
    axes[1].set_xlabel("Arrivals · shaded math interval · 100-query windows")
    save(fig,"recovery")
    fig,ax=plt.subplots(figsize=(8,3))
    for i,v in tests.iterrows():
        lo,hi=(v.low,v.high) if v.workload=="stationary" else (v.seed_low,v.seed_high)
        ax.plot([lo,hi],[i,i],color=COLORS[0],lw=2)
        ax.scatter(v.effect,i,color=COLORS[0])
        ax.scatter(v.margin,i,color=COLORS[1],marker="|",s=180)
    ax.set_yticks(range(len(tests)),tests.left+" vs "+tests.right)
    ax.axvline(0,color="gray",ls=":")
    ax.set_title("Paired credit differences · marginal 95% intervals · orange ticks are margins")
    save(fig,"intervals")
    lat=pd.read_csv(R/"latency_ms.csv")
    fig,ax=plt.subplots(figsize=(8,3))
    lat[lat.percentile==.5].set_index("policy").iloc[:,1:7].plot.barh(stacked=True,ax=ax)
    ax.set_xlabel("Sum of component medians (ms)")
    ax.legend(ncol=3,fontsize=7,loc="lower right")
    save(fig,"latency")


def run():
    cfg=json.loads(LOCK.read_text())
    runs=pd.read_csv(R/"runs.csv")
    tests=pd.read_csv(R/"comparisons.csv")
    if len(runs)!=240 or runs.duplicated(["workload","limit","seed","policy"]).any():
        raise ValueError("Incomplete or repeated trajectory")
    keys=["workload","limit","policy"]
    s=runs.groupby(keys).mean(numeric_only=True).drop(columns="seed")
    s["recovered"]=runs.groupby(keys).into_math.count()
    s=s.reset_index()
    s["frontier"]=False
    for _,g in s[s.policy!="oracle"].groupby(keys[:2]):
        points=pd.DataFrame(dict(cost=g.usd_per_1000,quality=g.quality_per_request))
        s.loc[g.index,"frontier"]=nondominated(points)
    s.to_csv(R/"summary.csv",index=False)
    gates(runs,tests,cfg).to_csv(R/"decisions.csv",index=False)
    diagnostics(cfg)
    plots(s,tests)


if __name__=="__main__":
    run()
