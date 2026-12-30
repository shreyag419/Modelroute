"""Paired simulation statistics and presentation figures; never used to choose an action."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from ..baselines import nondominated
from .prepare import REPORT, OUT, config

COLORS = {"budget":"#007a72", "risk_q90":"#dc6b27", "warm_fixed":"#415590",
          "linucb":"#9b4f93", "greedy":"#b49117", "raw_q90":"#ce4d40", "static_joint":"#464b8d"}


def tables(runs):
    keys = ["workload","budget","policy"]
    grouped = runs.drop(columns="seed").groupby(keys)
    summary = grouped.mean().reset_index()
    summary["reward_sd"] = grouped.reward_per_request.std().values
    summary["recovered_seeds"] = grouped.into_math.count().values
    summary["frontier"] = False
    for _, group in summary.groupby(keys[:2]):
        feasible = group[(group.policy != "oracle") & (group.service >= .999999)]
        points = feasible.rename(columns={"usd_per_1000":"cost"})
        summary.loc[points.index,"frontier"] = nondominated(points)
    summary.to_csv(REPORT/"summary.csv", index=False)
    pairs = []
    for (name, budget), sub in runs.groupby(keys[:2]):
        for metric in ["reward_per_request","quality","usd_per_1000","cap_rate","coverage","service"]:
            frame = sub.pivot(index="seed", columns="policy", values=metric)
            for base in frame:
                if base == "budget":
                    continue
                diff = frame.budget-frame[base]
                margin = t.ppf(.975,len(diff)-1)*diff.sem()
                pairs.append(dict(workload=name, budget=budget, metric=metric, reference=base,
                                  delta=diff.mean(), low=diff.mean()-margin, high=diff.mean()+margin))
    pd.DataFrame(pairs).to_csv(REPORT/"paired.csv",index=False)
    return summary


def save(fig, file):
    for ax in fig.axes:
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(REPORT/file, dpi=130)
    plt.close(fig)


def timeplots(windows):
    cfg = config()
    segment = cfg["segment"]
    names = ["budget","warm_fixed","risk_q90","linucb"]
    w = windows[windows.workload == "abrupt"].groupby(["policy","end"]).mean(numeric_only=True)
    def mark(ax):
        ax.axvspan(segment, 2*segment, color="#bfcbd9", alpha=.25, zorder=-3)
        ax.set_xlabel("Arrivals")
        ax.grid(axis="y", alpha=.2)

    fig, axes = plt.subplots(2, 2, figsize=(11,7), layout="constrained")
    for ax, col, title in zip(axes.flat, ["reward","cost","regret","explore"],
            ["Cumulative reward","Cumulative spending (USD)","Cumulative quality regret","Exploration per 100 requests"]):
        for key in names:
            g = w.loc[key]
            series = g[col] if col == "explore" else g[col].cumsum()
            if col == "cost":
                series = series/1000
            if col != "explore" or key in ("budget","linucb"):
                ax.plot(series.index, series, label=key, color=COLORS[key])
        if col == "cost":
            ax.plot(g.index, g.index*cfg["budgets"]["standard"][1]/1000, "--",color="#303641",label="Planned pace")
        ax.set_title(title)
        mark(ax)
        if col in ("cost","explore"):
            ax.legend(fontsize=8)
    fig.suptitle("Abrupt shift  /  shaded interval contains math queries  /  five-seed averages")
    save(fig,"trajectories.png")

    fig, axes = plt.subplots(2,2, figsize=(11,7),layout="constrained")
    for ax, key, title in zip(axes.flat, ["quality","cost","covered","factor"],
            ["Served quality","USD per 1,000 arrivals","Selected cost bound coverage","Online Q90 multiplier"]):
        for model in (names[:3] if key in ("quality","cost") else ["budget","raw_q90","static_joint"]):
            g = w.loc[model]
            if key == "factor" and model != "budget":
                continue
            series = g[key]/g["served" if key in ("quality","covered") else "n"]
            ax.plot(g.index,series,label=model,color=COLORS[model],marker=".",lw=1.6)
        if key=="covered":
            ax.axhline(.85, color="#333333",linestyle=":",lw=1)
        ax.set_title(title)
        mark(ax)
        if key in ("quality","covered"):
            ax.legend(fontsize=8)
    fig.suptitle("Before, during and after math  /  non-overlapping 100-request windows")
    save(fig,"recovery.png")

    models = json.loads((OUT/"metadata.json").read_text())["development"]["models"]
    names = ["WizardLM","Instant","Claude 1","Claude 2","GPT-3.5","GPT-4","Code Llama","Llama 2",
             "Mistral","Mixtral","Yi","Abstain"]
    fig, axes = plt.subplots(2,1,figsize=(11,6),layout="constrained")
    for ax, workload in zip(axes,["abrupt","gradual"]):
        g = windows[(windows.policy=="budget") & (windows.workload==workload)].groupby("end").sum(numeric_only=True)
        shares = g[models+["skip"]].div(g.n,axis=0)
        active = shares.max(axis=0).values > 0
        ax.stackplot(g.index-50,shares.values[:,active].T,labels=np.array(names)[active],
                     colors=np.array(plt.get_cmap("tab20").colors)[::1][:12][active],step="mid")
        ax.set(xlim=(50,3*segment-50),ylim=(0,1),title=workload.capitalize(),ylabel="Selection share")
        ax.legend(loc="center left", bbox_to_anchor=(1, .5),fontsize=8)
    axes[1].set_xlabel("Window midpoint (requests)")
    fig.suptitle("Budget-aware LinUCB  /  model selection over time")
    save(fig,"actions.png")


def comparisons(d):
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax, name in zip(axes.flat, ["stationary","math","abrupt","gradual"]):
        group = d[(d.workload==name)&(d.budget=="standard")&(d.policy!="oracle")&(d.service>=.999999)]
        line = group[group.frontier].sort_values("usd_per_1000")
        ax.plot(line.usd_per_1000,line.quality,lw=1,color="#727889")
        ax.scatter(group.usd_per_1000,group.quality,color="#aeb6bf",s=18)
        for model, marker in [("risk_q90","D"),("warm_fixed","s"),("budget","*")]:
            g = group[group.policy==model]
            if len(g):
                ax.scatter(g.usd_per_1000,g.quality,color=COLORS[model],marker=marker,s=85,label=model)
        ax.axvline(.5,ls=":",color="#444444")
        ax.set(xscale="log",xlabel="USD per 1,000 arrivals",ylabel="Quality",title=name.capitalize())
        ax.legend(fontsize=8,loc="lower right")
    fig.suptitle("Full-service cost and quality  /  dotted line marks spending target")
    save(fig,"frontiers.png")

    fig, axes = plt.subplots(1,2,figsize=(11,5),layout="constrained")
    for ax, budget in zip(axes,["standard","tight"]):
        frame = d[d.budget==budget].pivot(index="policy",columns="workload",values="reward_per_request")
        delta = frame.loc["budget"]-frame.loc[["cold","greedy","point_only","unmanaged","raw_q90",
                                                "static_joint","no_detector","fixed_paced"]]
        scale = max(abs(delta.values).max(),.001)
        ax.imshow(delta, cmap="BrBG", vmin=-scale,vmax=scale, aspect="auto")
        ax.set_xticks(range(len(delta.columns)),delta.columns,rotation=28,ha="right")
        ax.set_yticks(range(len(delta)),delta.index)
        for (i,j),value in np.ndenumerate(delta.values):
            ax.text(j,i,f"{value:+.3f}",ha="center",va="center",fontsize=8,
                    color="white" if abs(value)>.6*scale else "black")
        ax.set_title(budget.capitalize())
    fig.suptitle("Reward per arrival  /  full policy minus each variant  /  positive favors full policy")
    save(fig,"ablations.png")


def run():
    runs = pd.read_csv(REPORT/"runs.csv")
    if runs.duplicated(["seed","workload","budget","policy"]).any():
        raise ValueError("Duplicate runs")
    d = tables(runs)
    timeplots(pd.read_csv(REPORT/"windows.csv"))
    comparisons(d)


if __name__ == "__main__":
    run()

