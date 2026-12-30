"""Reliability, service trade-offs and discrete cost frontiers."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..models.phase5 import REPORT


def run():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    data = pd.read_csv(REPORT / "development_reliability.csv")
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", lw=1, color="#333333", label="Ideal")
    for label, color in [("raw", "#cd5428"), ("isotonic", "#087e84")]:
        part = data[data.method == label]
        points = [np.average(g[["prediction", "observed"]], axis=0, weights=g.n)
                  for _, g in part.groupby("bin")]
        ax.plot(*np.array(points).T, marker="o", ms=4, color=color, label=label)
    ax.set(title="Pooled quality reliability", xlabel="Mean predicted credit", ylabel="Observed credit")
    ax.legend()
    b = pd.read_csv(REPORT / "development_bounds.csv")
    b = b.pivot(index="method", columns="scope", values="coverage")
    methods = ["point", "quantile", "marginal_0.95", "simultaneous_0.9", "simultaneous_0.95"]
    bars = b.loc[methods, ["marginal", "selected", "all_11"]]
    bars.index = ["Point", "Q90", "Marg. 95", "Joint 90", "Joint 95"]
    bars.plot.bar(ax=axes[1], color=["#278580", "#df8844", "#394477"], rot=30, width=.8)
    axes[1].legend(fontsize=8, loc="lower right")
    axes[1].set(title="Cost bound coverage", ylabel="Fraction covered", ylim=(0, 1.05))
    risk = pd.read_csv(REPORT / "development_risk.csv")
    axes[2].plot(risk.service*100, risk.regret, "o-", color="#394477")
    axes[2].set(xlabel="Requests served (%)", ylabel="Oracle regret on served queries",
                title="Risk vs service, point cap")
    for ax in axes:
        ax.grid(alpha=.18)
    fig.savefig(REPORT / "reliability.png", dpi=140)
    plt.close(fig)

    chosen = json.loads((REPORT / "locked.json").read_text())["policy"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for ax, name in zip(axes.flat, ["development", "grade-school-math", "hellaswag", "arc-challenge"]):
        tab = pd.read_csv(REPORT / f"{name}_policies.csv", index_col=0).drop("oracle")
        full = tab[tab.service >= .999999]
        front = full[full.pareto].sort_values("cost")
        ax.scatter(full.cost, full.quality, color="#8693a8", s=24, label="Full service")
        ax.plot(front.cost, front.quality, "o-", lw=1, ms=4, color="#087e84", label="Frontier")
        for key, color, symbol in [("forest_cap", "#d86922", "s"), ("huber_soft", "#344772", "D"),
                                   (chosen, "#783ba6", "*")]:
            row = tab.loc[key]
            ax.scatter(row.cost, row.quality, color=color, marker=symbol, zorder=5,
                       s=115 if symbol == "*" else 35, label=key)
        ax.axvline(.5, color="#666666", ls=":", lw=1)
        ax.set(title=name, xscale="log", xlabel="USD per 1,000 incoming queries", ylabel="Mean quality")
        ax.grid(alpha=.18)
    axes[0,0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Full-service policies  /  dotted line marks the average spending target")
    fig.savefig(REPORT / "frontiers.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    run()

