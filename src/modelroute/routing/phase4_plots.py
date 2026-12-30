"""Plots use measured development predictions only."""
import json

import matplotlib.pyplot as plt
import pandas as pd

from ..models.phase4 import REPORT, config


def run():
    curves = pd.read_csv(REPORT / "validation_curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for ax, key in zip(axes.flat, ["structural", "semantic", "combined", "rank", "joint", "cost_mlp"]):
        for seed, part in curves[curves.model == key].groupby("seed"):
            line, = ax.plot(part.epoch, part.val_loss, label=str(seed))
            ax.plot(part.epoch, part.train_loss, ls="--", color=line.get_color(), alpha=.75)
        ax.set(title=key, xlabel="Epoch", ylabel="Objective")
        ax.grid(alpha=.2)
    axes[0, 0].legend(title="Seed", fontsize=8)
    fig.suptitle("Training (dashed) and validation (solid)  /  scales differ by objective")
    fig.savefig(REPORT / "learning.png", dpi=140)
    plt.close(fig)

    choices = json.loads((REPORT / "selection.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, name in zip(axes.flat, ["validation", *config()["holdouts"]]):
        df = pd.read_csv(REPORT / f"{name}_routes.csv", index_col=0)
        front = df[df.pareto].sort_values("cost")
        ax.plot(front.cost, front.quality, color="#333b53", lw=1, label="Frontier")
        for mask, label, color in [(df.index.str.startswith("fixed/"), "Fixed", "#718096"),
                                   (df.index.str.startswith(("forest/", "tfidf/")), "Classical", "#e3772d"),
                                   (~df.index.str.startswith(("fixed/", "forest/", "tfidf/", "oracle", "random")),
                                    "Neural", "#087e84")]:
            ax.scatter(df.cost[mask], df.quality[mask], color=color, label=label, s=21, alpha=.78)
        chosen = df.loc[list(choices.values())]
        ax.scatter(chosen.cost, chosen.quality, marker="*", s=120, label="Locked choices", color="#632aaa")
        ax.set(xscale="log", xlabel="Recorded USD per 1,000 queries", ylabel="Quality", title=name)
        ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("ModelRoute  /  discrete policy frontiers on development data")
    fig.savefig(REPORT / "frontiers.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    run()

