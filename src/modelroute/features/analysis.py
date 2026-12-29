"""Exploratory analysis restricted to training rows."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from .splits import keys


def compare_neighbors(x, texts, quality, seed):
    """Compare model-specific deviations from each query's own mean score."""
    norm, masked = keys(texts)
    tokens = norm.str.split()
    labels = [pd.factorize(s)[0] for s in
              (masked, tokens.str[:12].str.join(" "), tokens.str[-12:].str.join(" "))]
    rng = np.random.default_rng(seed)
    anchors = rng.choice(len(x), size=min(2000, len(x)), replace=False)
    centered = quality - quality.mean(axis=1, keepdims=True)
    results = []
    for start in range(0, len(anchors), 64):
        idx = anchors[start:start + 64]
        similarity = x[idx] @ x.T
        for strict in [False, True]:
            for key in labels[:3 if strict else 1]:
                similarity[key[idx, None] == key] = -np.inf
            if not np.isfinite(similarity.max(axis=1)).all():
                raise ValueError("No eligible neighbor")
            random = rng.random(similarity.shape, dtype=np.float32)
            random[~np.isfinite(similarity)] = -np.inf
            for name, scores in [("nearest", similarity), ("random", random)]:
                other = scores.argmax(axis=1)
                results.append(pd.DataFrame({
                    "filter": "different_edges" if strict else "different_digit_group",
                    "pair": name,
                    "cosine": similarity[np.arange(len(idx)), other],
                    "profile_mae": np.abs(centered[idx] - centered[other]).mean(axis=1),
                    "quality_mae": np.abs(quality[idx] - quality[other]).mean(axis=1),
                }))
    return pd.concat(results).groupby(["filter", "pair"]).mean()


@threadpool_limits.wrap(limits=4)
def analyze(data, out, reports, seed=42):
    folder = out / "train"
    ids = np.load(folder / "ids.npy")
    stats, quality, cost = [pd.read_parquet(folder / f"{name}.parquet")
                            for name in ("structural", "quality", "cost")]
    for frame in (stats, quality, cost):
        np.testing.assert_array_equal(ids, frame.index)
    rows = pd.read_parquet(data / "processed/queries.parquet", columns=["query_id", "text", "split"])
    train = rows.set_index("query_id").loc[ids]
    assert train.split.eq("train").all()
    x = np.load(folder / "embeddings.npy")
    assert x.shape == (len(ids), 384)
    lengths = np.load(folder / "lengths.npy")
    stats["wordpieces_with_specials"] = lengths
    stats.describe(percentiles=[.25, .5, .75, .95]).T.to_csv(reports / "phase2_distribution.csv")
    corr = {}
    for name, target in [("quality", quality), ("cost", cost)]:
        values = target.assign(model_mean=target.mean(axis=1))
        corr[name] = pd.concat([stats, values], axis=1).corr(method="spearman").loc[stats.columns, values.columns]
    pd.concat(corr).to_csv(reports / "phase2_correlations.csv")
    neighbors = compare_neighbors(x, train.text, quality.to_numpy(), seed)
    neighbors.to_csv(reports / "phase2_neighbors.csv")
    print(neighbors)
    pca = PCA(n_components=2, random_state=seed, svd_solver="randomized")
    coords = pca.fit_transform(x)
    shares = pca.explained_variance_ratio_
    print("PCA", shares, "train truncated", (lengths > 256).sum())
    print(pd.DataFrame({k: v.model_mean for k, v in corr.items()}))
    sns.set_theme(style="ticks")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    points = left.scatter(*coords.T, c=stats.words, s=3, alpha=.55, cmap="viridis",
                          vmax=stats.words.quantile(.99), linewidths=0)
    left.set(title="Training prompts in MiniLM space", xlabel=f"PC1 ({shares[0]:.1%})",
             ylabel=f"PC2 ({shares[1]:.1%})")
    fig.colorbar(points, ax=left, label="Words (color capped at 99th percentile)")
    right.hist(lengths, bins=60, color="#247979")
    right.axvline(256, color="#b64725", label="Encoder limit", linestyle="--")
    right.set(title="Full prompt lengths", xlabel="WordPieces including special tokens",
              ylabel="Training queries")
    right.legend()
    sns.despine()
    fig.savefig(reports / "phase2_pca.png", dpi=145)
    plt.close(fig)
