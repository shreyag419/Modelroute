"""Magnitude-weighted logistic preference loss over unique candidate pairs."""
import numpy as np
import torch
from torch.nn import functional as F


def pair_loss(scores, quality):
    i, j = torch.triu_indices(scores.size(1), scores.size(1), offset=1, device=scores.device)
    gap = quality[:, i] - quality[:, j]
    margin = scores[:, i] - scores[:, j]
    weight = gap.abs()
    return (weight * F.softplus(-gap.sign() * margin)).sum() / weight.sum().clamp_min(1e-8)


def concordance(scores, quality):
    i, j = np.triu_indices(quality.shape[1], 1)
    gap = quality[:, i] - quality[:, j]
    valid = gap != 0
    signed = (scores[:, i] - scores[:, j]) * gap
    return float(((signed[valid] > 0) + .5 * (signed[valid] == 0)).mean()) if valid.any() else np.nan

