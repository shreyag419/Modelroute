"""CPU-friendly eleven-output networks. Raw preferences never serve as utility."""
import copy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ranking import pair_loss

EXPERIMENTS = {
    "format": ("format", "mse"), "structural": ("structural", "mse"),
    "semantic": ("semantic", "mse"), "chunks": ("chunks", "mse"),
    "combined": ("combined", "mse"), "huber": ("combined", "huber"),
    "rank": ("combined", "rank"), "joint": ("combined", "joint"),
    "cost_mlp": ("structural", "cost")
}
FORMAT = ["characters", "words", "sentences", "mean_word_length", "punctuation",
          "line_breaks", "list_markers", "question_marks"]


def features(data, kind):
    if kind == "format":
        return data["structural"][FORMAT].to_numpy()
    if kind == "structural":
        return data["structural"].to_numpy()
    if kind == "combined":
        return np.column_stack([data["embeddings"], data["structural"]])
    return data[{"semantic": "embeddings", "chunks": "chunks"}[kind]]


class Network(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.net = nn.Sequential(nn.Linear(dim, cfg["hidden"]), nn.ReLU(),
                                 nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], 11))

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-10, 10))


def objective(z, y, kind, weight):
    if kind == "rank":
        return pair_loss(z, y)
    if kind == "cost":
        return F.mse_loss(F.softplus(z), y.log1p())
    if kind == "huber":
        return F.huber_loss(z.sigmoid(), y, delta=.25)
    mse = F.mse_loss(z.sigmoid(), y)
    return mse + weight * pair_loss(z, y) if kind == "joint" else mse


@torch.inference_mode()
def infer(net, x, kind):
    z = net.eval()(torch.as_tensor(x, dtype=torch.float32))
    if kind == "cost":
        return F.softplus(z).expm1().numpy()
    return (z if kind == "rank" else z.sigmoid()).numpy()


def restore(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = Network(state["dim"], state["config"])
    net.load_state_dict(state["weights"])
    return net.eval(), state


def fit(x, y, seed, kind, cfg, validation=None, fixed_epochs=None):
    if (validation is None) == (fixed_epochs is None):
        raise ValueError("Supply validation OR a fixed training duration")
    torch.manual_seed(seed)
    start = perf_counter()
    x, y = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y))
    net = Network(x.size(1), cfg)
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-6))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if validation is not None:
        vx, vy = (torch.as_tensor(a, dtype=torch.float32) for a in validation)
    history, best, epoch_best = [], np.inf, 0
    for epoch in range(1, (fixed_epochs or cfg["epochs"]) + 1):
        net.train()
        total = 0.
        for ix in torch.randperm(len(x)).split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = objective(net(x[ix]), y[ix], kind, cfg["rank_weight"])
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        record = dict(epoch=epoch, train_loss=total / len(x))
        history.append(record)
        if validation is not None:
            net.eval()
            with torch.no_grad():
                val = objective(net(vx), vy, kind, cfg["rank_weight"]).item()
            record["val_loss"] = val
            if val < best - 1e-5:
                best, epoch_best, weights = val, epoch, copy.deepcopy(net.state_dict())
            if epoch - epoch_best >= cfg["patience"]:
                break
    if validation is not None:
        net.load_state_dict(weights)
    return net.eval(), history, fixed_epochs or epoch_best, perf_counter() - start

