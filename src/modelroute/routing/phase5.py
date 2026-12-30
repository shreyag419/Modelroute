"""Fit calibrators, lock one policy, then evaluate the untouched Phase 5 cohorts."""
import json

import joblib
import numpy as np
import pandas as pd

from ..models.phase5 import STORE, REPORT, cohorts, config
from ..models.calibration import fit_calibration, subset
from .evaluate import masks
from .reliability import replay, choose, diagnostics, metrics, bootstrap


def evaluate(name, rows, candidates, columns, choice=None):
    cfg = config()
    folder = STORE / name
    meta = json.loads((folder / "metadata.json").read_text())
    if cfg != meta["config"] or candidates != meta["candidates"] or columns != meta["features"]:
        raise ValueError("Stale model configuration")
    pd.testing.assert_frame_equal(pd.read_csv(folder / "roles.csv", index_col=0), rows[["role"]])
    fitting = rows[rows.role == "fit"]
    rest = rows[rows.role != "fit"]
    with np.load(folder / "predictions.npz") as cached:
        np.testing.assert_array_equal(cached["ids"], rest.index)
        p = {k: cached[k] for k in cached.files if k != "ids"}
    ix = rest.role.isin(["map", "bound"]).to_numpy()
    cal = fit_calibration(rest[ix], subset(p, ix), cfg)
    joblib.dump(cal, folder / "calibration.joblib")
    if name == "development":
        ix = rest.role.eq("select").to_numpy()
        selection, _ = replay(rest[ix], subset(p, ix), cal, fitting)
        selection.to_csv(REPORT / "selection.csv", index_label="policy")
        choice = choose(selection, cfg)
        (REPORT / "locked.json").write_text(json.dumps(dict(policy=choice, config=cfg), indent=2))
    if not choice:
        raise ValueError("Missing development policy")
    print(name, choice, flush=True)
    ix = rest.role.eq("evaluate").to_numpy()
    ev, pred = rest[ix], subset(p, ix)
    results = diagnostics(ev, pred, cal, subset(p, rest.role.eq("bound").to_numpy()), candidates)
    table, values = replay(ev, pred, cal, fitting)
    results["policies"] = table.rename_axis("policy").reset_index()
    results["intervals"] = bootstrap(ev, values, choice, cfg)
    overlaps = masks(fitting.text, ev.text)["any_overlap"]
    slices = []
    for group, mask in [("long", ev.long.to_numpy()), ("template_or_near", overlaps)]:
        for present in (True, False):
            keep = mask == present
            if keep.any():
                for key, vals in values.items():
                    slices.append(dict(group=group, present=present, policy=key,
                                       **metrics(vals[keep], cfg["mean_target"])))
    results["slices"] = pd.DataFrame(slices)
    for report, df in results.items():
        df.to_csv(REPORT / f"{name}_{report}.csv", index=False)
    return choice


def run():
    choice = None
    for name, rows, candidates, columns in cohorts():
        choice = evaluate(name, rows, candidates, columns, choice)


if __name__ == "__main__":
    run()

