"""Published aggregates only. No access to test rows or evaluation traces."""

import csv

from .package import ROOT


def rows(path):
    with (ROOT / "reports" / path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def models():
    return [
        dict(
            model=r[""],
            quality=float(r["quality"]),
            cost=float(r["cost"]) * 1000,
            availability="Historical · current availability unknown",
        )
        for r in rows("models.csv")
    ]


def results():
    return dict(
        summary=rows("phase7/summary.csv"),
        tests=rows("phase7/comparisons.csv"),
        replay=[
            {
                k: x[k]
                for k in (
                    "end",
                    "served",
                    "quality",
                    "cost",
                    "covered",
                    "reward",
                    "explore",
                )
            }
            for x in rows("phase6/windows.csv")
            if x["workload"] == "abrupt"
            and x["policy"] == "budget"
            and x["seed"] == "17"
            and x["budget"] == "standard"
        ],
        decisions=rows("phase7/decisions.csv"),
        windows=rows("phase7/windows.csv"),
        baseline=rows("baselines.csv"),
        distribution=rows("phase2_distribution.csv")[:1],
        ridge=[
            x
            for x in rows("phase3/validation_routes.csv")
            if x["policy"] == "max/quality_ridge_tfidf"
        ],
        rank=[
            x
            for x in rows("phase4/validation_routes.csv")
            if x["policy"] == "rank/max_quality"
        ],
        calibration=[
            x for x in rows("phase5/development_bounds.csv") if x["scope"] == "all_11"
        ],
        simulation=[
            x
            for x in rows("phase6/summary.csv")
            if x["policy"]
            in (
                "budget",
                "greedy",
                "fixed_paced",
                "risk_q90",
                "linucb",
                "epsilon",
                "thompson",
            )
        ],
    )
