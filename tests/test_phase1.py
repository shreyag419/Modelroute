from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelroute.baselines import evaluate, select_fixed


@pytest.mark.skipif(not Path("data/processed/queries.parquet").exists(), reason="run notebook 01")
def test_phase1_regression():
    data = Path("data/processed")
    rows = pd.read_parquet(data / "queries.parquet").set_index("query_id")
    pairs = pd.read_parquet(data / "evaluations.parquet")
    q, c = [pairs.pivot(index="query_id", columns="model", values=k).loc[rows.index]
            for k in ("quality", "cost")]
    train = rows.split.eq("train")
    _, cheap, strong = select_fixed(q[train], c[train])
    assert (cheap, strong) == ("mistralai/mistral-7b-chat", "gpt-4-1106-preview")
    _, results, _ = evaluate(q[~train], c[~train], cheap, strong)
    np.testing.assert_allclose(results, [
        [0.30415696479934257, 4.552225722503767e-05],
        [0.7801944939049446, 0.0032974263799479524],
        [0.5185690627684875, 0.000833182607762324],
        [0.9136077249691823, 0.0002523155315710177],
    ], rtol=1e-12)
