import json
import numpy as np
import pandas as pd
import pytest
from modelroute.evaluation.integrity import verify, LOCK, MANIFEST
from modelroute.evaluation.statistics import holm, bootstrap, read
from modelroute.evaluation.development import R, A


def test_holm():
    np.testing.assert_allclose(holm([.03,.001,.03,.4]),[.09,.004,.09,.4])


def test_paired_bootstrap_groups():
    args = [np.repeat([1,2],2),np.array([1.,-1.,0.,0.]),0,500,123]
    assert bootstrap(*args)==(0.,0.,1.)
    assert bootstrap(*args)==bootstrap(*args)


@pytest.mark.skipif(not (A/"opened.txt").exists(),reason="requires local locked artifacts")
def test_integrity():
    from modelroute.evaluation.integrity import digest
    assert (A/"opened.txt").read_text()==digest(MANIFEST)
    verify()


@pytest.mark.skipif(not (R/"runs.csv").exists(),reason="requires completed evaluation")
def test_complete():
    cfg=json.loads(LOCK.read_text())
    d=pd.read_csv(R/"runs.csv")
    assert len(d)==240
    assert not d.duplicated(["policy","limit","workload","seed"]).any()
    assert set(d.policy)==set(cfg["policies"])
    np.testing.assert_allclose(d.quality*d.service,d.quality_per_request)
    np.testing.assert_allclose(d.reward_per_request,d.quality_per_request-.1*d.usd_per_1000)
    assert d.query("policy=='oracle'").regret.eq(0).all()
    assert d.query("policy in ['budget','fixed_paced','greedy','q90','risk_q90']").predicted_cap_failures.eq(0).all()


@pytest.mark.skipif(not (A/"opened.txt").exists(),reason="requires local trajectories")
@pytest.mark.parametrize("work",["stationary","abrupt"])
def test_matched_orders(work):
    for seed in json.loads(LOCK.read_text())["seeds"]:
        a=read(work,"standard",seed,"budget")
        b=read(work,"tight",seed,"fixed_paced")
        assert a.row.is_unique and a.row.equals(b.row)
        assert b.loc[b.arm<0,["cost","y","reward"]].eq(0).all().all()
        if work=="abrupt":
            assert a.category.eq("grade-school-math").sum()==900
            assert a.category.iloc[900:1800].eq("grade-school-math").all()
