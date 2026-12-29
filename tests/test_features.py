import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from modelroute.features import embeddings as emb
from modelroute.features.audit import near_pairs
from modelroute.features.pipeline import DATA, OUT, inputs, targets
from modelroute.features.splits import keys, partition
from modelroute.features.text import extract, fit_tfidf, structural


def test_text():
    text = "Write Python code.\nWhat is 3 + 4?"
    row = structural(text)
    assert row["characters"] == len(text)
    assert row["sentences"] == 2 and row["words"] == 7
    assert row["code_terms"] == 2 and row["instruction_terms"] == 1
    assert row["numbers"] == 2 and row["math_symbols"] == 1
    assert row["question_marks"] == row["line_breaks"] == 1
    pd.testing.assert_frame_equal(extract([text]), extract([text]))
    assert structural("?!")["mean_word_length"] == 0
    with pytest.raises(ValueError):
        structural("   ")


def test_grouping_and_holdout():
    rows = pd.DataFrame({"text": ["A  3", "a 3", "a 4", "B", "C", "D", "test only"],
                         "split": ["train"] * 6 + ["test"], "query_id": range(7)})
    split = partition(rows)
    assert split.iloc[:3].nunique() == 1
    assert split.iloc[-1] == "test"
    pd.testing.assert_series_equal(split, partition(rows.assign(category="foo", cost=10)))
    rows.loc[6, "text"] = "A 3"
    with pytest.raises(ValueError, match="overlap"):
        partition(rows)


def test_near_duplicate():
    base = " ".join(f"word{i}" for i in range(40))
    assert list(near_pairs([base, base + " more"])) == [(0, 1)]


def test_vocabulary_is_frozen():
    vec = fit_tfidf(["train words"] * 3)
    before = vec.idf_.copy()
    assert vec.transform(["holdoutonly"] * 4).nnz == 0
    np.testing.assert_array_equal(vec.idf_, before)


def test_cache(monkeypatch, tmp_path):
    calls = []

    def fake(texts, *args):
        calls.append(texts)
        return np.eye(len(texts), emb.DIM, dtype=np.float32), np.ones(len(texts))

    monkeypatch.setattr(emb, "encode", fake)
    rows = pd.DataFrame({"query_id": ["a", "b"], "text": ["first", "second"]})
    emb.cached_embeddings(rows, tmp_path)
    emb.cached_embeddings(rows.assign(cost=4, quality=1, category="ignored"), tmp_path)
    assert len(calls) == 1
    emb.cached_embeddings(rows.iloc[::-1], tmp_path)
    rows.loc[0, "text"] = "changed"
    emb.cached_embeddings(rows.iloc[::-1], tmp_path)
    (tmp_path / "embeddings.npy").write_bytes(b"damaged")
    emb.cached_embeddings(rows.iloc[::-1], tmp_path)
    emb.cached_embeddings(rows.iloc[::-1], tmp_path, batch_size=16)
    assert len(calls) == 5
    with pytest.raises(ValueError):
        emb.cached_embeddings(rows.assign(text=" "), tmp_path)


@pytest.mark.skipif(not (DATA / "minilm/model_quint8_avx2.onnx").exists(), reason="needs local weights")
def test_real_encoder():
    texts = ["short", "word " * 500, "word " * 500 + "different"]
    args = (texts, DATA / "minilm", "onnx/model_quint8_avx2.onnx", "cpu", 2)
    x, lengths = emb.encode(*args)
    assert x.shape == (3, 384) and lengths.tolist() == [3, 502, 503]
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(emb.encode(*args)[0], x, atol=1e-6)
    # Identical retained prefixes produce identical inputs within a batch.
    y, _ = emb.encode(texts[1:], *args[1:])
    np.testing.assert_allclose(y[0], y[1], atol=1e-6)


def test_missing_pair_rejected():
    pairs = pd.DataFrame({"query_id": ["a"] * 11 + ["b"], "model": [*range(11), 0],
                          "quality": 1, "cost": 0.1})
    with pytest.raises(ValueError, match="Incomplete"):
        targets(pairs, ["a", "b"])


@pytest.mark.skipif(not (OUT / "splits.csv").exists(), reason="run Phase 2")
def test_exported_artifacts():
    rows, config = inputs()
    assert set(rows) == {"query_id", "split", "text"}
    frozen = pd.read_parquet(DATA / "processed/queries.parquet")
    pd.testing.assert_series_equal(rows.split.eq("test"), frozen.split.eq("test"))
    pd.testing.assert_frame_equal(pd.read_csv(OUT / "splits.csv"), rows[["query_id", "split"]])
    norm, masked = keys(rows.text)
    assert rows.groupby(norm).split.nunique().max() == 1
    assert not set(masked[rows.split == "train"]) & set(masked[rows.split == "validation"])
    pairs = pd.read_parquet(DATA / "processed/evaluations.parquet")
    vec = joblib.load(OUT / "tfidf.joblib")
    ref = fit_tfidf(rows.loc[rows.split == "train", "text"])
    assert vec.vocabulary_ == ref.vocabulary_
    np.testing.assert_array_equal(vec.idf_, ref.idf_)
    for name, part in rows.groupby("split"):
        folder = OUT / name
        ids = np.load(folder / "ids.npy")
        np.testing.assert_array_equal(ids, part.query_id)
        for key in ["quality", "cost"]:
            actual = pd.read_parquet(folder / f"{key}.parquet")
            expected = pairs.pivot(index="query_id", columns="model", values=key).loc[ids]
            pd.testing.assert_frame_equal(actual, expected, check_exact=True)
            assert actual.shape == (len(ids), 11)
        stats = pd.read_parquet(folder / "structural.parquet")
        np.testing.assert_array_equal(stats.index, ids)
        assert stats.shape == (len(ids), 15)
        mat = sparse.load_npz(folder / "tfidf.npz")
        assert mat.shape == (len(ids), len(vec.vocabulary_))
        assert (mat[:10] != vec.transform(part.text.iloc[:10])).nnz == 0
        x = np.load(folder / "embeddings.npy")
        assert x.shape == (len(ids), 384) and x.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        assert np.load(folder / "lengths.npy").shape == (len(ids),)
