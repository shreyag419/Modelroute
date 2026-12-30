"""Reuse Phase 2's first window. Encode only the non-overlapping remaining pieces."""
import json
from time import perf_counter

import numpy as np
import onnxruntime as ort
import tokenizers

from .embeddings import DIM, LIMIT, asset, sha
from ..models.data import ROOT, FEATURES, load

CACHE = ROOT / "artifacts/phase4"
WIDTH = LIMIT - 2


class Windows:
    def __init__(self, config):
        folder = ROOT / "data/minilm"
        self.tokenizer = tokenizers.Tokenizer.from_file(str(asset(folder, "tokenizer.json")))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(asset(folder, config["weights"])), opt,
                                            providers=["CPUExecutionProvider"])

    def pool(self, sequences):
        ids = np.zeros((len(sequences), max(map(len, sequences))), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, seq in enumerate(sequences):
            ids[i, :len(seq)] = seq
            mask[i, :len(seq)] = 1
        h = self.session.run(None, dict(input_ids=ids, attention_mask=mask,
                                        token_type_ids=np.zeros_like(ids)))[0]
        x = (h * mask[..., None].astype("f")).sum(1)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def encode_one(self, text, chunked):
        seq = self.tokenizer.encode(text).ids
        parts = list(windows(seq))
        if not chunked:
            parts = parts[:1]
        vectors = self.pool(parts)
        out = np.average(vectors, axis=0, weights=[len(p)-2 for p in parts])
        return (out / np.linalg.norm(out)).astype("f")


def windows(ids):
    for start in range(1, len(ids)-1, WIDTH):
        yield ids[:1] + ids[start:min(start + WIDTH, len(ids)-1)] + ids[-1:]


def extend(encoder, data):
    x = data["embeddings"].copy()
    lengths = data["lengths"]
    long = np.flatnonzero(lengths > LIMIT)
    x[long] *= WIDTH
    tails = []
    for i in long:
        ids = encoder.tokenizer.encode(data["rows"].text.iloc[i]).ids
        if len(ids) != lengths[i]:
            raise ValueError("Tokenizer changed")
        tails.extend((i, part) for part in list(windows(ids))[1:])
    tails.sort(key=lambda item: len(item[1]))
    for start in range(0, len(tails), 32):
        batch = tails[start:start+32]
        for (i, part), vec in zip(batch, encoder.pool([p for _, p in batch])):
            x[i] += (len(part)-2) * vec
    x[long] /= np.linalg.norm(x[long], axis=1, keepdims=True)
    return x


def chunk_features(data, split):
    if split not in ("train", "validation"):
        raise ValueError(split)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{split}_chunks.npy"
    info = path.with_suffix(".json")
    source = FEATURES / split / "embedding.json"
    tag = sha(source)
    if path.exists() and info.exists():
        meta = json.loads(info.read_text())
        if meta["source"] == tag and meta["sha"] == sha(path):
            return np.load(path)
    start = perf_counter()
    x = extend(Windows(json.loads(source.read_text())["config"]), data)
    if x.shape != (len(data["rows"]), DIM) or not np.isfinite(x).all():
        raise ValueError("Invalid chunk features")
    np.save(path, x)
    info.write_text(json.dumps(dict(source=tag, sha=sha(path), seconds=perf_counter()-start)))
    return x


if __name__ == "__main__":
    for name in ["train", "validation"]:
        print(name, chunk_features(load(name), name).shape, flush=True)

