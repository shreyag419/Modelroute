"""Frozen MiniLM via the publisher's ONNX exports."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort
import tokenizers

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIGESTS = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model_quint8_avx2.onnx": "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}
LIMIT = 256
DIM = 384


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def asset(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(name).name
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", temp)
        if sha(temp) != DIGESTS[name]:
            raise ValueError(f"Invalid download {name}")
        temp.replace(path)
    if sha(path) != DIGESTS[name]:
        raise ValueError(f"Corrupt model file {path}")
    return path


def encode(texts, folder, weights, device, batch_size):
    tokenizer = tokenizers.Tokenizer.from_file(str(asset(folder, "tokenizer.json")))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    provider = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider"}[device]
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"{provider} unavailable")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(asset(folder, weights)), options, providers=[provider])
    if session.get_providers()[0] != provider:
        raise RuntimeError("Requested execution provider did not initialize")
    # Measure complete lengths, then keep CLS, the first 254 pieces and SEP.
    sequences = []
    for start in range(0, len(texts), 512):
        sequences.extend(e.ids for e in tokenizer.encode_batch(texts[start:start + 512]))
    lengths = np.array(list(map(len, sequences)))
    order = np.argsort(lengths, kind="stable")
    vectors = np.empty((len(texts), DIM), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        ids = np.zeros((len(rows), min(int(lengths[rows[-1]]), LIMIT)), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, j in enumerate(rows):
            seq = sequences[j]
            if len(seq) > LIMIT:
                seq = seq[:LIMIT - 1] + seq[-1:]
            ids[i, :len(seq)] = seq
            mask[i, :len(seq)] = 1
        hidden = session.run(None, {"input_ids": ids, "attention_mask": mask,
                                    "token_type_ids": np.zeros_like(ids)})[0]
        hidden *= mask[..., None].astype(np.float32)
        pooled = hidden.sum(axis=1) / mask.sum(axis=1, keepdims=True, dtype=np.float32)
        vectors[rows] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        if start % (batch_size * 32) == 0:
            print(f"Encoded {start + len(rows)}/{len(order)}", flush=True)
    return vectors, lengths


def cached_embeddings(rows, folder, device="cpu", batch_size=32):
    if device not in {"cpu", "cuda"} or batch_size < 1:
        raise ValueError("Invalid device or batch size")
    texts = rows.text.tolist()
    if not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("Missing or empty text")
    weights = "onnx/model_quint8_avx2.onnx" if device == "cpu" else "onnx/model.onnx"
    config = dict(model=MODEL, revision=REV, weights=weights, limit=LIMIT, dimension=DIM,
                  device=device, batch_size=batch_size, runtime=ort.__version__,
                  tokenizers=tokenizers.__version__, pooling="masked-mean-l2-v1",
                  inputs=hashlib.sha256(rows[["query_id", "text"]].to_json(
                      orient="values").encode()).hexdigest())
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "embeddings.npy"
    counts = folder / "lengths.npy"
    manifest = folder / "embedding.json"
    if manifest.exists() and path.exists() and counts.exists():
        try:
            meta = json.loads(manifest.read_text())
            if (meta["config"] == config and meta["sha256"] == sha(path)
                    and meta["length_sha256"] == sha(counts)):
                matrix, lengths = np.load(path), np.load(counts)
                if matrix.shape == (len(rows), DIM) and lengths.shape == (len(rows),):
                    print("Cache hit", folder)
                    return matrix, lengths, meta
        except (ValueError, KeyError, TypeError):
            pass
    start = perf_counter()
    matrix, lengths = encode(texts, folder.parent.parent / "minilm", weights, device, batch_size)
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
        raise ValueError("Invalid embeddings")
    np.save(path, matrix)
    np.save(counts, lengths)
    meta = dict(config=config, seconds=perf_counter() - start, bytes=path.stat().st_size,
                sha256=sha(path), length_sha256=sha(counts))
    manifest.write_text(json.dumps(meta, indent=2))
    return matrix, lengths, meta
