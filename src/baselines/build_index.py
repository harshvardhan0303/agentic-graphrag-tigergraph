"""Build the vector index for the RAG / GraphRAG comparison pipelines.

    python -m src.baselines.build_index --corpus ../../round2/01-resources/corpus.jsonl

Chunks = exactly the chunks build.sh loads into TigerGraph (src/v2/parse.py), embedded with
gemini-embedding-001 (768 dims) and stored in a FAISS exact inner-product index (cosine on unit
vectors). Resumable: finished batches are kept in data/baselines/parts/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

try:
    import faiss          # vector index (pip install faiss-cpu)
except ImportError:      # fallback: the same exact search with NumPy
    faiss = None

from ..config import ensure_loaded
from ..v2.parse import build
from .embed import DIM, EMBED_MODEL, embed

OUT = pathlib.Path("data/baselines")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args()
    ensure_loaded()
    t0 = time.time()
    tables, _ = build(a.corpus)
    docs = {d["id"]: d for d in tables["v_Document"]}
    chunks = sorted(tables["v_Chunk"], key=lambda c: c["id"])
    meta = [{"id": c["id"], "doc_id": c["doc_id"], "title": docs.get(c["doc_id"], {}).get("title", ""),
             "kind": docs.get(c["doc_id"], {}).get("kind", ""), "text": c["text"]} for c in chunks]
    print(f"{len(meta)} chunks from {len(docs)} documents ({time.time() - t0:.0f}s)")
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    n_batches = (len(meta) + a.batch - 1) // a.batch
    for b in range(n_batches):
        p = parts / f"{b:05d}.npy"
        if p.exists():
            continue
        np.save(p, embed([m["text"] for m in meta[b * a.batch:(b + 1) * a.batch]], "RETRIEVAL_DOCUMENT"))
        if b % 20 == 0 or b == n_batches - 1:
            print(f"  embedded batch {b + 1}/{n_batches} ({time.time() - t0:.0f}s)", flush=True)
    vecs = np.concatenate([np.load(parts / f"{b:05d}.npy") for b in range(n_batches)]).astype("float32")
    assert vecs.shape == (len(meta), DIM), vecs.shape
    np.save(OUT / "chunks_vectors.npy", vecs)
    if faiss is not None:
        index = faiss.IndexFlatIP(DIM)
        index.add(vecs)
        faiss.write_index(index, str(OUT / "chunks.faiss"))
    with open(OUT / "chunks_meta.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    info = {"chunks": len(meta), "documents": len(docs), "embedding_model": EMBED_MODEL, "dim": DIM,
            "index": ("FAISS IndexFlatIP" if faiss is not None else "NumPy exact search") + " (exact cosine on L2-normalised vectors)",
            "faiss_version": getattr(faiss, "__version__", None),
            "numpy_version": np.__version__, "build_seconds": round(time.time() - t0)}
    (OUT / "index_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    pathlib.Path("out").mkdir(exist_ok=True)
    pathlib.Path("out/vector_index_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("index OK:", json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
