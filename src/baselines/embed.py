"""Gemini embeddings over REST (same API key as the LLM; no SDK)."""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request

import numpy as np

EMBED_MODEL = "gemini-embedding-001"
DIM = 768
URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:batchEmbedContents"


def _post(body: dict, retries: int = 8) -> dict:
    data = json.dumps(body).encode("utf-8")
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(URL.format(m=EMBED_MODEL), data=data, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "x-goog-api-key": os.environ.get("GEMINI_API_KEY", "")})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After") if e.headers else None
                time.sleep(float(ra) if ra and ra.isdigit() else min(5 * 2 ** attempt, 60) + random.random())
                continue
            raise RuntimeError(f"embedding HTTP {e.code}: {e.read()[:300]!r}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            time.sleep(min(2 ** attempt, 30) + random.random())
    raise RuntimeError(f"embedding failed after {retries} attempts: {last}")


def embed(texts: list[str], task: str) -> np.ndarray:
    """task = RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY. Returns L2-normalised float32 vectors (n, DIM)."""
    body = {"requests": [{"model": f"models/{EMBED_MODEL}", "content": {"parts": [{"text": t[:6000]}]},
                          "taskType": task, "outputDimensionality": DIM} for t in texts]}
    out = _post(body)
    v = np.array([e["values"] for e in out["embeddings"]], dtype="float32")
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12     # reduced dimensions are not pre-normalised
    return v
