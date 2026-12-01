"""Round 2 preflight: can this machine reach Gemini and the TigerGraph workspace?

    python scripts/preflight.py

Read-only. Prints no secrets. Checks, in order:
  1. .env has every key build.sh / run.sh need
  2. Gemini answers with the pinned model + thinking level, and reports tokens
  3. the TigerGraph workspace answers (GSQL `SHOW GRAPH *` via the database secret)
  4. a REST token can be obtained for TG_GRAPH (expected to fail until build.sh creates the graph)
"""
from __future__ import annotations

import os
import pathlib
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.config import ensure_loaded, redact, tg_host  # noqa: E402

ok_all = True


def check(name, fn):
    global ok_all
    t0 = time.time()
    try:
        msg = fn()
        print(f"[ OK ] {name} ({time.time()-t0:.1f}s) {msg or ''}")
    except Exception as e:  # noqa: BLE001
        ok_all = False
        print(f"[FAIL] {name} ({time.time()-t0:.1f}s) {type(e).__name__}: {str(e)[:400]}")
        if os.environ.get("PREFLIGHT_DEBUG"):
            traceback.print_exc()


def env_keys():
    need = ["GEMINI_API_KEY", "GEMINI_MODEL", "TG_HOST", "TG_GRAPH", "TG_SECRET"]
    missing = [k for k in need if not os.environ.get(k)]
    if missing:
        raise RuntimeError(f"missing in .env: {missing}")
    return (f"model={os.environ['GEMINI_MODEL']} thinking_level={os.environ.get('GEMINI_THINKING_LEVEL') or '(default)'} "
            f"graph={os.environ['TG_GRAPH']} host={tg_host()[:12]}…{tg_host()[-14:]} secret={redact(os.environ['TG_SECRET'])}")


def gemini():
    from src.llm.client import build_client
    r = build_client("gemini").complete("Reply with exactly: OK", max_output_tokens=200)
    u = (r.raw or {}).get("usageMetadata", {})
    return (f"reply={r.text.strip()[:20]!r} in={r.input_tokens} out={r.output_tokens} "
            f"(thoughts={u.get('thoughtsTokenCount', 0)}) model_version={(r.raw or {}).get('modelVersion')}")


def tg_conn():
    from src.graph.tigergraph import connect
    import pyTigerGraph as tg
    os.environ.setdefault("TG_GRAPH", "GraphRAG_R2")
    # connect() also fetches a token for TG_GRAPH, which does not exist yet,
    # so build the bare connection here.
    return tg.TigerGraphConnection(host=tg_host(), graphname=os.environ["TG_GRAPH"],
                                   gsqlSecret=os.environ["TG_SECRET"],
                                   restppPort=os.environ.get("TG_RESTPP_PORT", "14240"),
                                   gsPort=os.environ.get("TG_GS_PORT", "14240")), tg.__version__


def tg_gsql():
    conn, ver = tg_conn()
    out = conn.gsql("SHOW GRAPH *")
    first = " | ".join(str(out).strip().splitlines()[:6])
    return f"pyTigerGraph={ver} SHOW GRAPH * -> {first[:300]}"


def tg_token():
    conn, _ = tg_conn()
    conn.getToken(os.environ["TG_SECRET"])
    return f"token obtained for graph {os.environ['TG_GRAPH']}"


if __name__ == "__main__":
    ensure_loaded()
    check("1 .env keys", env_keys)
    check("2 Gemini call", gemini)
    check("3 TigerGraph GSQL reachable", tg_gsql)
    check("4 TigerGraph REST token for TG_GRAPH (fails until build.sh creates the graph)", tg_token)
    print("\nRESULT:", "all checks passed" if ok_all else "see FAIL lines above (check 4 failing is expected before the first build)")
