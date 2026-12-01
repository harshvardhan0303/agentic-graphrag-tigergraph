"""TigerGraph connection for Round 2 (pyTigerGraph 2.0.5, Savanna).

Credentials come only from .env: TG_HOST, TG_GRAPH, TG_SECRET (a database secret
from `CREATE SECRET`). A REST token is fetched from the secret on every connect.
"""
from __future__ import annotations

import os

from ..config import ensure_loaded, tg_host

NEEDED = ("gsql", "getToken", "upsertVertices", "upsertEdges", "getVertexCount",
          "getEdgeCount", "runInstalledQuery")


def connect(with_token: bool = True):
    import pyTigerGraph as tg
    ensure_loaded()
    for k in ("TG_HOST", "TG_GRAPH", "TG_SECRET"):
        if not os.environ.get(k):
            raise SystemExit(f"{k} is not set in .env (see .env.example)")
    conn = tg.TigerGraphConnection(host=tg_host(), graphname=os.environ["TG_GRAPH"],
                                   gsqlSecret=os.environ["TG_SECRET"],
                                   restppPort=os.environ.get("TG_RESTPP_PORT", "14240"),
                                   gsPort=os.environ.get("TG_GS_PORT", "14240"))
    missing = [m for m in NEEDED if not callable(getattr(conn, m, None))]
    if missing:
        raise SystemExit(f"pyTigerGraph {tg.__version__} lacks {missing}; pin pyTigerGraph==2.0.5")
    if with_token:
        wake(conn)
    return conn


def wake(conn, tries: int = 30, wait_s: int = 20):
    """Get a REST token, waiting while a suspended Savanna workspace auto-resumes.
    While it wakes, tgcloud answers with its HTML console page ('Cannot parse json: <!DOCTYPE html>')."""
    import time
    for i in range(1, tries + 1):
        try:
            conn.getToken(os.environ["TG_SECRET"])
            if i > 1:
                print(f"[tigergraph] workspace is up (after {i - 1} retries)", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            waking = "DOCTYPE" in msg or "Cannot parse json" in msg or "503" in msg or "502" in msg or "timed out" in msg.lower()
            if not waking or i == tries:
                raise
            print(f"[tigergraph] workspace not ready (suspended / resuming) - retry {i}/{tries} in {wait_s}s", flush=True)
            time.sleep(wait_s)


def run_query(conn, name: str, params: dict):
    """Run an installed query. ALWAYS GET (usePost=False): pyTigerGraph 2.0.5 defaults to
    usePost=None and then sends POST, which garbles any parameter containing '%' (every LIKE
    filter came back empty). Measured with scripts/transport_probe.py on 30 Nov 2026."""
    return conn.runInstalledQuery(name, params=safe_params(params), usePost=False)


NO_MATCH = "__none__"


def safe_params(params: dict) -> dict:
    """GET cannot carry an empty SET: pyTigerGraph omits it and TigerGraph reports
    'Parameter ... is NULL'. An empty list becomes [NO_MATCH], an id no vertex has.
    An empty LIKE filter matches nothing, so callers send '%' for 'no filter'."""
    return {k: ([NO_MATCH] if isinstance(v, (list, tuple, set)) and not v else
                (sorted(v) if isinstance(v, set) else v)) for k, v in params.items()}
