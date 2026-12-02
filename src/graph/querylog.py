"""TigerGraph query log (Round 2 deliverable #6).

Every call the answering path makes to TigerGraph goes through LoggedConnection.
Each call appends one JSON line to the log file AND returns a trace record, so
the per-question trace and the query log share the same timestamps and ids.

Log line:
  {"ts": ISO-8601 UTC, "ts_ms": epoch ms, "run_id", "qid", "call_id",
   "kind": "installed_query"|"gsql"|"vector_search"|"rest",
   "query": name or GSQL text, "params": {...},
   "rows": n, "latency_ms": n, "ok": bool, "error": str|null}
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> tuple[str, int]:
    t = time.time()
    return (datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="milliseconds"),
            int(t * 1000))


def count_rows(result: Any) -> int:
    """Rows returned by a GSQL query: sum of list lengths in the PRINT blocks."""
    if isinstance(result, list):
        n = 0
        for block in result:
            if isinstance(block, dict):
                for v in block.values():
                    # rows = returned vertices / map entries / list items; scalar summaries
                    # such as a 'matched' total are not rows
                    n += len(v) if isinstance(v, (list, dict)) else 0
            else:
                n += 1
        return n
    return 1 if result else 0


class QueryLog:
    def __init__(self, path: str | Path, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self._ctx = threading.local()

    # the run loop sets the current question so every call is attributed
    def set_qid(self, qid: str | None) -> None:
        self._ctx.qid = qid

    @property
    def qid(self) -> str | None:
        return getattr(self._ctx, "qid", None)

    def write(self, rec: dict[str, Any]) -> None:
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


class LoggedConnection:
    """Thin wrapper over a pyTigerGraph connection. Only these methods are used
    by the answering path, so nothing can reach TigerGraph unlogged."""

    def __init__(self, conn, log: QueryLog) -> None:
        self.conn = conn
        self.log = log
        self.last_record: dict | None = None
        self.retried: list[dict] = []

    def _call(self, kind: str, query: str, params: dict[str, Any], fn):
        ts, ts_ms = _now()
        t0 = time.perf_counter()
        err, result = None, None
        try:
            result = fn()
            return result, self._record(kind, query, params, result, ts, ts_ms, t0, None)
        except Exception as e:  # noqa: BLE001 - logged, then re-raised
            err = f"{type(e).__name__}: {e}"
            self._record(kind, query, params, None, ts, ts_ms, t0, err)
            raise

    def _record(self, kind, query, params, result, ts, ts_ms, t0, err):
        rec = {
            "ts": ts, "ts_ms": ts_ms, "run_id": self.log.run_id, "qid": self.log.qid,
            "call_id": uuid.uuid4().hex[:10], "kind": kind, "query": query,
            "params": params, "rows": count_rows(result) if err is None else 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "ok": err is None, "error": err,
        }
        self.log.write(rec)
        self.last_record = rec
        return rec

    def installed(self, name: str, params: dict[str, Any] | None = None):
        """Run an installed GSQL query. Returns (result, log_record)."""
        from ..v2.tg import safe_params
        params = safe_params(params or {})
        # GET only (usePost=False): see src/v2/tg.run_query for why.
        import time as _t
        for attempt in range(3):
            try:
                return self._call("installed_query", name, params,
                                  lambda: self.conn.runInstalledQuery(name, params=params, usePost=False))
            except Exception as e:  # noqa: BLE001
                transient = any(k in f"{type(e).__name__} {e}" for k in
                                ("RemoteDisconnected", "ConnectionError", "Connection reset", "timed out", "502", "503", "504"))
                if not transient or attempt == 2:
                    raise
                self.retried.append(self.last_record)   # failed attempt: in the query log AND (via the toolbox) the trace
                _t.sleep(3 * (attempt + 1))

    def gsql(self, text: str):
        return self._call("gsql", text, {}, lambda: self.conn.gsql(text))
