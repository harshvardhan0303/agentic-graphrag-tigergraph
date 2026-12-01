"""Which parameter values survive pyTigerGraph's GET transport? (diagnostic, not part of run.sh)

    python scripts/transport_probe.py

Sends q_find_events / q_find_people / q_search_text with different parameter shapes and
prints the exact URL that went out plus what TigerGraph matched.
"""
from __future__ import annotations

import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.v2.tg import connect, run_query  # noqa: E402

urls: list[str] = []


class Grab(logging.Handler):
    def emit(self, rec):
        msg = rec.getMessage()
        if "/query/" in msg:
            urls.append(msg)


for name in ("urllib3.connectionpool", "httpx", "httpcore", "pyTigerGraph"):
    lg = logging.getLogger(name)
    lg.setLevel(logging.DEBUG)
    lg.addHandler(Grab())

conn = connect()
base = {"sport_key": "athletics", "year": 2024, "season": "Summer", "max_rows": 1}
for like in ["%", "%%", "%men%", "% men%", "% men s %", "%women%", ""]:
    urls.clear()
    try:
        o = conn.runInstalledQuery("q_find_events", params={**base, "name_like": like}, usePost=False)
        got = o[0].get("matched")
    except Exception as e:  # noqa: BLE001
        got = f"{type(e).__name__}: {str(e)[:120]}"
    print(f"name_like={like!r:14} matched={got!s:6} url={urls[-1][-120:] if urls else '(not logged)'}")

for p in (["%olympic%"], ["% olympic %"]):
    for doc in ("", "Q303623"):
        urls.clear()
        try:
            o = conn.runInstalledQuery("q_search_text", params={"patterns": p, "doc_id": doc, "k": 2}, usePost=False)
            got = len(o[0].get("chunks", []))
        except Exception as e:  # noqa: BLE001
            got = f"{type(e).__name__}: {str(e)[:120]}"
        print(f"search patterns={p} doc_id={doc!r:10} chunks={got!s:4} url={urls[-1][-140:] if urls else '(not logged)'}")

import pyTigerGraph, inspect  # noqa: E402,E401
print("\npyTigerGraph", pyTigerGraph.__version__)
print("runInstalledQuery", inspect.signature(conn.runInstalledQuery))
