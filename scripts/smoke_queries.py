"""Call every installed Round 2 query once with generic inputs and report rows + time.

    python scripts/smoke_queries.py

A diagnostic for the build, NOT part of run.sh. Inputs are generic (a sport, a year,
wildcards) and chained from earlier results; nothing here comes from any question.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.v2.tg import connect, run_query  # noqa: E402

conn = connect()
failed = 0


def run(name, params):
    global failed
    t0 = time.time()
    try:
        out = run_query(conn, name, params)
        rows = sum(len(v) if isinstance(v, (list, dict)) else 1 for blk in out for v in blk.values())
        print(f"[ OK ] {name:18} rows={rows:5} {1000*(time.time()-t0):7.0f} ms  {json.dumps(out)[:160]}")
        return out
    except Exception as e:  # noqa: BLE001
        failed += 1
        print(f"[FAIL] {name:18} {type(e).__name__}: {str(e)[:300]}")
        return []


def first(out, key):
    for blk in out:
        if key in blk and blk[key]:
            return blk[key]
    return []


# transport check: the same LIKE query sent in the URL (GET) and in the body (POST)
for how in (False, True):
    try:
        o = conn.runInstalledQuery("q_find_events", params={"sport_key": "athletics", "year": 2024, "season": "Summer",
                                   "name_like": "% men s %", "max_rows": 1}, usePost=how)
        print(f"transport {'POST' if how else 'GET '}: matched={o[0].get('matched')}")
    except Exception as e:  # noqa: BLE001
        print(f"transport {'POST' if how else 'GET '}: {type(e).__name__}: {str(e)[:200]}")

ev = first(run("q_find_events", {"sport_key": "athletics", "year": 2024, "season": "Summer", "name_like": "%", "max_rows": 5}), "events")
eid = (ev[0].get("v_id") or ev[0]["attributes"].get("R.id")) if ev else ""
det = first(run("q_event_details", {"ids": [eid]}), "events")
run("q_medal_table", {"sport_key": "athletics", "year": 2024, "season": "Summer", "medal": "gold"})
ekey = (ev[0]["attributes"].get("R.event_key") if ev else "") or ""
run("q_event_series", {"sport_key": "athletics", "series_key": (ev[0]["attributes"].get("R.series_key") if ev else "") or "", "season": "Summer"})
ath = first(run("q_find_athletes", {"name_like": "% a%", "max_rows": 3}), "athletes")
aid = ath[0].get("v_id") if ath else ""
run("q_athlete_record", {"ids": [aid]})
run("q_repeat_winners", {"sport_key": "athletics", "medal": "gold", "min_times": 2})
run("q_adjacent_games", {"year": 2016, "season": "Summer"})
run("q_find_people", {"name_like": "% a%", "max_rows": 3})
run("q_films", {"person_like": "%", "role": "any", "title_like": "%", "year_from": 1990, "year_to": 1991})
run("q_offices", {"person_like": "%", "office_like": "% governor %"})
run("q_sources", {"event_ids": [], "athlete_ids": [], "text_like": "% the %"})
run("q_search_text", {"patterns": ["% olympic %", "% final %"], "doc_id": "", "k": 3})
run("q_infobox_fields", {"title_like": "%", "fname_like": "director", "value_like": "%", "max_rows": 3})
run("q_read_document", {"doc_id": eid})
print("\nRESULT:", "all 15 queries ran" if failed == 0 else f"{failed} queries failed")
