"""Held-out generalisation test: NEW questions whose expected answers are COMPUTED from the
corpus by code (not written by a person or an AI), about entities that do NOT appear in any
public question. Used only to measure whether the system generalises; never used by run.sh.

    python scripts/make_dev_questions.py --corpus <corpus.jsonl> --public <questions_public.jsonl> --out eval/dev_questions.jsonl

Deterministic (fixed seed): the same corpus always gives the same questions.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.ingest.normalize import norm  # noqa: E402
from src.v2.parse import build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--out", default="eval/dev_questions.jsonl")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    T, _ = build(a.corpus)
    pub_text = " " + " ".join(norm(json.loads(l)["question"]) for l in open(a.public, encoding="utf-8")) + " "
    def unseen(*names):            # held out: no entity name that occurs in any public question
        return all(f" {norm(n)} " not in pub_text for n in names if n)

    ev = {e["id"]: e for e in T["v_Event"]}
    ath = {x["id"]: x["name"] for x in T["v_Athlete"]}
    medals = collections.defaultdict(list)
    for m in T["e_MEDAL"]:
        medals[m["from"]].append(m)
    nat = collections.defaultdict(list)
    for m in T["e_NATION_MEDAL"]:
        nat[m["to"]].append(m)
    out = []

    def add(q, status, answer, docs, cap):
        out.append({"qid": f"dev-{len(out)+1:03d}", "question": q, "status": status, "answer": answer,
                    "gold_doc_ids": sorted(set(docs)), "capability": cap})

    # 1. medal table leader (single leader only)
    combos = sorted({(e["sport"], e["year"], e["season"]) for e in ev.values() if not e["synthetic"]})
    rnd.shuffle(combos)
    n = 0
    for sp, yr, se in combos:
        evs = [e for e in ev.values() if e["sport"] == sp and e["year"] == yr and e["season"] == se]
        c = collections.Counter(m["from"] for e in evs for m in nat[e["id"]] if m["medal"] == "gold")
        if len(evs) < 6 or len(c) < 3 or not unseen(sp):
            continue
        (top, k), (_, k2) = c.most_common(2)
        if k == k2:
            continue
        add(f"In {sp.lower()} at the {yr} {se} Olympics, which nation collected the most gold medals according to the corpus, and how many?",
            "answered", {"noc": top, "golds": k}, [e["id"] for e in evs if any(m["from"] == top and m["medal"] == "gold" for m in nat[e["id"]])], "medal_table")
        n += 1
        if n == 3:
            break
    # 2. participation trend of one event series
    series = collections.defaultdict(list)
    for e in ev.values():
        if e["nations"] > 0 and not e["synthetic"]:
            series[(e["sport"], e["series_key"])].append(e)
    keys = sorted(k for k, v in series.items() if len(v) >= 4 and len({x["nations"] for x in v}) == len(v))
    rnd.shuffle(keys)
    n = 0
    for sp, sk in keys:
        v = sorted(series[(sp, sk)], key=lambda x: x["year"])
        name = v[-1]["event_name"]
        if not unseen(name):
            continue
        mx, mn = max(v, key=lambda x: x["nations"]), min(v, key=lambda x: x["nations"])
        add(f"Track how many countries took part in the Olympic {sp.lower()} event '{name}' in each edition the corpus covers. Which edition had the most and which the fewest?",
            "answered", {"rows": [{"year": x["year"], "nations": x["nations"]} for x in v], "most": mx["year"], "fewest": mn["year"]},
            [x["id"] for x in v], "event_series")
        n += 1
        if n == 3:
            break
    # 3. athlete career (3-6 medals, not in public questions)
    cands = sorted(k for k, v in medals.items() if 3 <= len(v) <= 6 and all(m["team_size"] == 1 for m in v) and unseen(ath[k]))
    rnd.shuffle(cands)
    for k in cands[:3]:
        v = sorted(medals[k], key=lambda m: (ev[m["to"]]["year"], ev[m["to"]]["event_name"]))
        add(f"Which Olympic medals are recorded in the corpus for {ath[k]}? Give the year, event and medal for each.", "answered",
            [{"year": ev[m["to"]]["year"], "event": ev[m["to"]]["event_name"], "medal": m["medal"]} for m in v], [m["to"] for m in v], "athlete_record")
    # 4. not in corpus: a 2024 event that has no LA 2028 article
    la = {(e["sport"], e["series_key"]) for e in ev.values() if e["year"] == 2028}
    miss = sorted({(e["sport"], e["event_name"]) for e in ev.values() if e["year"] == 2024 and (e["sport"], e["series_key"]) not in la and unseen(e["event_name"])})
    rnd.shuffle(miss)
    for sp, nm in miss[:3]:
        add(f"Who took the gold medal in the {sp.lower()} event '{nm}' at the 2028 Summer Olympics in Los Angeles?", "not_in_corpus", None, [], "not_in_corpus")
    # 5. films by director after a year (2-6 films)
    fl = {f["id"]: f for f in T["v_Film"]}
    pname = {p["id"]: p["name"] for p in T["v_Person"]}
    by_dir = collections.defaultdict(list)
    for d in T["e_DIRECTED"]:
        by_dir[d["from"]].append(fl[d["to"]])
    dirs = sorted(k for k, v in by_dir.items() if len(v) >= 3 and unseen(pname[k]))
    rnd.shuffle(dirs)
    for k in dirs[:2]:
        v = sorted(by_dir[k], key=lambda f: (f["year"], f["title"]))
        cut = v[len(v) // 2]["year"]
        sel = [f for f in v if f["year"] > cut]
        if not sel:
            continue
        add(f"Which films directed by {pname[k]} that have their own article in the corpus were released after {cut}? Give title and year.",
            "answered", [{"film": f["title"], "year": f["year"]} for f in sel], [f["id"] for f in sel], "films")
    # 6. office succession (tenure with both neighbours named)
    ten = [t for t in T["v_Tenure"] if t["office"] and t["predecessor_raw"] and t["successor_raw"]]
    holder = {e["to"]: pname[e["from"]] for e in T["e_HELD_OFFICE"]}
    ten = sorted([t for t in ten if unseen(holder.get(t["id"], ""))], key=lambda t: t["id"])
    rnd.shuffle(ten)
    for t in ten[:3]:
        add(f"According to the corpus, who held the office of {t['office']} immediately before {holder[t['id']]}, and who came next after them?",
            "answered", {"before": t["predecessor_raw"], "after": t["successor_raw"]}, [t["doc_id"]], "offices")
    # 7. one-field lookup: competitors in one event
    single = sorted(e["id"] for e in ev.values() if e["competitors"] > 0 and unseen(e["event_name"]) and e["year"] >= 2000)
    rnd.shuffle(single)
    for i in single[:3]:
        e = ev[i]
        add(f"How many athletes competed in the {e['sport'].lower()} event '{e['event_name']}' at the {e['year']} {e['season']} Olympics?",
            "answered", e["competitors"], [i], "lookup")
    # 8. partial: winners in 3 years, one of them missing from the corpus
    keys = sorted(k for k, v in series.items() if len(v) >= 3)
    rnd.shuffle(keys)
    n = 0
    for sp, sk in keys:
        v = sorted(series[(sp, sk)], key=lambda x: x["year"])
        years = [x["year"] for x in v]
        allg = sorted({e["year"] for e in ev.values() if e["season"] == v[0]["season"] and e["year"] < 2028})
        absent = [y for y in allg if y not in years and min(years) < y < max(years)]
        gold = {x["year"]: [ath[m["from"]] for m in medals_by_event(x["id"], T) if m["medal"] == "gold"] for x in v}
        if not absent or not unseen(v[-1]["event_name"]) or any(len(g) != 1 for g in gold.values()):
            continue
        ask = sorted(years[:2] + [absent[0]])
        add(f"Who won the {sp.lower()} event '{v[-1]['event_name']}' at the {ask[0]}, {ask[1]} and {ask[2]} Olympics?", "partial",
            {"found": [{"year": y, "gold": gold[y][0]} for y in ask if y in gold], "not_in_corpus": [y for y in ask if y not in gold]},
            [x["id"] for x in v if x["year"] in ask], "partial")
        n += 1
        if n == 2:
            break
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        for q in out:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"wrote {len(out)} held-out questions -> {a.out}:", dict(collections.Counter(q["capability"] for q in out)))


_MBE = None


def medals_by_event(eid, T):
    global _MBE
    if _MBE is None:
        _MBE = collections.defaultdict(list)
        for m in T["e_MEDAL"]:
            _MBE[m["to"]].append(m)
    return _MBE[eid]


if __name__ == "__main__":
    main()
