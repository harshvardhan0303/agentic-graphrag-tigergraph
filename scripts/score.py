"""Deterministic scorer: our answers vs a reference file (public questions or held-out dev set).
No LLM is involved. Diagnostics only: run.sh never imports this.

    python scripts/score.py --gold <questions_with_answers.jsonl> --answers <answers.jsonl> [--show]

Method (also the text used for metrics.json 'accuracy_method'):
  * reference not_in_corpus -> 1 if we said not_in_corpus, else 0
  * reference answered/partial -> 0 if we said not_in_corpus; otherwise fact recall:
      the reference answer is split into atomic facts (every name, number, year in it); each fact
      counts if it appears in our answer after normalisation (case, accents, punctuation, bracketed notes).
      Long free-text reference answers (why-questions) are scored by the share of their content words
      (>3 letters) found in our answer + explanation.
  * reported separately: status agreement, citation precision/recall vs the reference doc ids.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.ingest.normalize import norm  # noqa: E402

METHOD = ("Automatic, deterministic fact-level scoring (scripts/score.py, no LLM): not_in_corpus questions score 1 "
          "only if we answered not_in_corpus; other questions score the share of atomic facts of the published answer "
          "(names, numbers, years) found in our answer after normalisation; long free-text answers score the share of "
          "their content words found in our answer and explanation. accuracy_pct = mean score x 100.")


def clean(s) -> str:
    return norm(re.sub(r"\([^)]*\)", " ", str(s)))


def atoms(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, dict):
        return [a for v in x.values() for a in atoms(v)]
    if isinstance(x, list):
        return [a for v in x for a in atoms(v)]
    if isinstance(x, bool):
        return []
    c = clean(x)
    return [c] if c else []


def score_one(g: dict, a: dict) -> tuple[float, str]:
    if g["status"] == "not_in_corpus":
        return (1.0, "ok") if a.get("status") == "not_in_corpus" else (0.0, "should be not_in_corpus")
    if a.get("status") == "not_in_corpus":
        return 0.0, "said not_in_corpus"
    # bracketed notes are dropped from the REFERENCE facts only ("Mike Huckabee (1993)" -> "mike huckabee");
    # our answer keeps everything, so "Backdraft (1991)" still contains the year 1991
    ours = " " + norm(json.dumps(a.get("answer"), ensure_ascii=False)) + " "
    gold = g["answer"]
    if isinstance(gold, str) and len(gold.split()) > 8:          # free-text why-answer
        words = {w for w in clean(gold).split() if len(w) > 3}
        ours_all = ours + " " + norm(a.get("explanation", "")) + " "
        hit = sum(1 for w in words if f" {w} " in ours_all)
        return (hit / len(words) if words else 0.0), f"content words {hit}/{len(words)}"
    facts = atoms(gold)
    if not facts:
        return 0.0, "no reference facts"
    hit = [f for f in facts if f" {f} " in ours]
    missing = [f for f in facts if f" {f} " not in ours]
    return len(hit) / len(facts), ("ok" if not missing else f"missing {missing[:6]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open(a.gold, encoding="utf-8") if l.strip()}
    ans = [json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()]
    tot = st = cp_n = cp_d = cr_n = cr_d = 0.0
    by_cap: dict[str, list[float]] = {}
    for x in ans:
        g = gold[x["qid"]]
        s, why = score_one(g, x)
        tot += s
        st += x.get("status") == g["status"]
        cites, gd = set(x.get("citations") or []), set(g.get("gold_doc_ids") or [])
        if cites:
            cp_n += len(cites & gd); cp_d += len(cites)
        if gd:
            cr_n += len(cites & gd); cr_d += len(gd)
        by_cap.setdefault(g.get("capability", "public"), []).append(s)
        if a.show or s < 1:
            print(f"{x['qid']:12} score={s:4.2f} status={x.get('status')}/{g['status']:13} {why}")
    n = len(ans)
    print(f"\n{n} answers | accuracy {100*tot/n:.1f}% | status agreement {100*st/n:.0f}% | "
          f"citation precision {100*cp_n/max(cp_d,1):.0f}% recall {100*cr_n/max(cr_d,1):.0f}%")
    if len(by_cap) > 1:
        print("by capability:", {k: f"{100*sum(v)/len(v):.0f}% (n={len(v)})" for k, v in sorted(by_cap.items())})
    return 0


if __name__ == "__main__":
    sys.exit(main())
