"""Reproducibility check: compare a re-run with the submitted answers (diagnostic, not part of run.sh).

    python -m src.v2.run --questions questions_hidden.jsonl --out out/repro_check.jsonl --limit 5
    python scripts/compare_runs.py --submitted out/answers_hidden.jsonl --rerun out/repro_check.jsonl

For each re-run question: are status, answer, citations identical? Are the TigerGraph queries
(name + parameters + rows returned) identical? Do the trace steps and tokens match?
"""
from __future__ import annotations

import argparse
import json


def tg(a):
    return [(s["query"], json.dumps(s["params"], sort_keys=True), s["rows"]) for s in a["trace"] if s.get("tigergraph")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--submitted", required=True)
    ap.add_argument("--rerun", required=True)
    a = ap.parse_args()
    sub = {json.loads(l)["qid"]: json.loads(l) for l in open(a.submitted, encoding="utf-8") if l.strip()}
    rer = [json.loads(l) for l in open(a.rerun, encoding="utf-8") if l.strip()]
    same_ans = same_tg = 0
    for r in rer:
        s = sub[r["qid"]]
        ans = r["status"] == s["status"] and r["answer"] == s["answer"] and r["citations"] == s["citations"]
        q1, q2 = tg(s), tg(r)
        tgs = q1 == q2
        common = sum(1 for x, y in zip(q1, q2) if x == y)
        same_ans += ans
        same_tg += tgs
        print(f"{r['qid']}: answer+status+citations {'IDENTICAL' if ans else 'DIFFERENT'} | TigerGraph queries "
              f"{'IDENTICAL' if tgs else f'{common} of {max(len(q1), len(q2))} identical'} | steps {len(s['trace'])}→{len(r['trace'])} | "
              f"tokens {s['input_tokens']}+{s['output_tokens']} → {r['input_tokens']}+{r['output_tokens']}")
        if not ans:
            print("   submitted:", json.dumps(s["answer"], ensure_ascii=False)[:200])
            print("   re-run   :", json.dumps(r["answer"], ensure_ascii=False)[:200])
    n = len(rer)
    print(f"\n{same_ans}/{n} answers identical (status, answer, citations); {same_tg}/{n} with identical TigerGraph query sequences.")


if __name__ == "__main__":
    main()
