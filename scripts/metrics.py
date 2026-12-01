"""metrics.json from the two answer files ONLY (README item 3). Every number can be recomputed
from answers_public.jsonl / answers_hidden.jsonl; nothing comes from logs or memory.

    python scripts/metrics.py --public out/answers_public.jsonl --hidden out/answers_hidden.jsonl \
        --gold ../../round2/01-resources/questions_public.jsonl --out out/metrics.json

Definitions:
  llm call        = a trace step with input_tokens/output_tokens
  TigerGraph query = a trace step with "tigergraph": true
  latency p50/p95 = nearest-rank percentiles of latency_ms
  total_run_time_s = sum of latency_ms / 1000 (questions are answered one after another)
  cost_usd_total  = input_tokens x $0.30/1M + output_tokens x $2.50/1M (gemini-3.5-flash-lite paid tier,
                    Google AI Studio pricing page, read 1 Dec 2026; thinking tokens are in output_tokens)
  accuracy_pct    = public only, scripts/score.py (deterministic, no LLM); hidden = null
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from score import METHOD, score_one  # noqa: E402

PRICE_IN, PRICE_OUT = 0.30, 2.50     # USD per 1M tokens


def pct(vals: list[int], p: float) -> int:
    v = sorted(vals)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)] if v else 0


def summarise(path: str, gold: dict | None) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    n = len(rows)
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    lat = [r["latency_ms"] for r in rows]
    llm = sum(1 for r in rows for s in r["trace"] if "input_tokens" in s)
    tg = sum(1 for r in rows for s in r["trace"] if s.get("tigergraph"))
    out = {
        "questions": n,
        "accuracy_pct": None,
        "accuracy_method": None,
        "not_in_corpus_answers": sum(1 for r in rows if r["status"] == "not_in_corpus"),
        "partial_answers": sum(1 for r in rows if r["status"] == "partial"),
        "input_tokens_total": tin,
        "output_tokens_total": tout,
        "tokens_per_question_avg": round((tin + tout) / n, 1),
        "latency_ms_avg": round(sum(lat) / n),
        "latency_ms_p50": pct(lat, 50),
        "latency_ms_p95": pct(lat, 95),
        "llm_calls_per_question_avg": round(llm / n, 2),
        "tigergraph_queries_per_question_avg": round(tg / n, 2),
        "trace_steps_per_question_avg": round(sum(len(r["trace"]) for r in rows) / n, 2),
        "answers_with_tigergraph_step": sum(1 for r in rows if any(s.get("tigergraph") for s in r["trace"])),
        "total_run_time_s": round(sum(lat) / 1000, 1),
        "cost_usd_total": round(tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT, 4),
    }
    if gold is not None:
        out["accuracy_pct"] = round(100 * sum(score_one(gold[r["qid"]], r)[0] for r in rows) / n, 1)
        out["accuracy_method"] = METHOD
    else:
        del out["accuracy_method"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--hidden", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", default="out/metrics.json")
    a = ap.parse_args()
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open(a.gold, encoding="utf-8") if l.strip()}
    m = {"public": summarise(a.public, gold), "hidden": summarise(a.hidden, None),
         "settings": {"model": "gemini-3.5-flash-lite", "thinking_level": "low", "temperature": 0, "seed": 20261130,
                      "price_usd_per_1M_tokens": {"input": PRICE_IN, "output": PRICE_OUT},
                      "same_code_and_settings_for_both_runs": True}}
    pathlib.Path(a.out).write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(json.dumps(m, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
