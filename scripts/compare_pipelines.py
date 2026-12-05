"""Benchmark table: RAG vs GraphRAG vs Agentic GraphRAG on the 50 public questions (same LLM).

    python scripts/compare_pipelines.py --gold <questions_public.jsonl> \
        --rag out/baselines/answers_public_rag.jsonl --graphrag out/baselines/answers_public_graphrag.jsonl \
        --agentic out/answers_public.jsonl --out out/pipelines_public.json

Every number is computed from the answer files with the same definitions as scripts/metrics.py
(tokens = all LLM input+output tokens; latency = wall clock per question) and the same scorer
as metrics.json (scripts/score.py, deterministic, no LLM).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from score import METHOD, score_one  # noqa: E402

PRICE_IN, PRICE_OUT = 0.30, 2.50


def pct(v, p):
    v = sorted(v)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)] if v else 0


def summarise(path: str, gold: dict) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    n = len(rows)
    sc = [score_one(gold[r["qid"]], r)[0] for r in rows]
    st = sum(r["status"] == gold[r["qid"]]["status"] for r in rows)
    cp_n = cp_d = cr_n = cr_d = 0
    for r in rows:
        c, g = set(r.get("citations") or []), set(gold[r["qid"]].get("gold_doc_ids") or [])
        cp_n += len(c & g) if c else 0
        cp_d += len(c)
        cr_n += len(c & g) if g else 0
        cr_d += len(g)
    tin = sum(r["input_tokens"] for r in rows)
    tout = sum(r["output_tokens"] for r in rows)
    lat = [r["latency_ms"] for r in rows]
    gold_nic = [r for r in rows if gold[r["qid"]]["status"] == "not_in_corpus"]
    return {
        "questions": n,
        "accuracy_pct": round(100 * sum(sc) / n, 1),
        "status_agreement_pct": round(100 * st / n, 1),
        "not_in_corpus_correct": f"{sum(r['status'] == 'not_in_corpus' for r in gold_nic)}/{len(gold_nic)}",
        "citation_precision_pct": round(100 * cp_n / max(cp_d, 1), 1),
        "citation_recall_pct": round(100 * cr_n / max(cr_d, 1), 1),
        "tokens_per_question_avg": round((tin + tout) / n, 1),
        "input_tokens_total": tin, "output_tokens_total": tout,
        "latency_s_avg": round(sum(lat) / n / 1000, 2),
        "latency_s_p50": round(pct(lat, 50) / 1000, 2),
        "latency_s_p95": round(pct(lat, 95) / 1000, 2),
        "llm_calls_per_question_avg": round(sum(1 for r in rows for s in r["trace"] if "input_tokens" in s) / n, 2),
        "tigergraph_queries_per_question_avg": round(sum(1 for r in rows for s in r["trace"] if s.get("tigergraph")) / n, 2),
        "trace_steps_per_question_avg": round(sum(len(r["trace"]) for r in rows) / n, 2),
        "cost_usd_total": round(tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT, 4),
        "system_errors": sum(str(r.get("explanation", "")).startswith("system error") for r in rows),
        "answers_file": path,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--rag", required=True)
    ap.add_argument("--graphrag", required=True)
    ap.add_argument("--agentic", required=True)
    ap.add_argument("--out", default="out/pipelines_public.json")
    a = ap.parse_args()
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open(a.gold, encoding="utf-8") if l.strip()}
    res = {"rag": summarise(a.rag, gold), "graphrag": summarise(a.graphrag, gold), "agentic_graphrag": summarise(a.agentic, gold)}
    try:
        vec = json.loads(pathlib.Path("out/vector_index_info.json").read_text(encoding="utf-8"))
    except OSError:
        vec = None
    out = {"set": "public (50 questions)", "llm": "gemini-3.5-flash-lite, thinking level low, temperature 0, seed 20261130 (all three)",
           "vector_index": vec, "accuracy_method": METHOD, "pipelines": res}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    keys = [("accuracy_pct", "Accuracy %"), ("status_agreement_pct", "Status agreement %"), ("not_in_corpus_correct", "not_in_corpus correct"),
            ("citation_precision_pct", "Citation precision %"), ("citation_recall_pct", "Citation recall %"),
            ("tokens_per_question_avg", "Tokens / question"), ("latency_s_avg", "Latency avg (s)"), ("latency_s_p50", "Latency p50 (s)"),
            ("latency_s_p95", "Latency p95 (s)"), ("llm_calls_per_question_avg", "LLM calls / question"),
            ("tigergraph_queries_per_question_avg", "TigerGraph queries / question"), ("cost_usd_total", "Cost, 50 questions (USD)"),
            ("system_errors", "System errors")]
    print("| Metric | RAG | GraphRAG | Agentic GraphRAG |\n|---|---|---|---|")
    for k, label in keys:
        print(f"| {label} | " + " | ".join(str(res[p][k]) for p in ("rag", "graphrag", "agentic_graphrag")) + " |")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
