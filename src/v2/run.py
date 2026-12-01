"""./run.sh questions.jsonl answers.jsonl  ->  python -m src.v2.run --questions ... --out ...

Answers each question in file order, sequentially (deterministic order of the query log), and
writes one README-format JSON line per question as soon as it is answered. Every TigerGraph
call goes to out/tg_query_log_<answers file stem>.jsonl with the same ts/call_id as the trace.
Reads ONLY the 'qid' and 'question' fields of the input; never any answer key.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import sys
import time
from datetime import datetime, timezone

from ..config import ensure_loaded
from ..graph.querylog import LoggedConnection, QueryLog
from ..llm.client import build_client
from .agent import Agent
from .tg import connect


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--query-log", default="")
    ap.add_argument("--limit", type=int, default=0, help="answer only the first N questions (smoke tests)")
    ap.add_argument("--retry-errors", action="store_true",
                    help="development only: keep the lines of an existing --out file and re-answer only those that "
                         "ended in a system error (e.g. API quota). Submitted files come from full runs.")
    a = ap.parse_args()
    ensure_loaded()

    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    qs = [{"qid": q["qid"], "question": q["question"]} for q in qs]       # nothing else is read
    if a.limit:
        qs = qs[: a.limit]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(a.query_log or f"out/tg_query_log_{out.stem}.jsonl")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + out.stem
    qlog = QueryLog(log_path, run_id=run_id)
    lconn = LoggedConnection(connect(), qlog)
    llm = build_client("gemini", temperature=0.0)
    agent = Agent(llm, lconn)

    # warm-up (not part of any question's latency): first query after a resume/install is slow
    qlog.set_qid("__warmup__")
    lconn.installed("q_adjacent_games", {"year": 2000, "season": "Summer"})

    meta = {"run_id": run_id, "questions_file": a.questions, "answers_file": str(out), "query_log": str(log_path),
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": os.environ.get("GEMINI_MODEL"), "thinking_level": os.environ.get("GEMINI_THINKING_LEVEL"),
            "seed": os.environ.get("GEMINI_SEED"), "temperature": 0.0, "max_tool_steps": agent.max_tool_steps,
            "tg_graph": os.environ.get("TG_GRAPH"), "python": platform.python_version()}
    keep: dict[str, dict] = {}
    if a.retry_errors and out.exists():
        for l in open(out, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                if not str(x.get("explanation", "")).startswith("system error"):
                    keep[x["qid"]] = x
        meta["retry_errors_kept"] = len(keep)
        print(f"--retry-errors: keeping {len(keep)} existing answers, re-answering {len(qs) - len(keep)}")
    t_run = time.perf_counter()
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for n, q in enumerate(qs, 1):
            if q["qid"] in keep:
                fh.write(json.dumps(keep[q["qid"]], ensure_ascii=False) + "\n")
                continue
            qlog.set_qid(q["qid"])
            try:
                line = agent.answer(q["qid"], q["question"])
            except Exception as e:  # noqa: BLE001 - one failure must not lose the rest of the run
                line = {"qid": q["qid"], "status": "not_in_corpus", "answer": None,
                        "explanation": f"system error, no answer produced: {type(e).__name__}: {str(e)[:200]}",
                        "citations": [], "input_tokens": 0, "output_tokens": 0, "latency_ms": 0, "trace": []}
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            fh.flush()
            tg = sum(1 for s in line["trace"] if s.get("tigergraph"))
            print(f"[{n:3}/{len(qs)}] {q['qid']} {line['status']:13} {line['latency_ms']:6} ms  "
                  f"tok={line['input_tokens']}+{line['output_tokens']}  tg={tg}  steps={len(line['trace'])}", flush=True)
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["total_run_time_s"] = round(time.perf_counter() - t_run, 1)
    pathlib.Path(f"out/run_meta_{out.stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out} ({len(qs)} answers), query log {log_path}, {meta['total_run_time_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
