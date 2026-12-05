"""Run a comparison pipeline over a questions file (same answer format as run.sh).

    python -m src.baselines.run --pipeline rag      --questions <questions.jsonl> --out out/baselines/answers_public_rag.jsonl
    python -m src.baselines.run --pipeline graphrag --questions <questions.jsonl> --out out/baselines/answers_public_graphrag.jsonl

RAG      : embed question -> top-K chunks from the FAISS index -> ONE answer call.
GraphRAG : same top-K chunks -> fixed TigerGraph expansion of the retrieved documents, chosen only by
           the document KIND, never by the question (event docs -> event_details + linked source records +
           the event's series across Games; officeholder/person docs -> offices; film docs -> films)
           -> ONE answer call. No planning, no second retrieval.
Same LLM, settings and answer prompt as the agent (src/v2/prompts.ANSWER_SYSTEM). Reads only qid + question.
Token counts are the LLM (generation) tokens, as for the agent; the one query embedding per question
(~20 tokens, gemini-embedding-001) is shown as its own trace step.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from datetime import datetime, timezone

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from ..config import ensure_loaded
from ..llm.client import build_client
from ..v2 import prompts
from ..v2.agent import STATUSES, _json
from .embed import EMBED_MODEL, embed

IDX = pathlib.Path("data/baselines")
TOP_K = 8
EVIDENCE_CHARS = 16000          # same evidence budget as the agent


class Retriever:
    def __init__(self):
        if faiss is not None and (IDX / "chunks.faiss").exists():
            self.index = faiss.read_index(str(IDX / "chunks.faiss"))
            self.kind = f"faiss {faiss.__version__} IndexFlatIP"
        else:                                          # same exact cosine search without FAISS
            self.index, self.vecs = None, np.load(IDX / "chunks_vectors.npy")
            self.kind = f"numpy {np.__version__} exact"

        self.meta = [json.loads(l) for l in open(IDX / "chunks_meta.jsonl", encoding="utf-8")]

    def search(self, question: str, k: int = TOP_K):
        q = embed([question], "RETRIEVAL_QUERY")
        if self.index is not None:
            scores, ids = self.index.search(q, k)
        else:
            sims = self.vecs @ q[0]
            top = np.argsort(-sims, kind="stable")[:k]
            scores, ids = sims[top][None, :], top[None, :]
        return [dict(self.meta[i], score=float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]


def answer_step(llm, question: str, evidence: str):
    prompt = f"QUESTION: {question}\n\nRESULTS:\n{evidence}\n\nWrite the final answer."
    s = time.perf_counter()
    resp = llm.complete(prompt, system=prompts.ANSWER_SYSTEM, json_mode=True, max_output_tokens=4096)
    return resp, {"tool": "llm_answer", "tigergraph": False, "input_tokens": resp.input_tokens,
                  "output_tokens": resp.output_tokens, "ms": round((time.perf_counter() - s) * 1000)}


def run_one(pipeline: str, qid: str, question: str, llm, retr: Retriever, tb_factory) -> dict:
    t0 = time.perf_counter()
    trace: list[dict] = []
    add = lambda st: trace.append(dict(st, step=len(trace) + 1))   # noqa: E731

    s = time.perf_counter()
    hits = retr.search(question)
    add({"tool": "vector_search", "tigergraph": False, "query": f"{retr.kind} top-{TOP_K} ({EMBED_MODEL})",
         "params": {"k": TOP_K}, "rows": len(hits), "ms": round((time.perf_counter() - s) * 1000),
         "docs": [h["doc_id"] for h in hits]})
    seen = list(dict.fromkeys(h["doc_id"] for h in hits))
    parts = [f"[doc {h['doc_id']}] {h['title']} (similarity {h['score']:.3f})\n{h['text']}" for h in hits]

    if pipeline == "graphrag":
        tb = tb_factory()
        kinds = {}
        for h in hits:
            kinds.setdefault(h["doc_id"], (h["kind"], h["title"]))
        events = [d for d, (k, _) in kinds.items() if k == "olympic event"]
        plan = []
        if events:
            plan.append(("event_details", {"event_ids": events[:12]}))
            plan.append(("sources", {"event_ids": events[:12]}))
            plan.append(("event_series", {"event_id": events[0]}))
        for d, (k, title) in kinds.items():
            if k in ("officeholder", "person"):
                plan.append(("offices", {"person": title}))
            elif k == "film":
                plan.append(("films", {"title_words": title.split(" (")[0]}))
        graph_parts = []
        for name, args in plan[:8]:
            before = len(tb.all_calls)
            try:
                r = tb.run(name, args)
                summary, docs = r.summary, r.docs
            except Exception as e:  # noqa: BLE001
                summary, docs = f"error: {type(e).__name__}", []
            for c in tb.all_calls[before:]:          # every TigerGraph call, including retried/failed ones
                if not c:
                    continue
                add({"tool": name, "tigergraph": True, "query": c["query"], "params": c["params"], "rows": c["rows"],
                     "ms": round(c["latency_ms"]), "ts": c["ts"], "call_id": c["call_id"]})
            graph_parts.append(f"#graph {name}({json.dumps(args, ensure_ascii=False)})\n{summary[:6000]}")
            for d in docs:
                if d not in seen:
                    seen.append(d)
        parts = graph_parts + parts          # structured graph facts first, then the retrieved text

    evidence = "\n\n".join(parts)
    if len(evidence) > EVIDENCE_CHARS:
        evidence = evidence[:EVIDENCE_CHARS] + "\n...(trimmed)"
    resp, st = answer_step(llm, question, evidence)
    add(st)
    d = _json(resp)
    if "status" not in d:
        resp, st = answer_step(llm, question, evidence + "\n\nReturn ONLY the JSON object.")
        add(dict(st, note="previous answer reply was not valid JSON; asked again"))
        d = _json(resp)
    status = d.get("status") if d.get("status") in STATUSES else ("answered" if d.get("answer") not in (None, "") else "not_in_corpus")
    cited = [c for c in (d.get("citations") or []) if isinstance(c, str) and c in seen]
    res = {"status": status, "answer": None if status == "not_in_corpus" else d.get("answer"),
           "explanation": str(d.get("explanation", "")).strip(), "citations": list(dict.fromkeys(cited))}
    if status != "not_in_corpus" and not res["citations"]:
        res["citations"] = seen[:10]
    tin = sum(x.get("input_tokens", 0) for x in trace)
    tout = sum(x.get("output_tokens", 0) for x in trace)
    return {"qid": qid, **res, "input_tokens": tin, "output_tokens": tout,
            "latency_ms": round((time.perf_counter() - t0) * 1000), "trace": trace, "pipeline": pipeline}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["rag", "graphrag"], required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ensure_loaded()
    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    qs = [{"qid": q["qid"], "question": q["question"]} for q in qs]          # nothing else is read
    if a.limit:
        qs = qs[: a.limit]
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    llm = build_client("gemini", temperature=0.0)
    retr = Retriever()
    tb_factory = None
    if a.pipeline == "graphrag":
        from ..graph.querylog import LoggedConnection, QueryLog
        from ..v2.tg import connect
        from ..v2.tools import Toolbox
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + out.stem
        qlog = QueryLog(out.parent / f"tg_query_log_{out.stem}.jsonl", run_id=run_id)
        lconn = LoggedConnection(connect(), qlog)
        qlog.set_qid("__warmup__")
        lconn.installed("q_adjacent_games", {"year": 2000, "season": "Summer"})

        def tb_factory():
            return Toolbox(lconn)
    t_run = time.perf_counter()
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for n, q in enumerate(qs, 1):
            if a.pipeline == "graphrag":
                qlog.set_qid(q["qid"])
            try:
                line = run_one(a.pipeline, q["qid"], q["question"], llm, retr, tb_factory)
            except Exception as e:  # noqa: BLE001
                line = {"qid": q["qid"], "status": "not_in_corpus", "answer": None,
                        "explanation": f"system error, no answer produced: {type(e).__name__}: {str(e)[:200]}",
                        "citations": [], "input_tokens": 0, "output_tokens": 0, "latency_ms": 0, "trace": [],
                        "pipeline": a.pipeline}
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
            fh.flush()
            tg = sum(1 for s in line["trace"] if s.get("tigergraph"))
            print(f"[{n:3d}/{len(qs)}] {q['qid']} {line['status']:13s} {line['latency_ms']:6d} ms  "
                  f"tok={line['input_tokens']}+{line['output_tokens']}  tg={tg}", flush=True)
    print(f"wrote {out} ({len(qs)} answers), {time.perf_counter() - t_run:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
