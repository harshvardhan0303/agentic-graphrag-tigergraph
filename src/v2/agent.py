"""Round 2 agent: plan -> one TigerGraph tool -> observe -> ... -> answer.

The trace is written step by step while the question is being answered (README: "written by
your code as it runs, not reconstructed afterwards"). Step fields follow the README:
step, tool, tigergraph, query, params, rows (TigerGraph steps), input_tokens, output_tokens
(LLM steps), ms (every step). TigerGraph steps also carry ts + call_id, identical to the
query-log line, so trace and log can be joined.
"""
from __future__ import annotations

import json
import time

from . import prompts
from .tools import Toolbox

STATUSES = ("answered", "partial", "not_in_corpus")


def fallback_words(question: str) -> list[str]:
    """Generic retrieval fallback: the question's longest words as search terms (plain split,
    no patterns). Used only when the model refuses to call any tool."""
    words = [w.strip("?.,;:!'\"()") for w in question.split()]
    words = sorted({w for w in words if len(w) > 3}, key=lambda w: (-len(w), w))
    return words[:4] or [question[:40]]


def _json(resp) -> dict:
    try:
        out = resp.json()
        return out if isinstance(out, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


class Agent:
    def __init__(self, llm, lconn, max_tool_steps: int = 8, evidence_chars: int = 16000):
        self.llm = llm
        self.lconn = lconn
        self.max_tool_steps = max_tool_steps
        self.evidence_chars = evidence_chars

    # ------------------------------------------------------------------
    def answer(self, qid: str, question: str) -> dict:
        t0 = time.perf_counter()
        tb = Toolbox(self.lconn)                 # fresh state per question: no cross-question memory
        trace: list[dict] = []
        evidence: list[dict] = []
        seen_docs: list[str] = []
        done_calls: set[str] = set()
        tin = tout = 0

        def add(step: dict) -> None:
            step["step"] = len(trace) + 1
            trace.append(step)

        def llm_step(tool: str, prompt: str, system: str, max_out: int):
            nonlocal tin, tout
            s = time.perf_counter()
            resp = self.llm.complete(prompt, system=system, json_mode=True, max_output_tokens=max_out)
            tin += resp.input_tokens
            tout += resp.output_tokens
            st = {"tool": tool, "tigergraph": False, "input_tokens": resp.input_tokens,
                  "output_tokens": resp.output_tokens, "ms": round((time.perf_counter() - s) * 1000)}
            return resp, st

        catalog = tb.catalog()
        forced = 0
        broadened = False
        for i in range(self.max_tool_steps + 4):
            prompt = (f"QUESTION: {question}\n\nTOOLS:\n{catalog}\n\nRESULTS SO FAR:\n"
                      f"{self._render(evidence)}\n\nChoose the next action.")
            resp, st = llm_step("plan" if i == 0 else "decide", prompt, prompts.DECIDE_SYSTEM, 4096)
            d = _json(resp)
            if "action" not in d:
                # Unparseable / cut-off reply. Never treat it as "answer": record it and ask once more.
                st["note"] = "reply was not valid JSON; asked again"
                add(st)
                resp, st = llm_step("decide", prompt + "\n\nReturn ONLY the JSON object.", prompts.DECIDE_SYSTEM, 4096)
                d = _json(resp)
            action, args = str(d.get("action", "answer")), d.get("args") or {}
            st.update({"decision": action, "args": args if action != "answer" else {}, "reason": str(d.get("reason", ""))[:300]})
            add(st)
            if action == "answer" and not tb.all_calls:
                # Nothing has been looked up yet: the system may not conclude anything (not even
                # not_in_corpus) without querying TigerGraph. Ask twice; then search it ourselves.
                forced += 1
                if forced <= 2:
                    evidence.append({"tool": "(system)", "args": {}, "summary": "No tool has been called yet. You must "
                                     "search the graph with at least one tool before answering."})
                    continue
                action = "search_text"
                args = {"words": fallback_words(question)}
                trace[-1]["note"] = "model would not call a tool; system ran a keyword search"
            if action == "answer" and not broadened and not seen_docs and tb.all_calls and i < self.max_tool_steps:
                # Nothing found yet: before concluding not_in_corpus, look once from a different angle
                # (absence in one index is not absence in the corpus). Never fires once evidence exists,
                # so easy questions pay nothing extra.
                broadened = True
                tried = sorted({e["tool"] for e in evidence if e["tool"] != "(system)"})
                evidence.append({"tool": "(system)", "args": {}, "summary": f"Nothing has been found yet (tried: {', '.join(tried)}). "
                                 "Before concluding that the corpus does not contain it, try one DIFFERENT tool or different "
                                 "words once (e.g. search_text with the key names, infobox_fields, sources, find_athletes)."})
                continue
            if action == "answer" or i == self.max_tool_steps:
                break
            sig = action + json.dumps(args, sort_keys=True, ensure_ascii=False)
            if sig in done_calls:
                evidence.append({"tool": action, "args": args, "summary": "(already called with these arguments; result is above)"})
                continue
            done_calls.add(sig)
            s = time.perf_counter()
            n_before = len(tb.all_calls)
            try:
                res = tb.run(action, args)
                summary, docs = res.summary, res.docs
            except Exception as e:  # noqa: BLE001 - a failed tool must not kill the question
                summary, docs = f"tool error: {type(e).__name__}: {str(e)[:300]}", []
            calls = [c for c in tb.all_calls[n_before:] if c]
            for c in calls:
                add({"tool": action, "tigergraph": True, "query": c["query"], "params": c["params"],
                     "rows": c["rows"], "ms": round(c["latency_ms"]), "ts": c["ts"], "call_id": c["call_id"]})
            if not calls:
                add({"tool": action, "tigergraph": False, "ms": round((time.perf_counter() - s) * 1000),
                     "note": "no TigerGraph call (invalid arguments or error)"})
            for doc in docs:
                if doc not in seen_docs:
                    seen_docs.append(doc)
            evidence.append({"tool": action, "args": args, "summary": summary})

        # ---------------- answer ----------------
        if not seen_docs:
            # Nothing in the corpus was found. Asking the model now could only produce an answer
            # from memory, which the brief forbids; so the system says so without an LLM call.
            result = {"status": "not_in_corpus", "answer": None,
                      "explanation": "No document in the graph matched the entities or facts the question asks about "
                                     "after the searches listed in the trace.", "citations": []}
        else:
            prompt = f"QUESTION: {question}\n\nRESULTS:\n{self._render(evidence)}\n\nWrite the final answer."
            resp, st = llm_step("llm_answer", prompt, prompts.ANSWER_SYSTEM, 4096)
            add(st)
            d = _json(resp)
            if "status" not in d:
                resp, st = llm_step("llm_answer", prompt + "\n\nReturn ONLY the JSON object.", prompts.ANSWER_SYSTEM, 4096)
                st["note"] = "previous answer reply was not valid JSON; asked again"
                add(st)
                d = _json(resp)
            status = d.get("status") if d.get("status") in STATUSES else ("answered" if d.get("answer") not in (None, "") else "not_in_corpus")
            cited = [c for c in (d.get("citations") or []) if isinstance(c, str) and c in seen_docs]
            result = {"status": status, "answer": None if status == "not_in_corpus" else d.get("answer"),
                      "explanation": str(d.get("explanation", "")).strip(), "citations": list(dict.fromkeys(cited))}
            if status != "not_in_corpus" and not result["citations"]:
                result["citations"] = seen_docs[:10]   # model cited nothing it read: fall back to what the tools returned

        return {"qid": qid, **result, "input_tokens": tin, "output_tokens": tout,
                "latency_ms": round((time.perf_counter() - t0) * 1000), "trace": trace}

    # ------------------------------------------------------------------
    def _render(self, evidence: list[dict]) -> str:
        if not evidence:
            return "(nothing yet)"
        parts = [f"#{n} {e['tool']}({json.dumps(e['args'], ensure_ascii=False)})\n{e['summary'][:9000]}"
                 for n, e in enumerate(evidence, 1)]
        txt = "\n\n".join(parts)
        if len(txt) > self.evidence_chars:      # keep the newest results whole, trim the oldest
            txt = "...(older results trimmed)...\n" + txt[-self.evidence_chars:]
        return txt
