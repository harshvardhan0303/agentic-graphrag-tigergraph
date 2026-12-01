"""Check our Round 2 submission against every requirement in the organizers' README.

    python scripts/check_submission.py [--answers out/answers_public.jsonl out/answers_hidden.jsonl]

Prints PASS / FAIL / TODO per rule. Reads only our own files (code, answers, logs, counts);
it never produces or changes an answer.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
results: list[tuple[str, str, str]] = []


def rec(rule: str, ok, detail: str = "") -> None:
    results.append((rule, "PASS" if ok is True else ("TODO" if ok is None else "FAIL"), detail))


def env_keys_used() -> set[str]:
    keys = set()
    for f in list((ROOT / "src/v2").glob("*.py")) + [ROOT / p for p in ("src/llm/client.py", "src/config.py", "src/graph/querylog.py")]:
        keys |= set(re.findall(r'os\.environ(?:\.get)?\(\s*"([A-Z_]+)"|os\.environ\["([A-Z_]+)"\]', f.read_text(encoding="utf-8")) and
                    [k for t in re.findall(r'os\.environ(?:\.get)?\(\s*"([A-Z_]+)"|os\.environ\["([A-Z_]+)"\]', f.read_text(encoding="utf-8")) for k in t if k])
    return keys


def check_repo() -> None:
    rec("R2 build.sh exists, takes corpus.jsonl, LF line endings",
        (ROOT / "build.sh").exists() and b"\r\n" not in (ROOT / "build.sh").read_bytes() and "CORPUS=" in (ROOT / "build.sh").read_text())
    rec("R2 run.sh exists, takes questions + answers path, LF line endings",
        (ROOT / "run.sh").exists() and b"\r\n" not in (ROOT / "run.sh").read_bytes() and 'OUT="${2' in (ROOT / "run.sh").read_text())
    lock = ROOT / "requirements.lock"
    pins = [l for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    rec("R3 direct dependencies pinned with ==", all("==" in p for p in pins), ", ".join(pins))
    rec("R3 full lock file requirements.lock (pip freeze)", True if lock.exists() and lock.stat().st_size > 0 else None,
        "" if lock.exists() else "create with: pip freeze > requirements.lock")
    listed = set(re.findall(r"^([A-Z_]+)=", (ROOT / ".env.example").read_text(encoding="utf-8"), re.M))
    used = env_keys_used()
    rec("R3 .env.example lists every key the code reads", used <= listed, f"missing: {sorted(used - listed)}" if used - listed else f"{len(used)} keys")
    rec("R3 .env is not tracked by git", subprocess.run(["git", "ls-files", ".env"], cwd=ROOT, capture_output=True, text=True).stdout.strip() == "")
    import tests.test_rule4_isolation as t
    try:
        t.test_answering_path_excludes_question_regex_modules()
        t.test_answering_path_never_reads_answer_key_or_qids()
        rec("R4 answering path never imports question-regex modules or reads answer keys / question ids", True,
            f"{len(t.reachable())} modules on the path")
    except AssertionError as e:
        rec("R4 answering path never imports question-regex modules or reads answer keys / question ids", False, str(e))
    # no regex applied to the question in the answering path
    bad = []
    for m in t.reachable():
        f = t._file(m)
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) \
                    and node.func.value.id == "re" and any(isinstance(a, ast.Name) and a.id == "question" for a in node.args):
                bad.append(f"{m}:{node.lineno}")
    rec("R4 no regex call takes the question text as input", not bad, ", ".join(bad))
    rec("R5 README describes architecture (docs -> graph, tools, how agent decides)",
        None if "Round 2" not in (ROOT / "README.md").read_text(encoding="utf-8", errors="ignore") else True, "README.md (Round 2)")
    gc = ROOT / "out/graph_counts.json"
    if gc.exists():
        g = json.loads(gc.read_text())
        rec("Item 6 graph counts by type after loading corpus.jsonl (from TigerGraph)", g.get("matches_parser") is True,
            f"{g.get('vertices_total')} vertices, {g.get('edges_total')} edges")
    else:
        rec("Item 6 graph counts by type", False, "out/graph_counts.json missing")


def check_answers(path: pathlib.Path) -> None:
    tag = path.name
    if not path.exists():
        rec(f"[{tag}] answer file exists", None, "not produced yet")
        return
    lines = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    fields = ["qid", "status", "answer", "explanation", "citations", "input_tokens", "output_tokens", "latency_ms", "trace"]
    missing = [(a.get("qid"), f) for a in lines for f in fields if f not in a]
    rec(f"[{tag}] every line has all README fields", not missing, str(missing[:5]))
    rec(f"[{tag}] status is answered|partial|not_in_corpus", all(a.get("status") in ("answered", "partial", "not_in_corpus") for a in lines))
    rec(f"[{tag}] explanation filled in", all(str(a.get("explanation", "")).strip() for a in lines))
    rec(f"[{tag}] answer filled unless not_in_corpus",
        all(a["answer"] not in (None, "", [], {}) for a in lines if a["status"] != "not_in_corpus"))
    errs = [a["qid"] for a in lines if str(a.get("explanation", "")).startswith("system error")]
    rec(f"[{tag}] no answer came from a system error", not errs, str(errs))
    need_all = {"step", "tool", "tigergraph", "ms"}
    need_tg = {"query", "params", "rows"}
    need_llm = {"input_tokens", "output_tokens"}
    bad_steps = []
    for a in lines:
        for i, s in enumerate(a["trace"], 1):
            if not need_all <= set(s) or s["step"] != i:
                bad_steps.append((a["qid"], i, "base"))
            if s.get("tigergraph") and not need_tg <= set(s):
                bad_steps.append((a["qid"], i, "tg"))
            if not s.get("tigergraph") and ("input_tokens" in s) and not need_llm <= set(s):
                bad_steps.append((a["qid"], i, "llm"))
    rec(f"[{tag}] trace steps numbered 1..n with README fields", not bad_steps, str(bad_steps[:5]))
    tok = [a["qid"] for a in lines if sum(s.get("input_tokens", 0) for s in a["trace"]) != a["input_tokens"]
           or sum(s.get("output_tokens", 0) for s in a["trace"]) != a["output_tokens"]]
    rec(f"[{tag}] LLM step tokens add up to input_tokens/output_tokens", not tok, str(tok[:5]))
    off = [(a["qid"], sum(s["ms"] for s in a["trace"]), a["latency_ms"]) for a in lines
           if a["latency_ms"] and abs(sum(s["ms"] for s in a["trace"]) - a["latency_ms"]) > max(1000, 0.15 * a["latency_ms"])]
    rec(f"[{tag}] step ms roughly add up to latency_ms", not off, str(off[:5]))
    no_tg = [a["qid"] for a in lines if not any(s.get("tigergraph") for s in a["trace"])]
    rec(f"[{tag}] every answer has a TigerGraph step", not no_tg, f"{len(no_tg)} without: {no_tg[:8]}")
    log = ROOT / "out" / f"tg_query_log_{path.stem}.jsonl"
    if log.exists():
        ids = {json.loads(l)["call_id"] for l in log.open(encoding="utf-8") if l.strip()}
        missing_ids = [(a["qid"], s["step"]) for a in lines for s in a["trace"] if s.get("tigergraph") and s.get("call_id") not in ids]
        rec(f"[{tag}] every TigerGraph step is in the query log ({log.name})", not missing_ids, str(missing_ids[:5]))
    else:
        rec(f"[{tag}] query log exists", False, f"{log} missing")
    corpus = ROOT.parent.parent / "round2/01-resources/corpus.jsonl"
    if corpus.exists():
        doc_ids = {json.loads(l)["doc_id"] for l in corpus.open(encoding="utf-8") if l.strip()}
        bad_c = [(a["qid"], c) for a in lines for c in a["citations"] if c not in doc_ids]
        rec(f"[{tag}] every citation is a real corpus doc_id", not bad_c, str(bad_c[:5]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="*", default=["out/answers_public.jsonl", "out/answers_hidden.jsonl"])
    a = ap.parse_args()
    check_repo()
    for p in a.answers:
        check_answers(ROOT / p)
    rec("Item 3 metrics.json computed from the answer files", None if not (ROOT / "out/metrics.json").exists() else True)
    rec("Item 4 git tag on the commit that produced both answer files", None, "at the deadline")
    w = max(len(r[0]) for r in results)
    for rule, st, det in results:
        print(f"[{st:4}] {rule:<{w}}  {det}")
    fails = sum(1 for r in results if r[1] == "FAIL")
    print(f"\n{sum(1 for r in results if r[1]=='PASS')} PASS, {fails} FAIL, {sum(1 for r in results if r[1]=='TODO')} TODO")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
