"""Local demo app: Report | Run | Compare  (diagnostic tool, NOT part of build.sh / run.sh).

    source .venv/Scripts/activate          # Windows Git Bash  (Linux/macOS: source .venv/bin/activate)
    python scripts/demo_server.py          # opens http://127.0.0.1:8000

What it does
  * Report  - shows docs/round2/report.html (the published report) unchanged.
  * Run     - takes questions (upload a .jsonl or type them), runs the SAME command as run.sh (or one of the
              comparison pipelines: src.baselines.run --pipeline rag|graphrag)
              (python -m src.v2.run, same .env, same settings) and stores the result as a new version.
              Version 1 = the submitted run (out/answers_public.jsonl + out/answers_hidden.jsonl); the submitted
              RAG and GraphRAG runs on the public questions are there too (read-only).
  * Compare - any two versions, question by question (status, answer, citations, TigerGraph queries,
              accuracy, tokens, latency, cost).

Safety
  * Listens on 127.0.0.1 only: nothing is reachable from other machines; keys stay in .env on this laptop.
  * This program never imports the agent. It starts `python -m src.v2.run` exactly like run.sh, which reads
    only `qid` and `question` from the questions file. Answer keys, when a file contains them, are kept
    in a separate file and used only by scripts/score.py to score a finished run.
  * Every run writes to out/demo_runs/ (git-ignored), never to the submitted files.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score import score_one  # noqa: E402  (diagnostic scorer, no LLM)

RUNS = ROOT / "out" / "demo_runs"
INDEX = RUNS / "versions.json"
APP = ROOT / "demo" / "index.html"
V1 = {"id": "v1", "num": 1, "name": "Version 1 — submitted run (public + hidden)", "kind": "submitted",
      "answers": ["out/answers_public.jsonl", "out/answers_hidden.jsonl"],
      "qlogs": ["out/tg_query_log_answers_public.jsonl", "out/tg_query_log_answers_hidden.jsonl"],
      "pipeline": "agentic", "label": "V1"}
# the comparison pipelines' submitted runs on the 50 public questions (README: RAG vs GraphRAG vs Agentic GraphRAG)
BASELINES = [
    {"id": "rag1", "num": 1, "label": "RAG", "pipeline": "rag", "kind": "submitted",
     "name": "RAG baseline — public 50 (same LLM, FAISS vector search)",
     "answers": ["out/baselines/answers_public_rag.jsonl"], "qlogs": []},
    {"id": "graphrag1", "num": 1, "label": "GraphRAG", "pipeline": "graphrag", "kind": "submitted",
     "name": "GraphRAG baseline — public 50 (same LLM, vector search + fixed TigerGraph expansion)",
     "answers": ["out/baselines/answers_public_graphrag.jsonl"],
     "qlogs": ["out/baselines/tg_query_log_answers_public_graphrag.jsonl"]},
]
PIPELINES = {"agentic": ["-m", "src.v2.run"], "rag": ["-m", "src.baselines.run", "--pipeline", "rag"],
             "graphrag": ["-m", "src.baselines.run", "--pipeline", "graphrag"]}

LOCK = threading.Lock()
STATE: dict = {"proc": None, "id": None, "total": 0, "started": 0.0, "stopped": False}
QTEXT: dict[str, str] = {}      # qid -> question text (organizers' files + uploaded files)
GOLD: dict[str, dict] = {}      # qid -> {answer, status, gold_doc_ids} (public answer key + uploaded keys)


# ------------------------------------------------------------------ files
def read_jsonl(p: pathlib.Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass            # a line still being written by a running process
    return out


def write_jsonl(p: pathlib.Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_index() -> list[dict]:
    try:
        return json.loads(INDEX.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def save_index(vs: list[dict]) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = INDEX.with_suffix(".tmp")
    tmp.write_text(json.dumps(vs, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, INDEX)


def all_versions() -> list[dict]:
    return [V1] + [b for b in BASELINES if (ROOT / b["answers"][0]).exists()] + load_index()


def find(vid: str) -> dict | None:
    return next((v for v in all_versions() if v["id"] == vid), None)


def answers_of(v: dict) -> list[dict]:
    rows: list[dict] = []
    for a in v["answers"]:
        rows += read_jsonl(ROOT / a)
    return rows


def add_questions(rows: list[dict]) -> None:
    for r in rows:
        if "qid" in r and "question" in r:
            QTEXT[r["qid"]] = r["question"]
        if "qid" in r and "status" in r and "answer" in r and "trace" not in r:
            GOLD[r["qid"]] = {"answer": r["answer"], "status": r["status"], "gold_doc_ids": r.get("gold_doc_ids") or []}


# ------------------------------------------------------------------ per-version details
def details(v: dict) -> dict:
    rows = answers_of(v)
    # every TigerGraph step of every answer must be in the run's query log (same call_id)
    logged = set()
    for q in v.get("qlogs", []):
        logged |= {r.get("call_id") for r in read_jsonl(ROOT / q)}
    missing = [r["qid"] for r in rows
               if any(s.get("tigergraph") and s.get("call_id") not in logged for s in r.get("trace", []))]
    scores = {}
    for r in rows:
        g = GOLD.get(r["qid"])
        if g:
            s, why = score_one(g, r)
            cites, gd = set(r.get("citations") or []), set(g.get("gold_doc_ids") or [])
            scores[r["qid"]] = {"score": round(s, 4), "why": why, "status_ok": r.get("status") == g["status"],
                                "cite_hit": len(cites & gd), "cite_n": len(cites), "gold_n": len(gd),
                                "gold_answer": g["answer"], "gold_status": g["status"]}
    return {"id": v["id"], "name": v["name"], "pipeline": v.get("pipeline", "agentic"), "answers": rows,
            "questions": {r["qid"]: QTEXT[r["qid"]] for r in rows if r["qid"] in QTEXT},
            "scores": scores, "qlog_checked": bool(v.get("qlogs")), "qlog_missing": missing}


def summary(v: dict) -> dict:
    out = {k: v.get(k) for k in ("id", "num", "name", "kind", "created", "state", "total", "label", "pipeline")}
    rows = answers_of(v)
    out["n"] = len(rows)
    out["status"] = {}
    for r in rows:
        out["status"][r.get("status")] = out["status"].get(r.get("status"), 0) + 1
    if STATE["id"] == v["id"] and STATE["proc"] is not None:
        out["state"] = "running"
    return out


# ------------------------------------------------------------------ running
def watcher(vid: str, proc: subprocess.Popen, logf) -> None:
    rc = proc.wait()
    logf.close()
    with LOCK:
        vs = load_index()
        for v in vs:
            if v["id"] == vid:
                v["state"] = "stopped" if STATE["stopped"] else ("done" if rc == 0 else f"failed (exit {rc})")
                v["finished"] = datetime.now().isoformat(timespec="seconds")
                v["run_seconds"] = round(time.time() - STATE["started"], 1)
        save_index(vs)
        STATE.update(proc=None, id=None, stopped=False)


def start_run(name: str, questions: list[dict], pipeline: str = "agentic") -> dict:
    with LOCK:
        if STATE["proc"] is not None:
            return {"error": "a run is already in progress"}
        if pipeline not in PIPELINES:
            return {"error": f"unknown pipeline {pipeline!r}"}
        if pipeline != "agentic" and not (ROOT / "data" / "baselines" / "chunks_meta.jsonl").exists():
            return {"error": "the RAG/GraphRAG vector index is missing: run python -m src.baselines.build_index --corpus <corpus.jsonl> once"}
        qs = [q for q in questions if str(q.get("qid", "")).strip() and str(q.get("question", "")).strip()]
        if not qs:
            return {"error": "no questions with both qid and question"}
        if len({q["qid"] for q in qs}) != len(qs):
            return {"error": "duplicate qid in the questions"}
        vs = load_index()
        num = max([1] + [v["num"] for v in vs]) + 1
        vid = f"v{num}"
        d = RUNS / vid
        d.mkdir(parents=True, exist_ok=True)
        write_jsonl(d / "questions.jsonl", [{"qid": q["qid"], "question": q["question"]} for q in qs])
        gold = [q for q in qs if "answer" in q and "status" in q]
        if gold:                                    # kept apart; the run never sees this file
            write_jsonl(d / "answer_key.jsonl", gold)
        add_questions(qs)
        label = {"agentic": "", "rag": " (RAG)", "graphrag": " (GraphRAG)"}[pipeline]
        v = {"id": vid, "num": num, "name": (name.strip() or f"Version {num}") + label, "kind": "run", "pipeline": pipeline,
             "created": datetime.now().isoformat(timespec="seconds"), "state": "running", "total": len(qs),
             "answers": [f"out/demo_runs/{vid}/answers.jsonl"], "qlogs": [f"out/demo_runs/{vid}/tg_query_log.jsonl"],
             "command": "python " + " ".join(PIPELINES[pipeline]) + f" --questions out/demo_runs/{vid}/questions.jsonl "
                        f"--out out/demo_runs/{vid}/answers.jsonl"
                        + (f" --query-log out/demo_runs/{vid}/tg_query_log.jsonl" if pipeline == "agentic" else "")}
        if pipeline == "rag":
            v["qlogs"] = []                                    # plain RAG never queries TigerGraph
        elif pipeline == "graphrag":
            v["qlogs"] = [f"out/demo_runs/{vid}/tg_query_log_answers.jsonl"]   # src.baselines.run names it after --out
        vs.append(v)
        save_index(vs)
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONUNBUFFERED="1")   # as run.sh
        logf = open(d / "console.log", "w", encoding="utf-8")
        cmd = [sys.executable, *PIPELINES[pipeline], "--questions", str(d / "questions.jsonl"), "--out", str(d / "answers.jsonl")]
        if pipeline == "agentic":
            cmd += ["--query-log", str(d / "tg_query_log.jsonl")]
        proc = subprocess.Popen(cmd,
                                cwd=ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT)
        STATE.update(proc=proc, id=vid, total=len(qs), started=time.time(), stopped=False)
        threading.Thread(target=watcher, args=(vid, proc, logf), daemon=True).start()
        return {"id": vid}


def run_status() -> dict:
    vid = STATE["id"]
    if vid is None:
        return {"running": False}
    d = RUNS / vid
    done = len(read_jsonl(d / "answers.jsonl"))
    try:
        tail = (d / "console.log").read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
    except OSError:
        tail = []
    return {"running": True, "id": vid, "done": done, "total": STATE["total"],
            "elapsed_s": round(time.time() - STATE["started"]), "console": tail}


# ------------------------------------------------------------------ HTTP
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):          # quiet console
        pass

    def send(self, code: int, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            return self.send(200, APP.read_bytes(), "text/html; charset=utf-8")
        if path.startswith("/docs/"):                                  # the published report and its figures
            p = (ROOT / path.lstrip("/")).resolve()
            if (ROOT / "docs") in p.parents and p.is_file():
                ctype = {".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png"}.get(
                    p.suffix, "application/octet-stream")
                return self.send(200, p.read_bytes(), ctype)
            return self.send(404, {"error": "not found"})
        if path == "/api/versions":
            return self.send(200, {"versions": [summary(v) for v in all_versions()], "run": run_status()})
        if path == "/api/run-status":
            return self.send(200, run_status())
        m = re.fullmatch(r"/api/version/([a-z]+\d+)", path)
        if m:
            v = find(m.group(1))
            return self.send(200, details(v)) if v else self.send(404, {"error": "no such version"})
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            b = self.body()
        except json.JSONDecodeError:
            return self.send(400, {"error": "bad JSON"})
        if path == "/api/run":
            r = start_run(str(b.get("name", "")), b.get("questions") or [], str(b.get("pipeline") or "agentic"))
            return self.send(409 if "error" in r else 200, r)
        if path == "/api/stop":
            with LOCK:
                if STATE["proc"] is None:
                    return self.send(200, {"stopped": False})
                STATE["stopped"] = True
                STATE["proc"].terminate()
            return self.send(200, {"stopped": True})
        if path == "/api/import":                 # an answers file made earlier by run.sh
            rows = b.get("answers") or []
            if not rows or not all("qid" in r and "trace" in r for r in rows):
                return self.send(400, {"error": "not an answers file (each line needs qid and trace)"})
            add_questions(b.get("questions") or [])
            with LOCK:
                vs = load_index()
                num = max([1] + [v["num"] for v in vs]) + 1
                vid = f"v{num}"
                write_jsonl(RUNS / vid / "answers.jsonl", rows)
                if b.get("questions"):
                    write_jsonl(RUNS / vid / "questions.jsonl", [{"qid": q["qid"], "question": q["question"]}
                                                                for q in b["questions"] if "question" in q])
                vs.append({"id": vid, "num": num, "name": str(b.get("name") or f"Version {num}"), "kind": "imported",
                           "created": datetime.now().isoformat(timespec="seconds"), "state": "done",
                           "total": len(rows), "answers": [f"out/demo_runs/{vid}/answers.jsonl"], "qlogs": [],
                           "source_file": str(b.get("file") or "")})
                save_index(vs)
            return self.send(200, {"id": vid})
        if path == "/api/rename":
            with LOCK:
                vs = load_index()
                for v in vs:
                    if v["id"] == b.get("id"):
                        v["name"] = str(b.get("name") or v["name"])[:120]
                save_index(vs)
            return self.send(200, {"ok": True})
        if path in ("/api/delete", "/api/reset"):
            with LOCK:
                if STATE["proc"] is not None:
                    return self.send(409, {"error": "stop the running version first"})
                vs = load_index()
                gone = [v for v in vs if path == "/api/reset" or v["id"] == b.get("id")]
                for v in gone:
                    shutil.rmtree(RUNS / v["id"], ignore_errors=True)
                save_index([v for v in vs if v not in gone])
            return self.send(200, {"deleted": [v["id"] for v in gone]})
        return self.send(404, {"error": "not found"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--resources", default=str(ROOT.parent.parent / "round2" / "01-resources"),
                    help="folder with questions_public.jsonl / questions_hidden.jsonl (question text + public answer key)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not (ROOT / ".env").exists():
        print("note: no .env here - viewing works, running questions needs .env (see .env.example)")
    for name in ("questions_public.jsonl", "questions_hidden.jsonl"):
        add_questions(read_jsonl(pathlib.Path(a.resources) / name))
    for v in load_index():                       # keys and texts uploaded with earlier runs
        add_questions(read_jsonl(RUNS / v["id"] / "questions.jsonl") + read_jsonl(RUNS / v["id"] / "answer_key.jsonl"))
    vs = load_index()
    for v in vs:
        if v.get("state") == "running":          # the server was closed while it ran
            v["state"] = "interrupted"
    if vs:
        save_index(vs)
    print(f"questions known: {len(QTEXT)}, answer key entries: {len(GOLD)} (from {a.resources})")
    url = f"http://127.0.0.1:{a.port}/"
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"demo app on {url}  (Ctrl+C to stop; a running version is stopped too)")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if STATE["proc"] is not None:
            STATE["stopped"] = True
            STATE["proc"].terminate()
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
