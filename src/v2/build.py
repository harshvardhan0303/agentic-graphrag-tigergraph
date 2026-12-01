"""./build.sh corpus.jsonl  ->  python -m src.v2.build --corpus corpus.jsonl

Stages (all run by default, in order):
  parse    corpus -> data/v2/*.jsonl (deterministic)
  schema   DROP GRAPH (if present) -> CREATE GRAPH -> schema change job (gsql/v2/schema.gsql)
  load     upsert every vertex and edge over REST, in batches
  queries  install gsql/v2/queries.gsql (if present)
  counts   vertex/edge counts reported BY TIGERGRAPH -> out/graph_counts.json,
           compared with the parser's counts; any mismatch fails the build
"""
from __future__ import annotations

import argparse
import re
import json
import os
import pathlib
import sys
import time

from .parse import build as parse_corpus

EDGE_ENDS = {
    "HAS_CHUNK": ("Document", "Chunk"), "HAS_FIELD": ("Document", "InfoField"), "IN_GAMES": ("Event", "Games"), "IN_SPORT": ("Event", "Sport"),
    "HELD_AT": ("Event", "Venue"), "MEDAL": ("Athlete", "Event"), "NATION_MEDAL": ("Nation", "Event"),
    "PLACED": ("Athlete", "Event"), "REPRESENTS": ("Athlete", "Nation"), "DIRECTED": ("Person", "Film"),
    "STARRED_IN": ("Person", "Film"), "HELD_OFFICE": ("Person", "Tenure"), "PRECEDED_BY": ("Tenure", "Person"),
    "SUCCEEDED_BY": ("Tenure", "Person"), "ABOUT_EVENT": ("Source", "Event"),
    "ABOUT_ATHLETE": ("Source", "Athlete"), "ABOUT_VENUE": ("Source", "Venue"),
}
ROOT = pathlib.Path(__file__).resolve().parents[2]


def say(msg: str) -> None:
    print(f"[build {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gsql_ok(conn, text: str, label: str) -> str:
    out = str(conn.gsql(text))
    # Real failures only: 'failed: 0' / 'succeeded: 15' in a summary line is success, and
    # WARN-* lines are warnings. Fail on error lines, semantic-check failures, or failed: N>0.
    bad = []
    for l in out.splitlines():
        low = l.lower().strip()
        if re.search(r"\bfailed:\s*[1-9]", low) or low.startswith(("error", "failed", "semantic check fail")) \
                or "exception" in low or "does not exist" in low or "syntax error" in low:
            bad.append(l)
    say(f"{label}: {' | '.join(out.strip().splitlines()[-3:])[:300]}")
    if bad:
        raise SystemExit(f"GSQL step '{label}' reported a problem:\n{out}")
    return out


def batches(rows: list, max_rows: int, max_bytes: int):
    cur, size = [], 0
    for r in rows:
        b = len(json.dumps(r, ensure_ascii=False))
        if cur and (len(cur) >= max_rows or size + b > max_bytes):
            yield cur
            cur, size = [], 0
        cur.append(r)
        size += b
    if cur:
        yield cur


def check_endpoints(tables: dict) -> None:
    for k, v in tables.items():
        if k.startswith("v_") and any(not str(r["id"]).strip() for r in v):
            raise SystemExit(f"{k[2:]} has a vertex with an empty id (parser bug)")
    ids = {k[2:]: {r["id"] for r in v} for k, v in tables.items() if k.startswith("v_")}
    for et, (s, t) in EDGE_ENDS.items():
        for r in tables.get(f"e_{et}", []):
            if r["from"] not in ids.get(s, ()) or r["to"] not in ids.get(t, ()):
                raise SystemExit(f"edge {et} {r['from']}->{r['to']} points at a vertex the parser did not create")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", default="data/v2")
    ap.add_argument("--counts", default="out/graph_counts.json")
    ap.add_argument("--stages", default="parse,schema,load,queries,counts")
    ap.add_argument("--count-wait", type=int, default=300, help="seconds to wait for counts to settle")
    a = ap.parse_args()
    stages = set(a.stages.split(","))
    t_all = time.time()

    # ---------------- parse ----------------
    say(f"parsing {a.corpus}")
    tables, stats = parse_corpus(a.corpus)
    check_endpoints(tables)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in sorted(tables.items()):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "parse_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")
    say(f"parsed {stats['documents']} docs -> {sum(stats['vertices'].values())} vertices, "
        f"{sum(stats['edges'].values())} edges; issues={stats['issues']}")
    if stages == {"parse"}:
        return 0

    from .tg import connect
    graph = os.environ.get("TG_GRAPH") or ""
    conn = connect(with_token=False)
    graph = os.environ["TG_GRAPH"]
    if not graph.replace("_", "").isalnum():
        raise SystemExit(f"TG_GRAPH must be letters/digits/underscore, got {graph!r}")

    # ---------------- schema ----------------
    if "schema" in stages:
        listing = str(conn.gsql("SHOW GRAPH *"))
        if f"Graph {graph}(" in listing or f"Graph {graph} (" in listing or f"- Graph {graph}" in listing:
            say(f"graph {graph} exists -> dropping it for a clean, reproducible rebuild")
            # CASCADE: the graph's installed queries depend on it and are reinstalled below
            gsql_ok(conn, f"DROP GRAPH {graph} CASCADE", "drop graph")
        gsql_ok(conn, f"CREATE GRAPH {graph}()", "create graph")
        schema = (ROOT / "gsql/v2/schema.gsql").read_text(encoding="utf-8").replace("$GRAPH", graph)
        gsql_ok(conn, schema, "schema change job")

    conn.getToken(os.environ["TG_SECRET"])

    # ---------------- load ----------------
    if "load" in stages:
        for k in sorted(t for t in tables if t.startswith("v_")):
            vt, rows, n, t0 = k[2:], tables[k], 0, time.time()
            for b in batches(rows, 2000, 1_500_000):
                payload = []
                for r in b:
                    attrs = {x: y for x, y in r.items() if x != "id"}
                    if vt == "Source" and not attrs.get("published_utc"):
                        attrs["published_utc"] = "1970-01-01 00:00:00"
                    payload.append((r["id"], attrs))
                n += conn.upsertVertices(vt, payload)
            say(f"vertices {vt:9} upserted {n:6} of {len(rows):6} ({time.time()-t0:.1f}s)")
            if n != len(rows):
                raise SystemExit(f"{vt}: TigerGraph accepted {n} of {len(rows)}")
        for et, (s, t) in EDGE_ENDS.items():
            rows, n, t0 = tables.get(f"e_{et}", []), 0, time.time()
            for b in batches(rows, 5000, 1_500_000):
                n += conn.upsertEdges(s, et, t, [(r["from"], r["to"], {x: y for x, y in r.items() if x not in ("from", "to")}) for r in b])
            say(f"edges    {et:13} upserted {n:6} of {len(rows):6} ({time.time()-t0:.1f}s)")
            if n != len(rows):
                raise SystemExit(f"{et}: TigerGraph accepted {n} of {len(rows)}")

    # ---------------- queries ----------------
    qf = ROOT / "gsql/v2/queries.gsql"
    if "queries" in stages and qf.exists():
        gsql_ok(conn, qf.read_text(encoding="utf-8").replace("$GRAPH", graph), "install queries")

    # ---------------- counts ----------------
    if "counts" in stages:
        # TigerGraph acknowledges upserts at once but applies them to its counts in the
        # background, so counts read right after loading lag. Poll until they settle.
        deadline, waited = time.time() + a.count_wait, 0
        while True:
            vc = conn.getVertexCount("*")
            ec = conn.getEdgeCount("*")
            vertices = {k: int(vc.get(k, 0)) for k in sorted(stats["vertices"])}
            edges = {k: int(ec.get(k, 0)) for k in sorted(stats["edges"])}
            mismatch = {k: (stats["vertices"][k], vertices[k]) for k in vertices if vertices[k] != stats["vertices"][k]}
            mismatch.update({k: (stats["edges"][k], edges[k]) for k in edges if edges[k] != stats["edges"][k]})
            if not mismatch or time.time() > deadline:
                break
            say(f"waiting for TigerGraph to apply the load ({len(mismatch)} types not settled yet, {waited}s)")
            time.sleep(10)
            waited += 10
        report = {"graph": graph, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "source": "TigerGraph getVertexCount('*') / getEdgeCount('*') after loading corpus.jsonl",
                  "vertices": vertices, "edges": edges,
                  "vertices_total": sum(vertices.values()), "edges_total": sum(edges.values()),
                  "reverse_edges_not_listed": "each edge type also has a rev_<TYPE> reverse edge with the same count",
                  "matches_parser": not mismatch, "mismatches_expected_vs_tigergraph": mismatch}
        p = pathlib.Path(a.counts)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        say(f"graph counts -> {p}: {report['vertices_total']} vertices, {report['edges_total']} edges; "
            f"matches parser: {not mismatch}")
        if mismatch:
            say(f"MISMATCH (expected, tigergraph): {mismatch}")
            return 1
    say(f"done in {time.time()-t_all:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
