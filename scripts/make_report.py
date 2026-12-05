"""Visual guide + HTML report for Round 2, generated from our own result files.

    python scripts/make_report.py --gold <questions_public.jsonl>

Reads out/answers_public.jsonl, out/answers_hidden.jsonl, out/answers_dev.jsonl (if present),
out/metrics.json, out/graph_counts.json, eval/dev_questions.jsonl. Writes SVG figures and
docs/round2/report.html. Presentation only: never part of build.sh / run.sh. Hidden-question
TEXT is not shown anywhere (only our own answers' status and costs).
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score import score_one  # noqa: E402

OUT = ROOT / "docs/round2"
ORANGE, NAVY, PURPLE, GREEN, RED, GREY, LIGHT = "#F28C28", "#1F2A44", "#6C5CE7", "#2E9E5B", "#D64545", "#8A94A6", "#F4F6FA"
FONT = "font-family='Segoe UI, Helvetica, Arial, sans-serif'"


def wrap(t: str, n: int) -> list[str]:
    out, cur = [], ""
    for w in str(t).split():
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


def esc(s) -> str:
    return html.escape(str(s), quote=True)


def svg(w, h, body) -> str:
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT}>"
            f"<defs><marker id='a' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{NAVY}'/></marker></defs>"
            f"<rect width='{w}' height='{h}' fill='white'/>{body}</svg>")


def box(x, y, w, h, title, lines=(), fill=LIGHT, stroke=NAVY, tcol=NAVY, r=10, tsize=15):
    out = [f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{r}' fill='{fill}' stroke='{stroke}' stroke-width='1.5'/>",
           f"<text x='{x + w / 2}' y='{y + 24}' text-anchor='middle' font-size='{tsize}' font-weight='600' fill='{tcol}'>{esc(title)}</text>"]
    for i, ln in enumerate(lines):
        out.append(f"<text x='{x + w / 2}' y='{y + 46 + i * 18}' text-anchor='middle' font-size='12.5' fill='{tcol}'>{esc(ln)}</text>")
    return "".join(out)


def arrow(x1, y1, x2, y2, label="", dash=False, lx=None, ly=None):
    d = " stroke-dasharray='5,4'" if dash else ""
    t = (f"<text x='{lx if lx is not None else (x1 + x2) / 2}' y='{ly if ly is not None else (y1 + y2) / 2 - 6}' "
         f"text-anchor='middle' font-size='12' fill='{GREY}'>{esc(label)}</text>") if label else ""
    return f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{NAVY}' stroke-width='1.6' marker-end='url(#a)'{d}/>{t}"


# ---------------------------------------------------------------------------
def fig_architecture(gc, m) -> str:
    v, e = gc["vertices_total"], gc["edges_total"]
    b = [f"<text x='30' y='34' font-size='20' font-weight='700' fill='{NAVY}'>How it works: from documents to cited answers</text>",
         f"<text x='30' y='56' font-size='13' fill='{GREY}'>Build once with ./build.sh, then every question goes through ./run.sh. TigerGraph is queried at every step.</text>",
         box(30, 90, 170, 92, "Corpus", ["3,530 documents", "Olympics · films ·", "politicians · LA 2028 records"]),
         arrow(200, 136, 250, 136, ""),
         box(250, 90, 190, 92, "build.sh", ["parse infoboxes, tables,", "source records, text", "→ typed graph data"]),
         arrow(440, 136, 490, 136, ""),
         box(490, 80, 250, 116, "TigerGraph (Savanna)", [f"{v:,} vertices · {e:,} edges", "events, medals, athletes, films,", "offices, sources, text chunks", "15 installed GSQL queries"], fill="#FFF3E6", stroke=ORANGE),
         box(30, 270, 170, 80, "Question", ["natural language", "(never seen before)"]),
         arrow(200, 310, 250, 310, ""),
         box(250, 250, 190, 120, "Agent (run.sh)", ["1 plan next step (LLM)", "2 call ONE tool", "3 read the result", "4 repeat or answer"], fill="#F0EEFF", stroke=PURPLE),
         arrow(420, 250, 540, 198, "GSQL query", lx=430, ly=222),
         arrow(560, 198, 440, 268, "rows", dash=True, lx=545, ly=250),
         arrow(440, 330, 790, 330, ""),
         box(790, 270, 200, 120, "Answer line", ["status: answered /", "partial / not_in_corpus", "answer + explanation", "citations + full trace"], fill="#EAF7EF", stroke=GREEN),
         arrow(740, 138, 790, 138, ""),
         box(790, 90, 200, 92, "Query log", ["every TigerGraph call", "with timestamp, params,", "rows (matches the trace)"]),
         arrow(890, 390, 890, 420, ""),
         box(790, 420, 200, 62, "metrics.json", ["tokens · latency · cost"]),
         f"<text x='30' y='420' font-size='13' fill='{NAVY}' font-weight='600'>Public run:</text>",
         f"<text x='30' y='440' font-size='13' fill='{NAVY}'>{m['public']['accuracy_pct']}% accuracy · {m['public']['latency_ms_p50']/1000:.1f} s median · ${m['public']['cost_usd_total']:.2f} for 50 questions</text>",
         f"<text x='30' y='462' font-size='13' fill='{NAVY}'>{m['public']['tigergraph_queries_per_question_avg']} TigerGraph queries and {m['public']['llm_calls_per_question_avg']} LLM calls per question on average</text>"]
    return svg(1020, 500, "".join(b))


def fig_schema(gc) -> str:
    V, E = gc["vertices"], gc["edges"]
    def node(x, y, name, fill=LIGHT, stroke=NAVY, w=150):
        return box(x, y, w, 52, name, [f"{V.get(name, 0):,}"], fill=fill, stroke=stroke, tsize=14)
    def layer(x, y, w, h, title):
        return (f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='14' fill='none' stroke='#D5DAE3' stroke-dasharray='6,5'/>"
                f"<text x='{x + 14}' y='{y + 22}' font-size='13' font-weight='600' fill='{GREY}'>{esc(title)}</text>")
    b = [f"<text x='30' y='34' font-size='20' font-weight='700' fill='{NAVY}'>What is inside the graph</text>",
         f"<text x='30' y='56' font-size='13' fill='{GREY}'>Every fact a question compares is a typed value, so TigerGraph counts and compares; the language model never does arithmetic.</text>",
         layer(20, 72, 860, 410, "Olympics layer"), layer(900, 72, 380, 250, "Text layer (every document)"),
         layer(900, 340, 380, 280, "Films and politicians"),
         node(40, 110, "Games"), node(40, 220, "Sport"), node(40, 330, "Venue"),
         node(360, 220, "Event", fill="#FFF3E6", stroke=ORANGE),
         node(700, 110, "Athlete"), node(700, 330, "Nation"),
         node(360, 410, "Source", fill="#FDECEC", stroke=RED),
         arrow(360, 238, 190, 140, f"IN_GAMES {E.get('IN_GAMES', 0):,}", lx=265, ly=172),
         arrow(360, 246, 190, 246, f"IN_SPORT {E.get('IN_SPORT', 0):,}", lx=275, ly=238),
         arrow(360, 254, 190, 352, f"HELD_AT {E.get('HELD_AT', 0):,}", lx=265, ly=322),
         arrow(700, 140, 510, 236, f"MEDAL {E.get('MEDAL', 0):,}", lx=640, ly=150),
         arrow(700, 352, 510, 256, f"NATION_MEDAL {E.get('NATION_MEDAL', 0):,}", lx=640, ly=340),
         arrow(775, 162, 775, 330, f"REPRESENTS {E.get('REPRESENTS', 0):,}", lx=830, ly=250),
         arrow(435, 410, 435, 272, "ABOUT_EVENT / ATHLETE / VENUE", lx=540, ly=380),
         node(1015, 100, "Document"), node(930, 220, "Chunk"), node(1110, 220, "InfoField"),
         arrow(1060, 152, 1005, 220, f"HAS_CHUNK", lx=990, ly=190), arrow(1110, 152, 1170, 220, "HAS_FIELD", lx=1185, ly=190),
         f"<text x='920' y='302' font-size='11.5' fill='{GREY}'>keyword search + every infobox fact of any document</text>",
         node(920, 470, "Person"), node(1110, 380, "Film"), node(1110, 550, "Tenure"),
         arrow(1070, 488, 1110, 410, "DIRECTED / STARRED_IN", lx=985, ly=440),
         arrow(1070, 504, 1110, 566, "HELD_OFFICE", lx=1065, ly=550),
         f"<path d='M1185,550 C1185,520 1000,530 995,524' fill='none' stroke='{NAVY}' stroke-width='1.4' stroke-dasharray='5,4' marker-end='url(#a)'/>",
         f"<text x='920' y='610' font-size='11.5' fill='{GREY}'>dashed: Tenure → Person PRECEDED_BY / SUCCEEDED_BY</text>",
         f"<text x='30' y='520' font-size='12.5' fill='{NAVY}'><tspan font-weight='600'>Source</tspan> = LA 2028 records (scoreboards, jury decisions, blogs…) with an authority tier</text>",
         f"<text x='30' y='540' font-size='12.5' fill='{NAVY}'>(official / operational / unverified) and a publication time, so conflicts are settled by rules, not guesses.</text>",
         f"<text x='30' y='566' font-size='12.5' fill='{NAVY}'><tspan font-weight='600'>Event</tspan> also carries a series key, so the same event is linked across all Games even when renamed;</text>",
         f"<text x='30' y='584' font-size='12.5' fill='{NAVY}'>Athlete → Event PLACED {E.get('PLACED', 0):,} edges hold results-table placings.</text>",
         f"<text x='30' y='612' font-size='12' fill='{GREY}'>Counts are TigerGraph's own after loading corpus.jsonl ({gc['vertices_total']:,} vertices, {gc['edges_total']:,} edges; out/graph_counts.json).</text>"]
    return svg(1300, 630, "".join(b))


def fig_loop() -> str:
    b = [f"<text x='30' y='34' font-size='20' font-weight='700' fill='{NAVY}'>How the agent decides what to do next</text>",
         box(30, 70, 170, 64, "Question", []),
         arrow(200, 102, 250, 102),
         box(250, 62, 200, 80, "Plan / decide", ["LLM picks ONE tool", "or says 'answer'"], fill="#F0EEFF", stroke=PURPLE),
         arrow(450, 102, 500, 102),
         box(500, 62, 210, 80, "Run tool", ["installed GSQL query", "on TigerGraph"], fill="#FFF3E6", stroke=ORANGE),
         arrow(710, 102, 760, 102),
         box(760, 62, 210, 80, "Observe", ["rows → compact summary", "+ doc ids actually read"]),
         f"<path d='M865,142 C865,220 350,220 350,146' fill='none' stroke='{NAVY}' stroke-width='1.6' marker-end='url(#a)'/>",
         f"<text x='610' y='212' text-anchor='middle' font-size='12' fill='{GREY}'>not enough yet → next step (max 8 tools)</text>",
         arrow(350, 142, 350, 260, "enough → answer", lx=410, ly=250),
         box(250, 260, 200, 70, "Write answer", ["LLM, from results only"], fill="#F0EEFF", stroke=PURPLE),
         arrow(350, 330, 140, 380), arrow(350, 330, 350, 380), arrow(350, 330, 560, 380),
         box(50, 380, 180, 60, "answered", ["every part supported"], fill="#EAF7EF", stroke=GREEN),
         box(260, 380, 180, 60, "partial", ["+ what is missing"], fill="#FFF8E1", stroke=ORANGE),
         box(470, 380, 180, 60, "not_in_corpus", ["no invented answers"], fill="#FDECEC", stroke=RED),
         box(720, 250, 270, 200, "Built-in rules", [], fill="white"),
         *[f"<text x='735' y='{300 + i * 20}' font-size='12.5' fill='{NAVY}'>• {esc(t)}</text>" for i, t in enumerate([
             "must query TigerGraph before answering", "nothing found → not_in_corpus (no LLM)",
             "official > operational > unverified", "later EFFECTIVE decision wins; a later", "post repeating old data does not",
             "missing evidence ≠ evidence of absence", "citations = docs the tools really read"])]]
    return svg(1020, 470, "".join(b))


def fig_trace(a: dict, question: str) -> str:
    steps = a["trace"]
    rowh, top = 34, 128
    h = top + rowh * len(steps) + 70
    mx = max(s["ms"] for s in steps) or 1
    b = [f"<text x='30' y='34' font-size='20' font-weight='700' fill='{NAVY}'>One real run, step by step ({esc(a['qid'])}, public set)</text>",
         f"<text x='30' y='58' font-size='13' fill='{NAVY}'>Q: {esc(question[:120])}</text>",
         *[f"<text x='30' y='{80 + 18 * k}' font-size='13' fill='{GREEN}'>{esc(('A (' + a['status'] + '): ' if k == 0 else '') + part)}</text>"
           for k, part in enumerate(wrap(json.dumps(a['answer'], ensure_ascii=False).strip('"'), 125)[:2])],
         f"<text x='60' y='{top - 8}' font-size='12' fill='{GREY}'>step</text><text x='110' y='{top - 8}' font-size='12' fill='{GREY}'>what happened</text>"
         f"<text x='640' y='{top - 8}' font-size='12' fill='{GREY}'>time</text>"]
    for i, s in enumerate(steps):
        y = top + i * rowh
        tg = s.get("tigergraph")
        col = ORANGE if tg else PURPLE
        label = (f"TigerGraph · {s['query']} · {s['rows']} rows · {json.dumps(s.get('params', {}), ensure_ascii=False)[:60]}" if tg
                 else f"LLM · {s['tool']} · {s.get('input_tokens', 0)} in / {s.get('output_tokens', 0)} out tokens"
                 + (f" → {s.get('decision')}" if s.get("decision") else ""))
        b.append(f"<rect x='30' y='{y}' width='960' height='{rowh - 6}' rx='6' fill='{'#FFF3E6' if tg else '#F0EEFF'}'/>")
        b.append(f"<text x='60' y='{y + 19}' font-size='13' font-weight='600' fill='{col}'>{s['step']}</text>")
        b.append(f"<text x='110' y='{y + 19}' font-size='12.5' fill='{NAVY}'>{esc(label[:88])}</text>")
        b.append(f"<rect x='640' y='{y + 8}' width='{max(2, 300 * s['ms'] / mx):.0f}' height='12' rx='3' fill='{col}'/>")
        b.append(f"<text x='{648 + 300 * s['ms'] / mx:.0f}' y='{y + 19}' font-size='11.5' fill='{GREY}'>{s['ms']} ms</text>")
    y = top + rowh * len(steps) + 24
    b.append(f"<text x='30' y='{y}' font-size='13' fill='{NAVY}'>Total {a['latency_ms']} ms · {a['input_tokens']}+{a['output_tokens']} tokens · "
             f"{sum(1 for s in steps if s.get('tigergraph'))} TigerGraph queries · citations: {esc(', '.join(a['citations']))}</text>")
    b.append(f"<text x='30' y='{y + 20}' font-size='12' fill='{GREY}'>Orange = TigerGraph query (also in the query log with the same timestamp) · purple = language-model call</text>")
    return svg(1020, h + 10, "".join(b))


def bars(title, items, maxv, unit="%", w=1020, color=ORANGE, sub=""):
    rowh, top = 30, 80
    h = top + rowh * len(items) + 30
    b = [f"<text x='30' y='34' font-size='18' font-weight='700' fill='{NAVY}'>{esc(title)}</text>",
         f"<text x='30' y='56' font-size='12.5' fill='{GREY}'>{esc(sub)}</text>"]
    for i, (lab, val, col) in enumerate(items):
        y = top + i * rowh
        b.append(f"<text x='260' y='{y + 16}' text-anchor='end' font-size='13' fill='{NAVY}'>{esc(lab)}</text>")
        b.append(f"<rect x='272' y='{y + 3}' width='{max(2, 600 * val / maxv):.0f}' height='18' rx='4' fill='{col or color}'/>")
        b.append(f"<text x='{280 + 600 * val / maxv:.0f}' y='{y + 16}' font-size='12.5' fill='{NAVY}'>{val:g}{unit}</text>")
    return svg(w, h, "".join(b))


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--example", default="r2-pub-042")
    ap.add_argument("--simple", default="r2-pub-006")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gold = {json.loads(l)["qid"]: json.loads(l) for l in open(a.gold, encoding="utf-8") if l.strip()}
    load = lambda p: [json.loads(l) for l in open(ROOT / p, encoding="utf-8") if l.strip()] if (ROOT / p).exists() else []
    P, H, D = load("out/answers_public.jsonl"), load("out/answers_hidden.jsonl"), load("out/answers_dev.jsonl")
    devg = {json.loads(l)["qid"]: json.loads(l) for l in open(ROOT / "eval/dev_questions.jsonl", encoding="utf-8")}
    m = json.loads((ROOT / "out/metrics.json").read_text())
    gc = json.loads((ROOT / "out/graph_counts.json").read_text())

    (OUT / "architecture.svg").write_text(fig_architecture(gc, m), encoding="utf-8")
    (OUT / "graph_schema.svg").write_text(fig_schema(gc), encoding="utf-8")
    (OUT / "agent_loop.svg").write_text(fig_loop(), encoding="utf-8")
    byq = {x["qid"]: x for x in P}
    (OUT / "example_trace_conflict.svg").write_text(fig_trace(byq[a.example], gold[a.example]["question"]), encoding="utf-8")
    (OUT / "example_trace_simple.svg").write_text(fig_trace(byq[a.simple], gold[a.simple]["question"]), encoding="utf-8")

    pub_scores = {x["qid"]: score_one(gold[x["qid"]], x) for x in P}
    dev_scores = {x["qid"]: score_one(devg[x["qid"]], x) for x in D}
    acc_p = 100 * sum(s for s, _ in pub_scores.values()) / len(P)
    acc_d = 100 * sum(s for s, _ in dev_scores.values()) / len(D) if D else 0
    caps: dict[str, list[float]] = {}
    for q, (s, _) in dev_scores.items():
        caps.setdefault(devg[q]["capability"], []).append(s)
    items = [("Public questions (50)", round(acc_p, 1), ORANGE), ("Held-out questions, never tuned on (22)", round(acc_d, 1), GREEN)]
    items += [(f"  held-out · {k} ({len(v)})", round(100 * sum(v) / len(v)), GREY) for k, v in sorted(caps.items())]
    (OUT / "accuracy.svg").write_text(bars("Accuracy: public vs held-out (over-fitting check)", items, 100,
                                           sub="Deterministic fact-level scoring (scripts/score.py, no LLM). Held-out answers are computed from the corpus by code."), encoding="utf-8")
    st = lambda R, s: sum(1 for x in R if x["status"] == s)
    items = [(f"{name} · {s}", st(R, s), c) for name, R in (("public", P), ("hidden", H)) for s, c in
             (("answered", GREEN), ("partial", ORANGE), ("not_in_corpus", RED))]
    (OUT / "status.svg").write_text(bars("Answer status (honesty)", items, 50, unit="", sub="Public reference: 44 answered · 2 partial · 4 not_in_corpus"), encoding="utf-8")
    groups = [("Tokens per question (thousands)", [("public", round(m["public"]["tokens_per_question_avg"] / 1000, 1)), ("hidden", round(m["hidden"]["tokens_per_question_avg"] / 1000, 1))], PURPLE, ""),
              ("Latency (seconds)", [("public p50", round(m["public"]["latency_ms_p50"] / 1000, 1)), ("public p95", round(m["public"]["latency_ms_p95"] / 1000, 1)),
                                     ("hidden p50", round(m["hidden"]["latency_ms_p50"] / 1000, 1)), ("hidden p95", round(m["hidden"]["latency_ms_p95"] / 1000, 1))], ORANGE, " s"),
              ("Cost of the whole 50-question run (US$)", [("public", m["public"]["cost_usd_total"]), ("hidden", m["hidden"]["cost_usd_total"])], GREEN, "")]
    rows, yb = [f"<text x='30' y='34' font-size='18' font-weight='700' fill='{NAVY}'>Efficiency (from metrics.json)</text>"], 60
    for title, vals, col, unit in groups:
        mx = max(v for _, v in vals) * 1.15
        rows.append(f"<text x='30' y='{yb + 14}' font-size='13.5' font-weight='600' fill='{NAVY}'>{esc(title)}</text>")
        for j, (lab, v) in enumerate(vals):
            y = yb + 24 + j * 26
            rows.append(f"<text x='170' y='{y + 14}' text-anchor='end' font-size='12.5' fill='{NAVY}'>{esc(lab)}</text>")
            rows.append(f"<rect x='180' y='{y + 2}' width='{max(2, 560 * v / mx):.0f}' height='16' rx='4' fill='{col}'/>")
            rows.append(f"<text x='{188 + 560 * v / mx:.0f}' y='{y + 14}' font-size='12' fill='{NAVY}'>{v:g}{unit}</text>")
        yb += 40 + 26 * len(vals)
    (OUT / "efficiency.svg").write_text(svg(1020, yb + 10, "".join(rows)), encoding="utf-8")

    # ---------------- RAG vs GraphRAG vs Agentic GraphRAG (out/pipelines_public.json, scripts/compare_pipelines.py) ----
    pp = ROOT / "out/pipelines_public.json"
    PL = json.loads(pp.read_text(encoding="utf-8"))["pipelines"] if pp.exists() else None
    pipe_html = ""
    if PL:
        names = [("rag", "RAG", GREY), ("graphrag", "GraphRAG", PURPLE), ("agentic_graphrag", "Agentic GraphRAG", ORANGE)]
        groups = [("Accuracy (scripts/score.py)", "accuracy_pct", "%", 100), ("Status correct: answered / partial / not_in_corpus", "status_agreement_pct", "%", 100),
                  ("Citation precision", "citation_precision_pct", "%", 100), ("Citation recall", "citation_recall_pct", "%", 100),
                  ("Tokens per question (thousands)", "tokens_per_question_avg", "k", None), ("Average latency (seconds)", "latency_s_avg", " s", None)]
        rows, yb = [f"<text x='30' y='34' font-size='18' font-weight='700' fill='{NAVY}'>Three pipelines, same LLM, 50 public questions</text>",
                    f"<text x='30' y='56' font-size='12.5' fill='{GREY}'>gemini-3.5-flash-lite for all three · same answer prompt · same scorer · out/pipelines_public.json</text>"], 72
        for title, key, unit, mx in groups:
            vals = [(lab, PL[k][key] / (1000 if unit == "k" else 1), col) for k, lab, col in names]
            mx = mx or max(v for _, v, _ in vals) * 1.15
            rows.append(f"<text x='30' y='{yb + 14}' font-size='13.5' font-weight='600' fill='{NAVY}'>{esc(title)}</text>")
            for j, (lab, v, col) in enumerate(vals):
                y = yb + 24 + j * 24
                rows.append(f"<text x='190' y='{y + 13}' text-anchor='end' font-size='12.5' fill='{NAVY}'>{esc(lab)}</text>")
                rows.append(f"<rect x='200' y='{y + 2}' width='{max(2, 560 * v / mx):.0f}' height='15' rx='4' fill='{col}'/>")
                rows.append(f"<text x='{208 + 560 * v / mx:.0f}' y='{y + 13}' font-size='12' fill='{NAVY}'>{round(v, 1):g}{unit}</text>")
            yb += 38 + 24 * len(vals)
        (OUT / "pipelines.svg").write_text(svg(1020, yb + 10, "".join(rows)), encoding="utf-8")
        cols = [("Accuracy %", "accuracy_pct"), ("Status agreement %", "status_agreement_pct"), ("Citation precision %", "citation_precision_pct"),
                ("Citation recall %", "citation_recall_pct"), ("Tokens / question", "tokens_per_question_avg"), ("Latency avg (s)", "latency_s_avg"),
                ("LLM calls / question", "llm_calls_per_question_avg"), ("TigerGraph queries / question", "tigergraph_queries_per_question_avg"),
                ("Cost, 50 questions (US$)", "cost_usd_total")]
        trs = "".join(f"<tr><td>{esc(lab)}</td>" + "".join(f"<td>{PL[k][key]:,}</td>" for k, _, _ in names) + "</tr>" for lab, key in cols)
        pipe_html = (f"<h3>RAG vs GraphRAG vs Agentic GraphRAG (same LLM)</h3>"
                     f"<p class='sub'>RAG = FAISS vector search over the same chunks + one answer call. GraphRAG = the same search + a fixed TigerGraph "
                     f"expansion + one answer call. Agentic GraphRAG = the submitted system. Code: <code>src/baselines/</code>, "
                     f"<code>scripts/compare_pipelines.py</code>.</p>"
                     + (OUT / "pipelines.svg").read_text(encoding="utf-8")
                     + f"<table><tr><th>metric</th>{''.join(f'<th>{esc(lab)}</th>' for _, lab, _ in names)}</tr>{trs}</table>")

    # ---------------- HTML report ----------------
    def trace_html(x):
        rows = "".join(
            f"<tr class='{'tg' if s.get('tigergraph') else 'llm'}'><td>{s['step']}</td><td>{esc(s['tool'])}</td>"
            f"<td>{'TigerGraph' if s.get('tigergraph') else 'LLM'}</td><td>{esc(s.get('query', ''))}</td>"
            f"<td><code>{esc(json.dumps(s.get('params', s.get('args', {})), ensure_ascii=False)[:160])}</code></td>"
            f"<td>{s.get('rows', '')}</td><td>{s.get('input_tokens', '')}</td><td>{s.get('output_tokens', '')}</td><td>{s['ms']}</td></tr>"
            for s in x["trace"])
        return ("<table class='t'><tr><th>#</th><th>tool</th><th>where</th><th>query</th><th>params / args</th><th>rows</th>"
                f"<th>in tok</th><th>out tok</th><th>ms</th></tr>{rows}</table>")
    pub_rows = []
    for x in P:
        s, why = pub_scores[x["qid"]]
        g = gold[x["qid"]]
        pub_rows.append(
            f"<details><summary><b>{esc(x['qid'])}</b> · score {s:.2f} · {esc(x['status'])} (ref {esc(g['status'])}) · "
            f"{x['latency_ms']/1000:.1f} s · {x['input_tokens'] + x['output_tokens']} tok · "
            f"{sum(1 for t in x['trace'] if t.get('tigergraph'))} TG queries — {esc(g['question'][:110])}</summary>"
            f"<p><b>Our answer:</b> <code>{esc(json.dumps(x['answer'], ensure_ascii=False)[:600])}</code></p>"
            f"<p><b>Published answer:</b> <code>{esc(json.dumps(g['answer'], ensure_ascii=False)[:600])}</code></p>"
            f"<p><b>Explanation:</b> {esc(x['explanation'])}</p><p><b>Citations:</b> {esc(', '.join(x['citations']))} "
            f"· <b>scorer:</b> {esc(why)}</p>{trace_html(x)}</details>")
    hid_rows = "".join(
        f"<tr><td>{esc(x['qid'])}</td><td>{esc(x['status'])}</td><td>{x['latency_ms']/1000:.1f}</td>"
        f"<td>{x['input_tokens'] + x['output_tokens']}</td><td>{sum(1 for t in x['trace'] if t.get('tigergraph'))}</td>"
        f"<td>{len(x['trace'])}</td><td>{len(x['citations'])}</td></tr>" for x in H)
    img = lambda n: (OUT / n).read_text(encoding="utf-8")
    mp, mh = m["public"], m["hidden"]
    html_doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Round 2 report — Agentic GraphRAG on TigerGraph</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>body{{font-family:Segoe UI,Helvetica,Arial,sans-serif;color:{NAVY};max-width:1100px;margin:24px auto;padding:0 16px;line-height:1.45}}
h1{{margin-bottom:4px}} .sub{{color:{GREY}}} .cards{{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}}
.card{{background:{LIGHT};border-radius:10px;padding:12px 16px;min-width:150px}} .card b{{font-size:22px;display:block}}
svg{{max-width:100%;height:auto;border:1px solid #E3E7EF;border-radius:8px;margin:8px 0}} details{{border-bottom:1px solid #E3E7EF;padding:6px 0}}
summary{{cursor:pointer}} code{{background:{LIGHT};padding:1px 4px;border-radius:4px;font-size:12px;word-break:break-word}}
table{{border-collapse:collapse;font-size:12.5px;width:100%}} td,th{{border:1px solid #E3E7EF;padding:4px 6px;text-align:left;vertical-align:top}}
tr.tg td{{background:#FFF3E6}} tr.llm td{{background:#F0EEFF}} th{{background:{LIGHT}}}</style></head><body>
<h1>Agentic GraphRAG on TigerGraph — Round 2 report</h1>
<p class="sub">Generated by <code>scripts/make_report.py</code> from the submitted answer files, metrics.json and graph_counts.json. Nothing here is typed by hand.</p>
<div class="cards"><div class="card"><b>{mp['accuracy_pct']}%</b>public accuracy</div><div class="card"><b>{round(acc_d,1)}%</b>held-out accuracy</div>
<div class="card"><b>{mp['answers_with_tigergraph_step'] + mh['answers_with_tigergraph_step']}/100</b>answers with a TigerGraph step</div>
<div class="card"><b>{mp['latency_ms_p50']/1000:.1f} s</b>median latency (public)</div><div class="card"><b>${mp['cost_usd_total'] + mh['cost_usd_total']:.2f}</b>cost of both runs</div>
<div class="card"><b>{gc['vertices_total']:,}</b>vertices · {gc['edges_total']:,} edges</div>{(f'<div class="card"><b>{PL["rag"]["accuracy_pct"]} → {PL["graphrag"]["accuracy_pct"]} → {PL["agentic_graphrag"]["accuracy_pct"]}%</b>RAG → GraphRAG → Agentic (same LLM)</div>' if PL else '')}</div>
<h2>1. How it works</h2>{img('architecture.svg')}<h2>2. What is inside the graph</h2>{img('graph_schema.svg')}
<h2>3. How the agent decides</h2>{img('agent_loop.svg')}<h2>4. Real runs, step by step</h2>{img('example_trace_simple.svg')}{img('example_trace_conflict.svg')}
<h2>5. Results</h2>{pipe_html}<h3>Agentic GraphRAG: public vs held-out, status, efficiency</h3>{img('accuracy.svg')}{img('status.svg')}{img('efficiency.svg')}
<h2>6. Every public question (click to see answer, published answer and full trace)</h2>{''.join(pub_rows)}
<h2>7. Hidden questions (our answers' status and cost only — question text is not reproduced)</h2>
<table><tr><th>qid</th><th>status</th><th>latency s</th><th>tokens</th><th>TigerGraph queries</th><th>trace steps</th><th>citations</th></tr>{hid_rows}</table>
</body></html>"""
    (OUT / "report.html").write_text(html_doc, encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
