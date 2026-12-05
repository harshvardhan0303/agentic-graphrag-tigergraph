# Agentic GraphRAG on TigerGraph — Round 2

An agent that answers questions over a 3,530-document corpus by **planning its own steps and querying a
TigerGraph graph at every step**, weighing sources that disagree, tracking facts that change over time, and
saying honestly when the corpus does not contain an answer (`not_in_corpus`) or only part of it (`partial`).

> Round 1 (RAG vs GraphRAG vs agentic GraphRAG on the first corpus) is documented in
> [`docs/ROUND1_README.md`](docs/ROUND1_README.md). Round 2 code lives in `src/v2/`, `gsql/v2/`, `build.sh`, `run.sh`.

**Three pipelines, same LLM, 50 public questions:** RAG **63.5 %** · GraphRAG **67.5 %** · Agentic GraphRAG **84.9 %** accuracy
([table and method](#rag-vs-graphrag-vs-agentic-graphrag-50-public-questions-same-llm), [`out/pipelines_public.json`](out/pipelines_public.json)).

## Visual guide

**Full interactive report:** [`docs/round2/report.html`](docs/round2/report.html) — open it in a browser (or via GitHub Pages:
<https://harshvardhan0303.github.io/agentic-graphrag-tigergraph/docs/round2/report.html>). It shows every public
question with our answer, the published answer and the complete step-by-step trace. All figures below are generated
from the submitted result files by `scripts/make_report.py`; nothing is drawn by hand.

**Local demo app:** `python scripts/demo_server.py` opens a page on your own machine with three tabs: the report,
**Run** (upload or type questions and run the system live, each run saved as a version) and **Compare** (any two
versions side by side: same answers? same TigerGraph queries? accuracy, tokens, latency, cost). See
[Local demo app](#local-demo-app-live-judging-and-reproducibility).

**1. The big picture.** The documents are turned into a graph once (`build.sh`). For every question, an agent asks the
graph one precise question at a time, reads the answer, and decides what to ask next — then writes a cited answer and
a record of every step.

![How it works](docs/round2/architecture.svg)

**2. What the graph contains.** Facts that questions compare (medals, nation counts, film budgets, terms in office,
source reliability and publication times) are stored as typed values, so TigerGraph does the counting and comparing.

Screenshot of TigerGraph Savanna Design Schema -
<img width="1917" height="970" alt="image" src="https://github.com/user-attachments/assets/2449e5bf-b804-4046-bc65-2806b41976cf" />

![Graph schema](docs/round2/graph_schema.svg)

**3. How the agent decides.** One step at a time: pick a tool, query TigerGraph, look at the result, repeat or answer.
Built-in rules make it honest: it must search before answering, and if nothing is found it says `not_in_corpus`
instead of guessing.

![Agent loop](docs/round2/agent_loop.svg)

**4. Two real runs.** A simple question answered with one graph query, and a question where sources disagree
(a draft venue plan vs the signed final assignment) — the agent pulls the source records, weighs them, and explains.

![Simple run](docs/round2/example_trace_simple.svg)

**5. Results.** Accuracy on the public questions and on 22 extra questions the system was never tuned on (the
over-fitting check), how often it said `answered` / `partial` / `not_in_corpus`, and what it costs.

![Accuracy](docs/round2/accuracy.svg)

![Efficiency](docs/round2/efficiency.svg)

## Setup from a fresh clone

**You need**
- **Python 3.10+** and **Git**. On Windows, run every command in **Git Bash** (comes with Git for Windows), not PowerShell.
- A **TigerGraph Savanna** workspace (Read/Write) at <https://tgcloud.io> and a **database secret**: open the workspace's
  GSQL editor and run `CREATE SECRET` (a Savanna *API key* does not work for data access). No graph needs to exist —
  `build.sh` creates it.
- A **Google Gemini API key** (<https://aistudio.google.com/apikey>). A paid key is recommended: a full 50-question run
  makes ~270 model calls (about US$0.30–0.45 at current prices); free keys hit their daily limit.
- The organizers' files from `hackathon-resources-round2` (`corpus.jsonl`, `questions_public.jsonl`,
  `questions_hidden.jsonl`). They are not stored in this repo; put them anywhere and pass their paths.

**Steps**
```bash
git clone https://github.com/harshvardhan0303/agentic-graphrag-tigergraph.git
cd agentic-graphrag-tigergraph
cp .env.example .env       # then edit .env: TG_HOST (workspace URL), TG_SECRET, GEMINI_API_KEY
                           # (GEMINI_MIN_INTERVAL_S=0 for a paid key, 4 for a free key)

./build.sh /path/to/corpus.jsonl
./run.sh /path/to/questions_public.jsonl answers_public.jsonl
./run.sh /path/to/questions_hidden.jsonl answers_hidden.jsonl
```

**What each step does and what you should see**
| Step | Time | What happens | Success looks like |
|---|---|---|---|
| `./build.sh corpus.jsonl` | ~15–20 min | creates `.venv`, installs `requirements.lock`, parses the corpus, **drops and recreates** the graph `TG_GRAPH`, loads 98,610 vertices / 120,749 edges, installs 15 GSQL queries (≈4 min, the bar may look stuck), compares TigerGraph's counts with the parser's | last lines: `matches parser: True` and `build OK`; `out/graph_counts.json` written |
| `./run.sh questions.jsonl answers.jsonl` | ~10–20 s per question | answers every question in order, one line printed per question | `answers.jsonl` (one JSON line per question), `out/tg_query_log_<answers>.jsonl`, `out/run_meta_<answers>.json` |

If the Savanna workspace was suspended, the first call prints `workspace not ready … retry` and waits until it is up.
`build.sh` replaces the graph named in `TG_GRAPH`; do not run it during a judging call (the graph is already loaded).

**Check the outputs (optional)**
```bash
source .venv/Scripts/activate        # Windows Git Bash  (Linux/macOS: source .venv/bin/activate)
python scripts/metrics.py --public answers_public.jsonl --hidden answers_hidden.jsonl --gold /path/to/questions_public.jsonl --out metrics.json
python scripts/check_submission.py --answers answers_public.jsonl answers_hidden.jsonl   # every README rule: PASS / FAIL
python scripts/score.py --gold /path/to/questions_public.jsonl --answers answers_public.jsonl
python scripts/compare_runs.py --submitted out/answers_hidden.jsonl --rerun answers_hidden.jsonl   # reproducibility
python scripts/make_report.py --gold /path/to/questions_public.jsonl                              # figures + report.html
```

## Local demo app (live judging and reproducibility)

A small local web app to run questions and compare runs. It runs on the machine that holds `.env`, listens on
`127.0.0.1` only, and never exposes the keys. It is a diagnostic tool, not part of `build.sh` / `run.sh`.

```bash
source .venv/Scripts/activate        # Windows Git Bash  (Linux/macOS: source .venv/bin/activate)
python scripts/demo_server.py         # opens http://127.0.0.1:8000
```

- **Report**: the published report (`docs/round2/report.html`), unchanged.
- **Run**: upload a questions `.jsonl` (all, chosen qids or the first N) or type new questions, press **Run**. The app
  starts exactly the `run.sh` command (`python -m src.v2.run`, same `.env` and settings; it reads only `qid` and `question`)
  and saves the result as a new **version** with its own query log in `out/demo_runs/` (git-ignored; the submitted
  files are never touched). **Version 1** is the submitted run (public + hidden). Each version shows the `metrics.json`
  numbers, the `check_submission.py` format checks (including trace ↔ query log), and every answer with its full trace.
  If the uploaded questions contain published answers, they are stored apart and only `scripts/score.py` uses them,
  after the run, to show accuracy. Versions can be renamed or deleted; **Reset** deletes every run except Version 1.
- **Compare**: any two versions, matched by `qid`: identical status / answer / citations, same TigerGraph query
  sequence (names, parameters, rows), then accuracy, citation precision/recall, tokens, latency, LLM calls, TigerGraph
  queries and cost side by side, and each question side by side (same check as `scripts/compare_runs.py`).

## Architecture

```
corpus.jsonl ─ build.sh ─▶ src/v2/parse.py ─▶ 13 vertex + 17 edge tables ─▶ TigerGraph (Savanna)
                                                                              │ 15 installed GSQL queries
questions ─ run.sh ─▶ agent: plan ─▶ ONE tool (= TigerGraph query) ─▶ observe ─▶ … ─▶ answer
                         every TigerGraph call ─▶ trace step + query-log line (same ts / call_id)
```

### 1. How documents become graph data (`src/v2/parse.py`, `gsql/v2/schema.gsql`)
Every value a question compares is stored as a **typed attribute**, so TigerGraph counts and compares; the
LLM never does arithmetic.

| Vertex | From | Key attributes |
|---|---|---|
| `Event` (2,702) | Olympic event infoboxes + titles | sport, year, season, venue, date, competitors, nations, `series_key` |
| `Games`, `Sport`, `Venue`, `Nation`, `Athlete` | event infoboxes, results tables | |
| `Film` (546) | film infoboxes | year, budget/gross as numbers + currency |
| `Tenure` (239) | officeholder infoboxes | office, term dates, predecessor, successor |
| `Source` (39) | LA 2028 source records | source label, **authority tier**, publication time (UTC), text |
| `Person`, `Document`, `Chunk` (24,571), `InfoField` (53,660) | all docs | full text; every infobox field of every doc |

Edges: `MEDAL`/`NATION_MEDAL` (discriminated by medal slot, so a nation's gold and bronze in one event both
count), `PLACED` (results tables), `IN_GAMES`, `IN_SPORT`, `HELD_AT`, `REPRESENTS`, `DIRECTED`, `STARRED_IN`,
`HELD_OFFICE`, `PRECEDED_BY`, `SUCCEEDED_BY`, `ABOUT_EVENT/ATHLETE/VENUE` (source records → entities by full
name), `HAS_CHUNK`, `HAS_FIELD`, all with reverse edges.

General data rules (no per-document exceptions):
* **Same event across editions**: `series_key` = normalised event name without the sport's own words and filler
  words ("Women's judo 78 kg category" 2012 ≡ "Women's 78 kg" 2016). 44 series linked; no same-Games collisions.
* **Names**: team medallists are concatenated in the infoboxes; split at case boundaries, repairing particles
  (McLaughlin, LeBron) and comma lists; placeholders such as "—" are not entities.
* **Offices**: each numbered term reads `officeN | orderN | jr/srN+stateN | state_houseN | …`; a term naming no
  office continues the previous one; `office_key` drops ordinals ("72nd Governor of Maine" → governor of maine).
* **Source authority** (documented rule on the record's own `Source:` label, never on questions):
  `official` (signed, jury, certified, binding, federation, director, inspector), `unverified` (blog, fan,
  social media, tourism, aggregator, newsletter, notebook, spectator, legacy feed), otherwise `operational`.
  Publication times are converted to UTC from the stated offset.
* `build.sh` verifies that **TigerGraph's own vertex/edge counts equal the parser's** → `out/graph_counts.json`
  (98,610 vertices, 120,749 edges).

### 2. The agent's tools (`src/v2/tools.py`) — every tool is an installed GSQL query
| Tool | GSQL query | Use |
|---|---|---|
| `find_events` | `q_find_events` | events by sport/year/season/name words; returns all matches plus computed most/fewest nations & competitors |
| `event_details` | `q_event_details` | medallists, nation medals, results-table placings |
| `medal_table` | `q_medal_table` | medals per nation for one sport at one Games, ties reported |
| `event_series` | `q_event_series` | one event across every edition; most/fewest nations |
| `find_athletes` / `athlete_record` | `q_find_athletes` / `q_athlete_record` | careers across all event documents |
| `repeat_winners` | `q_repeat_winners` | same event won at 2+ Games |
| `adjacent_games` | `q_adjacent_games` | Games immediately before/after a year (in the corpus) |
| `films` | `q_films` | by director/cast/title/year range, gross/budget ratio |
| `offices` | `q_offices` | terms, predecessors, successors |
| `sources` | `q_sources` | LA 2028 records about events/athletes/words, with authority + UTC time |
| `search_text` | `q_search_text` | keyword search over all text chunks (why-questions, indirect evidence) |
| `infobox_fields` | `q_infobox_fields` | any infobox fact of any document type |
| `read_document` | `q_read_document` | one document's text |

Tool outputs are sorted deterministically. Filters are normalised, space-padded `LIKE` patterns
(`% men s %` can never match "women s"). All calls use GET (`src/v2/tg.run_query`).

### 3. How the agent decides what to do next (`src/v2/agent.py`, `src/v2/prompts.py`)
1. **Plan / decide** (one LLM call): sees the question, the tool catalogue and all results so far, and picks
   exactly one tool + arguments, or `answer`. Prefer tools that compute in the graph; text search for why/how.
2. **Act**: run the tool → TigerGraph. Repeat (max 8 tools). It must query TigerGraph at least once; an
   unreadable/cut-off model reply is retried, never treated as "answer".
3. **Answer** (one LLM call) from the gathered results only, with `status`:
   `answered` | `partial` (supported parts + explicit missing list) | `not_in_corpus`. If no tool returned any
   document, the system answers `not_in_corpus` **without** asking the model (no answer from memory).
4. **Evidence rules** (prompt): explicit correction > official > operational > unverified; the later
   *effective* official decision wins; a later publication repeating older data does not; provisional displays
   and plans are not final results; unverified rival claims are reported, not settled; "as of" questions use
   what was effective then; missing evidence ≠ absence; registered ≠ competed.
5. **Citations** = doc ids the answer uses ∩ doc ids the tools actually returned.

Model: `gemini-3.5-flash-lite`, temperature 0, fixed seed, thinking level `low` (thinking tokens are counted
in `output_tokens`).

## Traces, query log, metrics
* Each answer line has `qid, status, answer, explanation, citations, input_tokens, output_tokens, latency_ms,
  trace`. Trace steps are written while the question runs: `step, tool, tigergraph, query, params, rows, ms`
  (+ `input_tokens, output_tokens` for LLM steps; + `ts, call_id` for TigerGraph steps).
* **Query log** `out/tg_query_log_<answers>.jsonl`: one line per TigerGraph call (timestamp, query, params,
  rows, latency) with the same `call_id`/`ts` as the trace.
* `scripts/metrics.py` computes `metrics.json` from the two answer files only (definitions in the script).
* `scripts/check_submission.py` checks every README requirement (fields, token sums, step times, a TigerGraph
  step in every answer, trace ↔ query log, citations are real doc ids, keys in `.env.example`, rule 4).

## Rules (organizers' README) and how we meet them
1. **TigerGraph when answering** — every tool is a GSQL query; every answer has ≥1 TigerGraph step (checked).
2. **One-command build and run** — `build.sh`, `run.sh` above.
3. **Locked dependencies + `.env.example`** — `requirements.lock`, `requirements.txt`, `.env.example`.
4. **No question-specific rules** — the answering path (`src/v2/run.py` and its imports) contains no question
   text, no question ids, no answers; `tests/test_rule4_isolation.py` walks its import graph and fails if it
   reaches the Round 1 modules that pattern-matched question text (`src/bench/oracle.py`,
   `src/llm/mock_policy.py`) or any answer key. `run.py` reads only `qid` and `question`.
5. **Live reproduction** — deterministic tools, temperature 0, fixed seed, pinned model.

## Results (same code and settings for both runs)
| Set | Questions | Accuracy | Tokens / question | Latency p50 / p95 | LLM calls / TG queries per q | Cost (whole run) |
|---|---|---|---|---|---|---|
| Public | 50 | **84.9 %** (scripts/score.py) | 18,632 | 8.0 s / 22.1 s | 6.5 / 3.78 | $0.44 |
| Hidden | 50 | scored by organizers | 22,286 | 10.6 s / 20.7 s | 7.0 / 4.58 | $0.52 |
| Held-out generalisation set (ours) | 22 | **98.2 %** | | | | |

Every one of the 100 submitted answers contains at least one TigerGraph query (`answers_with_tigergraph_step`: 50 + 50).

**Generalisation check.** `eval/dev_questions.jsonl` (made by `scripts/make_dev_questions.py`) holds 22 new
questions about entities that appear in **no** public question, with expected answers **computed from the
corpus by code**. Scoring the same system on both sets measures over-fitting: held-out 98.2 % vs public 84.9 %.
The hidden questions were never read by anyone on the team; only `run.sh` reads them.

**Transparency notes.** Public accuracy is our own deterministic measurement (method in `metrics.json`).
Both answer files come from one uninterrupted run each of the final code; no answer was re-run or edited.

## RAG vs GraphRAG vs Agentic GraphRAG (50 public questions, same LLM)

All three use **gemini-3.5-flash-lite** (thinking level low, temperature 0, seed 20261130), the **same answer prompt**
(`src/v2/prompts.ANSWER_SYSTEM`), the same answer format and the same deterministic scorer (`scripts/score.py`).
Numbers are computed from the answer files by `scripts/compare_pipelines.py` → [`out/pipelines_public.json`](out/pipelines_public.json).

| Metric | RAG | GraphRAG | **Agentic GraphRAG** |
|---|---|---|---|
| Accuracy % | 63.5 | 67.5 | **84.9** |
| Status agreement % (answered / partial / not_in_corpus) | 66.0 | 76.0 | **96.0** |
| Citation precision % | 73.9 | 80.2 | **97.7** |
| Citation recall % | 54.5 | 56.1 | **92.0** |
| Tokens / question | 4,235 | 5,353 | 18,632 |
| Latency avg / p50 / p95 (s) | 2.22 / 2.09 / 3.75 | 2.22 / 2.14 / 2.83 | 10.44 / 8.04 / 22.14 |
| LLM calls / question | 1.0 | 1.0 | 6.5 |
| TigerGraph queries / question | 0 | 3.78 | 3.78 |
| Cost for 50 questions (USD) | 0.09 | 0.10 | 0.44 |

- **RAG** (`src/baselines/run.py --pipeline rag`): question embedding (gemini-embedding-001, 768 dims) → top-8 of the same 24,571
  chunks that are loaded into TigerGraph, from a **FAISS 1.16.1** exact inner-product index (cosine) → one answer call. No TigerGraph.
- **GraphRAG** (`--pipeline graphrag`): the same vector search finds the starting documents, then a **fixed** TigerGraph expansion
  chosen only by each document's kind (event → results/medals + linked source records + the event series across Games;
  person/officeholder → offices and successions; film → film facts), then one answer call. No planning.
- **Agentic GraphRAG** (the submitted system, `run.sh`): plans its own steps, one TigerGraph tool per step, re-plans on what it
  finds, and settles conflicting sources by authority and time.

The agent costs ~4× the tokens and ~5× the time of the one-shot pipelines and buys **+17 to +21 accuracy points**, far better
status decisions and citations that are almost all correct: complete lists, multi-part questions and conflicting LA 2028
records need several targeted lookups, which a single retrieval cannot provide.

Reproduce (after `./build.sh`; needs `pip install -r requirements-baselines.txt`, locked in `requirements-baselines.lock`):
```bash
python -m src.baselines.build_index --corpus corpus.jsonl            # embeds the chunks, builds the FAISS index (~4 min)
python -m src.baselines.run --pipeline rag      --questions questions_public.jsonl --out out/baselines/answers_public_rag.jsonl
python -m src.baselines.run --pipeline graphrag --questions questions_public.jsonl --out out/baselines/answers_public_graphrag.jsonl
python scripts/compare_pipelines.py --gold questions_public.jsonl --rag out/baselines/answers_public_rag.jsonl \
    --graphrag out/baselines/answers_public_graphrag.jsonl --agentic out/answers_public.jsonl --out out/pipelines_public.json
```
Answer files with full traces are in `out/baselines/` (GraphRAG's TigerGraph query log: `out/baselines/tg_query_log_answers_public_graphrag.jsonl`).

## Repository map (Round 2)
`build.sh`, `run.sh` · `src/v2/` (parse, build, tg, tools, prompts, agent, run) · `src/graph/querylog.py` ·
`src/llm/client.py` · `gsql/v2/` (schema, queries) · `scripts/` (metrics, score, check_submission,
make_dev_questions, make_report, preflight, smoke_queries, transport_probe, profile_resources) · `docs/round2/` (figures + report.html) · `eval/` · `tests/` ·
`out/` (answers, query logs, metrics, graph counts).
