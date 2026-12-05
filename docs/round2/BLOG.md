# When the documents disagree: building an agentic GraphRAG on TigerGraph

*Round 2 of the TigerGraph Agentic GraphRAG Hackathon · code: https://github.com/harshvardhan0303/agentic-graphrag-tigergraph*

In Round 1 we reached an honest and slightly awkward conclusion: on questions that follow a few fixed templates, an
agent does not pay for itself. If you know in advance which lookup a question needs, a fixed GraphRAG pipeline is
just as accurate and much cheaper.

Round 2 removed that comfort. The new corpus has 3,530 documents: Olympic events up to Paris 2024 and Milano Cortina 2026, films,
politicians, and a fictional LA 2028 Games whose **39 source records disagree with each other**. There
are provisional scoreboards, later jury decisions, fan blogs that repeat the old result after it was corrected, and
questions the corpus simply cannot answer. Here, the route to an answer is not known in advance. This is the case
we said would be different, so we rebuilt the system to test it.

## 1. Put the facts where they can be computed

The core idea is unchanged from Round 1: **the language model should never count, rank or compare**. So `build.sh`
turns the corpus into a typed graph in TigerGraph Savanna, with 98,610 vertices and 120,749 edges:

- events, Games, sports, venues, nations and athletes, with medals and full results tables as edges;
- people, offices and the succession chains between office holders; films with directors, cast, budget and gross;
- every LA 2028 source record as a `Source` vertex with an **authority tier** (official, operational or unverified,
  taken from the record's own source label) and its **publication time in UTC**, linked to the events and athletes it mentions;
- every document, all 24,571 text chunks and 53,660 infobox facts, so even "why" questions are answered from TigerGraph.

A **series key** links the same event across Games even when it was renamed ("Women's judo 78 kg category" in 2012
and "Women's 78 kg" in 2016). Normalised, space-padded name keys make sure a search for "men" never matches "women".
The build checks TigerGraph's own vertex and edge counts against the parser and stops on any mismatch.

## 2. An agent that chooses its next lookup

For each question the agent runs a short loop: **plan → one tool → read the result → decide again**, up to 8 tools.
Each of its 14 tools is backed by an installed GSQL query: find events, event details, medal tables, an event's series
across Games, athlete careers, repeat winners, adjacent Games, films, offices, source records, text search,
infobox facts and reading a document. Lists, "most/fewest" and counts come back already computed by GSQL.

The answer step follows explicit evidence rules. A correction beats an official record, which beats an operational
one, which beats an unverified one. A later official decision wins, but a later blog repeating old data does not.
A plan is not a result, and "missing" is not the same as "absent". Every answer gets a status (`answered`, `partial`
or `not_in_corpus`). If no document was found, the system says `not_in_corpus` without asking the LLM at all, so it
cannot answer from memory. Citations are limited to documents the tools actually returned.

## 3. Same LLM, three pipelines

All three pipelines use gemini-3.5-flash-lite with the same answer prompt and the same deterministic scorer on the 50
public questions:

| | RAG | GraphRAG | Agentic GraphRAG |
|---|---|---|---|
| Accuracy | 63.5 % | 67.5 % | **84.9 %** |
| Status correct (answered / partial / not_in_corpus) | 66 % | 76 % | **96 %** |
| Citation precision / recall | 74 / 55 % | 80 / 56 % | **98 / 92 %** |
| Tokens per question | 4,235 | 5,353 | 18,632 |
| Average latency | 2.2 s | 2.2 s | 10.4 s |

RAG uses FAISS over Gemini embeddings of the same chunks. GraphRAG starts from the same vector search and then does a
fixed TigerGraph expansion. The agent costs about four times the tokens and buys **17 to 21 accuracy points**,
almost entirely correct citations and far better decisions about what the corpus does *not* say. Complete lists,
multi-part questions and conflicting LA 2028 records need several targeted lookups, and one retrieval cannot provide them.

## 4. Making it reproducible and honest

- **One command each:** `./build.sh corpus.jsonl` and `./run.sh questions.jsonl answers.jsonl`. Dependencies are locked.
- **Every TigerGraph call is logged** with a timestamp and a call id that match the step in the answer's trace.
- **Same answers every time:** temperature 0 and a fixed seed. A fresh clone rebuilt the graph and reproduced the submitted
  hidden answers *and* the exact TigerGraph query sequences, 5 out of 5.
- **No question-specific rules:** a test walks the answering code's imports to prove it never touches question
  ids, answer keys or regexes on question wording. We also checked our own generalisation on 22 held-out questions whose
  answers are computed from the corpus by code: 98.2 %.
- **A local demo app** (`python scripts/demo_server.py`) runs new questions live, keeps every run as a version, and
  compares any two versions answer by answer and query by query.

## What we would do next

The agent is slower than the one-shot pipelines. A first cheap step could answer simple lookups directly and save the
loop for questions that need it. We would also move text search to TigerGraph's vector search so retrieval and graph
live in one engine. Finally, we would turn the evidence rules into graph edges (`SUPERSEDES`, `CONTRADICTS`) so
conflicts are resolved in GSQL as well.

The lesson from Round 1 still holds, now with the other half proved: **an agent earns its cost exactly when the route
to the answer is not known in advance**, and conflicting, changing evidence is that case.
