#!/usr/bin/env bash
# One-command run (Round 2 rule 2):   ./run.sh questions.jsonl answers.jsonl
# Answers every question with the agent over TigerGraph, writes one answer
# line per question, appends every TigerGraph call to out/tg_query_log.jsonl.
set -euo pipefail
cd "$(dirname "$0")"

IN="${1:?usage: ./run.sh questions.jsonl answers.jsonl}"
OUT="${2:?usage: ./run.sh questions.jsonl answers.jsonl}"
[ -f "$IN" ] || { echo "questions not found: $IN" >&2; exit 2; }
[ -f .env ] || { echo "missing .env" >&2; exit 2; }
if [ -f .venv/Scripts/activate ]; then . .venv/Scripts/activate; else . .venv/bin/activate; fi

export PYTHONHASHSEED=0 PYTHONUTF8=1
python -m src.v2.run --questions "$IN" --out "$OUT"
