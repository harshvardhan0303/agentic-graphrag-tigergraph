#!/usr/bin/env bash
# One-command build (Round 2 rule 2):   ./build.sh corpus.jsonl
# 1. venv + locked dependencies   2. parse corpus -> graph tables
# 3. create schema on TigerGraph, load, install queries   4. write graph counts
set -euo pipefail
cd "$(dirname "$0")"

CORPUS="${1:?usage: ./build.sh corpus.jsonl}"
[ -f "$CORPUS" ] || { echo "corpus not found: $CORPUS" >&2; exit 2; }
[ -f .env ] || { echo "missing .env - copy .env.example to .env and fill it in" >&2; exit 2; }

PY=python; command -v "$PY" >/dev/null 2>&1 || PY=python3
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
if [ -f .venv/Scripts/activate ]; then . .venv/Scripts/activate; else . .venv/bin/activate; fi

LOCK=requirements.lock; [ -f "$LOCK" ] || LOCK=requirements.txt
python -m pip install --quiet --disable-pip-version-check -r "$LOCK"

export PYTHONHASHSEED=0 PYTHONUTF8=1
python -m src.v2.build --corpus "$CORPUS" --out data/v2 --counts out/graph_counts.json
echo "build OK - graph counts in out/graph_counts.json"
