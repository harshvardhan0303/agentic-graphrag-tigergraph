"""Rule 4: no regexes on question wording, no question ids, no answers in code.

The answering path is everything reachable by import from src.v2.run (what
run.sh calls). That set must never include the Round 1 diagnostics that
pattern-match question text (src.bench.oracle, src.llm.mock_policy), and no
module in it may read question ids or the public answer key.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = "src.v2.run"
FORBIDDEN = {"src.bench.oracle", "src.llm.mock_policy", "src.bench.judge"}


def _file(mod: str) -> Path | None:
    p = ROOT / Path(*mod.split("."))
    for cand in (p.with_suffix(".py"), p / "__init__.py"):
        if cand.exists():
            return cand
    return None


def _imports(mod: str, path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pkg = mod if path.name == "__init__.py" else mod.rsplit(".", 1)[0]
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                base = ".".join(parts + ([base] if base else []))
            out.add(base)
            out |= {f"{base}.{a.name}" for a in node.names}
    return {m for m in out if m.startswith("src")}


def reachable(entry: str = ENTRY) -> set[str]:
    seen, todo = set(), [entry]
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        f = _file(m)
        if f is None:
            continue
        seen.add(m)
        todo.extend(_imports(m, f))
    return seen


def test_answering_path_excludes_question_regex_modules():
    if _file(ENTRY) is None:
        import pytest
        pytest.skip("src.v2.run not written yet")
    bad = reachable() & FORBIDDEN
    assert not bad, f"answering path imports question-pattern modules: {bad}"


def test_answering_path_never_reads_answer_key_or_qids():
    if _file(ENTRY) is None:
        import pytest
        pytest.skip("src.v2.run not written yet")
    for m in reachable():
        src = _file(m).read_text(encoding="utf-8")
        for needle in ("gold_doc_ids", "questions_public", "questions_hidden", "r2-pub-", "r2-0"):
            assert needle not in src, f"{m} references {needle!r}"
