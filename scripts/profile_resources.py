"""Profile any JSONL file without assuming its format.

    python scripts/profile_resources.py <file.jsonl> [--max-cat 25] [--samples 2]

For each field (nested dicts are walked with dotted paths, depth <= 3):
fill rate, value types, and either top values (low-cardinality strings) or
length stats (free text). Used once to design schema v2; not part of run.sh.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict


def walk(obj, prefix="", depth=0):
    if isinstance(obj, dict) and depth < 3:
        for k, v in obj.items():
            yield from walk(v, f"{prefix}.{k}" if prefix else k, depth + 1)
    else:
        yield prefix, obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--max-cat", type=int, default=25)
    ap.add_argument("--samples", type=int, default=2)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]
    n = len(rows)
    types: dict[str, Counter] = defaultdict(Counter)
    vals: dict[str, Counter] = defaultdict(Counter)
    lens: dict[str, list[int]] = defaultdict(list)
    present: Counter = Counter()
    for r in rows:
        for path, v in walk(r):
            present[path] += 1
            types[path][type(v).__name__] += 1
            if isinstance(v, str):
                vals[path][v] += 1
                lens[path].append(len(v))
            elif isinstance(v, list):
                lens[path].append(len(v))
                for x in v:
                    if isinstance(x, (str, int, float, bool)):
                        vals[path + "[]"][str(x)] += 1
                    elif isinstance(x, dict):
                        for k in x:
                            vals[path + "[].keys"][k] += 1
            elif isinstance(v, (int, float, bool)) or v is None:
                vals[path][repr(v)] += 1

    print(f"# {a.path}: {n} records, {len(present)} field paths\n")
    for path in sorted(present, key=lambda p: (-present[p], p)):
        t = ", ".join(f"{k}:{c}" for k, c in types[path].most_common())
        line = f"- {path}  fill={present[path]}/{n}  types[{t}]"
        if lens[path]:
            L = lens[path]
            line += f"  len(min/med/max)={min(L)}/{int(statistics.median(L))}/{max(L)}"
        print(line)
        for key in (path, path + "[]", path + "[].keys"):
            c = vals.get(key)
            if not c:
                continue
            if len(c) <= a.max_cat or key.endswith(".keys"):
                top = c.most_common(a.max_cat)
                print(f"    {key} distinct={len(c)} top: " +
                      "; ".join(f"{str(v)[:60]!r}×{k}" for v, k in top))
            else:
                ex = [str(v)[:50] for v, _ in c.most_common(3)]
                print(f"    {key} distinct={len(c)} (high-cardinality) e.g. {ex}")
    print("\n# samples (strings truncated to 300 chars)")
    def trunc(o):
        if isinstance(o, str):
            return o[:300] + ("…" if len(o) > 300 else "")
        if isinstance(o, list):
            return [trunc(x) for x in o[:8]] + (["…"] if len(o) > 8 else [])
        if isinstance(o, dict):
            return {k: trunc(v) for k, v in o.items()}
        return o
    for r in rows[: a.samples]:
        print(json.dumps(trunc(r), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
