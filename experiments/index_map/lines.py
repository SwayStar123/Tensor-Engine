"""Lines of `tensor_engine/frontend.py` per category of `frontend_functions.json` (a reading of each function at
master bbf02df: its category, the share of it that is axis bookkeeping, its refusals), spans from the source.

    python -m experiments.index_map.lines
"""
from __future__ import annotations

import ast
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def spans() -> dict[str, int]:
    out = {}
    for node in ast.parse((ROOT / "tensor_engine" / "frontend.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name in ("_Builder", "Traced"):
            out.update({f"{node.name}.{m.name}": m.end_lineno - m.lineno + 1
                        for m in node.body if isinstance(m, ast.FunctionDef)})
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            out[node.name] = node.end_lineno - node.lineno + 1
    return out


def totals() -> dict:
    lines, out = spans(), defaultdict(lambda: defaultdict(float))
    for entry in json.loads(Path(__file__).with_name("frontend_functions.json").read_text(encoding="utf-8")):
        row = out[entry["category"]]
        row["functions"] += 1
        row["lines"] += lines[entry["name"]]
        row["layout lines"] += lines[entry["name"]] * entry["layout_fraction"]
        row["refusals"] += entry["refusals"]
        row["layout refusals"] += entry["layout_refusals"]
    return {category: {key: round(value) for key, value in row.items()} for category, row in out.items()}


if __name__ == "__main__":
    print(json.dumps(totals(), indent=1))
