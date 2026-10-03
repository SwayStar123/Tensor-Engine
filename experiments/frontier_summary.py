"""Summaries of the frontier validation results (`frontier_check`'s and `frontier_transfer`'s JSONL files).

    python -m experiments.frontier_summary coord results/frontier_coord.jsonl [--tol 0.3]
    python -m experiments.frontier_summary transfer results/frontier_transfer.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np


def coord(path: str, tol: float) -> None:
    runs = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        runs[(r["model"], r["axis"], r["arm"])] = r          # the last run of each condition
    for (model, axis, arm), r in sorted(runs.items()):
        compared, off = 0, []
        for name, s in r["slopes"].items():
            for what in ("init", "delta"):
                m, e = s["measured"].get(what), s["engine"].get(what)
                if m is None or e is None:
                    continue
                compared += 1
                if abs(m[0] - e) > tol:
                    off.append(f"{what} {name} {m[0]:+.2f}+-{m[1]:.2f} vs {e:+.2f}")
        print(f"== {model} {axis} {arm}: {compared} compared, {len(off)} off by > {tol}")
        for o in off:
            print("   " + o)


def transfer(path: str) -> None:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["arm"], r["width"], r["log2_lr"])].append(r)
    for (model, arm) in sorted({(k[0], k[1]) for k in by}):
        print(f"== {model} {arm}")
        best = {}
        for width in sorted({k[2] for k in by if k[:2] == (model, arm)}):
            cells = []
            for e in sorted({k[3] for k in by if k[:3] == (model, arm, width)}):
                rs = by[(model, arm, width, e)]
                val = [r["val"] for r in rs]
                test = [r["test"] for r in rs]
                v = float(np.mean(val)) if all(math.isfinite(x) for x in val) else float("inf")
                cells.append((e, v, float(np.mean(test)), float(np.std(test)), len(rs)))
            e_best = min(cells, key=lambda c: c[1])
            best[width] = e_best
            grid = "  ".join(f"{e:+.0f}:{v:.3f}" for e, v, *_ in cells)
            print(f"  width {width}: val by log2 lr  {grid}")
            print(f"    best (val) log2 lr {e_best[0]:+.0f}: test {e_best[2]:.4f} +- {e_best[3]:.4f} ({e_best[4]} seeds)")
        edges = [w for w, c in best.items() if c[0] in (min(k[3] for k in by), max(k[3] for k in by))]
        if edges:
            print(f"  best lr at the grid's edge for widths {edges}: not bracketed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("coord", "transfer"))
    ap.add_argument("path")
    ap.add_argument("--tol", type=float, default=0.3)
    args = ap.parse_args()
    coord(args.path, args.tol) if args.kind == "coord" else transfer(args.path)


if __name__ == "__main__":
    main()
