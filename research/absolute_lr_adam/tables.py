"""REPORT.md's tables from results/: the ladder (task 1) and the ratio test (task 3). Shifts are variant − reference
optima (log2 lr) in each predictor's own parameterization; ± is the root-sum-square of the two per-seed standard
errors (single-seed rows have none). Usage: python tables.py > logs/tables.txt"""
import json
import math
import os

from analyze import summary

HERE = os.path.dirname(os.path.abspath(__file__))
S = {k: summary(k) for k in ("true", "F1", "F2", "F2B", "F3B", "PD4", "PD16", "EK", "ER")
     if os.path.exists(os.path.join(HERE, "results", f"{k}.jsonl"))}
TABLE = json.load(open(os.path.join(HERE, "results", "engine_table.json")))


def opt(kind, v):
    s = S.get(kind, {}).get(v)
    return None if s is None else (s["vertex"], s["se"], s["nseeds"])


def fmt(x):
    if x is None:
        return "—"
    v, se, n = x
    return f"{v:+.2f}" + (f" ± {se:.2f}" if se is not None else "") + (f" ({n})" if n else " (theory)")


def shift(kind, v, ref):
    a, b = opt(kind, v), opt(kind, ref)
    if a is None or b is None:
        return None
    se = math.hypot(a[1] or 0, b[1] or 0) if a[1] is not None and b[1] is not None else None
    return a[0] - b[0], se, min(a[2], b[2])


def global_kappa_shift(v):
    """The engine's whole-model first-step reading, -log2(aligned_v / aligned_dense) (results/engine_table.json)."""
    g = TABLE.get(v, {}).get("global")
    ref = TABLE["dense"].get("global")
    if not g or not ref or not isinstance(g.get("aligned"), (int, float)):
        return None
    return -math.log2(g["aligned"] / ref["aligned"]), None, 0


print("## Ladder (log2 optimum, ± per-seed SE, (seeds))\n")
print("| kind | dense | gdn | kda |")
print("|---|---|---|---|")
for k in ("true", "F1", "F2", "F2B", "F3B", "PD4", "PD16"):
    if k in S:
        print(f"| {k} | " + " | ".join(fmt(opt(k, a)) for a in ("dense", "gdn", "kda")) + " |")

print("\n## Ratio test: shift of the optimum, variant − reference (octaves)\n")
print("| variant | ref | true (global lr) | (a) F2B | (b) EK: c_g = D/κ_g | (b) global κ | (b) ER: rules | (c) |")
print("|---|---|---|---|---|---|---|---|")
for v, ref in (("dense_w32", "dense"), ("dense_out8", "dense"), ("dense_res4", "dense"), ("dense_ffn4", "dense"),
               ("dense_noqk", "dense"), ("gdn_w32", "gdn"), ("gdn_res4", "gdn"), ("gdn_bias2", "gdn"),
               ("gdn_bias8", "gdn"), ("kda", "dense"), ("gdn", "dense")):
    cells = [shift("true", v, ref), shift("F2B", v, ref), shift("EK", v, ref), global_kappa_shift(v),
             shift("ER", v, ref)]
    print(f"| {v} | {ref} | " + " | ".join(fmt(c) for c in cells) + " | 0 |")
