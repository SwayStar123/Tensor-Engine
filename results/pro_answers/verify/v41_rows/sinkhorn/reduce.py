"""`decompose.py`'s per-sublayer rows reduced to one row per (sublayer kind, depth, seed): each mean square averaged
over the kind's blocks (the conformance check's reading before its square root), each identity error at its largest.

    python reduce.py RAW.jsonl OUT.jsonl
"""
import json
import sys
from collections import defaultdict

KINDS = ("sinkhorn", "sinkhorn_1", "sinkhorn_2", "sinkhorn_3")     # enc attn, enc moe, dec attn, dec moe
ERRORS = ("identity_error", "BG_error", "a_from_writes_error", "radial_out_error")
SKIP = ("depth", "seed", "steps", "index", "node", "radial_out", *ERRORS)
cells = defaultdict(list)
for line in open(sys.argv[1]):
    row = json.loads(line)
    kind = KINDS[2 * (row["index"] >= 2 * row["depth"]) + row["index"] % 2]
    cells[kind, row["depth"], row["seed"], row["steps"]].append(row)
with open(sys.argv[2], "w") as f:
    for (kind, depth, seed, steps), rows in sorted(cells.items()):
        out = {"kind": kind, "depth": depth, "seed": seed, "steps": steps, "blocks": len(rows)}
        out.update({q: sum(r[q] for r in rows) / len(rows) for q in rows[0] if q not in SKIP})
        # the last sublayer's <Y, g_Y> is zero up to rounding: its relative error is not one
        out.update({q: max(r[q] for r in rows if q != "radial_out_error" or r["index"] < 4 * depth - 1) for q in ERRORS})
        f.write(json.dumps(out) + "\n")
