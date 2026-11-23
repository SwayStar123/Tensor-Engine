"""Slopes along depth of `decompose.py`'s rows as `reduce.py` reduces them, per sublayer kind (the conformance row's
name), as the release check fits them (`validate.fit`: the seeds' mean log-log slope and its standard error) and per
doubling.

    python analyze.py ROWS.jsonl [MAX_SEEDS]
"""
import json
import math
import sys

import numpy as np

from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, Check, fit

KINDS = ("sinkhorn", "sinkhorn_1", "sinkhorn_2", "sinkhorn_3")     # enc attn, enc moe, dec attn, dec moe
ERRORS = ("identity_error", "BG_error", "a_from_writes_error", "radial_out_error")
rows = [json.loads(line) for line in open(sys.argv[1])]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
cells = {(row["kind"], row["depth"], row["seed"]): row for row in rows}
worst = {q: max(row[q] for row in rows) for q in ERRORS}
depths = sorted({depth for _, depth, _ in cells})
seeds = {depth: sorted({s for _, d, s in cells if d == depth})[:limit] for depth in depths}
print("depths and seeds:", {depth: len(seeds[depth]) for depth in depths})
print("largest relative squared errors of the identities:", {k: f"{v:.1e}" for k, v in worst.items()})


def value(kind, depth, seed, q):
    """The check's reading: the RMS over the kind's blocks."""
    if "/" in q:
        return math.prod(value(kind, depth, seed, part) ** sign for part, sign in zip(q.split("/"), (1, -1)))
    return math.sqrt(cells[kind, depth, seed][q])


def window(kind, q, ds):
    common = sorted(set.intersection(*(set(seeds[depth]) for depth in ds)))
    f = fit(np.log(np.array(ds, dtype=float)), [[value(kind, depth, s, q) for s in common] for depth in ds], 1)
    return f, len(common)


def verdict(f, n, against):
    """The release check's gate (SMALL_SIZES plus the seed margin, two-sided) at one test."""
    return "fails" if Check("grad", "", against, f.slope, f.se, n).failure(SMALL_SIZES, ERROR_RATE) else "passes"


windows = [ds for ds in (depths[i:i + 3] for i in range(len(depths) - 2))]
windows += [depths[i:] for i in range(len(depths) - 3) if depths[i:] not in windows]       # every upper range
print("\n== the conformance row (grad of the Sinkhorn's output), slope by window: measured, se, seeds; "
      "the gate against 0 (the engine), -1/2 and -1 ==")
for kind in KINDS:
    for ds in windows:
        f, n = window(kind, "G", ds)
        gates = ", ".join(f"{against:+.1f} {verdict(f, n, against)}" for against in (0.0, -0.5, -1.0))
        print(f"  {kind:10s} {str(tuple(ds)):14s} {f.slope:+.3f} se {f.se:.3f} n {n:2d} | {gates}")
print("\n== the row over the stream gradient at its sublayer's output (G / g), slope by window ==")
for kind in KINDS:
    print(f"  {kind:10s} " + " | ".join(f"{tuple(ds)} {f.slope:+.3f} se {f.se:.3f} n {n}"
                                       for ds in windows for f, n in [window(kind, "G/g", ds)]))
print("\n== per doubling: the row, the law (later writes as independent blocks), their log ratio, and the wrong laws ==")
for kind in KINDS:
    for lo, hi in zip(depths, depths[1:]):
        out = []
        for q in ("G", "writes_orthogonal", "own_write"):
            f, n = window(kind, q, [lo, hi])
            out.append(f"{q} {f.slope:+.3f} se {f.se:.3f}")
        print(f"  {kind:10s} {lo:3d}->{hi:3d} n {n:2d} | " + " | ".join(out))
print("\n== levels: log(G / law) per depth (mean over seeds, se), the constant part's mean over positions and blocks "
      "against its RMS, and the parts' shares of G's mean square ==")
for kind in KINDS:
    for depth in depths:
        logs = [math.log(value(kind, depth, s, "G") / value(kind, depth, s, "writes_orthogonal")) for s in seeds[depth]]
        coherent = [math.log(value(kind, depth, s, "G") / value(kind, depth, s, "writes_sum")) for s in seeds[depth]]
        share = {q: np.mean([value(kind, depth, s, q) ** 2 / value(kind, depth, s, "G") ** 2 for s in seeds[depth]])
                 for q in ("constant", "source", "target", "rest")}
        signed = np.mean([cells[kind, depth, s]["constant_mean"] / value(kind, depth, s, "constant") for s in seeds[depth]])
        print(f"  {kind:10s} L={depth:3d} log(G/law) {np.mean(logs):+.3f} se {np.std(logs, ddof=1) / math.sqrt(len(logs)):.3f}"
              f" | log(G/writes summed) {np.mean(coherent):+.1e} | mean/rms of the constant part {signed:+.2f} | "
              + " ".join(f"{q} {v:.1e}" for q, v in share.items()))
print("\n== nulls and other rows, slope by window (engine: g 0, X 0, F -1; base_res -1 as an upper bound) ==")
for q, against in (("g", 0.0), ("X", 0.0), ("F", -1.0), ("base_res", -1.0), ("alpha_res", -1.0), ("dev", None)):
    for kind in KINDS:
        line = []
        for ds in windows:
            f, n = window(kind, q, ds)
            line.append(f"{tuple(ds)} {f.slope:+.3f} se {f.se:.3f}"
                        + ("" if against is None else f" {verdict(f, n, against)} {against:+.1f}"))
        print(f"  {q:9s} {kind:10s} " + " | ".join(line))
