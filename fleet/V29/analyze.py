"""F200-V29: slopes of the per-entry median log2 sqrt(v_hat) on (log2 B, log2 D) against the frozen predictions."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PRED = {"engine noise-dominated": (-0.5, 0.0), "engine mean-dominated": (0.0, None), "Complete(d)P": (-0.5, 0.5)}
rows = [json.loads(line) for path in sorted(Path(sys.argv[1]).glob("seed*.jsonl")) for line in path.open()]


def fit(points):
    """OLS slopes of y on (log2 B, log2 D) from {(B, D): y}."""
    keys = sorted(points)
    design = np.array([[1, math.log2(b), math.log2(d)] for b, d in keys])
    return np.linalg.lstsq(design, np.array([points[k] for k in keys]), rcond=None)[0][1:]


def regime(share):
    return "noise-dominated" if share < 0.2 else "mean-dominated" if share > 0.8 else "mixed"


for cell in ("NOISE", "MEAN"):
    sel = [r for r in rows if r["cell"] == cell]
    seeds = sorted({r["seed"] for r in sel})
    bad = [(r["seed"], r["B"], r["D"]) for r in sel if not all(math.isfinite(v) for v in r["log2_sqrt_v"]["1.0"].values())]
    shares = defaultdict(list)
    for r in sel:
        shares[(r["B"], r["D"])].append(r["mean_share"])
    share = np.mean([np.mean(v) for v in shares.values()])
    print(f"\n== {cell}: {len(sel)} runs, seeds {seeds}, non-finite {bad}")
    print(f"mean share S: cell mean {share:.3f} -> {regime(share)}; per (B, D), seed mean:")
    for b in sorted({k[0] for k in shares}):
        print(f"  B={b:5d}: " + "  ".join(f"D=2^{int(math.log2(d))}: {np.mean(shares[(b, d)]):.3f}"
                                         for bb, d in sorted(shares) if bb == b))
    names = list(sel[0]["log2_sqrt_v"]["1.0"])
    for frac in ("1.0", "0.5", "0.25"):
        per_seed = []
        for seed in seeds:
            per_seed.append(np.mean([fit({(r["B"], r["D"]): r["log2_sqrt_v"][frac][n] for r in sel if r["seed"] == seed})
                                     for n in names], axis=0))
        per_seed = np.array(per_seed)
        tensors = np.array([fit({k: np.mean([r["log2_sqrt_v"][frac][n] for r in sel if (r["B"], r["D"]) == k])
                                 for k in shares}) for n in names])
        head, se = tensors.mean(0), per_seed.std(0, ddof=1) / math.sqrt(len(seeds))
        print(f"run fraction {frac}: d/dlogB = {head[0]:+.3f} +- {se[0]:.3f} (tensors {tensors[:, 0].min():+.3f}..{tensors[:, 0].max():+.3f}), "
              f"d/dlogD = {head[1]:+.3f} +- {se[1]:.3f} (tensors {tensors[:, 1].min():+.3f}..{tensors[:, 1].max():+.3f})")
        if frac == "1.0":
            for side, (pb, pd) in PRED.items():
                verdicts = []
                for axis, pred, got in (("B", pb, head[0]), ("D", pd, head[1])):
                    if pred is None:
                        verdicts.append(f"{axis}: no frozen number")
                        continue
                    gap = abs(got - pred)
                    verdicts.append(f"{axis}: |gap| {gap:.3f} " + ("tracks" if gap <= 0.15 else "off" if gap > 0.25 else "unresolved"))
                print(f"    {side:24s} " + "; ".join(verdicts))
    losses = defaultdict(list)
    for r in sel:
        losses[(r["B"], r["D"])].append(r["loss"]["1.0"])
    print("final minibatch loss, seed mean: " + "  ".join(f"({b},2^{int(math.log2(d))}) {np.mean(v):.2f}" for (b, d), v in sorted(losses.items())))
