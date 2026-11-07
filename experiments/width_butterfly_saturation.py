"""Width and the butterfly at saturation: the long-run addendum to `experiments/width_butterfly.py`.

Preregistered in `experiments/width_butterfly_saturation_preregistration.md` (committed before the first run): the
same task, model and pairs, 10k steps, widths 64-512, engine and SP-with-lr-∝-1/n arms, bf16 vs fp32 and the seed null,
three seeds, the lrs the registered run tuned. Validation only; nothing here feeds the engine.

    python -m experiments.width_butterfly_saturation          # ~25 min on 2 threads
    python -m experiments.width_butterfly_saturation --report results/width_butterfly_saturation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.width_butterfly import band, experiment, lookup, monotone_t_star, ratio, report, seed_slopes, slope, \
    value

WIDTHS = [64, 128, 256, 512]
STEPS = 10_000
CHECKPOINTS = [1, 3, 10, 30, 100, 300, 1000, 2000, 3000, 5000, 7000, 10_000]
LRS = {"engine": 2.0 ** -8, "sp": 2.0 ** -9, "sp_inv": 2.0 ** -9}     # tuned by the registered 300-step run
WARMUP = 15


def per_seed(results, fn):
    """fn(seed, width) per seed and width; None for a seed where any width is missing."""
    rows = [[fn(s, w) for w in results["widths"]] for s in range(results["seeds"])]
    return [None if any(v is None for v in vs) else vs for vs in rows]


def saturation(results):
    """The S1-S6 verdicts of `experiments/width_butterfly_saturation_preregistration.md`, at the final step."""
    final, widths = results["steps"], results["widths"]

    def ratios(arm):
        return per_seed(results, lambda s, w: ratio(results, arm, "bf16", s, w, final))

    def weight_ratio(s, w):
        a = value(lookup(results, "engine", "bf16", s, w), final, "fc2.weight")
        b = value(lookup(results, "engine", "null", s, w), final, "fc2.weight")
        return None if a is None or b is None else a / b

    engine = ratios("engine")
    sigma = [None if v is None else -v for v in seed_slopes(results, "engine", "bf16", "f", 1)]
    s6 = monotone_t_star("S6", results, "engine", "bf16", sigma)
    if all(v is not None for v in sigma) and min(sigma) < 0.5 < max(sigma):
        s6 = s6[:4] + ("not evaluable (sigma straddles 1/2)",)
    return [
        band("S1", "engine min over n of bf16/null D_f", [None if r is None else min(r) for r in engine], lo=0.5),
        band("S2", "engine bf16 D_f slope", seed_slopes(results, "engine", "bf16", "f", final), -0.75, -0.15),
        band("S3a", "engine min over n of bf16/null fc2 D_W",
             [None if r is None else min(r) for r in per_seed(results, weight_ratio)], lo=0.5),
        band("S3b", "engine bf16 fc2 D_W slope", seed_slopes(results, "engine", "bf16", "fc2.weight", final),
             -0.25, 0.25),
        band("S4", "engine bf16/null D_f slope", [None if r is None else slope(widths, r) for r in engine],
             -0.25, 0.25),
        band("S5", "sp_inv bf16/null D_f slope", [None if r is None else slope(widths, r) for r in ratios("sp_inv")],
             -0.75, -0.15),
        s6,
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/width_butterfly_saturation.json")
    ap.add_argument("--report", help="print the tables and verdicts of a saved run instead of running")
    args = ap.parse_args()
    if args.report:
        results = json.loads(Path(args.report).read_text())
    else:
        torch.set_num_threads(2)
        results = experiment(WIDTHS, STEPS, 3, ("engine", "sp_inv"), ("bf16",), CHECKPOINTS, WARMUP, LRS)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=1))
    report(results, saturation, "Preregistered saturation verdicts (S1-S6)")
    for arm in ("engine", "sp_inv"):
        losses = [[lookup(results, arm, "null", s, w)["loss"] for s in range(results["seeds"])]
                  for w in results["widths"]]
        print(f"{arm} held-out loss of the fp32 references at step {results['steps']}, seed mean by width: "
              + " ".join("diverged" if None in ls else f"{np.mean(ls):.4f}" for ls in losses))


if __name__ == "__main__":
    main()
