"""LoRA's A init against width, over a long horizon (validation of the engine's A init n^-1; CPU, finite width).

The adapter stack of `experiments.frozen_adapter_widths` (pretrained frozen base, zero-init adapters, three blocks) under
the candidates of `experiments.tp_frozen_order`: the engine's rules (every A at sigma n^-1: the solver maximises the
stream's change before the init of the A that reads it), A at the reference LoRA's CLT init n^-1/2 with the solver's
other rules ("upstream-first": a lazy stack), and that init with the engine's B rates ("LoRA+ rates": unstable).
Findings (2026-10-03) measured only 10 steps, where the engine's A out change shrank with width. If that is the
transient of an n^-1/2 init term still above the update's A out change, the slopes must reach the engine's exponent at
a horizon that grows with width. Reported per candidate: the log-log slope against width of the RMS change of each
tensor at step t (one step's change, as `frozen_adapter_widths`), next to the engine's exponent, at the listed steps.

    python -m experiments.lora_a_init --steps 100 --report 1 2 5 10 30 100 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.frozen_adapter_widths import BASE, WATCH, data, fine_tune, runs
from experiments.tp_frozen_order import OUT
from tensor_engine import ADAM



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", nargs="+", type=float, default=[4, 8, 16, 32, 64])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--report", nargs="+", type=int, default=[1, 2, 5, 10, 30, 100])
    ap.add_argument("--only", nargs="+", default=["engine", "upstream-first", "LoRA+ rates"])
    ap.add_argument("--pre-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(OUT / "lora_a_init.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    opt = ADAM
    lw = np.log2([BASE["d_model"] * r for r in args.ratios])
    record = {}
    for label, d in runs(opt).items():
        if label not in args.only:
            continue
        res = {s: {r: fine_tune(d, opt, r, s, args.steps, args.pre_steps, args.lr, args.lr) for r in args.ratios}
               for s in args.seeds}
        record[label] = {str(s): {str(r): [{f"{k[0]}@{k[1]}": v for k, v in step.items()} for step in steps]
                                  for r, steps in by_r.items()} for s, by_r in res.items()}
        print(f"\n=== {label}: engine issues {d.issues or 'none'}", flush=True)
        keys = sorted({k for k in res[args.seeds[0]][args.ratios[0]][0] if k[0] in WATCH},
                      key=lambda k: (WATCH.index(k[0]), k[1]))
        report = [t - 1 for t in args.report if t <= args.steps]
        print(f"  {'tensor@block':16s} {'engine':>7s}  " + "  ".join(f"s{t + 1:<4d}slope" for t in report), flush=True)
        for key in keys:
            e = d.delta.get(key[0])
            engine = "-" if e is None else f"{float(e.get('width')):+.2f}"
            slopes = []
            for t in report:
                per_seed = [np.polyfit(lw, np.log2([res[s][r][t][key] for r in args.ratios]), 1)[0]
                            if min(res[s][r][t][key] for r in args.ratios) > 0 else np.nan for s in args.seeds]
                slopes.append(f"{np.mean(per_seed):+.2f}±{np.std(per_seed):.2f}")
            print(f"  {key[0] + '@' + str(key[1]):16s} {engine:>7s}  " + "  ".join(slopes), flush=True)
    with open(args.out, "w") as f:
        json.dump(record, f)


if __name__ == "__main__":
    main()
