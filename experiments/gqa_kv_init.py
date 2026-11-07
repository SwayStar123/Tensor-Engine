"""GQA with fixed kv heads and a repetition that grows with width: which init of the K / V projections is stable and
maximal, n^-1 (the engine's, a readout-like reading) or n^-1/2 (GQA-muP's Table 1)? (todo P0.7.1, `tests/references.py`
KNOWN_DISAGREEMENTS[("GQA_MUP", "kv_projection", "growing_repetition")].)

W_k, W_v map width n to a fixed kv_heads x head_dim (fan_in n > fan_out): the coherent gain n applies to the part of the
residual input's change built through W_k^T, the CLT gain n^1/2 to the rest. The engine derives init n^-1 (the whole change
built through them: the repeated K / V's gradients add over the r query heads, r ~ n, so W_k^T g_K carries the stream's
gradient); GQA-muP's table gives n^-1/2. Here the derived parameterization is run as it is and with only the K / V init
raised by n^1/2, and every quantity's change after one step (`validate.measure`, CPU, float32) is fitted along width as a
log-log slope. The engine says every change is Theta(1) (slope 0): a positive slope is an instability (the larger init is
too large), a negative one a change that vanishes with width (not maximal).

    python -m experiments.gqa_kv_init [--seeds 3] [--base 64] [--ratios 1 2 4 8]
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, Mono
from tensor_engine.validate import measure, seed_mean
from tensor_engine.model_zoo import models as M

READINGS = {"derived (init n^-1)": 0, "K/V init n^-1/2 (GQA-muP), other rules as derived": 1}
WATCH = (("delta", "W_k"), ("delta", "W_v"), ("delta", "k_rep"), ("delta", "scores"), ("delta", "attn"),
         ("delta", "ln_f"), ("delta", "logits"))


def base(d_model: int) -> dict:
    return {"vocab": 512, "d_model": d_model, "heads": d_model // 16, "head_dim": 16, "d_ff": d_model * 8 // 3,
            "kv_heads": 1}


def slopes(optimizer, widen: int, seeds: int, d_model: int, ratios, depth: int = 2, graph=None):
    """``widen``: powers of n^1/2 added to the K / V init over the derived one (1: n^-1 -> n^-1/2)."""
    graph = graph or M.deep_transformer(kv_groups=True)
    def widen_kv(rules):
        for name in ("W_k", "W_v"):
            rules[name] = replace(rules[name], init_std=rules[name].init_std + Mono.of(width=Fraction(widen, 2)))
        return rules
    d, _, data, _ = measure(graph, optimizer, "width", ratios, base(d_model), {"stream": depth}, batch=2, seq=8,
                         seeds=seeds, init_independent_of=("depth",), edit_rules=widen_kv)
    x = np.log(np.array(ratios, dtype=float))
    out = {}
    for key in data[ratios[0]]:
        ys = [seed_mean(key[0], data[r][key]) if key in data[r] else None for r in ratios]
        if all(y is not None and y > 0 for y in ys):
            out[key] = float(np.polyfit(x, np.log(ys), 1)[0])
    return d, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--ratios", type=int, nargs="+", default=[1, 2, 4, 8])
    args = ap.parse_args()
    for opt in (ADAM, SGD):
        for label, widen in READINGS.items():
            d, s = slopes(opt, widen, args.seeds, args.base, tuple(args.ratios))
            init = {n: str(d.params[n].sigma) for n in ("W_k", "W_v", "W_q")}
            print(f"{opt.name:5s} {label:38s} init(derived) {init}")
            print("      " + "  ".join(f"{q[1]} {s.get(q, float('nan')):+.2f}(eng {d.delta.get(q[1])})"
                                       for q in WATCH if q[1] in d.delta))


if __name__ == "__main__":
    main()
