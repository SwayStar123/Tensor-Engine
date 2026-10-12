"""Nondegenerate attention logits against non-laziness when head_dim grows (todo: desiderata priority).

One pre-norm attention + MLP layer (`tests.tp_models.attention_graph(scale_heads=False)`: 2 heads, head_dim grows with
width), trained by the shipped path (`derive_for` -> `parameterize` -> `GraphModel` + `EngineOptimizer`, via
`tp.finite.finite_trace`) for a few steps at width ratios r, several seeds. Four parameterizations:

  A   the engine's derivation (muP: scores multiplier n^-1, init scores vanish like n^-1/2);
  B   the engine's derivation with the scores required to be unit at init (`Graph.require_unit`): multiplier n^-1/2,
      and the solver lowers the lr of W_q, W_k *and* of the embedding and the attention norm's gain;
  B'  B with the embedding and ln_attn rules of A (only W_q, W_k compensated);
  SP  A with B's scores multiplier n^-1/2 (1/sqrt(d) attention with muP learning rates).

Pre-registered predictions (log-log slope against r, from step 2 on; step 1 is the onset, not decisive). Null: the
init RMS of W_v's output, Theta(1) by construction (slope 0); its seed spread calibrates the slopes.

  A:   init scores -1/2; change of the scores 0; relative change of q and of the embedding 0.
  B:   init scores 0; change of the scores 0; relative change of q -1/2 and of the embedding -1/2 (a lazy stream).
  B':  change of the scores +1/2 (the stream's update aligns q with k through W_q's init: backward alignment).
  SP:  change of the scores +1/2 (TP5's LLN argument).

    python -m experiments.attention_desiderata [--opts sgd adam muon] [--ratios 1 4 16 64] [--seeds 3] [--steps 4] [--lr]
"""
from __future__ import annotations

import argparse
import copy
import re

import numpy as np
import torch

from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.finite import finite_trace, rms
from experiments.unit_scores_widths import float64_inputs
from tests.tp_models import attention_graph, unit

OPTS = {"sgd": SGD, "adam": ADAM, "muon": MUON}
LR = {"sgd": 0.5, "adam": 0.02, "muon": 0.02}
BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
STREAM = ("embed", "ln_attn")       # the parameters upstream of the attention that B lowers
PREDICTED = {   # slope per statistic, from step 2 on
    "A": {"null": 0.0, "init": -0.5, "change": 0.0, "q": 0.0, "embed": 0.0},
    "B": {"null": 0.0, "init": 0.0, "change": 0.0, "q": -0.5, "embed": -0.5},
    "B'": {"null": 0.0, "change": 0.5},
    "SP": {"null": 0.0, "change": 0.5},
}


def conditions(opt):
    """(graph, derivation, rules) per condition."""
    o = OPTS[opt]
    plain, unit_graph = attention_graph(scale_heads=False), unit(lambda: attention_graph(scale_heads=False), "scores")()
    da, db = derive_for(plain, o), derive_for(unit_graph, o)
    ra, rb = parameterize(da, o), parameterize(db, o)
    sp = copy.copy(da)
    sp.factors = {**da.factors, "scores": db.factors["scores"]}
    return {"A": (plain, da, ra), "B": (unit_graph, db, rb), "B'": (unit_graph, db, {**rb, **{k: ra[k] for k in STREAM}}),
            "SP": (plain, sp, ra)}


def data():
    gen = torch.Generator().manual_seed(0)
    return torch.randint(0, 16, (2, 4), generator=gen), torch.randint(0, 16, (2, 4), generator=gen)


def stats(values, steps):
    """Init RMS of the scores; RMS of their change since init per step; relative change of q and of the embedding's
    output at each step."""
    def v(t, name):
        return values[t][(name, 0)]

    def rel(t, name):
        return rms(v(t, name) - v(0, name)) / rms(v(0, name))

    return {"null": rms(v(0, "W_v")), "init": rms(v(0, "scores")),
            **{f"change{t}": rms(v(t, "scores") - v(0, "scores")) for t in range(1, steps + 1)},
            **{f"q{t}": rel(t, "W_q") for t in range(1, steps + 1)},
            **{f"embed{t}": rel(t, "embed") for t in range(1, steps + 1)}}


def slope(rs, ys):
    return float(np.polyfit(np.log(rs), np.log(ys), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", nargs="+", default=list(OPTS))
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--lr", type=float, help="base lr for every optimizer (default: LR)")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    float64_inputs()
    tokens, targets = data()
    rs = np.array(args.ratios)
    for opt in args.opts:
        for name, (g, d, rules) in conditions(opt).items():
            runs = {r: [stats(finite_trace(g, d, rules, OPTS[opt], BASE, {"width": float(r)}, tokens, targets,
                                           args.steps, base_lr=args.lr or LR[opt], base_eps=BASE_EPS, seed=s)["values"], args.steps)
                        for s in range(args.seeds)] for r in rs}
            print(f"\n== {opt} {name}   (mean over {args.seeds} seeds; slope: mean +- sd over seeds, all widths | last two)")
            for key in runs[rs[0]][0]:
                ys = np.array([[run[key] for run in runs[r]] for r in rs])       # widths x seeds
                per_seed = [slope(rs, ys[:, s]) for s in range(args.seeds)]
                tail = [slope(rs[-2:], ys[-2:, s]) for s in range(args.seeds)]
                base, step = re.fullmatch(r"([a-z]+)(\d*)", key).groups()
                want = PREDICTED[name].get(base) if not step or int(step) >= 2 else None
                print(f"  {key:8s} " + " ".join(f"{y:10.4g}" for y in ys.mean(1)) +
                      f"   slope {np.mean(per_seed):+.2f} +- {np.std(per_seed):.2f} | {np.mean(tail):+.2f} +- {np.std(tail):.2f}"
                      + ("" if want is None else f"   predicted {want:+.1f}"), flush=True)


if __name__ == "__main__":
    main()
