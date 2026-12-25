"""Sequence-length exponents of `attn_plain` under independent activations with beta = 1/2 value independence, Adam.

Validates the derived coefficients on the shipped path (GraphModel + EngineOptimizer): init scale of W_v / W_o, size of
the attention output, and its change after one step. Tokens are uniform over ~seq^distinct embeddings (default 1/2), so the
values attention averages have Var(mean) ~ seq^-1/2 (beta = 1/2). Run from a checkout to measure its coefficients.

Also measured: the W_v / W_o gradients' P_eff (`linear_positions` below, the reciprocal mean squared input-gradient
cosine; the graph declares it fixed along seq), the sign law's tested-use ratio at that P_eff, and the two terms of the
attention output's change: the probabilities' change on the values (dP v) and the attention average of W_v's own change
(P own), the latter against a null whose keys' changes are made independent by random signs (a CLT sum: seq^-1/2 of the
change; the engine reads it with the values' common part, seq^-beta/2, `rules.value_change_gains`).

    python -m experiments.attn_seq_nonlazy --out results/attn_seq.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, Assumptions, derive_for, parameterize
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.attend import attend
from tensor_engine.probes import tested_use_noncancellation
from tensor_engine.tp.finite import finite_trace, rms

BASE = {"vocab": 4096, "d_model": 64, "heads": 2, "head_dim": 32}
BASE_SEQ, BATCH = 16, 4
ASSUME = Assumptions(activation_alignment="independent", value_independence="1/2")


def linear_positions(values, signals):
    """Reciprocal mean squared cosine between input rows and their summed-gradient rows."""
    x, g = values.detach().double(), signals.detach().double()
    row_energy = x.square().sum(-1)
    diagonal_energy = row_energy @ g.square().sum(-1)
    if not torch.isfinite(diagonal_energy) or diagonal_energy <= 0:
        raise ValueError("position measurement requires positive finite diagonal gradient energy")
    gradient = g.T @ x
    denominator = row_energy[:, None] * gradient.square().sum(-1)[None, :]
    numerator = (x @ gradient.T).square()
    if not torch.isfinite(denominator).all() or not torch.isfinite(numerator).all():
        raise ValueError("position measurement produced nonfinite energy")
    coherence = (numerator / denominator.masked_fill(denominator == 0, 1)).masked_fill(denominator == 0, 0)
    if not torch.isfinite(coherence).all():
        raise ValueError("position measurement produced nonfinite coherence")
    positions = coherence.mean().reciprocal()
    if not torch.isfinite(positions) and (coherence > 0).any():
        raise ValueError("positive coherence has a nonfinite reciprocal")
    return positions


def stats(seq, seed, steps, lr, distinct, width=1):
    g = M.attention_block()
    g.freeze("W_k")         # its step is not derived along seq (`context_count`): held at init
    d = derive_for(g, ADAM, ASSUME)
    gen = torch.Generator().manual_seed(1000 + seed)
    tokens = torch.randint(0, max(2, round(seq ** distinct)), (BATCH, seq), generator=gen)
    targets = torch.randint(0, BASE["vocab"], (BATCH, seq), generator=gen)
    tr = finite_trace(g, d, parameterize(d, ADAM), ADAM, BASE, {"seq": seq / BASE_SEQ, "width": width}, tokens, targets,
                      steps, base_lr=lr, base_eps=1e-8, seed=seed)
    v, p, grads = tr["values"], tr["params"], tr["grads"][0]
    attn0 = rms(v[0][("attn", 0)])
    a, merge = v[0][("ln", 0)], v[0][("merge", 0)]
    d_v, d_o = p[1]["W_v__0"] - p[0]["W_v__0"], p[1]["W_o__0"] - p[0]["W_o__0"]
    # a parameter's own contribution: its update applied to the input it saw at init
    own_v = torch.einsum("bsd,hkd->bshk", a, d_v)
    own_o = torch.einsum("bsd,ed->bse", merge, d_o)
    flips = torch.randint(0, 2, own_v.shape[:2], generator=gen) * 2.0 - 1
    probs = v[0][("probs", 0)]
    out = {"W_v init std": p[0]["W_v__0"].std().item(), "W_o init std": p[0]["W_o__0"].std().item(),
           "rms W_v out": rms(v[0][("W_v", 0)]), "rms attn": attn0,
           "d attn": rms(v[1][("attn", 0)] - v[0][("attn", 0)]),
           "d attn / attn": rms(v[1][("attn", 0)] - v[0][("attn", 0)]) / attn0,
           "own W_v": rms(own_v), "own W_o": rms(own_o),
           "dP v": rms(attend(v[1][("probs", 0)] - probs, v[0][("W_v", 0)])),
           "P own W_v": rms(attend(probs, own_v)), "P own W_v null": rms(attend(probs, own_v * flips[..., None, None]))}
    for key in ("P own W_v", "P own W_v null"):
        out[key + " / own"] = out[key] / out["own W_v"]
    for name, x, update in (("W_v", a, d_v.flatten(0, 1)), ("W_o", merge, d_o)):
        x = x.reshape(-1, x.shape[-1])
        p_eff = linear_positions(x, grads[(name, 0)].reshape(len(x), -1)).item()
        out[f"P_eff {name}"] = p_eff
        out[f"tested {name}"] = tested_use_noncancellation(update, x, p_eff).item()
    return out


def slope(seqs, ys):
    """Least-squares slope in log seq per seed, mean and standard error over seeds."""
    s = [np.polyfit(np.log(seqs), np.log(y), 1)[0] for y in np.array(ys).T]
    return float(np.mean(s)), float(np.std(s, ddof=1) / np.sqrt(len(s)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, nargs="+", default=[16, 64, 256, 1024])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--distinct", type=float, default=0.5, help="distinct tokens per sequence ~ seq^distinct")
    ap.add_argument("--width", type=float, default=1, help="d_model / 64")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    runs = {s: [stats(s, seed, args.steps, args.lr, args.distinct, args.width) for seed in range(args.seeds)]
            for s in args.seqs}
    out = {}
    for key in runs[args.seqs[0]][0]:
        ys = [[r[key] for r in runs[s]] for s in args.seqs]
        out[key] = slope(args.seqs, ys)
        print(f"{key:16s} " + " ".join(f"{np.mean(y):10.4g}" for y in ys) + "   slope %+.3f +- %.3f" % out[key])
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
