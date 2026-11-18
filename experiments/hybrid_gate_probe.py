"""Why the hybrid's expert w_gate / w_in init carries granularity^-1/2.

`engine`: the built shares (`Assumptions.propagation`) and notes the Adam derivation read for every expert / mixer use.
`measure`: executed, at init, one SGD and one Adam (sign) step on w_down alone: for each token's selected experts j, the
share of the latent change dz in w_gate[j]'s row space, s2 = |P_j dz|^2 / |dz|^2 (a random direction: ff / latent =
1 / g), and the gain ratio r2 = |W_j dz|^2 / (|W_j|_F^2 |dz|^2 / latent) (CLT: 1; the whole change built: ~g).

    python -m experiments.hybrid_gate_probe engine
    python -m experiments.hybrid_gate_probe measure
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.models.kimi import LatentMoE

WIDTH, TOKENS, SEEDS, GRANULARITIES = 256, 256, 3, (1, 2, 4, 8)


def engine():
    from experiments.hybrid_demo import AXES, SEQ, VOCAB, Hybrid
    from tensor_engine import ADAM, derive_for, trace
    torch.manual_seed(0)
    traced = trace(lambda **kw: Hybrid(**kw), lambda m: (torch.randint(0, VOCAB, (2, SEQ)),), None, {"idx": "BT"},
                   axes=AXES)
    d = derive_for(traced.graph, ADAM)
    shares = dict(d.assumptions.propagation.shares)
    print("propagation default:", d.assumptions.propagation.default)
    for use, change in sorted(d.built_changes.items()):
        weight = d.graph.tensors[use].producer.param.name
        if "blocks.0.0" in weight:
            print(f"use {use} (weight {weight}): share {shares.get(use, 'default')}, change {change},"
                  f" capped {d.capped_shares.get(use)}")
    for name in ("blocks.0.0.moe.w_gate", "blocks.0.0.moe.w_in", "blocks.0.0.moe.w_out", "blocks.0.0.mixer.wq"):
        print(f"{name}: sigma {d.params[name].sigma}")
    for note in d.joint_optimality_unchecked:
        if "moe.w_" in note.reason or any("moe.w_" in o for o in note.owners or ()):
            print(f"note [{note.kind}]: {note.reason[:400]}")


def step_shares(g: int, seed: int, sign: bool) -> tuple[float, float]:
    """Mean s2 and r2 over every (token, selected expert) of one w_down step."""
    torch.manual_seed(seed)
    moe = LatentMoE(WIDTH, 4, g)
    x = torch.nn.functional.rms_norm(torch.randn(TOKENS, WIDTH), (WIDTH,))
    readout = torch.randn(TOKENS, WIDTH)
    (moe(x[None]) * readout).sum().backward()
    grad = moe.w_down.weight.grad
    dz = -(grad.sign() if sign else grad / grad.abs().max()) @ x.T            # (latent, tokens)
    selected = torch.topk(torch.sigmoid(moe.router(x)) + moe.balance, moe.k, dim=-1).indices
    latent = dz.shape[0]
    s2, r2 = [], []
    with torch.no_grad():
        for t in range(TOKENS):
            v = dz[:, t]
            for j in selected[t].tolist():
                w = moe.w_gate[j]                                            # (ff, latent)
                q, _ = torch.linalg.qr(w.T)                                  # orthonormal basis of its row space
                s2.append(float((q.T @ v).square().sum() / v.square().sum()))
                r2.append(float((w @ v).square().sum() / (w.square().sum() * v.square().sum() / latent)))
    return sum(s2) / len(s2), sum(r2) / len(r2)


def measure():
    for sign in (False, True):
        print(f"== {'Adam step 1 (sign)' if sign else 'SGD'} on w_down; width {WIDTH}, {TOKENS} tokens, {SEEDS} seeds")
        print("g   k   s2 (random 1/g)   s2*g   r2 (CLT 1, whole-built ~g)")
        rows = []
        for g in GRANULARITIES:
            runs = [step_shares(g, seed, sign) for seed in range(SEEDS)]
            s2 = [s for s, _ in runs]
            r2 = [r for _, r in runs]
            rows.append((g, sum(r2) / SEEDS))
            print(f"{g:<3} {2 * g:<3} {sum(s2) / SEEDS:.4f} ±{(max(s2) - min(s2)) / 2:.4f}   "
                  f"{g * sum(s2) / SEEDS:.3f}   {sum(r2) / SEEDS:.3f} ±{(max(r2) - min(r2)) / 2:.3f}")
        (g0, a), (g1, b) = rows[0], rows[-1]
        print(f"r2 log-slope in g ({g0}..{g1}): {math.log(b / a) / math.log(g1 / g0):.3f} (whole built: 1, CLT: 0)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("engine", "measure"))
    {"engine": engine, "measure": measure}[ap.parse_args().part]()
