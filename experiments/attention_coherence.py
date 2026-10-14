"""alpha = 1/2 depth coherence on the actual Adam-moved stream (todo P0.7.4, T1): the hypotheses of Lean's
`prenorm_transformer_alpha_half_reduction`, measured on the executed network.

For residual write l (attention or MLP, L_all of them) with branch factor s, base stream h0_l, trained stream h1_l and
init / trained parameters theta0 / theta1: Q_l = s [f(h1; theta0) - f(h0; theta0)] (the init map on the moved input,
`initProp`), P_l = s [f(h1; theta1) - f(h0; theta1)] (the executed prop channel), own_l = s [f(h0; theta1) -
f(h0; theta0)], s_l = h1_l - h0_l. Float64 on the shipped `GraphModel` / `EngineOptimizer` path at imposed alpha = 1/2,
Adam, one batch, optionally with the engine's weight decay (``decay`` = lr wd per step, the same for every group).
Lean's norm mxs is the largest token mean square of one sample; ratios are maximised over samples:

* ``K_Q`` / ``K_P``: max over J of L_all mxs(sum_{l<J} V_l) / sum_{l<J} mxs(s_l) for V = Q / P (hypothesis (a) and the
  prefix bound itself), ``K_Q_L`` / ``K_P_L`` at J = L_all (small J are single-block Lipschitz ratios);
* ``KE`` / ``KE_decay``: L_all^2 max_l mxs(P_l - g Q_l) / mxs(s_l) at g = 1 and at g = P^2, P = (1 - decay)^steps
  (hypothesis (b): k^2 L^2 R);
* ``c2``: max over J of mxs(sum_{l<J} own_l) (hypothesis (c));
* ``b_cum_Q`` / ``b_cum_P``: Lean's cumulative cross coefficient (`prefix_of_cross`) for V = Q / P, the max over
  samples, tokens and J of L_all sum_{j<J} <S_j, V_j>_n / sum_{j<J} sqrt(mxs s_j) sqrt(ms S_j), S_j = sum_{l<j} V_l at
  the token (its maximum sits at small J, where finite-width fluctuations scale like sqrt(L)); ``b_max``: the per-block
  worst case over the whole batch, max_j L_all <S_j, Q_j> / (|s_j| |S_j|);
* attention writes only, norms over the whole batch, D_l = |s_l|: ``K`` (max over J) and ``K_L`` of
  L |sum_{l<J} Q_l|^2 / sum_{l<J} D_l^2, ``null`` (mean K_L with random signs on the Q_l), ``lam`` = L lambda_max(B)
  with B_ij = <Q_i, Q_j> / (D_i D_j), ``control`` (K with every write's init map replaced by write 0's: coherent when
  the stream changes are aligned across depth; a detector check).

    python -m experiments.attention_coherence --widths 64 128 --depths 4 8 16 32 64 --steps 1 3 [--decay 0.1]
"""
from __future__ import annotations

import argparse
import json

import torch

from experiments.depth_coherence import BASES, build, make_batch, read, stepper, units

ATTN = "res_attn"
SIGN_DRAWS = 64


def changes(model, batch, us):
    """Per write: Q_l, P_l, own_l, the control (write 0's init map on the same inputs) and s_l, each stacked to
    (writes, samples, positions, features)."""
    old = read(model, batch, lambda name, layer: layer)
    new = read(model, batch, lambda name, layer: None)

    def stream_in(rec, k):
        return rec[us[0].residual.inputs[0].name][0] if k == 0 else rec[us[k - 1].residual.output.name][us[k - 1].layer]

    out = {key: [] for key in ("Q", "P", "own", "C", "S")}
    for k, u in enumerate(us):
        name, i, s = u.residual.inputs[1].name, u.layer, model.factor(u.residual)

        def own(src, rest):
            return lambda n, layer: src if (n in u.params and layer == i) else rest(layer)
        trained_at_base = read(model, batch, own(None, lambda layer: layer))[name][i]
        out["Q"].append(s * (read(model, batch, own(i, lambda layer: None))[name][i] - old[name][i]))
        out["P"].append(s * (new[name][i] - trained_at_base))
        out["own"].append(s * (trained_at_base - old[name][i]))
        out["C"].append(s * (read(model, batch, own(0, lambda layer: None))[name][i]
                             - read(model, batch, own(0, lambda layer: layer))[name][i]))
        out["S"].append(stream_in(new, k) - stream_in(old, k))
    return {key: torch.stack(v) for key, v in out.items()}


def prefix_ratio(V, D2):
    """L |sum_{l<J} V_l|^2 / sum_{l<J} D2_l for every J, V of shape (L, dim)."""
    return len(V) * V.cumsum(0).norm(dim=1).square() / D2.cumsum(0)


def mxs(X):
    """The largest token mean square per sample, X of shape (..., samples, positions, features)."""
    return X.square().mean(-1).amax(-1)


def cross_coefficients(Q, D2):
    """L <S_j, Q_j> / (D_j |S_j|) for j >= 1, S_j = sum_{l<j} Q_l, Q of shape (L, dim)."""
    S = Q.cumsum(0)[:-1]
    return len(Q) * (S * Q[1:]).sum(1) / (D2[1:].sqrt() * S.norm(dim=1))


def cumulative_cross(V, s_mxs):
    """Max over samples, tokens and J >= 2 of L sum_{j<J} <S_j, V_j>_n / sum_{j<J} sqrt(mxs s_j) sqrt(ms S_j), V of shape
    (L, samples, positions, features), s_mxs of shape (L, samples)."""
    S = V.cumsum(0) - V
    num = (S * V).mean(-1).cumsum(0)
    den = (s_mxs.sqrt()[..., None] * S.square().mean(-1).sqrt()).cumsum(0)
    return (len(V) * num[1:] / den[1:]).amax().item()


def measure(width: int, depth: int, seed: int, steps: int, lr: float, decay: float = 0.0) -> dict:
    """The statistics of the module docstring after ``steps`` Adam steps on one batch."""
    model, optimizer = build("transformer", "B", "adam", depth, seed, width=width / BASES["transformer"]["d_model"])
    batch = make_batch("transformer", 8, 1000 + seed)
    step = stepper(model, optimizer, lr, decay / lr if decay else None)
    for _ in range(steps):
        step(batch)
    us = units(model)
    ch = changes(model, batch, us)
    n_all = len(us)
    s_mxs = mxs(ch["S"]).cumsum(0)

    def prefix_mxs(V):
        return n_all * mxs(V.cumsum(0)) / s_mxs

    def remainder(g):
        return n_all ** 2 * (mxs(ch["P"] - g * ch["Q"]) / mxs(ch["S"])).amax().item()

    b = cross_coefficients(ch["Q"].flatten(1), ch["S"].flatten(1).square().sum(1))
    attn = [k for k, u in enumerate(us) if u.residual.output.name == ATTN]
    if not attn:
        raise ValueError(f"no residual write named {ATTN!r}")
    Q, C = ch["Q"][attn].flatten(1), ch["C"][attn].flatten(1)
    D2 = ch["S"][attn].flatten(1).square().sum(1)
    L = len(attn)
    B = Q @ Q.T / D2.sqrt().outer(D2.sqrt())
    signs = torch.randint(0, 2, (SIGN_DRAWS, L, 1), generator=torch.Generator().manual_seed(seed)).to(Q.dtype) * 2 - 1
    K_Q, K_P = prefix_mxs(ch["Q"]), prefix_mxs(ch["P"])
    return {"width": width, "L": L, "seed": seed, "steps": steps, "lr": lr, "decay": decay,
            "K_Q": K_Q.amax().item(), "K_Q_L": K_Q[-1].amax().item(), "K_P": K_P.amax().item(),
            "K_P_L": K_P[-1].amax().item(), "KE": remainder(1.0), "KE_decay": remainder((1 - decay) ** (2 * steps)),
            "c2": mxs(ch["own"].cumsum(0)).amax().item(), "b_max": b.max().item(),
            "b_cum_Q": cumulative_cross(ch["Q"], mxs(ch["S"])), "b_cum_P": cumulative_cross(ch["P"], mxs(ch["S"])),
            "K": prefix_ratio(Q, D2).max().item(), "K_L": prefix_ratio(Q, D2)[-1].item(),
            "null": torch.stack([prefix_ratio(e * Q, D2)[-1] for e in signs]).mean().item(),
            "lam": L * torch.linalg.eigvalsh(B)[-1].item(), "control": prefix_ratio(C, D2).max().item(),
            "disp": mxs(ch["S"][-1]).amax().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=int, nargs="+", default=[64])
    p.add_argument("--depths", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    p.add_argument("--steps", type=int, nargs="+", default=[1])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--decay", type=float, default=0.0)
    args = p.parse_args()
    for width in args.widths:
        for steps in args.steps:
            for depth in args.depths:
                for seed in args.seeds:
                    print(json.dumps(measure(width, depth, seed, steps, args.lr, args.decay)), flush=True)


if __name__ == "__main__":
    main()
