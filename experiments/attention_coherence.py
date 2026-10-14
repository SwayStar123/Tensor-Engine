"""alpha = 1/2 depth coherence on the actual Adam-moved stream (todo P0.7.4, T1): the hypotheses of Lean's
`prenorm_transformer_alpha_half_trained` and the conditions it can be reduced to, measured on the executed network.

For residual write l (attention or MLP, L_all of them) with branch factor s, base stream h0_l, trained stream h1_l and
init / trained parameters theta0 / theta1: Q_l = s [f(h1; theta0) - f(h0; theta0)] (the init map on the moved input,
`initProp`), P_l = s [f(h1; theta1) - f(h0; theta1)] (the executed prop channel, `PNTf.prop`), the own change
s [f(h0; theta1) - f(h0; theta0)] split as Lean's channels: shared (only the output-side parameters `SHARED` trained)
and local (the rest), and s_l = h1_l - h0_l. Float64 on the shipped `GraphModel` / `EngineOptimizer` path at imposed
alpha = 1/2, Adam, one batch, optionally with the engine's weight decay (``decay`` = lr wd per step; the engine's rules
give every group the same product). mxs is the largest token mean square of one sample; ratios are maximised over
samples, and L_all counts all writes:

* ``K_P`` / ``K_Q``: max over J of L_all mxs(sum_{l<J} V_l) / sum_{l<J} mxs(s_l) for V = P (the prefix hypothesis) / Q,
  and ``K_P_L`` / ``K_Q_L`` at J = L_all (small J are single-block Lipschitz ratios);
* ``c2``: max over J of mxs(sum_{l<J} shared_l) + mxs(sum_{l<J} local_l) (the own-sum hypothesis);
* ``KE`` / ``KE_decay``: L_all^2 max_l mxs(P_l - g Q_l) / mxs(s_l) at g = 1 and g = (1 - decay)^(2 steps) (the
  remainder bound of `prenorm_transformer_alpha_half_reduction`);
* ``b_cum_P`` / ``b_cum_Q``: the cumulative cross coefficient of `prefix_of_cross`, the max over samples, tokens and
  J >= 2 of L_all sum_{j<J} <S_j, V_j>_n / sum_{j<J} sqrt(mxs s_j) sqrt(ms S_j) (S_j = sum_{l<j} V_l at the token), and
  ``b_cum_J`` the J of P's maximum; ``b_max``: the per-block worst case over the whole batch,
  max_j L_all <S_j, Q_j> / (|s_j| |S_j|);
* attention writes only (L_attn of them), norms over the whole batch, D_l = |s_l|: ``K`` (max over J) and ``K_L`` of
  L_attn |sum_{l<J} Q_l|^2 / sum_{l<J} D_l^2, ``null`` (mean K_L with random signs on the Q_l), ``lam`` =
  L_attn lambda_max(B) with B_ij = <Q_i, Q_j> / (D_i D_j), ``control`` (K with every write's init map replaced by write
  0's: coherent when the stream changes are aligned across depth; a detector check).

    python -m experiments.attention_coherence --widths 64 128 --depths 4 8 16 32 64 --steps 1 3 [--decay 0.1]
"""
from __future__ import annotations

import argparse
import json

import torch

from experiments.depth_coherence import BASES, build, make_batch, read, stepper, units

ATTN = "res_attn"
SHARED = frozenset({"W_o", "W_v", "W_up", "W_down", "ln_mlp"})   # Lean's shared channel: attention's O, V; the MLP
SIGN_DRAWS = 64


def changes(model, batch, us):
    """Per write: Q, P, the shared and local own changes, the control (write 0's init map on the same inputs) and s,
    each stacked to (writes, samples, positions, features)."""
    old = read(model, batch, lambda name, layer: layer)
    new = read(model, batch, lambda name, layer: None)

    def stream_in(rec, k):
        return rec[us[0].residual.inputs[0].name][0] if k == 0 else rec[us[k - 1].residual.output.name][us[k - 1].layer]

    out = {key: [] for key in ("Q", "P", "shared", "local", "C", "S")}
    for k, u in enumerate(us):
        name, i, s = u.residual.inputs[1].name, u.layer, model.factor(u.residual)

        def own(src, rest):
            return lambda n, layer: src(n) if (n in u.params and layer == i) else rest(layer)
        trained_at_base = read(model, batch, own(lambda n: None, lambda layer: layer))[name][i]
        shared_at_base = read(model, batch, own(lambda n: None if n in SHARED else i, lambda layer: layer))[name][i]
        out["Q"].append(s * (read(model, batch, own(lambda n: i, lambda layer: None))[name][i] - old[name][i]))
        out["P"].append(s * (new[name][i] - trained_at_base))
        out["shared"].append(s * (shared_at_base - old[name][i]))
        out["local"].append(s * (trained_at_base - shared_at_base))
        out["C"].append(s * (read(model, batch, own(lambda n: 0, lambda layer: None))[name][i]
                             - read(model, batch, own(lambda n: 0, lambda layer: layer))[name][i]))
        out["S"].append(stream_in(new, k) - stream_in(old, k))
    return {key: torch.stack(v) for key, v in out.items()}


def mxs(X):
    """The largest token mean square per sample, X of shape (..., samples, positions, features)."""
    return X.square().mean(-1).amax(-1)


def prefix_ratio(V, D2):
    """L |sum_{l<J} V_l|^2 / sum_{l<J} D2_l for every J, V of shape (L, dim)."""
    return len(V) * V.cumsum(0).norm(dim=1).square() / D2.cumsum(0)


def prefix_mxs(V, S):
    """L mxs(sum_{l<J} V_l) / sum_{l<J} mxs(S_l) per J and sample, V and S of shape (L, samples, positions, features)."""
    return len(V) * mxs(V.cumsum(0)) / mxs(S).cumsum(0)


def remainder(P, Q, S, g):
    """L^2 max over writes and samples of mxs(P_l - g Q_l) / mxs(S_l)."""
    return len(P) ** 2 * (mxs(P - g * Q) / mxs(S)).amax().item()


def own_sums(shared, local):
    """Max over J and samples of mxs(sum_{l<J} shared_l) + mxs(sum_{l<J} local_l)."""
    return (mxs(shared.cumsum(0)) + mxs(local.cumsum(0))).amax().item()


def cross_coefficients(Q, D2):
    """L <S_j, Q_j> / (D_j |S_j|) for j >= 1, S_j = sum_{l<j} Q_l, Q of shape (L, dim)."""
    S = Q.cumsum(0)[:-1]
    return len(Q) * (S * Q[1:]).sum(1) / (D2[1:].sqrt() * S.norm(dim=1))


def cumulative_cross(V, s_mxs):
    """(max, its J) over samples, tokens and J >= 2 of L sum_{j<J} <S_j, V_j>_n / sum_{j<J} sqrt(mxs s_j) sqrt(ms S_j),
    V of shape (L, samples, positions, features), s_mxs of shape (L, samples)."""
    S = V.cumsum(0) - V
    num = (S * V).mean(-1).cumsum(0)
    den = (s_mxs.sqrt()[..., None] * S.square().mean(-1).sqrt()).cumsum(0)
    best = (len(V) * num[1:] / den[1:]).flatten(1).max(1).values
    return best.max().item(), int(best.argmax()) + 2


def measure(width: int, depth: int, seed: int, steps: int, lr: float, decay: float = 0.0) -> dict:
    """The statistics of the module docstring after ``steps`` Adam steps on one batch."""
    model, optimizer = build("transformer", "B", "adam", depth, seed, width=width / BASES["transformer"]["d_model"])
    batch = make_batch("transformer", 8, 1000 + seed)
    step = stepper(model, optimizer, lr, decay / lr if decay else None)
    for _ in range(steps):
        step(batch)
    us = units(model)
    ch = changes(model, batch, us)
    b = cross_coefficients(ch["Q"].flatten(1), ch["S"].flatten(1).square().sum(1))
    b_cum_P, b_cum_J = cumulative_cross(ch["P"], mxs(ch["S"]))
    attn = [k for k, u in enumerate(us) if u.residual.output.name == ATTN]
    if not attn:
        raise ValueError(f"no residual write named {ATTN!r}")
    Q, C = ch["Q"][attn].flatten(1), ch["C"][attn].flatten(1)
    D2 = ch["S"][attn].flatten(1).square().sum(1)
    L = len(attn)
    B = Q @ Q.T / D2.sqrt().outer(D2.sqrt())
    signs = torch.randint(0, 2, (SIGN_DRAWS, L, 1), generator=torch.Generator().manual_seed(seed)).to(Q.dtype) * 2 - 1
    K_Q, K_P = prefix_mxs(ch["Q"], ch["S"]), prefix_mxs(ch["P"], ch["S"])
    return {"width": width, "L": L, "seed": seed, "steps": steps, "lr": lr, "decay": decay,
            "K_P": K_P.amax().item(), "K_P_L": K_P[-1].amax().item(), "K_Q": K_Q.amax().item(),
            "K_Q_L": K_Q[-1].amax().item(), "c2": own_sums(ch["shared"], ch["local"]),
            "KE": remainder(ch["P"], ch["Q"], ch["S"], 1.0),
            "KE_decay": remainder(ch["P"], ch["Q"], ch["S"], (1 - decay) ** (2 * steps)),
            "b_cum_P": b_cum_P, "b_cum_J": b_cum_J, "b_cum_Q": cumulative_cross(ch["Q"], mxs(ch["S"]))[0],
            "b_max": b.max().item(), "K": prefix_ratio(Q, D2).max().item(), "K_L": prefix_ratio(Q, D2)[-1].item(),
            "null": torch.stack([prefix_ratio(e * Q, D2)[-1] for e in signs]).mean().item(),
            "lam": L * torch.linalg.eigvalsh(B)[-1].item(), "control": prefix_ratio(C, D2).max().item()}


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
