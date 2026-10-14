"""alpha = 1/2 depth coherence of the init maps on the actual Adam-moved stream (todo P0.7.4, T1).

For residual write l with branch factor s, Q_l = s [f_l(h1_l; theta0_l) - f_l(h0_l; theta0_l)] (the init map on the
moved input, `depth_coherence.decompose`'s prop0; `initProp` of Lean's `HalfStack.lean`) and s_l = h1_l - h0_l (the
stream change at its input). Float64 on the shipped `GraphModel` / `EngineOptimizer` path at imposed alpha = 1/2, Adam
without weight decay, one batch:

* attention writes only (L of them), norms over all samples, positions and features, D_l = |s_l|:
  ``K`` = max over partial depths J of L |sum_{l<J} Q_l|^2 / sum_{l<J} D_l^2 and ``K_L`` its value at J = L;
  ``lam`` = L lambda_max(B), B_ij = <Q_i, Q_j> / (D_i D_j); ``diag`` = L max_l B_ll;
  ``null`` = mean K_L with independent random signs on the Q_l (cross terms removed: the incoherent reference);
  ``control`` = K with every write's init map replaced by write 0's on the same inputs (coherent when the stream
  changes are aligned across depth, as at small lr: a detector check);
* every write, attention and MLP (L_all of them), in Lean's norm (`Prefix`): ``K_mxs`` = max over samples and J of
  L_all mxs(sum_{l<J} Q_l) / sum_{l<J} mxs(s_l), mxs the largest token mean square of one sample, and ``K_mxs_L`` its
  value at J = L_all (small J are single-block Lipschitz ratios).

    python -m experiments.attention_coherence --widths 64 128 --depths 4 8 16 32 64 --steps 1 3
"""
from __future__ import annotations

import argparse
import json

import torch

from experiments.depth_coherence import BASES, build, make_batch, read, stepper, units

ATTN = "res_attn"
SIGN_DRAWS = 64


def changes(model, batch, us):
    """Per write: Q_l, the control (write 0's init map on the same inputs) and s_l, each (samples, positions, features)."""
    old = read(model, batch, lambda name, layer: layer)
    new = read(model, batch, lambda name, layer: None)

    def stream_in(rec, k):
        return rec[us[0].residual.inputs[0].name][0] if k == 0 else rec[us[k - 1].residual.output.name][us[k - 1].layer]

    Q, C, S = [], [], []
    for k, u in enumerate(us):
        name, i, s = u.residual.inputs[1].name, u.layer, model.factor(u.residual)

        def own(src, rest):
            return lambda n, layer: src if (n in u.params and layer == i) else rest(layer)
        Q.append(s * (read(model, batch, own(i, lambda layer: None))[name][i] - old[name][i]))
        C.append(s * (read(model, batch, own(0, lambda layer: None))[name][i]
                      - read(model, batch, own(0, lambda layer: layer))[name][i]))
        S.append(stream_in(new, k) - stream_in(old, k))
    return torch.stack(Q), torch.stack(C), torch.stack(S)


def prefix_ratio(V, D2):
    """L |sum_{l<J} V_l|^2 / sum_{l<J} D2_l for every J, V of shape (L, dim)."""
    return len(V) * V.cumsum(0).norm(dim=1).square() / D2.cumsum(0)


def mxs(X):
    """The largest token mean square per sample, X of shape (..., samples, positions, features)."""
    return X.square().mean(-1).amax(-1)


def measure(width: int, depth: int, seed: int, steps: int, lr: float) -> dict:
    """The statistics of the module docstring after ``steps`` Adam steps on one batch."""
    model, optimizer = build("transformer", "B", "adam", depth, seed, width=width / BASES["transformer"]["d_model"])
    batch = make_batch("transformer", 8, 1000 + seed)
    step = stepper(model, optimizer, lr)
    for _ in range(steps):
        step(batch)
    us = units(model)
    Qs, Cs, Ss = changes(model, batch, us)
    attn = [k for k, u in enumerate(us) if u.residual.output.name == ATTN]
    if not attn:
        raise ValueError(f"no residual write named {ATTN!r}")
    Q, C = Qs[attn].flatten(1), Cs[attn].flatten(1)
    D2 = Ss[attn].flatten(1).square().sum(1)
    L = len(attn)
    B = Q @ Q.T / D2.sqrt().outer(D2.sqrt())
    gen = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (SIGN_DRAWS, L, 1), generator=gen).to(Q.dtype) * 2 - 1
    K_mxs = len(us) * mxs(Qs.cumsum(0)) / mxs(Ss).cumsum(0)
    return {"width": width, "L": L, "seed": seed, "steps": steps, "lr": lr, "K": prefix_ratio(Q, D2).max().item(),
            "K_L": prefix_ratio(Q, D2)[-1].item(), "lam": L * torch.linalg.eigvalsh(B)[-1].item(),
            "diag": L * B.diagonal().max().item(),
            "null": torch.stack([prefix_ratio(e * Q, D2)[-1] for e in signs]).mean().item(),
            "control": prefix_ratio(C, D2).max().item(),
            "K_mxs": K_mxs.amax().item(), "K_mxs_L": K_mxs[-1].amax().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--widths", type=int, nargs="+", default=[64])
    p.add_argument("--depths", type=int, nargs="+", default=[4, 8, 16, 32, 64])
    p.add_argument("--steps", type=int, nargs="+", default=[1])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--lr", type=float, default=0.003)
    args = p.parse_args()
    for width in args.widths:
        for steps in args.steps:
            for depth in args.depths:
                for seed in args.seeds:
                    print(json.dumps(measure(width, depth, seed, steps, args.lr)), flush=True)


if __name__ == "__main__":
    main()
