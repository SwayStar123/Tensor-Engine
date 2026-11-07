"""Measure the alpha=1/2 prefix, own-channel, remainder, cross, and rank-obstruction statistics on the shipped Adam
transformer; see ``prenorm_transformer_alpha_half_trained`` and the 2026-10-14 finding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.depth_coherence import BASES, build, make_batch, read, stepper, units
from tensor_engine.primitives import of

SIGN_DRAWS = 64


def _ops_from(tensor):
    """Branch ops upstream of ``tensor``, stopping at the residual stream."""
    result, todo = set(), [tensor]
    while todo:
        op = todo.pop().producer
        if op is None or op in result or of(op).stream_role is not None:
            continue
        result.add(op)
        todo.extend(op.inputs)
    return result


def _depends_on(tensor, source, allowed):
    if tensor is source:
        return True
    op = tensor.producer
    return op in allowed and any(_depends_on(x, source, allowed) for x in op.inputs)


def _first_parameter_ops(tensor, allowed):
    op = tensor.producer
    if op not in allowed:
        return set()
    if op.param is not None:
        return {op}
    return set().union(*(_first_parameter_ops(x, allowed) for x in op.inputs))


def channels(unit):
    """Return (is attention write, shared parameters), derived from primitive dataflow."""
    branch = unit.residual.inputs[1]
    ops = _ops_from(branch)
    attends = [op for op in ops if op.kind == "attend"]
    if not attends:
        return False, unit.params
    if len(attends) != 1 or len(attends[0].inputs) != 2:
        raise ValueError(f"{unit.residual.output.name}: expected exactly one binary attend op in the residual branch")
    attend = attends[0]
    downstream = {op for op in ops if op.param is not None and _depends_on(op.output, attend.output, ops)}
    value_ops = _first_parameter_ops(attend.inputs[1], ops)
    shared_ops = downstream | value_ops
    shared = {op.param.name for op in shared_ops}
    uses = {op.param.name for op in ops if op.param is not None}
    local_uses = {op.param.name for op in ops if op.param is not None and op not in shared_ops}
    if not shared or not local_uses or shared & local_uses or shared | local_uses != uses or uses != set(unit.params):
        raise ValueError(
            f"{unit.residual.output.name}: residual branch cannot be mapped to shared/local attention channels"
        )
    return True, frozenset(shared)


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
        _, shared_params = channels(u)

        def own(src, rest):
            return lambda n, layer: src(n) if (n in u.params and layer == i) else rest(layer)
        trained_at_base = read(model, batch, own(lambda n: None, lambda layer: layer))[name][i]
        shared_at_base = read(model, batch, own(lambda n: None if n in shared_params else i, lambda layer: layer))[name][i]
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


def ratio(num, den):
    """Divide nonnegative-denominator bounds, with 0/0 = 0 and nonzero/0 = signed infinity."""
    out = torch.empty_like(num)
    nonzero = den != 0
    out[nonzero] = num[nonzero] / den[nonzero]
    out[~nonzero] = torch.sign(num[~nonzero]) * torch.inf
    out[~nonzero & (num == 0)] = 0
    return out


def prefix_ratio(V, D2):
    """L |sum_{l<J} V_l|^2 / sum_{l<J} D2_l for every J, V of shape (L, dim)."""
    return len(V) * ratio(V.cumsum(0).norm(dim=1).square(), D2.cumsum(0))


def prefix_mxs(V, S):
    """L mxs(sum_{l<J} V_l) / sum_{l<J} mxs(S_l) per J and sample, V and S of shape (L, samples, positions, features)."""
    return len(V) * ratio(mxs(V.cumsum(0)), mxs(S).cumsum(0))


def remainder(P, Q, S, g):
    """L^2 max over writes and samples of mxs(P_l - g Q_l) / mxs(S_l)."""
    return len(P) ** 2 * ratio(mxs(P - g * Q), mxs(S)).amax().item()


def own_sums(shared, local):
    """Max over J and samples of mxs(sum_{l<J} shared_l) + mxs(sum_{l<J} local_l)."""
    return (mxs(shared.cumsum(0)) + mxs(local.cumsum(0))).amax().item()


def cross_coefficients(Q, D2):
    """L <S_j, Q_j> / (D_j |S_j|) for j >= 1, S_j = sum_{l<j} Q_l, Q of shape (L, dim)."""
    S = Q.cumsum(0)[:-1]
    return len(Q) * ratio((S * Q[1:]).sum(1), D2[1:].sqrt() * S.norm(dim=1))


def gram_certificate(Q, D2):
    """Depth-scaled top eigenvalue of the normalized Gram matrix on displaced rows."""
    if (D2 < 0).any():
        raise ValueError("Gram certificate requires nonnegative squared displacements")
    displaced = D2 > 0
    invalid = ~displaced & (Q != 0).any(dim=1)
    if invalid.any():
        rows = invalid.nonzero().flatten().tolist()
        raise ValueError(f"Gram certificate undefined for nonzero Q with zero displacement at rows {rows}")
    if not displaced.any():
        return 0.0
    normalized = Q[displaced] / D2[displaced].sqrt()[:, None]
    return len(Q) * torch.linalg.eigvalsh(normalized @ normalized.T)[-1].item()


def cumulative_cross(V, s_mxs):
    """(max, its J) over samples, tokens and J >= 2 of L sum_{j<J} <S_j, V_j>_n / sum_{j<J} sqrt(mxs s_j) sqrt(ms S_j),
    V of shape (L, samples, positions, features), s_mxs of shape (L, samples)."""
    S = V.cumsum(0) - V
    num = (S * V).mean(-1).cumsum(0)
    den = (s_mxs.sqrt()[..., None] * S.square().mean(-1).sqrt()).cumsum(0)
    best = (len(V) * ratio(num[1:], den[1:])).flatten(1).max(1).values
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
    attn = [k for k, u in enumerate(us) if channels(u)[0]]
    if not attn:
        raise ValueError("no residual write containing an attend primitive")
    Q, C = ch["Q"][attn].flatten(1), ch["C"][attn].flatten(1)
    D2 = ch["S"][attn].flatten(1).square().sum(1)
    L = len(attn)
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
            "lam": gram_certificate(Q, D2), "control": prefix_ratio(C, D2).max().item()}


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
