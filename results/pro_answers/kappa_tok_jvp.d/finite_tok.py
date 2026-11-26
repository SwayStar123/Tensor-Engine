"""Finite-width checks of limit_tok.py on the materialised dense Llama (experiments/models/llama.py blocks), float64.

grams: the JVP Gram (1/n) z'^T z' (xi on every occurrence of v), its primal Gram, per seed, at width n.
ab:    a, b of one replica at width n with the limit readout (seeds r0 = 1/K - e_y, reduced classes), the actual Adam first step on
       tok rows (autograd gradient summed per id, psi = G / (|G| + eps), decoupled decay lam), fdot by one JVP of the
       held row along it, a and b by `tp.kappa._Classes`' definitions (b from two particle halves and from the whole),
       and the loss curvature's second-order term g2 = sum_c (pi_c - 1/K) fddot_c (b_loss = b - g2; fddot by a central difference of the JVP).
"""
from __future__ import annotations

import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, "/home/user/wt-tok")
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
from experiments.models.llama import LlamaBlock  # noqa: E402
from limit_tok import Arch, Replica, coincident  # noqa: E402
import numpy as np  # noqa: E402

torch.set_num_threads(2)
DT = torch.float64
NAMES = dict(q="mixer.wq", k="mixer.wk", v="mixer.wv", o="mixer.wo", w1="mlp.w1", w3="mlp.w3", w2="mlp.w2")


def block(n: int, arch: Arch, i: int, gen) -> LlamaBlock:
    blk = LlamaBlock(n, arch.head_dim, True).double()
    with torch.no_grad():
        for key, name in NAMES.items():
            w = blk.get_submodule(name).weight
            w.copy_(torch.randn(w.shape, generator=gen, dtype=DT) * math.sqrt(arch.gains[i][key] / w.shape[1]))
    return blk


def trunk(n: int, arch: Arch, gen) -> list:
    return [block(n, arch, i, gen) for i in range(arch.depth)]


def forward_jvp(blocks, x, dx):
    """(z, z') of the blocks then the final RMS norm at x along dx."""
    with sdpa_kernel(SDPBackend.MATH):      # the fused CPU kernel has no forward AD
        return torch.func.jvp(lambda h: _final(blocks, h), (x,), (dx,))


def _final(blocks, h):
    for b in blocks:
        h = b(h)
    return F.rms_norm(h, (h.shape[-1],))


def second(blocks, x, dx, h: float = 1e-4):
    """z'' of the blocks then the final RMS norm at x along dx (the line x + c dx is straight: fddot = W z''): central
    difference of the exact JVP at step h, O(h^2) (torch has no forward-over-forward AD for silu)."""
    return (forward_jvp(blocks, x + h * dx, dx)[1] - forward_jvp(blocks, x - h * dx, dx)[1]) / (2 * h)


def grams(rows_ids: torch.Tensor, v: int, n: int, arch: Arch, seed: int):
    """(primal Gram, tangent Gram) over the rows' positions (flattened row-major) at width n."""
    gen = torch.Generator().manual_seed(seed)
    vocab = int(rows_ids.max()) + 1
    emb = torch.randn(vocab, n, generator=gen, dtype=DT) * math.sqrt(arch.emb_var)
    xi = torch.randn(n, generator=gen, dtype=DT)
    x = emb[rows_ids]
    dx = (rows_ids == v).to(DT)[..., None] * xi
    blocks = trunk(n, arch, gen)
    with torch.no_grad():
        z, dz = forward_jvp(blocks, x, dx)
    z, dz = z.reshape(-1, n), dz.reshape(-1, n)
    return z @ z.T / n, dz @ dz.T / n


def ab(rep: Replica, law: torch.Tensor, n: int, arch: Arch, omega: float, eta: float, eps: float, lam: float,
       seed: int) -> dict:
    """One replica at width n with the limit readout's seeds (`tp.kappa._classes`: one readout row per step target
    class c, seed (1/K - [c = y]) / N, and one row for the K - D others, sqrt(K - D) times a row, seed 1 / (K N));
    rows i.i.d. N(0, (omega / n)^2). The step: the autograd gradient of tok's rows, Adam's psi = G / (|G| + eps)
    (eps: the base eps times n_base / n, the rule's n^-1), decoupled decay lam; fdot by one JVP of the held row along
    d theta / dc; a and b by `_Classes.gain` / `.curvature` (b from two particle halves, and from the whole)."""
    gen = torch.Generator().manual_seed(seed)
    K = len(law)
    N = rep.step_ids.numel()
    vocab = int(max(rep.step_ids.max(), rep.held_ids.max())) + 1
    emb = torch.randn(vocab, n, generator=gen, dtype=DT) * math.sqrt(arch.emb_var)
    blocks = trunk(n, arch, gen)
    y = rep.step_targets.reshape(-1)
    labels = torch.unique(y)
    D = len(labels)
    W = torch.randn(D + 1, n, generator=gen, dtype=DT) * (omega / n)
    W[-1] *= math.sqrt(K - D)
    seeds = torch.cat((1 / K - (y[:, None] == labels[None]).to(DT), torch.full((N, 1), 1 / K, dtype=DT)), 1) / N
    tok = emb.clone().requires_grad_(True)
    h = tok[rep.step_ids]
    for b in blocks:
        h = b(h)
    (F.rms_norm(h, (n,)).reshape(N, n) @ W.T * seeds).sum().backward()
    G = tok.grad
    u = -eta * G / (G.abs() + eps) - lam * emb
    with torch.no_grad():
        z, dz = forward_jvp(blocks, emb[rep.held_ids][None], u[rep.held_ids][None])
        d2z = second(blocks, emb[rep.held_ids][None], u[rep.held_ids][None])[0]
    dz = dz[0]

    def shifted(f):
        return f[:, :D] - f[:, D:] / (K - D)
    pi = law[labels]
    x = shifted(dz @ W.T)
    halves = [shifted((dz * (2.0 * (torch.arange(n) % 2 == j))) @ W.T) for j in (0, 1)]
    return {"a": float((x @ (pi - 1 / K)).mean()), "g2": float((shifted(d2z @ W.T) @ (pi - 1 / K)).mean()),
            "b_half": float(((halves[0] * halves[1]).sum(1) - halves[0].sum(1) * halves[1].sum(1) / K).mean() / K),
            "b_full": float(((x * x).sum(1) - x.sum(1) ** 2 / K).mean() / K)}


def off_event(n: int, K: int, law: torch.Tensor, arch: Arch, omega: float, lam: float, h: float, seed: int) -> dict:
    """An id-disjoint replica (step row ids 0..31, held 32..63, step targets from ``law``) at width n under decoupled decay
    alone on the held rows (theta0 (1 - c lam): the step moves no held row): the executed loss's a, b by central
    differences at h (full K-class softmax at the finite logits, held targets integrated over ``law``), and the limit
    readout's a, b_half, b_full (`_Classes`, reduced classes, fdot by JVP)."""
    gen = torch.Generator().manual_seed(seed)
    P = 32
    emb = torch.randn(2 * P, n, generator=gen, dtype=DT) * math.sqrt(arch.emb_var)
    blocks = trunk(n, arch, gen)
    W = torch.randn(K, n, generator=gen, dtype=DT) * (omega / n)
    held = emb[P:][None]

    def loss(c):
        with torch.no_grad():
            h0 = held * (1 - c * lam)
            for b in blocks:
                h0 = b(h0)
            logits = F.rms_norm(h0[0], (n,)) @ W.T
        return float((-(torch.log_softmax(logits, -1) @ law)).mean())
    l0, lp, lm = loss(0.0), loss(h), loss(-h)
    with torch.no_grad():
        _, dz = forward_jvp(blocks, held, -lam * held)
    y = torch.multinomial(law, P, True, generator=gen)
    labels = torch.unique(y)
    out = torch.ones(K, dtype=torch.bool)
    out[labels] = False

    def shifted(f):
        return f[:, labels] - f[:, out].mean(1, keepdim=True)
    x = shifted(dz[0] @ W.T)
    halves = [shifted((dz[0] * (2.0 * (torch.arange(n) % 2 == j))) @ W.T) for j in (0, 1)]
    return {"a_exec": (lm - lp) / (2 * h), "b_exec": (lp - 2 * l0 + lm) / h ** 2,
            "a": float((x @ (law[labels] - 1 / K)).mean()),
            "b_half": float(((halves[0] * halves[1]).sum(1) - halves[0].sum(1) * halves[1].sum(1) / K).mean() / K),
            "b_full": float(((x * x).sum(1) - x.sum(1) ** 2 / K).mean() / K)}


def conditional(rep: Replica, law: torch.Tensor, n: int, arch: Arch, omega: float, eta: float, eps: float, seed: int,
                chunk: int = 128) -> dict:
    """E_W[a | trunk] at width n, the readout integrated exactly (Stein; Adam's psi_eps by its factor h): per coordinate
    i, the JVP of e_i put on every occurrence of each coincident id gives [J^T J]_ii, so
    E_W[x_ac | trunk] = eta sum_i (sigma_o^2 / N) sum_{tau: y = c} (z'_a . z'_tau)_i h(e_i) / sqrt(V_i),
    V_i = (sigma_o^2 / N^2) sum ([y = y'] - 1/K) (z'_tau . z'_tau')_i (decay: mean 0 given the trunk)."""
    from limit_tok import adam_factor, gain_curvature
    gen = torch.Generator().manual_seed(seed)
    K = len(law)
    B, P = rep.step_ids.shape
    N = B * P
    ids = torch.cat((rep.step_ids, rep.held_ids[None]))
    vocab = int(ids.max()) + 1
    emb = torch.randn(vocab, n, generator=gen, dtype=DT) * math.sqrt(arch.emb_var)
    blocks = trunk(n, arch, gen)
    sigma_o = omega / n
    y = rep.step_targets.reshape(-1)
    labels = torch.unique(y)
    onehot = (y[:, None] == labels[None]).to(DT)
    same = (y[:, None] == y[None]).to(DT) - 1 / K
    x0 = emb[ids]
    hgrid = torch.logspace(-8, 1, 400, dtype=DT)
    hvals = torch.tensor([adam_factor(float(e)) for e in hgrid], dtype=DT)
    xs = torch.zeros(P, len(labels), dtype=DT)
    for v in coincident(rep):
        occ = (ids == v).to(DT)[..., None]
        for i0 in range(0, n, chunk):
            basis = torch.eye(n, dtype=DT)[i0:i0 + chunk]
            dx = occ[None] * basis[:, None, None, :]
            with torch.no_grad():
                dz = torch.func.vmap(lambda d: forward_jvp(blocks, x0, d)[1])(dx)     # (c, B+1, P, n)
            g = torch.einsum("cpd,cqd->cpq", dz.reshape(len(basis), -1, n), dz.reshape(len(basis), -1, n))
            hs, ss = g[:, N:, :N], g[:, :N, :N]
            V = sigma_o ** 2 / N ** 2 * (ss * same).sum((1, 2))
            e = eps / V.sqrt()
            h = torch.from_numpy(np.interp(e.log().numpy(), hgrid.log().numpy(), hvals.numpy()))
            xs += eta * sigma_o ** 2 / N * torch.einsum("c,cps,sk->pk", h / V.sqrt(), hs, onehot)
    a, b = gain_curvature(xs, law, labels)
    return {"a": a, "b_of_mean": b}
