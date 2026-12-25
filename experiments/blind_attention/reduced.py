"""The independent derivation: the width limit of one optimizer step of the attention block, as an exact expectation.

Take d_model -> infinity at fixed positions T, batch B, classes m, and either fixed heads (head_dim growing with d) or
fixed head_dim (heads growing). Three facts, each a law of large numbers over the d input coordinates:

 (i)   x_t . x_u = d [t = u]: an input-reading weight W (pre-activation a_t = W x_t, cotangent e_t = dL/da_t) has
       gradient G = Sum_t e_t x_t^T, so SGD's step moves a_t by -lr d e_t and |G|_F^2 = d Sum_t |e_t|^2;
 (ii)  Adam's first step is -lr sign(G) and, for row i, (x_tj)_t is N(0, I) over j, so E[sign(e_.i . xi) xi_t] =
       sqrt(2/pi) e_ti / |e_.i|: the step moves a_ti by -lr d sqrt(2/pi) e_ti / |e_.i| (norm over the B T uses), and
       <G, sign G> = d sqrt(2/pi) Sum_i |e_.i|;
 (iii) the loss cotangent l = 2 c (y - target) is -2 c target (y vanishes against the targets: std(W_o) ~ 1/d).

Given l the block is a sum over H_u independent units (a key/value head with the query heads it serves), each a function
of its own pre-activations q, k, v ~ N(0, std^2 d) and its slice of W_o. So for any step group
    E |dy|^2 = E_l [ H_u E_unit |dy_u|^2 + H_u (H_u - 1) |E_unit dy_u|^2 ],
both conditional moments read off simulated units, exactly in T, B, m and the unit's size (the per-unit maps are
differentiated by autograd, so QK-norm, RoPE and grouping need no separate formula). `closed_sgd` gives the same SGD
quantities in closed form for iid Gaussian score rows (softmax moments by Gauss-Hermite quadrature) at large head_dim.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from torch.func import jvp

from mc import Spec, attention

SIGN = math.sqrt(2 / math.pi)


def _rotate(t: torch.Tensor, base: float) -> torch.Tensor:
    """Rotary embedding of (..., T, G, d_h) along T."""
    dh, seq = t.shape[-1], t.shape[-3]
    angle = torch.arange(seq, dtype=t.dtype)[:, None] * base ** (-torch.arange(0, dh, 2, dtype=t.dtype) / dh)
    cos, sin = angle.cos()[:, None, :], angle.sin()[:, None, :]
    a, b = t[..., :dh // 2], t[..., dh // 2:]
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


def unit_forward(spec: Spec, q, k, v, o):
    """Units' scores (U, B, G, T, T) and contributions to y (U, B, T, m) from q (U, B, T, G, d_h), k, v (U, B, T, d_h)
    and their W_o slices (U, m, G d_h)."""
    k, v = k.unsqueeze(-2), v.unsqueeze(-2)
    if spec.case in ("qknorm", "headsnorm"):
        q, k = (z / (z.square().mean(-1, keepdim=True) + spec.norm_eps).sqrt() for z in (q, k))
    if spec.case == "rope":
        q, k = _rotate(q, spec.rope_base), _rotate(k, spec.rope_base)
    scores = spec.gamma * torch.einsum("abtgi,abuhi->abgtu", q, k)
    out = torch.einsum("abgtu,abuhi->abtgi", attention(spec, scores), v).flatten(-2)
    return scores, torch.einsum("aci,abti->abtc", o, out)


def reduced(spec: Spec, groups: dict[str, tuple[str, ...]], outer: int, units: int, seed: int) -> dict:
    """The limit's readings (mean, standard error over the ``outer`` draws of l), named as `mc.one_seed`'s."""
    gen = torch.Generator().manual_seed(seed)
    per = spec.heads // spec.kv                      # query heads per unit
    names = ("W_q", "W_k", "W_v", "W_o")
    std = {n: spec.std["W_qkv" if spec.case == "fused" and n != "W_o" else n] for n in names}
    lr = {n: spec.lr["W_qkv" if spec.case == "fused" and n != "W_o" else n] for n in names}
    rows = []
    half = units // 2
    for _ in range(outer):
        l = torch.randn(spec.batch, spec.seq, spec.classes, generator=gen, dtype=torch.float64) * (2 * spec.loss_c * spec.tau)
        shape = (units, spec.batch, spec.seq)
        pre = {"W_q": torch.randn(*shape, per, spec.head_dim, generator=gen, dtype=torch.float64),
               "W_k": torch.randn(*shape, spec.head_dim, generator=gen, dtype=torch.float64),
               "W_v": torch.randn(*shape, spec.head_dim, generator=gen, dtype=torch.float64)}
        pre = {n: (p * std[n] * math.sqrt(spec.d)).requires_grad_() for n, p in pre.items()}
        pre["W_o"] = (torch.randn(units, spec.classes, per * spec.head_dim, generator=gen, dtype=torch.float64)
                      * std["W_o"]).requires_grad_()
        scores, y = unit_forward(spec, *pre.values())
        cot = dict(zip(pre, torch.autograd.grad((y * l).sum(), list(pre.values()))))
        steps, row = {}, {"scores": float(scores.detach().square().mean())}
        for n in names:
            e = cot[n]
            dims = tuple(range(1, e.dim()))
            if n == "W_o":
                steps[n] = -lr[n] * (e.sign() if spec.adam else e)
                gain = lr[n] * (e.abs() if spec.adam else e.square()).sum(dims)
                fro = lr[n] ** 2 * (torch.full((units,), float(e[0].numel())) if spec.adam else e.square().sum(dims))
                grad = e.square().mean()
            else:
                norm = e.square().sum((1, 2), keepdim=True).sqrt()        # over the B T uses, per coordinate
                steps[n] = -lr[n] * spec.d * (SIGN * e / norm if spec.adam else e)
                gain = lr[n] * spec.d * (SIGN * norm.sum(dims) if spec.adam else e.square().sum(dims))
                fro = lr[n] ** 2 * spec.d * (torch.full((units,), float(e[0, 0, 0].numel())) if spec.adam
                                             else e.square().sum(dims))
                grad = e.square().sum() / e[:, 0, 0].numel()               # E G_ij^2 = Sum_uses e^2
            row[f"gain {n}"] = float(gain.mean()) * spec.kv
            row[f"fro {n}"] = float(fro.mean()) * spec.kv
            row[f"grad {n}"] = float(grad)
        primal = tuple(p.detach() for p in pre.values())
        for name, members in groups.items():
            members = names[:3] if "W_qkv" in members and len(members) == 1 else \
                names if "W_qkv" in members else members
            tangent = tuple(steps[n] if n in members else torch.zeros_like(steps[n]) for n in names)
            _, (ds, dy) = jvp(lambda *ps: unit_forward(spec, *ps), primal, tangent)
            mean_sq = (dy[:half].mean(0) * dy[half:].mean(0)).mean()          # |E_unit dy_u|^2, unbiased
            row[f"dy {name}"] = float(spec.kv * dy.square().mean() + spec.kv * (spec.kv - 1) * mean_sq)
            row[f"ds {name}"] = float(ds.square().mean())
        rows.append(row)
    table = {k: torch.tensor([r[k] for r in rows], dtype=torch.float64) for k in rows[0]}
    return {k: (float(v.mean()), float(v.std() / math.sqrt(outer))) for k, v in table.items()}


def softmax_moments(sigma: float, keys: int, order: int = 24) -> dict[str, float]:
    """Moments of p = softmax of ``keys`` iid N(0, sigma^2) scores, by Gauss-Hermite quadrature: pi2 = E Sum p^2,
    pi22 = E (Sum p^2)^2, psi = E Sum_u p_u^2 c_uu, chi = E (Sum_u p_u^2 c_uu)(Sum p^2), and
    m1 = E Sum_uu' p_u^2 p_u'^2 c_uu c_u'u', m2 = E Sum_uu' p_u^2 p_u'^2 c_uu'^2, c_uu' = [u = u'] - p_u - p_u' + |p|^2
    (the Gram of the centred values v_u - o)."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(order)
    grid = np.array(list(itertools.product(range(order), repeat=keys)))
    w = np.prod(weights[grid], axis=1) / (2 * math.pi) ** (keys / 2)
    s = sigma * nodes[grid]
    p = np.exp(s - s.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p2 = (p ** 2).sum(1)
    c = np.eye(keys)[None] - p[:, :, None] - p[:, None, :] + p2[:, None, None]
    pp = (p ** 2)[:, :, None] * (p ** 2)[:, None, :]
    cd = np.einsum("nuu->nu", c)
    psi_row = ((p ** 2) * cd).sum(1)
    mean = lambda f: float((w * f).sum())   # noqa: E731
    return dict(pi2=mean(p2), pi22=mean(p2 ** 2), psi=mean(psi_row), chi=mean(psi_row * p2),
                m1=mean((pp * cd[:, :, None] * cd[:, None, :]).sum((1, 2))), m2=mean((pp * c ** 2).sum((1, 2))))


def closed_sgd(spec: Spec) -> dict[str, float]:
    """SGD's first step in closed form for separate projections at fixed heads H, head_dim -> infinity (per-unit Grams
    self-average: k_u . k_u' = d_h a_k^2 [u = u'], O_h O_h^T = std_o^2 d_h I), score rows iid N(0, sigma_s^2) keys:

      W_o + W_v:  dy_t = -(lr_o a_v^2 + lr_v d std_o^2) d_h Sum_u S_tu l_u,   S = Sum_h P_h P_h^T
      W_q + W_k:  ds_tu = -(kq + kk) a_tu,  a_tu = p_tu (v_u - o_t) . O_h^T l_t,  kq = lr_q d gamma^2 d_h a_k^2 (kk: a_q)
                  dy_t = -(kq + kk) M_t l_t,  M_t = Sum_h Sum_u p_tu^2 r_tu r_tu^T,  r_tu = O_h (v_u - o_t)
      all:        the two kernels are both PSD on the same l: cross term 2 E l_t^T M_t S_tt l_t > 0.
    Returns the mean squares named as `mc.one_seed`'s."""
    t, m, h, dh, d = spec.seq, spec.classes, spec.heads, spec.head_dim, spec.d
    a2 = {n: spec.std[n] ** 2 * d for n in ("W_q", "W_k", "W_v")}          # pre-activation variances
    lam2 = (2 * spec.loss_c * spec.tau) ** 2
    sigma_s = spec.gamma * math.sqrt(dh * a2["W_q"] * a2["W_k"])
    mo = softmax_moments(sigma_s, t)
    off = (1 - mo["pi2"]) / (t * (t - 1))                                    # E p_u p_u', u != u'
    tr_a2 = t * mo["pi22"] + t * (t - 1) * (t * (mo["pi2"] / t) ** 2 + t * (t - 1) * off ** 2)
    tr_ea2 = t * (mo["pi2"] - 1 / t) ** 2 + 2 * (mo["pi2"] - 1 / t) + 1
    tr_s2 = h * tr_a2 + h * (h - 1) * tr_ea2
    c_o, c_v = spec.lr["W_o"] * a2["W_v"] * dh, spec.lr["W_v"] * d * spec.std["W_o"] ** 2 * dh
    beta2 = spec.std["W_o"] ** 2 * dh * a2["W_v"]
    kq = spec.lr["W_q"] * d * spec.gamma ** 2 * dh * a2["W_k"]
    kk = spec.lr["W_k"] * d * spec.gamma ** 2 * dh * a2["W_q"]
    tr_m2 = h * beta2 ** 2 * (m * mo["m1"] + m * (m + 1) * mo["m2"]) + h * (h - 1) * m * beta2 ** 2 * mo["psi"] ** 2
    cross = 2 * lam2 * beta2 * (h * mo["chi"] + h * (h - 1) * mo["psi"] * mo["pi2"])
    out = {"scores": sigma_s ** 2}
    uses = spec.batch * t
    for name, c in (("W_o", c_o), ("W_v", c_v), ("W_o+W_v", c_o + c_v)):
        out[f"dy {name}"] = c ** 2 * lam2 * tr_s2 / t
    for name, kappa in (("W_q", kq), ("W_k", kk), ("W_q+W_k", kq + kk)):
        out[f"dy {name}"] = kappa ** 2 * lam2 * tr_m2 / m
        out[f"ds {name}"] = kappa ** 2 * beta2 * m * lam2 * mo["psi"] / t
    out["dy all"] = out["dy W_o+W_v"] + out["dy W_q+W_k"] + (kq + kk) * (c_o + c_v) * cross
    for name, c in (("W_o", c_o), ("W_v", c_v)):
        out[f"gain {name}"] = c * m * lam2 * h * uses * mo["pi2"]
    for name, kappa in (("W_q", kq), ("W_k", kk)):
        out[f"gain {name}"] = kappa * lam2 * uses * h * m * beta2 * mo["psi"]
    for name in ("W_q", "W_k", "W_v", "W_o"):
        out[f"fro {name}"] = spec.lr[name] * out[f"gain {name}"]
    return out
