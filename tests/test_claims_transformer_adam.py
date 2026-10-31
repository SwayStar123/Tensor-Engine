"""Ties the pre-norm transformer Adam claims to the shipped engine: the per-group exponents `derive_for` +
`parameterize` give for `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM (the table the Lean gauge of the
transformer proofs is rescaled from), and a finite-width differential between that Lean gauge (iid N(0, 1) arrays,
multipliers 1/sqrt(n) and 1/n, its own lr / eps per group, a hand-written bias-corrected Adam with eps outside the root)
and the engine gauge (rescaled arrays, the engine's init-scale weights, lr / eps / factors read from `parameterize`,
trained by the shipped `EngineOptimizer`)."""
from __future__ import annotations

import math
from fractions import Fraction as F

import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_optim import EngineOptimizer

D = torch.float64
N, L, H, S, DIM, O, T = 64, 2, 2, 3, 3, 2, 3
ETA, EPS0, BETAS, EPS_NORM = 0.5, 0.3, (0.9, 0.99), 1e-5

# the engine's table: per group (init, lr, eps) exponents as (width, depth) pairs, residual and scores factors
GROUPS = {
    ("embed",): ((0, 0), (0, 0), (-1, 0)),
    ("ln_attn", "ln_mlp"): ((0, 0), (0, 0), (-1, -1)),
    ("ln_f",): ((0, 0), (0, 0), (-1, 0)),
    ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down"): ((F(-1, 2), 0), (-1, 0), (-1, -1)),
    ("unembed",): ((-1, 0), (-1, 0), (0, 0)),
}
FACTORS = {"res_attn": (0, -1), "res_mlp": (0, -1), "scores": (-1, 0)}


def _engine():
    d = derive_for(deep_transformer(qk_norm=False, scale_heads=False), ADAM)
    return d, parameterize(d, ADAM)


def _exponents(mono):
    assert isinstance(mono, Mono)
    return mono.get("width"), mono.get("depth")


def test_engine_table():
    """The engine's per-group init / lr / eps exponents along width and depth and its residual and scores factors for the
    pre-norm transformer under Adam; every group's multiplier is 1 (the multiplier-free gauge)."""
    d, rules = _engine()
    assert {name for names in GROUPS for name in names} == set(rules)
    for names, (init, lr, eps) in GROUPS.items():
        for name in names:
            r = rules[name]
            assert r.multiplier == Mono() and r.plain_step
            assert (_exponents(r.init_std), _exponents(r.lr), _exponents(r.eps)) == (init, lr, eps), name
    assert {k: _exponents(v) for k, v in d.factors.items()} == FACTORS


def _forward(p, mat, rd, res, scores, tokens):
    """The plan's network: matrices times ``mat``, readout times ``rd``, residual factor ``res``, scores factor ``scores``."""
    rms = lambda x, g: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS_NORM) * g
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool))
    x = tokens @ p["embed"].T
    for l in range(L):
        a = rms(x, p["ln_attn"][l])
        q, k, v = (mat * torch.einsum("hij,sj->hsi", p[w][l], a) for w in ("W_q", "W_k", "W_v"))
        probs = (scores * q @ k.transpose(1, 2)).masked_fill(~causal, -math.inf).softmax(-1)
        y = x + res * mat * torch.einsum("hij,hsj->si", p["W_o"][l], probs @ v)
        b = rms(y, p["ln_mlp"][l])
        x = y + res * mat * torch.nn.functional.gelu(mat * b @ p["W_up"][l].T) @ p["W_down"][l].T
    return rms(x, p["ln_f"]) @ p["unembed"].T * rd


def _bias_corrected_adam(p, lr, eps, state, t):
    """torch's Adam formula: bias-corrected moments, eps outside the root."""
    m, v = state
    for k, g in p.items():
        m[k].mul_(BETAS[0]).add_(g.grad, alpha=1 - BETAS[0])
        v[k].mul_(BETAS[1]).addcmul_(g.grad, g.grad, value=1 - BETAS[1])
        den = (v[k] / (1 - BETAS[1] ** t)).sqrt() + eps[k]
        g.data.sub_(lr[k] * (m[k] / (1 - BETAS[0] ** t)) / den)


def _run(params, forward, step, tokens, target):
    """Per step (outputs, parameters before the step), then the final ones; squared loss on every position."""
    out = []
    for t in range(T + 1):
        f = forward(params, tokens)
        out.append((f.detach().clone(), {k: v.detach().clone() for k, v in params.items()}))
        if t < T:
            for v in params.values():
                v.grad = None
            (0.5 * (f - target).square().sum()).backward()
            step(t + 1)
    return out


def test_lean_gauge_is_the_shipped_engine_run():
    """The Lean gauge (iid N(0, 1) arrays, multipliers 1/sqrt(n) and 1/n, scores 1/n, residual c0 / L, lr / eps of the
    table's Lean-gauge column, hand-written Adam) equals the engine gauge (arrays W / sqrt(n) and R / n, multipliers,
    factors, lr and eps read from `parameterize`, the shipped `EngineOptimizer` Adam) in outputs and rescaled weights to
    1e-9 at every step (n = 64, L = H = 2, S = 3 one-hot tokens, T = 3, squared loss)."""
    d, rules = _engine()
    gen = torch.Generator().manual_seed(7)
    shapes = {"embed": (N, DIM), "ln_attn": (L, N), "ln_mlp": (L, N), "ln_f": (N,), "W_q": (L, H, N, N),
              "W_k": (L, H, N, N), "W_v": (L, H, N, N), "W_o": (L, H, N, N), "W_up": (L, N, N), "W_down": (L, N, N),
              "unembed": (O, N)}
    gains = {"ln_attn", "ln_mlp", "ln_f"}
    lean = {k: torch.ones(s, dtype=D) if k in gains else torch.randn(s, generator=gen, dtype=D)
            for k, s in shapes.items()}
    tokens = torch.eye(DIM, dtype=D)[:S]
    target = torch.randn(S, O, generator=gen, dtype=D)
    c0 = 0.7

    # Lean gauge: lr / eps column of the plan's table
    sq = math.sqrt(N)
    lean_lr = {k: ETA / sq if k.startswith("W_") else ETA for k in shapes}
    lean_eps = {k: EPS0 / (L * N * sq) if k.startswith("W_") else EPS0 / (L * N) if k in ("ln_attn", "ln_mlp")
                else EPS0 / N for k in shapes}
    p_lean = {k: v.clone().requires_grad_() for k, v in lean.items()}
    state = ({k: torch.zeros_like(v) for k, v in lean.items()}, {k: torch.zeros_like(v) for k, v in lean.items()})
    run_lean = _run(p_lean, lambda p, tok: _forward(p, 1 / sq, 1 / N, c0 / L, 1 / N, tok),
                    lambda t: _bias_corrected_adam(p_lean, lean_lr, lean_eps, state, t), tokens, target)

    # engine gauge: arrays rescaled to the engine's init, everything else from the rules
    ratios = {"width": float(N), "depth": float(L)}
    val = lambda mono: mono.value(ratios)
    scale = {k: sq if k.startswith("W_") else float(N) if k == "unembed" else 1.0 for k in shapes}
    p_eng = {k: (v / scale[k]).requires_grad_() for k, v in lean.items()}
    mult = {k: val(rules[k].multiplier) for k in shapes}
    assert set(mult.values()) == {1.0}
    opt = EngineOptimizer([{"params": [p_eng[k]], "lr": ETA * val(rules[k].lr), "eps": EPS0 * val(rules[k].eps),
                            "direction": "adam"} for k in shapes], betas=BETAS)
    res_attn, res_mlp, scores = (val(d.factors[k]) for k in ("res_attn", "res_mlp", "scores"))
    assert res_attn == res_mlp
    run_eng = _run(p_eng, lambda p, tok: _forward(p, 1.0, 1.0, c0 * res_attn, scores, tok),
                   lambda t: (opt.step(), opt.zero_grad()), tokens, target)

    for (f_lean, w_lean), (f_eng, w_eng) in zip(run_lean, run_eng):
        torch.testing.assert_close(f_lean, f_eng, rtol=0, atol=1e-9)
        for k in shapes:
            torch.testing.assert_close(w_lean[k], w_eng[k] * scale[k], rtol=0, atol=1e-9)
    assert (run_lean[T][0] - run_lean[0][0]).abs().max() > 0.05        # the run moves the outputs by Theta(1)
