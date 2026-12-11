"""Ties the pre-norm transformer Adam claims to the shipped engine: the per-group exponents `derive_for` +
`parameterize` give for `deep_transformer(qk_norm=False, scale_heads=False)` under ADAM (the table the Lean gauge of the
transformer proofs is rescaled from), and a finite-width differential between that Lean gauge (iid N(0, 1) arrays,
multipliers 1/sqrt(n) and 1/n, its own lr / eps per group, a hand-written bias-corrected Adam with eps outside the root)
and the engine gauge (rescaled arrays, the engine's init-scale weights, lr / eps / factors read from `parameterize`,
trained by the shipped `EngineOptimizer`); and a transcription of `Cfg.lrN` / `Cfg.epsN` checked against that table."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction as F

import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.claims import AREAS
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_optim import EngineOptimizer

D = torch.float64
N, L, H, S, DIM, O, T = 64, 2, 2, 3, 3, 2, 3
ETA, EPS0, BETAS, EPS_NORM, C0 = 0.5, 0.3, (0.9, 0.99), 1e-5, 0.7
SHAPES = {"embed": (N, DIM), "ln_attn": (L, N), "ln_mlp": (L, N), "ln_f": (N,), "W_q": (L, H, N, N),
          "W_k": (L, H, N, N), "W_v": (L, H, N, N), "W_o": (L, H, N, N), "W_up": (L, N, N), "W_down": (L, N, N),
          "unembed": (O, N)}
GAINS = {"ln_attn", "ln_mlp", "ln_f"}
# the Lean `Group` of each parameter
LEAN_GROUP = {"embed": "embed", "ln_attn": "gainA", "ln_mlp": "gainM", "ln_f": "gainF", "unembed": "readout",
              **{k: "mat" for k in SHAPES if k.startswith("W_")}}

# the engine's table: per group (init, lr, eps) exponents as (width, depth) pairs, residual and scores factors
GROUPS = {
    ("embed",): ((0, 0), (0, 0), (-1, 0)),
    ("ln_attn", "ln_mlp"): ((0, 0), (0, 0), (-1, -1)),
    ("ln_f",): ((0, 0), (0, 0), (-1, 0)),
    ("W_q", "W_k"): ((F(-1, 2), 0), (-1, 0), (F(-3, 2), -1)),
    ("W_v", "W_o", "W_up", "W_down"): ((F(-1, 2), 0), (-1, 0), (-1, -1)),
    ("unembed",): ((-1, 0), (-1, 0), (0, 0)),
}
FACTORS = {"res_attn": (0, -1), "res_mlp": (0, -1), "scores": (-1, 0)}


ADAM_NET_CLAIMS = {"adam_net_exec_eq", "adam_net_mom_limit", "adam_net_avg_limit", "adam_net_own_limit",
                   "adam_net_vown_limit", "adam_net_step_alignment", "adam_net_const_history",
                   "adam_net_zero_lr_static", "adam_net_parity", "adam_net_lr_continuity",
                   "adam_net_small_lr_positivity"}
TRANSFORMER_CLAIMS = {"transformer_adam_executed", "transformer_own_executed", "transformer_adam_spec",
                      "transformer_adam_limit_program", "transformer_adam_limit", "transformer_adam_qk_step1",
                      "transformer_adam_witness_reg", "transformer_adam_witness_gram_pos",
                      "transformer_adam_feature_learning", "transformer_adam_qk_step1_law",
                      "transformer_adam_gradient"}
FIXED_DEPTH_CLAIMS = {"transformer_adam_limit_program", "transformer_adam_limit", "transformer_adam_feature_learning"}


def test_claims_are_registered_and_tied_to_the_engine():
    """The generic IR claims and the transformer instance are registered under their areas; each transformer claim names
    the engine derivation this file pins, and the fixed-depth claims say that they do not verify depth exponents."""
    assert ADAM_NET_CLAIMS == {c.name for c in AREAS["AdamNet"].CLAIMS}
    claims = {c.name: c for c in AREAS["TransformerAdam"].CLAIMS}
    assert TRANSFORMER_CLAIMS == set(claims)
    for name, claim in claims.items():
        assert "deep_transformer(qk_norm=False, scale_heads=False)" in claim.used_by, name
        if name in FIXED_DEPTH_CLAIMS:
            assert "does not verify the depth exponents" in claim.statement, name


def _engine():
    d = derive_for(deep_transformer(qk_norm=False, scale_heads=False), ADAM)
    return d, parameterize(d, ADAM)


def _training_sized_eps(d, rules) -> dict:
    """Each eps the engine sizes below its training gradient (`solve.size_eps`), re-read at that gradient: the sizing the
    Lean gauge's `Cfg.epsN` is rescaled from."""
    return {k: ADAM.eps(replace(d.params[k], eps_gradient=None), rules[k].multiplier) for k in rules
            if d.params[k].eps_gradient is not None and d.params[k].eps_gradient != d.params[k].grad}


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
            assert r.multiplier == Mono() and r.stock == "AdamW"
            assert (_exponents(r.init_std), _exponents(r.lr), _exponents(r.eps)) == (init, lr, eps), name
    assert {k: _exponents(v) for k, v in d.factors.items()} == FACTORS


def _rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS_NORM)


def _forward(p, mat, rd, res, scores, tokens):
    """The transformer: matrices times ``mat``, readout times ``rd``, residual factor ``res``, scores factor ``scores``."""
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool))
    x = tokens @ p["embed"].T
    for l in range(L):
        a = _rms(x) * p["ln_attn"][l]
        q, k, v = (mat * torch.einsum("hij,sj->hsi", p[w][l], a) for w in ("W_q", "W_k", "W_v"))
        probs = (scores * q @ k.transpose(1, 2)).masked_fill(~causal, -math.inf).softmax(-1)
        y = x + res * mat * torch.einsum("hij,hsj->si", p["W_o"][l], probs @ v)
        b = _rms(y) * p["ln_mlp"][l]
        x = y + res * mat * torch.nn.functional.gelu(mat * b @ p["W_up"][l].T) @ p["W_down"][l].T
    return _rms(x) * p["ln_f"] @ p["unembed"].T * rd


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


def _lean_table():
    """The Lean-gauge lr / eps column of the engine's table, per parameter."""
    sq = math.sqrt(N)
    lr = {k: ETA / sq if k.startswith("W_") else ETA for k in SHAPES}
    eps = {k: EPS0 / (L * N * sq) if k.startswith("W_") else EPS0 / (L * N) if k in ("ln_attn", "ln_mlp")
           else EPS0 / N for k in SHAPES}
    return lr, eps


def _lean_init(seed=7, gain_noise=0.0):
    """Lean-gauge arrays (iid N(0, 1), gains 1 + gain_noise N(0, 1)), one-hot tokens and a squared-loss target."""
    gen = torch.Generator().manual_seed(seed)
    lean = {k: 1 + gain_noise * torch.randn(s, generator=gen, dtype=D) if k in GAINS
            else torch.randn(s, generator=gen, dtype=D) for k, s in SHAPES.items()}
    return lean, torch.eye(DIM, dtype=D)[:S], torch.randn(S, O, generator=gen, dtype=D)


def _lean_forward(p, tokens):
    return _forward(p, 1 / math.sqrt(N), 1 / N, C0 / L, 1 / N, tokens)


def _lean_run(lean, tokens, target):
    """The Lean-gauge run with the table's lr / eps and the hand-written Adam; gradients by autograd."""
    lr, eps = _lean_table()
    p = {k: v.clone().requires_grad_() for k, v in lean.items()}
    state = ({k: torch.zeros_like(v) for k, v in lean.items()}, {k: torch.zeros_like(v) for k, v in lean.items()})

    return _run(p, _lean_forward, lambda t: _bias_corrected_adam(p, lr, eps, state, t), tokens, target)


def test_lean_gauge_is_the_engine_run_but_the_query_and_key_eps():
    """The Lean gauge (iid N(0, 1) arrays, multipliers 1/sqrt(n) and 1/n, scores 1/n, residual c0 / L, lr / eps of the
    table's Lean-gauge column, hand-written Adam) equals the engine gauge (arrays W / sqrt(n) and R / n, multipliers,
    factors, lr and eps read from `parameterize`, the shipped `EngineOptimizer` Adam) in outputs and rescaled weights to
    1e-9 at every step (n = 64, L = H = 2, S = 3 one-hot tokens, T = 3, squared loss), but W_q / W_k's eps: the engine
    sizes them at their init reading, n^-1/2 below their training gradient, where `Cfg.epsN` puts every matrix's (the
    Lean claims do not cover the shipped W_q / W_k eps): the run reads theirs at the training gradient, and with the
    shipped ones it differs (negative control)."""
    d, rules = _engine()
    trained = _training_sized_eps(d, rules)
    assert set(trained) == {"W_q", "W_k"}
    assert all(rules[k].eps == trained[k] + Mono.of(width=F(-1, 2)) for k in trained)
    lean, tokens, target = _lean_init()
    sq = math.sqrt(N)
    run_lean = _lean_run(lean, tokens, target)

    # engine gauge: arrays rescaled to the engine's init, everything else from the rules
    ratios = {"width": float(N), "depth": float(L)}
    val = lambda mono: mono.value(ratios)
    scale = {k: sq if k.startswith("W_") else float(N) if k == "unembed" else 1.0 for k in SHAPES}
    mult = {k: val(rules[k].multiplier) for k in SHAPES}
    assert set(mult.values()) == {1.0}
    res_attn, res_mlp, scores = (val(d.factors[k]) for k in ("res_attn", "res_mlp", "scores"))
    assert res_attn == res_mlp

    def engine_run(eps):
        p_eng = {k: (v / scale[k]).requires_grad_() for k, v in lean.items()}
        opt = EngineOptimizer([{"optimizer": ADAM, "params": [p_eng[k]], "lr": ETA * val(rules[k].lr), "eps": EPS0 * val(eps[k]),
                                "direction": "adam", "betas": BETAS} for k in SHAPES])
        return _run(p_eng, lambda p, tok: _forward(p, 1.0, 1.0, C0 * res_attn, scores, tok),
                    lambda t: (opt.step(), opt.zero_grad()), tokens, target)

    lean_eps = engine_run({k: trained.get(k, rules[k].eps) for k in SHAPES})
    for (f_lean, w_lean), (f_eng, w_eng) in zip(run_lean, lean_eps):
        torch.testing.assert_close(f_lean, f_eng, rtol=0, atol=1e-9)
        for k in SHAPES:
            torch.testing.assert_close(w_lean[k], w_eng[k] * scale[k], rtol=0, atol=1e-9)
    assert (run_lean[T][0] - run_lean[0][0]).abs().max() > 0.05        # the run moves the outputs
    shipped = engine_run({k: rules[k].eps for k in SHAPES})
    assert (run_lean[T][0] - shipped[T][0]).abs().max() > 1e-6


# ---- transcription of Cfg.lrN / Cfg.epsN (the gradients are `transformer_adam_gradient` in Lean) ----

def _lean_lrN(group, lr):
    """`Cfg.lrN`."""
    return lr / math.sqrt(N) if group == "mat" else lr


def _lean_epsN(group, eps):
    """`Cfg.epsN`."""
    sq = math.sqrt(N)
    return eps / (L * N * sq) if group == "mat" else eps / (L * N) if group in ("gainA", "gainM") else eps / N


def test_lean_gauge_is_the_engine_table():
    """`Cfg.lrN` / `Cfg.epsN` are the table's Lean-gauge column (the gradients Adam is fed are the loss gradient by the
    Lean `transformer_adam_gradient`)."""
    lr, eps = _lean_table()
    assert all(_lean_lrN(LEAN_GROUP[k], ETA) == lr[k] and _lean_epsN(LEAN_GROUP[k], EPS0) == eps[k] for k in SHAPES)


def test_witness_ce_derivative_is_torch_cross_entropy():
    """`Witness.lean`'s `ceDeriv` (the causal softmax at the last row, where no logit is masked, minus the target) is the
    gradient of torch's cross-entropy in the logits, and at the init limit output f = 0 it is 1/O − y, nonzero for a
    one-hot target with O ≥ 2 (the `Loss.ce` witness condition)."""
    torch.manual_seed(0)
    o_dim = 4
    causal_last = torch.tril(torch.ones(o_dim, o_dim, dtype=torch.bool))[o_dim - 1]

    def ce_deriv(y, f):
        return torch.softmax(f.masked_fill(~causal_last, float("-inf")), -1) - y

    for f in (torch.randn(o_dim, dtype=D) * 3, torch.zeros(o_dim, dtype=D)):
        for t in range(o_dim):
            y = torch.nn.functional.one_hot(torch.tensor(t), o_dim).to(D)
            logits = f.clone().requires_grad_(True)
            torch.nn.functional.cross_entropy(logits[None], torch.tensor([t])).backward()
            assert torch.allclose(logits.grad, ce_deriv(y, f), atol=1e-12)
    zero = ce_deriv(torch.nn.functional.one_hot(torch.tensor(1), o_dim).to(D), torch.zeros(o_dim, dtype=D))
    assert torch.allclose(zero, torch.full((o_dim,), 1 / o_dim, dtype=D) - torch.eye(o_dim, dtype=D)[1])
    assert zero.abs().min() > 0.2
