"""Decisions on the open rule findings (todo P2.13-15), each with a numeric check on the shipped path.

1. softmax_derivative (rules.delta / rules.backward softmax, exponent v - keys in every regime): not a rule
   error. For any scores, sum_k dS_k^2 <= (max_k p_k)^2 sum_k v_k^2 and >= (min_k p_k)^2 sum_k (v_k - vbar)^2,
   so a bounded score range (|s_k - s_j| <= 2M) gives the -keys exponent with constants e^{+-4M}. The rule
   assumes spread attention; sharp attention needs a score range growing like log K, which exponents do not
   see (scores stay "O(1)" in exponent), and then the derivative is O(v), not O(v / K).
2. contract backward at init (value_independence beta < 1): a stated assumption. The beta model is right
   for repeated content (keys equal for repeated tokens, so dS repeats with them); a common part constant
   over the keys is annihilated exactly by the softmax's zero row sums (the rule over-estimates by
   T^((1 - beta)/2)); keys and values computed from the same input add a T-independent term of relative
   size n^-1/2 (n = their fan-in), which the init reading misses (already measured in
   test_conformance.test_attention_sequence_gradients).
3. rms_norm_backward (the rule reads the bound mean(u^2)/(ms + eps)): exact in exponent. The deficit is the
   radial fraction cos^2(u, x): ~1/n for a gradient independent of x's direction (init), and a constant
   below 1 in training (docs: measured), never dominant in exponent, because the tangential part is the
   gradient that trains everything before the norm.
- gain / lerp second-order terms (dx dw; dw db, dw da): carried (grown + dx, grown = mu). On the shipped path
   they bind only at the learned logit scale (input n^-1/2, change 1); one engine Adam step pins it.
CPU, float64, fixed seeds.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math
from fractions import Fraction

import numpy as np
import torch

from tensor_engine import Mono, torch_ops
from tensor_engine.calculus import ADAM

DT = torch.float64


def _slope(xs, ys) -> float:
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ----- 1. softmax derivative ------------------------------------------------------------------------------------

def _softmax_vjp(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Backward map of causal_softmax for one batch of rows (torch autograd), (T, T) -> (T, T)."""
    s = s.clone().view(1, *s.shape).requires_grad_(True)
    (ds,) = torch.autograd.grad(causal_softmax(s), s, v.view(1, *v.shape))
    return ds[0]


def test_softmax_derivative_bounded_by_largest_weight_for_any_scores():
    """sum dS^2 <= (max p)^2 sum v^2 and >= (min p)^2 sum (v - mean v)^2 over each row's unmasked keys, for
    scores of any size (including sharp rows): the stronger, provable form of softmax_derivative."""
    T = 48
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    for seed, scale in enumerate([0.0, 1.0, 3.0, 10.0]):
        g = _gen(seed)
        s = torch.randn(T, T, generator=g, dtype=DT) * scale
        v = torch.randn(T, T, generator=g, dtype=DT) * mask
        ds = _softmax_vjp(s, v)
        p = causal_softmax(s.view(1, T, T))[0]
        count = mask.sum(1)
        total = ds.pow(2).sum(1)
        p_max = p.max(1).values
        p_min = p.masked_fill(~mask, math.inf).min(1).values
        centred = (v - v.sum(1, keepdim=True) / count[:, None]) * mask
        assert bool((total <= p_max ** 2 * v.pow(2).sum(1) * (1 + 1e-12)).all())
        assert bool((total >= p_min ** 2 * centred.pow(2).sum(1) * (1 - 1e-12)).all())
        assert float(ds[~mask].abs().sum()) == 0.0   # masked keys get no gradient


def test_softmax_derivative_scale_is_inverse_keys_for_bounded_scores():
    """Scores bounded in [-M, M] (any v): RMS(J v) / RMS(v) ~ K^-1 (rule: v - keys), within e^{2M}."""
    Ks, M = [64, 256, 1024, 4096], 1.0
    for v_kind in ("random", "top"):
        ys = []
        for K in Ks:
            g = _gen(K)
            s = (torch.rand(K, generator=g, dtype=DT) * 2 - 1) * M
            p = torch.softmax(s, 0)
            v = torch.randn(K, generator=g, dtype=DT) if v_kind == "random" else (p == p.max()).to(DT)
            jv = p * (v - (p * v).sum())
            ys.append(float(jv.pow(2).mean().sqrt() / v.pow(2).mean().sqrt()))
        assert abs(_slope(Ks, ys) + 1) < 0.05, (v_kind, _slope(Ks, ys))
        assert all(math.exp(-4 * M) / 2 <= y * K <= math.exp(2 * M) for y, K in zip(ys, Ks)), ys


def test_sharp_attention_breaks_inverse_keys():
    """A score range growing like log K (one key boosted by log K: p_top = Theta(1)) is what makes the derivative
    O(v) for v on the top key: slope ~ 0 instead of -1. Exponents of the scores cannot see this (log K = K^0)."""
    Ks = [64, 256, 1024, 4096]
    ys = []
    for K in Ks:
        s = torch.zeros(K, dtype=DT)
        s[0] = math.log(K)
        p = torch.softmax(s, 0)
        v = torch.zeros(K, dtype=DT)
        v[0] = 1.0
        jv = p * (v - (p * v).sum())
        ys.append(float(jv.pow(2).mean().sqrt() / v.pow(2).mean().sqrt()))
    assert abs(_slope(Ks, ys)) < 0.05


# ----- 2. contract backward at init -----------------------------------------------------------------------------

def _uniform_ds(g: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Score gradient at constant scores (uniform causal attention) for output gradient g, values v."""
    T, D = v.shape
    s = torch.zeros(1, T, T, dtype=DT, requires_grad=True)
    out = attend(causal_softmax(s), v.view(1, T, D))
    (ds,) = torch.autograd.grad(out, s, g.view(1, T, D))
    return ds[0]


def test_common_part_constant_over_keys_is_annihilated():
    """softmax rows sum to 0, so a key part m shared by all keys contributes exactly 0 to da_q = sum_k dS_qk b_k:
    keys b_k = m + xi_k give the same da as xi_k alone (the rule's beta < 1 init term over-estimates this case)."""
    T, D = 64, 16
    g = _gen(0)
    grad, v, xi = (torch.randn(T, D, generator=g, dtype=DT) for _ in range(3))
    m = 5 * torch.randn(D, generator=g, dtype=DT)
    ds = _uniform_ds(grad, v)
    assert torch.allclose(ds @ (m + xi), ds @ xi, rtol=0, atol=1e-11)


def _da_ratio(T: int, beta: float, shared: bool, seed: int, D: int = 32) -> float:
    """RMS(da) / (RMS(dP) RMS(b)) over mid rows, tokens uniform over T^beta types (repeated content)."""
    g = _gen(seed)
    V = round(T ** beta)
    tok = torch.randint(0, V, (T,), generator=g)
    x = torch.randn(V, D, generator=g, dtype=DT)[tok]
    xv = x if shared else torch.randn(V, D, generator=g, dtype=DT)[tok]
    wk, wv = (torch.randn(D, D, generator=g, dtype=DT) / D ** 0.5 for _ in range(2))
    b, v = x @ wk, xv @ wv
    grad = torch.randn(T, D, generator=g, dtype=DT)
    da = _uniform_ds(grad, v) @ b
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    mid = slice(T // 4, 3 * T // 4)
    rms = lambda t: float(t.pow(2).mean().sqrt())   # noqa: E731
    return rms(da[mid]) / rms((grad @ v.T)[mask]) / rms(b)


def test_repeated_content_matches_beta_model():
    """Repeated tokens (K_eff = T^beta) with keys and values from separate tables: da ~ T^-beta/2 relative
    (rule's init reading, beta = 1/2: slope -1/4; independent positions would give -1/2)."""
    Ts = [64, 256, 1024]
    slopes = [_slope(Ts, [_da_ratio(T, 0.5, False, seed) for T in Ts]) for seed in range(2)]
    assert abs(np.mean(slopes) + 0.25) < 0.08, slopes


def test_shared_input_adds_a_term_the_init_reading_misses():
    """Keys and values from the same input (real attention), independent positions (beta = 1): the key-value
    correlation through the input gives da a T-independent part of relative size n^-1/2, so at T >> n the slope
    is well above the rule's -1/2 (it tends to 0)."""
    Ts = [256, 1024]
    slope = np.mean([_slope(Ts, [_da_ratio(T, 1.0, True, seed) for T in Ts]) for seed in range(2)])
    assert slope > -0.3, slope


# ----- 3. norm backward: radial fraction ------------------------------------------------------------------------

def _exact_over_bound(u: torch.Tensor, x: torch.Tensor, eps: float = 1e-12) -> float:
    """rms_norm_backward's exact mean(dx^2) over the rule's bound mean(u^2) / (ms + eps), summed over rows."""
    n = x.shape[-1]
    ms = x.pow(2).mean(-1) + eps
    bound = u.pow(2).mean(-1) / ms
    exact = bound - (u * x).sum(-1) ** 2 * (2 - (ms - eps) / ms) / (n ** 2 * ms ** 2)
    return float(exact.sum() / bound.sum())


def test_norm_backward_exact_formula_is_autograd():
    g = _gen(0)
    x = torch.randn(8, 40, generator=g, dtype=DT).requires_grad_(True)
    u = torch.randn(8, 40, generator=g, dtype=DT)
    u = u + 3 * x.detach()                              # a large radial part, so the deficit is visible
    (dx,) = torch.autograd.grad(torch_ops.norm(x, (-1,)), x, u)
    ms = x.detach().pow(2).mean(-1) + 1e-12
    assert abs(float(dx.pow(2).mean(-1).sum() / (u.pow(2).mean(-1) / ms).sum()) - _exact_over_bound(u, x.detach())) < 1e-12


def test_random_gradient_radial_fraction_is_inverse_width():
    """A gradient independent of x's direction (init): 1 - exact/bound = cos^2(u, x) ~ 1/n, so the bound the rule
    reads is exact in exponent."""
    ns = [32, 128, 512, 2048]
    fr = []
    for n in ns:
        g = _gen(n)
        x, u = torch.randn(256, n, generator=g, dtype=DT), torch.randn(256, n, generator=g, dtype=DT)
        fr.append(1 - _exact_over_bound(u, x))
    assert abs(_slope(ns, fr) + 1) < 0.1, fr


def test_radial_part_lowers_by_a_constant_only():
    """u = t + lambda x with a tangential part t of comparable size: the ratio is the tangential share
    |t|^2 / |u|^2, a width-independent constant; it is only small when the tangential part (the gradient that
    reaches everything before the norm) is lower order."""
    for n in (64, 1024):
        g = _gen(n)
        x = torch.randn(64, n, generator=g, dtype=DT)
        t = torch.randn(64, n, generator=g, dtype=DT)
        t = t - (t * x).sum(-1, keepdim=True) / x.pow(2).sum(-1, keepdim=True) * x   # exactly tangential
        u = t + 1.0 * x
        assert abs(_exact_over_bound(u, x) - 0.5) < 0.05


# ----- gain / lerp second-order terms ---------------------------------------------------------------------------

LOGIT_RATIOS = [1, 2, 4, 8]                        # d_model 32..256


def _logit_scale_rules():
    from tensor_engine import derive_for, parameterize
    from tensor_engine.model_zoo.models import deep_transformer
    graph = deep_transformer(logit_scale=True)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    return graph, d, parameterize(d, ADAM)


def _logit_gain_step(rules, ratio: float, seed: int) -> dict[str, float]:
    """One `EngineOptimizer` Adam step of `deep_transformer(logit_scale=True)` under ``rules``; the parts of the
    logit scale's exact output change (x + dx)(w + dw) - x w = dx w + x dw + dx dw (claims.GAIN_DELTA)."""
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer

    graph, d, rules = rules
    base = {"vocab": 32, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(base, {"width": ratio, "depth": 1.0}, {"stream": 1})).double()
    groups = param_groups(model, 0.03, 1e-12, optimizer=ADAM)
    (lr,) = [g["lr"] for g in groups if g["name"].startswith("logit_scale__")]
    opt = EngineOptimizer(groups)
    tokens = torch.randint(0, 32, (4, 8), generator=_gen(100 + seed))
    w0 = model.params["logit_scale__0"].detach().clone()
    (y0,), rec0 = model(tokens, record=True)
    loss_fn([y0], tokens).backward()
    opt.step()
    with torch.no_grad():
        (y1,), rec1 = model(tokens, record=True)
    x0 = rec0["unembed"][0]
    dx, dw = rec1["unembed"][0] - x0, model.params["logit_scale__0"].detach() - w0
    first, second = dx * w0 + x0 * dw, dx * dw
    torch.testing.assert_close(y1 - y0.detach(), first + second, rtol=0, atol=1e-12)

    def rms(t):
        return t.pow(2).mean().sqrt().item()
    return {"lr": lr, "x": rms(x0), "dx": rms(dx), "dw/w": rms(dw) / rms(w0), "second/first": rms(second) / rms(first)}


def _mean_slope(runs, key) -> float:
    """Slope over LOGIT_RATIOS of ``key``, per seed (runs[seed][ratio]), averaged over the seeds."""
    return float(np.mean([_slope(LOGIT_RATIOS, [r[key] for r in seed]) for seed in runs]))


def test_logit_gain_second_order_term_binds_the_logit_scale_lr(monkeypatch):
    """GAIN_DELTA's dx dw (grown + dx) dominates only if dx > x and dw > w. The logit scale's input (muP logits) is
    n^-1/2 at init and changes by ~1 in one step, so the term is what sets its lr: with it, lr 1 and dx dw / (first
    order) is constant in n; derived without it, lr n^1/2 and the dropped term outgrows every kept one (slope +1/2)."""
    from tensor_engine import rules as R
    from tensor_engine.claims import GAIN_DELTA
    from tensor_engine.primitives.gain import Gain

    engine = _logit_scale_rules()
    monkeypatch.setattr(Gain, "delta", lambda self, op, xs, dxs, p, ctx: R._present(
        GAIN_DELTA, sigma=p.sigma, dx=dxs[0], mu=p.mu, x=xs[0]))             # first order only
    first_order = _logit_scale_rules()
    assert first_order[2]["logit_scale"].lr == engine[2]["logit_scale"].lr + Mono.of(width=Fraction(1, 2))
    for rules, shift in ((engine, 0.0), (first_order, 0.5)):
        runs = [[_logit_gain_step(rules, r, seed) for r in LOGIT_RATIOS] for seed in range(3)]
        assert abs(_mean_slope(runs, "lr") - shift) < 1e-9                       # the executed group's lr
        assert abs(_mean_slope(runs, "x") + 0.5) < 0.05                           # muP logits at init
        # dx = a + b n^-1/2 (readout update + W0 dh): dx / x between 0 (dx ~ x, the null) and 1/2
        assert 0.25 < _mean_slope(runs, "dx") - _mean_slope(runs, "x") < 0.55
        assert abs(_mean_slope(runs, "second/first") - shift) < 0.05, shift
        if rules is engine:                                                       # dw << w, constant in n
            assert all(r["dw/w"] < 0.1 for seed in runs for r in seed) and abs(_mean_slope(runs, "dw/w")) < 1e-6
