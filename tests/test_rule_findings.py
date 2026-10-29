"""Round-2 decisions on three round-1 formalization findings, each recorded with a small numeric check.

1. softmax_derivative (rules.delta / rules.backward softmax, exponent v - keys in every regime): not a rule
   error. For any scores, sum_k dS_k^2 <= (max_k p_k)^2 sum_k v_k^2 and >= (min_k p_k)^2 sum_k (v_k - vbar)^2,
   so a bounded score range (|s_k - s_j| <= 2M) gives the -keys exponent with constants e^{+-4M}. The rule
   assumes spread attention; sharp attention needs a score range growing like log K, which exponents do not
   see (scores stay "O(1)" in exponent), and then the derivative is O(v), not O(v / K).
2. contract backward at init (value_independence beta < 1): a stated assumption. The beta model is right
   for repeated content (keys equal for repeated tokens, so dS repeats with them); a common part constant
   over the keys is annihilated exactly by the softmax's zero row sums (the rule over-estimates by
   T^((1 - beta)/2)); keys and values read from one input of width D give exactly dq_t = f W_k^T Cov_p(x) W_v g_t,
   mean square (1 + T_eff / D) times the init reading's: missed once T_eff > D (narrowed; the training reading
   bounds it, and no coefficient reads the init reading alone).
3. rms_norm_backward (the rule reads the bound mean(u^2)/(ms + eps)): exact in exponent. The deficit is the
   radial fraction cos^2(u, x): ~1/n for a gradient independent of x's direction (init), and a constant
   below 1 in training (docs: measured), never dominant in exponent, because the tangential part is the
   gradient that trains everything before the norm.
CPU, float64, fixed seeds.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math
from fractions import Fraction

import numpy as np
import torch

from tensor_engine import torch_ops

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


def _attention_query_grad(T: int, D: int, n: int, shared: bool, seed: int, batch: int = 4):
    """dq of one head through the executed ops (q, k, v = x W, contract with factor 1/n, causal softmax, attend), the
    keys' and values' input x (B, T, D), the weights, probabilities and output gradient; ``shared``: v reads x
    (real attention), else an independent table (the null: no key-value correlation)."""
    g = _gen(seed)
    x = torch.randn(batch, T, D, generator=g, dtype=DT)
    xv = x if shared else torch.randn(batch, T, D, generator=g, dtype=DT)
    wq, wk, wv = (torch.randn(D, n, generator=g, dtype=DT) / D ** 0.5 for _ in range(3))
    q = (x @ wq).requires_grad_(True)
    p = causal_softmax(torch_ops.contract(q, x @ wk, 1, 1 / n))
    out = attend(p, xv @ wv)
    grad = torch.randn(out.shape, generator=g, dtype=DT)
    (dq,) = torch.autograd.grad(out, q, grad)
    return dq, x, xv, wk, wv, p.detach(), grad


def test_query_gradient_is_the_attended_cross_covariance():
    """Exact on the executed ops: dq_t = f W_k^T Cov_p_t(x, x_v) W_v g_t, the covariance under row t's weights. Its mean
    over the input is (1 - sum_k p_tk^2) W_k^T Sigma W_v g_t when keys and values read the same input (x_v = x), a
    T-independent term; zero for independent tables (the null)."""
    for shared in (True, False):
        dq, x, xv, wk, wv, p, grad = _attention_query_grad(40, 12, 4, shared, 0, batch=2)
        mean, mean_v = p @ x, p @ xv
        cov = torch.einsum("btk,bki,bkj->btij", p, x, xv) - mean[..., :, None] * mean_v[..., None, :]
        expected = torch.einsum("in,btij,jm,btm->btn", wk, cov, wv, grad) / 4
        assert torch.allclose(dq, expected, rtol=0, atol=1e-12)


def _excess(T: int, D: int, shared: bool, seeds: int = 6, n: int = 8) -> tuple[float, float]:
    """(ms(dq) / ms(dq of the null) - 1, mean T_eff / D) over the rows past T/2, T_eff = (1 - sum p^2)^2 / sum p^2."""
    rows = slice(T // 2, None)
    ms, null, t_eff = [], [], []
    for seed in range(seeds):
        dq, *_, p, _ = _attention_query_grad(T, D, n, shared, seed)
        ms.append(float(dq[:, rows].pow(2).mean()))
        null.append(float(_attention_query_grad(T, D, n, False, 1000 + seed)[0][:, rows].pow(2).mean()))
        energy = p[:, rows].pow(2).sum(-1)
        t_eff.append(float(((1 - energy) ** 2 / energy).mean()))
    return np.mean(ms) / np.mean(null) - 1, np.mean(t_eff) / D


def test_shared_input_excess_is_effective_keys_over_fan_in():
    """Mean square of W_k^T Cov_p(x) W_v g: coherent (1 - sum p^2)^2 |W_k^T W_v g|^2 ~ n/D against the independent
    reading's sum p^2 n (per |g|^2), so ms(dq) = reading x (1 + T_eff / D): the crossover is T_eff ~ D, the keys' and
    values' fan-in (not the head dim), and the excess is a function of T / D alone. The null (independent tables)
    does not fire."""
    for D, T in ((16, 128), (24, 192)):
        excess, predicted = _excess(T, D, True)
        assert predicted > 4 and 0.7 < excess / predicted < 1.3, (D, T, excess, predicted)
    excess, predicted = _excess(128, 16, False)
    assert abs(excess) < 0.1 * predicted, (excess, predicted)


def test_shared_input_term_sets_no_coefficient():
    """The engine reads the init gradient only next to the training one (`ParamResult.grad_peak` for an update linear
    in the gradient; Adam's eps reads the training scale): the missed term, the init reading times (T / D)^(1/2) on
    the query, is below the training (aligned) reading, so no coefficient changes; only first-step (k = 1) reports
    (`damping`, `onset.orders`) read the init reading alone, an under-estimate along the positions axis for T > D."""
    from tensor_engine import SGD, derive_for
    from tensor_engine.assumptions import Assumptions, GradientScale
    from tensor_engine.exponents import Mono
    from tensor_engine.model_zoo.models import attention_block
    graph = attention_block()
    init, training = (derive_for(graph, SGD, Assumptions(gradient_scale=s)) for s in GradientScale)
    missed = init.grad["W_q"] + Mono.of(seq=Fraction(1, 2), width=Fraction(-1, 2))    # d_model grows with width
    assert not missed.le(init.grad["W_q"]) and missed.le(training.grad["W_q"])
    for name, r in training.params.items():
        assert r.grad_peak == r.grad, name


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
