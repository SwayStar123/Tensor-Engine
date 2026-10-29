"""Round-2 decisions on three round-1 formalization findings, each recorded with a small numeric check.

1. softmax_derivative (rules.delta / rules.backward softmax, exponent v - keys in every regime): not a rule
   error. For any scores, sum_k dS_k^2 <= (max_k p_k)^2 sum_k v_k^2 and >= (min_k p_k)^2 sum_k (v_k - vbar)^2,
   so a bounded score range (|s_k - s_j| <= 2M) gives the -keys exponent with constants e^{+-4M}. The rule
   assumes spread attention; sharp attention needs a score range growing like log K, which exponents do not
   see (scores stay "O(1)" in exponent), and then the derivative is O(v), not O(v / K). Under sharp attention the
   W_q / W_k lrs still hold (through attend: Cov_p, bounded by the aligned reading; Adam and SGD executed).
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
CPU, float64, fixed seeds.
"""
from tensor_engine.primitives.softmax import Softmax, causal_softmax, softmax
from tensor_engine.primitives.attend import attend

import math
from functools import lru_cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, EngineOptimizer, derive_for, parameterize, torch_ops
from tensor_engine.model_zoo.models import attention_block
from tensor_engine.torch_model import GraphModel, Shape, param_groups

DT = torch.float64


def _slope(xs, ys) -> float:
    return float(np.polyfit(np.log(xs), np.log(ys), 1)[0])


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


# ----- 1. softmax derivative (and under sharp attention) ----------------------------------------------------------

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


def test_softmax_derivative_gain_is_set_by_effective_keys():
    """sum_k (J v)_k^2 = sum_k p_k^2 (v_k - <p, v>)^2, so for v with i.i.d. entries of variance 1 independent of p,
    E sum (J v)^2 = S2 - 2 S3 + S2^2 (S_n = sum p^n): the per-entry gain RMS(J v) / RMS(v) is ~ (S2 / K)^(1/2), i.e.
    K^-1 when spread (S2 ~ 1/K, the rule) and K^-1/2 at a Theta(1) top weight (S2 = Theta(1))."""
    Ks, samples = [64, 256, 1024], 4000
    for gap, slope in ((0.0, -1.0), (1.0, -0.5)):       # top key's score lead: gap * ln K (p_top -> 1/2 at gap 1)
        ys = []
        for K in Ks:
            s = torch.zeros(samples, 1, K, dtype=DT)
            s[..., 0] = gap * math.log(K)
            s.requires_grad_(True)
            p = softmax(s, "none")                                     # the executed softmax, every key visible
            v = torch.randn(samples, 1, K, generator=_gen(K), dtype=DT)
            (jv,) = torch.autograd.grad(p, s, v)
            s2, s3 = p.detach()[0, 0].pow(2).sum(), p.detach()[0, 0].pow(3).sum()
            measured = float(jv.pow(2).sum(2).mean())
            assert abs(measured / float(s2 - 2 * s3 + s2 ** 2) - 1) < 0.1, (gap, K)
            ys.append(math.sqrt(measured / K))
        assert abs(_slope(Ks, ys) - slope) < 0.05, (gap, _slope(Ks, ys))


@lru_cache(maxsize=None)
def _attention_rules(optimizer):
    graph = attention_block()
    d = derive_for(graph, optimizer)
    return graph, d, parameterize(d, optimizer)


def _sharpen(monkeypatch, gap: float) -> None:
    """Offset key 0's score by gap * ln(visible keys) in every row of every executed softmax (scores laid out
    (batch, queries, keys, ...))."""
    run = Softmax.run

    def offset(self, op, xs, w, ctx):
        s = xs[0]
        bias = torch.zeros(s.shape[1:3], dtype=s.dtype)
        bias[:, 0] = gap * torch.log(torch.arange(1, s.shape[1] + 1, dtype=s.dtype))
        return run(self, op, [s + bias.view(1, *bias.shape, *[1] * (s.dim() - 3))], w, ctx)
    monkeypatch.setattr(Softmax, "run", offset)


def _score_step(T: int, seed: int, optimizer, name: str) -> tuple[float, float, float]:
    """One step of parameter ``name`` alone at its derived lr on the executed `attention_block` (causal, T positions),
    over the queries with >= T/2 visible keys: per-entry RMS change of the weights, RMS change of the attention output,
    mean sum_k p_k^2."""
    graph, d, rules = _attention_rules(optimizer)
    torch.manual_seed(seed)
    base = {"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8}
    model = GraphModel(graph, d, rules, Shape(base, {"seq": T / 16, "width": 1}, {})).double()
    groups = param_groups(model, 1e-2, 1e-12, optimizer=optimizer)
    opt = EngineOptimizer([g for g in groups if g["name"].startswith(name)])
    tokens, targets = torch.randint(0, 64, (1, T)), torch.randint(0, 64, (1, T))
    (y,), before = model(tokens, record=True)
    torch.nn.functional.cross_entropy(y.reshape(-1, 64), targets.reshape(-1), reduction="sum").backward()
    opt.step()
    with torch.no_grad():
        _, after = model(tokens, record=True)
    p, rows = before["probs"][0], slice(T // 2, T)
    visible = torch.ones(T, T, dtype=torch.bool).tril().view(1, T, T, 1).expand_as(p)[:, rows]
    dp = float((after["probs"][0] - p)[:, rows][visible].pow(2).mean().sqrt())
    dout = float((after["attn"][0] - before["attn"][0])[:, rows].pow(2).mean().sqrt())
    return dp, dout, float(p[:, rows].pow(2).sum(2).mean())


def _regime(optimizer, name: str, gap: float, monkeypatch) -> np.ndarray:
    """`_score_step` at T = 64, 256, 1024 (three seeds each, averaged): rows (dp, dout, sum p^2) per T."""
    _sharpen(monkeypatch, gap)
    r = np.array([[_score_step(T, seed, optimizer, name) for seed in (T, T + 1, T + 2)] for T in _TS]).mean(1)
    monkeypatch.undo()
    return r


_TS = [64, 256, 1024]


@pytest.mark.parametrize("optimizer,name", [(ADAM, "W_q"), (ADAM, "W_k"), (SGD, "W_q"), (SGD, "W_k")],
                         ids=["adam-W_q", "adam-W_k", "sgd-W_q", "sgd-W_k"])
def test_sharp_attention_keeps_the_score_lrs(optimizer, name, monkeypatch):
    """Score offsets of 0, 1, 3 ln T on key 0 (spread; sharp, sum p^2 ~0.2; saturated). Sharp/spread: the weights' change
    grows (the per-entry rule under-estimates), the output change does not (Cov_p(ds, v) through attend), far below the
    independent-v gain sqrt(S2 ratio) (alternative); saturated falls (lazy). Adam: output slope 0; SGD: +1/2 for both
    regimes (its gradient sums the T positions, todo P2.13), not a softmax effect. W_v reads no softmax derivative: not a case."""
    _, d, rules = _attention_rules(optimizer)
    assert rules[name].lr.get("seq") == 0 and "spread attention" in {s.name for s in d.stated}
    spread, sharp, saturated = (_regime(optimizer, name, gap, monkeypatch) for gap in (0.0, 1.0, 3.0))
    assert spread[-1, 2] < 0.01 and sharp[:, 2].min() > 0.1 and saturated[:, 2].min() > 0.99
    assert _slope(_TS, sharp[:, 0] / spread[:, 0]) > 0.3
    out = sharp[:, 1] / spread[:, 1]
    assert _slope(_TS, out) < 0.3 and out[-1] < 0.5 * math.sqrt(sharp[-1, 2] / spread[-1, 2]), out
    assert _slope(_TS, saturated[:, 1] / spread[:, 1]) < -1.25
    assert abs(_slope(_TS, spread[:, 1]) - (0.0 if optimizer is ADAM else 0.5)) < 0.2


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
