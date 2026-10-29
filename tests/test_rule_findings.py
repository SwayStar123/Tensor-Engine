"""Round-2 decisions on three round-1 formalization findings, each recorded with a small numeric check.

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
- concat part sizes: unequal parts conform (`GraphModel`); the backward's training term holds for SGD / Muon and
  over-estimates a diluted part under Adam.
CPU, float64, fixed seeds.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math

import numpy as np
import pytest
import torch

from tensor_engine import Graph, torch_ops, validate
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.parameterize import parameterize
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import conformance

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


# ----- concat part sizes ----------------------------------------------------------------------------------------

CONCAT_BASE = {"in": 16, "out": 16, "h": 32}
CONCAT_RATIOS = (4, 16, 128)                                   # n = 128..4096


class _SumShape(Shape):
    """The concatenated dim "cat" at the sum of its parts' extents (one power law cannot state n + k)."""

    def size(self, graph, dim_name):
        size = super().size                     # zero-argument super() is not available inside the generator
        return sum(size(graph, part) for part in ("h", "c")) if dim_name == "cat" else size(graph, dim_name)


def _concat_graph(c_axes: dict, frozen: str | None) -> Graph:
    """loss(W_out cat(relu(W_h x), W_c t)): a width part h next to a part c of size ``c_axes``."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), g.dim("h", width=1), "W_h"), "relu", name="hh")
    c = g.linear(g.input("t", d_in, encoding="dense"), g.dim("c", **c_axes), "W_c")
    g.loss(g.linear(g.concat([h, c], (g.dim("cat", width=1),), "y"), d_out, "W_out"))
    if frozen is not None:
        g.freeze(frozen)
    return g


def _concat_checks(monkeypatch, c_axes: dict, c_base: int, frozen=None) -> dict:
    """`validate.conformance` (Adam) along width, by (quantity, name)."""
    monkeypatch.setattr(validate, "Shape", _SumShape)
    checks = conformance(_concat_graph(c_axes, frozen), ADAM, "width", ratios=CONCAT_RATIOS,
                         base={**CONCAT_BASE, "c": c_base, "cat": CONCAT_BASE["h"] + c_base}, batch=4, seq=1, seeds=3)
    return {(c.quantity, c.name): c for c in checks}


@pytest.mark.parametrize("c_axes,c_base", [({"width": 1}, 32), ({"width": 1}, 8), ({}, 8)],
                         ids=["equal", "quarter", "fixed"])
def test_concat_unequal_parts_conform(monkeypatch, c_axes, c_base):
    """Parts n and n (null), n and n/4, n and a fixed k (a conditioning embedding): forward, per-part gradients,
    parameter gradients and one-step changes all at the engine's exponents."""
    checks = _concat_checks(monkeypatch, c_axes, c_base)
    assert {("grad", "hh"), ("grad", "W_c"), ("delta", "y")} <= set(checks)
    assert [str(c) for c in checks.values() if c.exceeds(0.1)] == []


def test_concat_dilution_is_size_weighted(monkeypatch):
    """A trained fixed-size part next to a frozen width part: cat and its change are diluted to n^-1/2 (the
    size-weighted mean square), where the max of the part scales would say 1; with the width part trained instead
    (null) both readings agree."""
    diluted = _concat_checks(monkeypatch, {}, 8, frozen="W_h")
    null = _concat_checks(monkeypatch, {}, 8, frozen="W_c")
    for key in (("forward", "y"), ("delta", "y")):
        assert abs(diluted[key].engine + 0.5) < 1e-9 and abs(diluted[key].error) < 0.1
        assert abs(diluted[key].measured) > 0.4               # the max-of-scales reading (0) is off
        assert abs(null[key].engine) < 1e-9 and abs(null[key].error) < 0.1


def _trained_slices(graph, optimizer, d, ratio: float, seed: int, batch: int = 4, positions: int = 8) -> np.ndarray:
    """Mean squares of the trained part dW^T g' on h's and on c's slice: one engine step of W_out, then g' on a fresh
    batch."""
    shape = _SumShape({**CONCAT_BASE, "c": 8, "cat": CONCAT_BASE["h"] + 8}, validate._ratios("width", ratio), {})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, optimizer), shape)
    opt = EngineOptimizer(param_groups(model, 1e-3, validate.BASE_EPS, optimizer=optimizer))

    def gradient(record: bool):
        inputs = validate._inputs(graph, shape, batch, positions)
        targets = torch.randint(0, validate._classes(graph, shape), (batch, positions))
        opt.zero_grad()
        logits, rec = model(None, inputs=inputs, record=record, retain_grad=record)
        validate._objective(graph.loss_inputs[0], logits[0], targets, batch).backward()
        return rec

    before = model.params["W_out__0"].detach().clone()
    gradient(False)
    opt.step()
    rec = gradient(True)
    trained = rec["W_out"][0].grad @ (model.params["W_out__0"].detach() - before)   # stored scale: a common factor
    n = shape.size(graph, "h")
    return np.array([trained[..., :n].pow(2).mean().item(), trained[..., n:].pow(2).mean().item()])


@pytest.mark.parametrize("frozen", ["W_h", "W_c"], ids=["diluted", "null"])
@pytest.mark.parametrize("optimizer,proportional", [(SGD, True), (MUON, True), (ADAM, False)],
                         ids=["sgd", "muon", "adam"])
def test_concat_training_slice_needs_an_input_proportional_update(frozen, optimizer, proportional):
    """The backward's training term reads the trained part dW^T g' of g's slice i at xs_i - x_cat, i.e. slices
    differing by x_c - x_h: right when the update's input factor is proportional to cat(xs) (SGD: dW = -lr sum g y^T;
    Muon: dW's row space is the span of the y's), so the slices are in the ratio of y's entries. Adam normalises
    each input coordinate (dW is invariant to rescaling a column of y), so its slices are alike (slope 0). Exact for
    one step (no lr or step count to tune). Diluted (W_h frozen): engine gap 1/2, Adam measures 0, an over-estimate
    by n^(1/2); null (W_c frozen, x_h = x_c): engine gap 0, every optimizer measures 0."""
    graph = _concat_graph({}, frozen)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    gap = float(d.grad["W_c"].get("width") - d.grad["hh"].get("width"))
    assert gap == (0.5 if frozen == "W_h" else 0.0)
    energies = [sum(_trained_slices(graph, optimizer, d, r, seed) for seed in range(3)) for r in CONCAT_RATIOS]
    ratios = [math.sqrt(c / h) for h, c in energies]           # rms of c's slice over h's, pooled over seeds
    measured = _slope(CONCAT_RATIOS, ratios)
    assert abs(measured - (gap if proportional else 0.0)) < 0.1, measured
    if frozen == "W_h" and not proportional:
        assert measured < gap - 0.3                          # the engine over-estimates the diluted part's slice


def test_concat_dim_must_carry_the_parts_leading_order():
    """The joined dim's size must be the leading order of the parts' sum: a mismatch (the downstream fan-in would
    read another size than the rule's total) and parts on incomparable axes (no single power law) are refused."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h, c, k = (g.linear(x, g.dim(name, **axes), f"W_{name}")
               for name, axes in (("h", {"width": 1}), ("c", {"heads": 1}), ("k", {})))
    with pytest.raises(ValueError, match=r"cat scales as 1, but the sum of the parts' extents \(n, 1\) as n"):
        g.concat([h, k], (g.dim("cat"),), "y")
    with pytest.raises(ValueError, match=r"no part dominates the size \(n, heads\)"):
        g.concat([h, c], (g.dim("cat2", width=1),), "z")
    assert g.concat([h, k], (g.dim("cat3", width=1),), "w").producer.attrs["axis"].name == "cat3"
