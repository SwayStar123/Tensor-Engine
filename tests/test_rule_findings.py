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
   below 1 in training, never dominant in exponent, because the tangential part is the gradient that trains
   everything before the norm. Measured on trained zoo transformers (pre-norm and nGPT stream, width 64-256): flat
   in width, largest at the final norm (~0.8, the readout's update is built from its inputs). It fails in exponent
   only when a consumer reads the output's magnitude at a higher order than its direction (a loss on the norm
   output itself): then the rule over-estimates the input gradient, which errs on the safe side (Adam eps too large,
   SGD lr too small: under-maximal, never unstable).
CPU, float64, fixed seeds.
"""
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import math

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


def _radial_shares(model, tokens, loss) -> dict[str, float]:
    """cos^2(u, x) of every norm (u = gain * output gradient), |u|^2-weighted over its statistic groups, on the shipped
    GraphModel."""
    from tensor_engine.primitives.norm import _statistic_axes
    model.tape = []
    model.zero_grad()
    outs, _ = model(tokens)
    norms = [(op, layer, xs[0].detach(), out) for op, layer, xs, out in model.tape if op.kind == "norm"]
    model.tape = None
    for *_, out in norms:
        out.retain_grad()
    loss(outs).backward()
    shares = {}
    for op, layer, x, out in norms:
        u = out.grad if op.param is None else out.grad * model.used_parameter(op, layer).detach()
        axes = _statistic_axes(op, x.shape)
        radial = (u * x).sum(axes) ** 2 / x.pow(2).sum(axes)     # weighted by |u|^2: rows without gradient drop out
        shares[f"{op.output.name}@{layer}"] = float(radial.sum() / u.pow(2).sum())
    return shares


def _trained_transformer_shares(stream: str, widths=(64, 128, 256), steps: int = 30) -> dict[int, dict[str, float]]:
    """Radial share of every norm of the zoo transformer (qk-norm) after engine-Adam steps on a learnable task
    (next token = token + 1)."""
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.model_zoo.models import deep_transformer
    from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    graph = deep_transformer(stream=stream, qk_norm=True)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    base = {"vocab": 16, "d_model": widths[0], "heads": widths[0] // 8, "head_dim": 8, "d_ff": 2 * widths[0]}
    result = {}
    for n in widths:
        torch.manual_seed(0)
        model = GraphModel(graph, d, rules, Shape(base, {"width": n / widths[0], "depth": 1.0}, {"stream": 2})).to(DT)
        opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=ADAM))
        g = _gen(1)
        for _ in range(steps):
            tokens = torch.randint(0, 16, (4, 8), generator=g)
            opt.zero_grad()
            loss_fn(model(tokens)[0], (tokens + 1) % 16).backward()
            opt.step()
        probe = torch.randint(0, 16, (8, 8), generator=g)
        result[n] = _radial_shares(model, probe, lambda outs: loss_fn(outs, (probe + 1) % 16))
    return result


def test_trained_tangential_share_is_flat_in_width():
    """Shipped path: pre-norm and nGPT-stream zoo transformers (qk-norm) after engine-Adam training. Every norm's
    tangential share 1 - cos^2 (= exact / bound) stays bounded below and flat in width, so the bound the rule reads is
    exact in exponent. The final norm before the trained readout is the largest radial share (~0.75-0.9: the readout's
    update is built from its own inputs), a constant over widths 128-512 (measured), not a rate. The slope fires on the
    alternative (`test_radial_loss_head_makes_the_bound_over_estimate`: -1)."""
    for stream in ("prenorm", "normalized"):
        shares = _trained_transformer_shares(stream)
        ws = sorted(shares)
        for name in shares[ws[0]]:
            tangential = [1 - shares[n][name] for n in ws]
            assert min(tangential) > 0.1, (stream, name, tangential)
            assert _slope(ws, tangential) > -0.25, (stream, name, tangential)


def _radial_head_graph(radial: bool):
    """input -> W_in (width) -> norm (gain) -> readout; with ``radial`` the norm output also feeds a loss itself."""
    from tensor_engine import Graph
    g = Graph()
    n = g.dim("hidden", width=1)
    y = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "W_in"), "ln")
    if radial:
        g.loss(y)
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def _radial_head_sweep(radial: bool, widths=(64, 128, 256, 512, 1024)):
    """Per width at init, under the loss sum of 1/2 |head|^2: (1 - cos^2, the norm's measured input-gradient RMS,
    the rule's bound RMS(u) / RMS(x))."""
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    graph = _radial_head_graph(radial)
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    (norm,) = [op for op in graph.ops if op.kind == "norm"]
    rows = []
    for n in widths:
        torch.manual_seed(0)
        shape = Shape({"in": 16, "hidden": widths[0], "out": 8}, {"width": n / widths[0]}, {})
        model = GraphModel(graph, d, rules, shape).to(DT)
        x = torch.randn(32, 4, 16, generator=_gen(1), dtype=DT)
        outs, rec = model(None, inputs={"x": x}, record=True, retain_grad=True)
        sum(0.5 * o.pow(2).sum(-1).mean() for o in outs).backward()
        (h,), (y,) = rec["W_in"], rec["ln"]
        h, u = h.detach(), y.grad * model.used_parameter(norm, 0).detach()
        cos2 = ((u * h).sum(-1) ** 2 / (u.pow(2).sum(-1) * h.pow(2).sum(-1))).mean()
        rows.append((float(1 - cos2), float(rec["W_in"][0].grad.pow(2).mean().sqrt()),
                     float(u.pow(2).mean().sqrt() / h.pow(2).mean().sqrt())))
    return widths, rows


def test_radial_loss_head_makes_the_bound_over_estimate():
    """The alternative, from engine primitives: a loss read directly off a norm's output with O(1) per-entry
    sensitivity (1/2 |y|^2, a function of |y| alone) adds a gradient along x that the norm annihilates exactly. The
    tangential share 1 - cos^2 then falls with width and the measured input gradient falls below the rule's bound at
    a rate: an over-estimate in exponent (`Norm.assumes`, 'bounded radial share'). Null: the same graph without that
    head, where 1 - cos^2 -> 1 and the measured gradient tracks the bound."""
    ws, null = _radial_head_sweep(False)
    assert min(r[0] for r in null) > 0.8, null
    assert abs(_slope(ws, [r[1] / r[2] for r in null])) < 0.1, null
    ws, alt = _radial_head_sweep(True)
    assert _slope(ws, [r[0] for r in alt]) < -0.6, alt
    assert _slope(ws, [r[1] / r[2] for r in alt]) < -0.3, alt
