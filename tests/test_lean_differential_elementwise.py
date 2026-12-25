"""Differential test for area Elementwise: the executable Lean ops (formal/TensorEngine/Ops/Elementwise.lean, evaluated
on Float by `primcheck_elementwise`, helpers: tests/lean_runner.py) against the torch computations the engine
executes (float64):

  * activations: `torch_ops.act` (identity, relu, tanh, sigmoid, silu, exact gelu with a Lean-computed erf,
    tanh-approximated gelu, relu6, hardsigmoid, hardswish, sin, bounded_decay, softplus, sqrt_softplus, abs, exp, sqrt,
    the leaky_relu family) and their backward maps against `torch.autograd` of it;
  * `torch_ops.bias`, `torch_ops.gain` (parameter tiled along x's suffix), `torch_ops.residual` (and L of them in a
    row), `torch_ops.normalized_residual`; the `add`, `mul`, `scale`, `offset` ops (GraphModel executes them as
    the torch expressions `a + b`, `a * b`, `x * factor`; there is no torch_ops function for them), and the mul
    backward against autograd;
  * the HDiT ops, which GraphModel does not execute but the frontend traces from torch: `torch.lerp` (forward and
    autograd), `torch.cat`, `torch.repeat_interleave` (forward and autograd of the broadcast ops).

The claims in Generated/Elementwise.lean are proved about these Lean definitions at ℝ, so this test ties them to
the computation torch runs. Tolerance as in tests/test_lean_differential.py (summation-order rounding); cases
include saturating inputs, the kinks of relu, relu6, hardsigmoid and hardswish, bounded_decay's float32 cap, both
branches of torch.lerp's formula, and tiny normalised-residual inputs where eps matters at O(1).
"""
import math

import mpmath
import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.activations import ACTIVATIONS, key
from tests.lean_runner import RECORDING, differs, executed_activations, floats, lean, requires_lean
from tests.lean_runner import check as _check
from tests.lean_runner import randn as _randn

pytestmark = requires_lean
PRIMCHECK = "primcheck_elementwise"

EPS = 1e-12      # torch_ops.normalized_residual's default
FNS = ["relu", "tanh", "sigmoid", "silu", "gelu"]


def _inputs(gen):
    """Vectors covering ordinary, saturating, tiny, exactly-zero and large negative entries."""
    ordinary = _randn(gen, 17) * 2.0
    wide = torch.tensor([-745.0, -40.0, -30.0, -5.0, -1e-9, 0.0, 1e-9, 0.5, 5.0, 30.0, 40.0, 700.0],
                        dtype=torch.float64)
    return [ordinary, wide, _randn(gen, 1), _randn(gen, 64) * 1e-6]


def _grad(f, args, dy, wrt):
    """torch autograd: the gradients w.r.t. args[i], i in wrt, of <dy, f(*args)>."""
    args = [a.clone().requires_grad_(i in wrt) for i, a in enumerate(args)]
    y = f(*args)
    return torch.autograd.grad(y, [args[i] for i in wrt], grad_outputs=dy)


def test_activation_forward(lean):
    gen = torch.Generator().manual_seed(40)
    cases, refs = [], []
    for fn in FNS:
        for x in _inputs(gen):
            cases.append(["act", fn, str(x.numel()), *floats(x)])
            refs.append(torch_ops.act(x.view(1, 1, -1), fn))
    outs = lean(cases)
    _check(outs, refs, "activation forward")
    # the functions differ from one another and from a tanh-for-everything bug (a mixed-up dispatch would pass
    # a single-function comparison)
    x = _randn(gen, 9)
    by_fn = dict(zip(FNS, lean([["act", fn, "9", *floats(x)] for fn in FNS])))
    for i, f1 in enumerate(FNS):
        for f2 in FNS[i + 1:]:
            assert (by_fn[f1] - by_fn[f2]).abs().max() > 1e-3, (f1, f2)
    # silu is x * sigmoid(x), relu has a kink at 0 (no smooth stand-in)
    assert not differs(by_fn["silu"], x * torch.sigmoid(x))
    assert (by_fn["relu"] - torch.nn.functional.softplus(x)).abs().max() > 1e-2


def test_gelu_tanh_forward(lean):
    gen = torch.Generator().manual_seed(46)
    xs = _inputs(gen)
    outs = lean([["act", "gelu_tanh", str(x.numel()), *floats(x)] for x in xs])
    _check(outs, [torch_ops.act(x, "gelu_tanh") for x in xs], "gelu_tanh forward")


def test_activation_backward(lean):
    gen = torch.Generator().manual_seed(41)
    cases, refs = [], []
    for fn in FNS:
        for x in _inputs(gen):
            dy = _randn(gen, x.numel())
            cases.append(["act_vjp", fn, str(x.numel()), *floats(dy), *floats(x)])
            (grad,) = _grad(lambda t: torch_ops.act(t, fn), [x], dy, [0])
            refs.append(grad)
    outs = lean(cases)
    _check(outs, refs, "activation backward")
    # relu at exactly 0: torch's subgradient is 0 (the Lean map must agree, not use >= 0)
    (zero,) = lean([["act_vjp", "relu", "3", *floats(torch.ones(3, dtype=torch.float64)),
                     *floats(torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64))]])
    assert zero.tolist() == [0.0, 1.0, 0.0]


def test_abs_and_exp_backward(lean):
    """abs's and exp's backward maps (dy sgn(x), with torch's sgn 0 = 0; dy exp(x)) against torch autograd of
    `torch_ops.act`, on the generic inputs (exactly 0 among them) and at 0 exactly: abs's is 0 there."""
    gen = torch.Generator().manual_seed(48)
    cases, refs = [], []
    for fn in ("abs", "exp"):
        for x in _inputs(gen):
            dy = _randn(gen, x.numel())
            cases.append(["act_vjp", fn, str(x.numel()), *floats(dy), *floats(x)])
            refs.append(_grad(lambda t: torch_ops.act(t, fn), [x], dy, [0])[0])
    _check(lean(cases), refs, "abs / exp backward")
    (zero,) = lean([["act_vjp", "abs", "3", *floats(torch.ones(3, dtype=torch.float64)),
                     *floats(torch.tensor([0.0, 2.0, -2.0], dtype=torch.float64))]])
    assert zero.tolist() == [0.0, 1.0, -1.0]


def _registry_inputs(gen, fn):
    """The generic inputs, plus the activation's kinks (`Activation.breakpoints`) and their float neighbours; for a
    floored activation (sqrt) their magnitudes plus a positive floor 1e-3 (tiny, ordinary and large entries)."""
    edges = ACTIVATIONS[fn].breakpoints
    near = [x for e in edges for x in (math.nextafter(e, -math.inf), e, math.nextafter(e, math.inf))]
    xs = [*_inputs(gen), *([torch.tensor(near, dtype=torch.float64)] if near else [])]
    return [x.abs() + 1e-3 for x in xs] if ACTIVATIONS[fn].floored else xs


def test_every_registry_backward_map(lean):
    """Every registry activation but a family (`test_leaky_relu_family`) has a forward and a backward arm in
    `primcheck_elementwise` (`executed_activations`, the ops the act claims state), each against `torch_ops.act` and
    torch autograd of it, at its kinks too."""
    gen = torch.Generator().manual_seed(49)
    fns = [fn for fn, a in ACTIVATIONS.items() if a.parameter is None]
    assert set(fns) <= set(executed_activations()) and set(fns) <= set(executed_activations(backward=True))
    cases, refs = [], []
    for fn in fns:
        for x in _registry_inputs(gen, fn):
            dy = _randn(gen, x.numel())
            cases += [["act", fn, str(x.numel()), *floats(x)], ["act_vjp", fn, str(x.numel()), *floats(dy), *floats(x)]]
            refs += [torch_ops.act(x, fn), _grad(lambda t: torch_ops.act(t, fn), [x], dy, [0])[0]]
    _check(lean(cases), refs, "registry activations, forward and backward")
    # torch's hardswish slope is 0 at -3 and 1 at 3 (the open interval (-3, 3) takes x / 3 + 1/2); the decay gate's
    # backward is 0 where the float32 cap binds (a very negative input)
    ones = floats(torch.ones(3, dtype=torch.float64))
    hs, cap = lean([["act_vjp", "hardswish", "3", *ones, *floats(torch.tensor([-3.0, 0.0, 3.0], dtype=torch.float64))],
                    ["act_vjp", "bounded_decay", "3", *ones, *floats(torch.tensor([-40.0, 0.0, 1.0],
                                                                                 dtype=torch.float64))]])
    assert hs.tolist() == [0.0, 0.5, 1.0] and cap[0].item() == 0.0 and cap[1].item() != 0.0


@pytest.mark.parametrize("slope", [0.01, 0.2, 0.5, 0.999])
def test_leaky_relu_family(lean, slope):
    """`Ops.leakyRelu s` and `Ops.leakyReluVjp s` (the family's one statement, every s in [0, 1]) against
    F.leaky_relu at negative_slope s and its autograd, with torch's slope s at exactly 0."""
    gen = torch.Generator().manual_seed(50)
    fn = key("leaky_relu", {"negative_slope": slope})
    cases, refs = [], []
    for x in _inputs(gen):
        dy = _randn(gen, x.numel())
        cases += [["act_family", "leaky_relu", *floats(slope), str(x.numel()), *floats(x)],
                  ["act_family_vjp", "leaky_relu", *floats(slope), str(x.numel()), *floats(dy), *floats(x)]]
        refs += [torch_ops.act(x, fn), _grad(lambda t: torch_ops.act(t, fn), [x], dy, [0])[0]]
    _check(lean(cases), refs, f"leaky_relu at {slope}")
    (zero,) = lean([["act_family_vjp", "leaky_relu", *floats(slope), "1", *floats(1.0), *floats(0.0)]])
    assert zero.item() == slope


def test_flat_edged_activations(lean):
    """relu6 and hardsigmoid, forward and autograd backward, on the generic inputs and around every kink: torch's
    backward is 0 at the kinks (open intervals (0, 6) and (-3, 3)) and hardsigmoid's slope is ATen's float32 1/6."""
    gen = torch.Generator().manual_seed(45)
    kinks = {"relu6": (0.0, 6.0), "hardsigmoid": (-3.0, 3.0)}
    cases, refs = [], []
    for fn, edges in kinks.items():
        near = torch.tensor([x for e in edges for x in (e - 1e-7, math.nextafter(e, -math.inf), e,
                                                       math.nextafter(e, math.inf), e + 1e-7)], dtype=torch.float64)
        for x in [*_inputs(gen), near]:
            dy = _randn(gen, x.numel())
            cases.append(["act", fn, str(x.numel()), *floats(x)])
            refs.append(torch_ops.act(x, fn))
            cases.append(["act_vjp", fn, str(x.numel()), *floats(dy), *floats(x)])
            refs.append(_grad(lambda t: torch_ops.act(t, fn), [x], dy, [0])[0])
    _check(lean(cases), refs, "relu6 / hardsigmoid")
    edges = torch.tensor([-3.0, 0.0, 3.0, 6.0, 1.0], dtype=torch.float64)
    ones = floats(torch.ones(5, dtype=torch.float64))
    r6, hs = lean([["act_vjp", fn, "5", *ones, *floats(edges)] for fn in kinks])
    assert r6.tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]
    sixth = float(torch.tensor(1 / 6, dtype=torch.float32))
    assert hs.tolist() == [0.0, sixth, 0.0, 0.0, sixth] and sixth != 1 / 6


def test_edge_activations_backward(lean):
    """identity, hardswish, gelu_tanh, sin, bounded_decay: forward and backward on generic inputs, at hardswish's kinks
    and around bounded_decay's float32 cap 1 - 2^-24 (`torch.minimum`: 0 above, dy / 2 at the tie, dy below). The tie
    is a ~2e-9 wide interval whose ends Lean's and torch's exp place an ulp apart, so the points sit well clear of
    them."""
    gen = torch.Generator().manual_seed(48)
    tie = (-18.2449703, -18.2449702042, -18.2449701)
    cap = 1 - 2.0 ** -24
    decay = torch.exp(-5.0 * torch.sigmoid(torch.tensor(tie, dtype=torch.float64))).tolist()
    assert decay[0] > cap and decay[1] == cap and decay[2] < cap
    kinks = (-3.0, 3.0)
    edges = {"hardswish": [x for e in kinks for x in (e - 1e-7, math.nextafter(e, -math.inf), e,
                                                      math.nextafter(e, math.inf), e + 1e-7)],
             "bounded_decay": [*tie, -40.0]}
    cases, refs = [], []
    for fn in ["identity", "hardswish", "gelu_tanh", "sin", "bounded_decay"]:
        near = [torch.tensor(edges[fn], dtype=torch.float64)] if fn in edges else []
        for x in [*_inputs(gen), *near]:
            dy = _randn(gen, x.numel())
            cases.append(["act", fn, str(x.numel()), *floats(x)])
            refs.append(torch_ops.act(x, fn))
            cases.append(["act_vjp", fn, str(x.numel()), *floats(dy), *floats(x)])
            refs.append(_grad(lambda t: torch_ops.act(t, fn), [x], dy, [0])[0])
    _check(lean(cases), refs, "identity / hardswish / gelu_tanh / sin / bounded_decay")
    # the branches themselves: hardswish's one-sided kinks, bounded_decay's 0 / half / full gradient at the cap
    ones = floats(torch.ones(4, dtype=torch.float64))
    hw, bd = lean([["act_vjp", "hardswish", "4", *ones, *floats(torch.tensor([-3.0, 3.0, 0.0, -4.0],
                                                                           dtype=torch.float64))],
                   ["act_vjp", "bounded_decay", "3", *ones[:3], *floats(torch.tensor(tie, dtype=torch.float64))]])
    assert hw.tolist() == [0.0, 1.0, 0.5, 0.0]
    (full,) = _grad(lambda t: torch_ops.act(t, "bounded_decay"), [torch.tensor(tie, dtype=torch.float64)],
                    torch.ones(3, dtype=torch.float64), [0])
    s = torch.sigmoid(torch.tensor(tie, dtype=torch.float64))
    slope = torch.exp(-5.0 * s) * -5.0 * (1 - s) * s
    assert full[0] == 0.0 and full[1] == 0.5 * slope[1] and full[2] == slope[2]
    _check([bd], [full], "bounded_decay at its cap")


def test_gate_activations_forward(lean):
    """softplus, sqrt_softplus forward on the generic inputs and around softplus' threshold 20 (above it torch returns
    x, which differs from log(1 + e^x) by ~e^-20, far above the tolerance), and bounded_decay at its float32 cap
    (reached for a very negative input); hardswish, sin and bounded_decay's generic forward are in
    `test_edge_activations_backward`."""
    gen = torch.Generator().manual_seed(47)
    fns = ["softplus", "sqrt_softplus"]
    threshold = torch.tensor([19.0, 20.0, math.nextafter(20.0, math.inf), 20.5, 25.0], dtype=torch.float64)
    xs = [*_inputs(gen), threshold]
    cases = [["act", fn, str(x.numel()), *floats(x)] for fn in fns for x in xs]
    _check(lean(cases), [torch_ops.act(x, fn) for fn in fns for x in xs], "gate activations forward")
    sp, cap = lean([["act", "softplus", "1", *floats(threshold[3:4])],
                    ["act", "bounded_decay", "1", *floats(torch.tensor([-40.0], dtype=torch.float64))]])
    assert sp.item() == 20.5 and cap.item() == 1 - 2.0 ** -24


def test_gate_activations_backward(lean):
    """softplus, sqrt_softplus backward (ATen's softplus_backward: dy above 20, else dy e^x / (e^x + 1); sqrt's
    dy / (2 result) before it) on the generic inputs, around the threshold 20 and at very negative inputs; the branch
    itself: exactly dy just above 20 (sqrt: dy / (2 sqrt x)), the sigmoid factor at 20."""
    gen = torch.Generator().manual_seed(49)
    fns = ["softplus", "sqrt_softplus"]
    above = math.nextafter(20.0, math.inf)
    edges = torch.tensor([19.0, math.nextafter(20.0, -math.inf), 20.0, above, 20.5, 25.0, -40.0, -700.0, -745.0],
                         dtype=torch.float64)
    cases, refs, bounded = [], [], []
    for fn in fns:
        for x in [*_inputs(gen), edges]:
            dy = _randn(gen, x.numel())
            cases.append(["act_vjp", fn, str(x.numel()), *floats(dy), *floats(x)])
            # sqrt_softplus at -745: its second derivative overflows float64 (no bound), so that entry is exact
            bounded.append((x, dy, x != -745.0 if fn == "sqrt_softplus" else torch.ones_like(x, dtype=torch.bool)))
            refs.append(_grad(lambda t: torch_ops.act(t, fn), [x[bounded[-1][2]]], dy[bounded[-1][2]], [0])[0])
    outs = lean(cases)
    _check([out[keep] for out, (_, _, keep) in zip(outs, bounded)], refs, "gate activations backward")
    with RECORDING[0].pause():
        for out, (x, dy, keep) in zip(outs, bounded):
            exact = _grad(lambda t: torch_ops.act(t, "sqrt_softplus"), [x[~keep]], dy[~keep], [0])[0]
            assert torch.equal(out[~keep], exact) and torch.isfinite(exact).all()
    at = torch.tensor([20.0, above], dtype=torch.float64)
    sp, sq = lean([["act_vjp", fn, "2", *floats(torch.ones(2, dtype=torch.float64)), *floats(at)] for fn in fns])
    assert sp[1].item() == 1.0 and sp[0].item() < 1.0
    assert sq[1].item() == 1.0 / (2.0 * math.sqrt(above))


def test_gelu_dense(lean):
    """Exact GELU: Lean computes erf itself (`Ops.floatErf`: Maclaurin series for |t| < 1, Laplace's continued
    fraction for erfc on 1 <= |t| < 6, +-1 beyond; Lean's Float has no erf), torch calls libm / Sleef. A dense grid
    across the three regimes and their switch points (x = sqrt(2) t at t = 1, 6), forward and backward (the Float erf
    is validated numerically only)."""
    grid = torch.linspace(-12.0, 12.0, 4801, dtype=torch.float64)
    s2 = 2.0 ** 0.5
    edges = torch.tensor([s2 * t + d for t in (-6.0, -1.0, 1.0, 6.0) for d in (-1e-12, 0.0, 1e-12)]
                         + [-1e-300, 0.0, 1e-300, -40.0, 40.0, -700.0, 700.0], dtype=torch.float64)
    x = torch.cat([grid, edges])
    dy = torch.ones_like(x)
    (fwd,) = lean([["act", "gelu", str(x.numel()), *floats(x)]])
    (bwd,) = lean([["act_vjp", "gelu", str(x.numel()), *floats(dy), *floats(x)]])
    (grad,) = _grad(lambda t: torch_ops.act(t, "gelu"), [x], dy, [0])
    _check([fwd, bwd], [torch_ops.act(x, "gelu"), grad], "gelu dense")
    # gelu is x Phi(x), not silu, nor the tanh approximation (which differs by up to ~5e-4)
    assert (fwd - torch.nn.functional.gelu(x, approximate="tanh")).abs().max() > 1e-4


def test_gelu_against_high_precision(lean):
    """The Lean Float GELU (its own erf) against x Phi(x) and Phi(x) + x phi(x) in 40-digit arithmetic (mpmath),
    rounded to float64: within the torch program's rounding bound for Lean's side and once for the rounded truth."""
    x = torch.linspace(-12.0, 12.0, 6001, dtype=torch.float64)
    (fwd,) = lean([["act", "gelu", str(x.numel()), *floats(x)]])
    (bwd,) = lean([["act_vjp", "gelu", str(x.numel()), *floats(torch.ones_like(x)), *floats(x)]])
    with mpmath.workdps(40):     # mpmath's precision is process-global: restore it for other modules
        xs = [mpmath.mpf(v) for v in x.tolist()]
        ref_f = torch.tensor([float(v * mpmath.ncdf(v)) for v in xs], dtype=torch.float64)
        ref_b = torch.tensor([float(mpmath.ncdf(v) + v * mpmath.npdf(v)) for v in xs], dtype=torch.float64)
    (grad,) = _grad(lambda t: torch_ops.act(t, "gelu"), [x], torch.ones_like(x), [0])
    _check([fwd, bwd], [ref_f, ref_b], "gelu vs mpmath", programs=[torch_ops.act(x, "gelu"), grad])


def test_bias_gain_scale_mul_offset(lean):
    gen = torch.Generator().manual_seed(42)
    B, T, C = 2, 3, 5
    cases, refs = [], []
    x, b, w = _randn(gen, B, T, C), _randn(gen, C), _randn(gen, C)
    tiled = lambda p: p.expand(B, T, C).reshape(-1)          # the parameter along x's suffix, flattened
    cases.append(["bias", str(x.numel()), *floats(x), *floats(tiled(b))])
    refs.append(torch_ops.bias(x, b))
    cases.append(["gain", str(x.numel()), *floats(x), *floats(tiled(w))])
    refs.append(torch_ops.gain(x, w))
    y = _randn(gen, B, T, C)
    cases.append(["bias", str(x.numel()), *floats(x), *floats(y)])
    refs.append(x + y)                                       # the `add` op
    cases.append(["mul", str(x.numel()), *floats(x), *floats(y)])
    refs.append(x * y)
    k = 0.37
    cases.append(["scale", str(x.numel()), *floats(k), *floats(x)])
    refs.append(x * k)
    c = 1.0
    cases.append(["offset", str(x.numel()), *floats(c), *floats(x)])
    refs.append(x + c)
    # the mul backward is dy * the other factor (autograd of a * b)
    dy = _randn(gen, B, T, C)
    ga, gb = _grad(lambda a, b_: a * b_, [x, y], dy, [0, 1])
    cases.append(["mul", str(x.numel()), *floats(dy), *floats(y)])
    refs.append(ga)
    cases.append(["mul", str(x.numel()), *floats(dy), *floats(x)])
    refs.append(gb)
    # the gain backward w.r.t. x is dy * w
    (gx,) = _grad(torch_ops.gain, [x, w], dy, [0])
    cases.append(["gain_vjp_x", str(x.numel()), *floats(dy), *floats(tiled(w))])
    refs.append(gx)
    outs = lean(cases)
    _check(outs, refs, "bias / gain / scale / mul / offset")
    # the parameter lies along the suffix of x: a gain tiled over the prefix instead is a different map
    assert (outs[1] - x.reshape(-1) * w.repeat_interleave(B * T)).abs().max() > 1e-3


def test_broadcast_backward(lean):
    """The gradient of a parameter broadcast over K copies (rows) sums over them; so does that of a repeated feature."""
    gen = torch.Generator().manual_seed(43)
    cases, refs = [], []
    for K, n in [(1, 4), (3, 5), (24, 2), (7, 1)]:
        x, b, w, dy = _randn(gen, K, n), _randn(gen, n), _randn(gen, n), _randn(gen, K, n)
        (gb,) = _grad(torch_ops.bias, [x, b], dy, [1])
        cases.append(["bias_vjp", str(K), str(n), *floats(dy)])
        refs.append(gb)
        (gw,) = _grad(torch_ops.gain, [x, w], dy, [1])
        cases.append(["gain_vjp", str(K), str(n), *floats(dy), *floats(x)])
        refs.append(gw)
        # expand: x (n,) repeated K times per feature (torch.repeat_interleave), dy of shape (n, K) flattened
        xe, dye = _randn(gen, n), _randn(gen, n * K)
        (ge,) = _grad(lambda t: torch.repeat_interleave(t, K), [xe], dye, [0])
        cases.append(["expand_vjp", str(n), str(K), *floats(dye)])
        refs.append(ge)
    outs = lean(cases)
    _check(outs, refs, "broadcast / expand backward")


def test_residual_and_stack(lean):
    gen = torch.Generator().manual_seed(44)
    cases, refs = [], []
    for factor in (1.0, 0.25, 1 / 12):
        x, br = _randn(gen, 8), _randn(gen, 8)
        cases.append(["residual", "8", *floats(factor), *floats(x), *floats(br)])
        refs.append(torch_ops.residual(x, br, factor))
    # L blocks one after the other: the sequentially applied torch_ops.residual
    for L, factor in [(1, 1.0), (4, 0.5), (24, 1 / 24), (100, 0.1)]:
        x0, b = float(_randn(gen, 1)), _randn(gen, L)
        h = torch.tensor(x0, dtype=torch.float64)
        for l in range(L):
            h = torch_ops.residual(h, b[l], factor)
        cases.append(["residual_stack", str(L), *floats(factor), *floats(x0), *floats(b)])
        refs.append(h.view(1))
    outs = lean(cases)
    _check(outs, refs, "residual / residual stack")


def test_normalized_residual(lean):
    gen = torch.Generator().manual_seed(45)
    cases, refs, tiny = [], [], []
    C = 6
    for scale, factor in [(1.0, 1.0), (1.0, 0.3), (3.0, 0.05), (1e-7, 1.0), (1e-6, 0.5)]:
        x, br = _randn(gen, C) * scale, _randn(gen, C) * scale
        step = _randn(gen, C).abs() + 0.1                  # nGPT's learned per-channel eigen learning rate
        cases.append(["normresidual", str(C), *floats(EPS), *floats(factor), *floats(step), *floats(x),
                      *floats(br)])
        refs.append(torch_ops.normalized_residual(x.view(1, 1, C), br.view(1, 1, C), step, factor))
        if scale < 1e-3:
            tiny.append((len(cases) - 1, x, br, step, factor))
    # a large eps (not torch_ops' default) so that ms / (ms + eps) is far from 1 at ordinary scale
    x, br, step = _randn(gen, C), _randn(gen, C), _randn(gen, C).abs() + 0.1
    cases.append(["normresidual", str(C), *floats(0.7), *floats(0.5), *floats(step), *floats(x), *floats(br)])
    refs.append(torch_ops.normalized_residual(x.view(1, 1, C), br.view(1, 1, C), step, 0.5, eps=0.7))
    outs = lean(cases)
    _check(outs, refs, "normalized residual")
    for i, x, br, step, factor in tiny:       # the eps inside the root is visible: without it the output has unit RMS
        h = x + factor * step * (br - x)
        assert differs(outs[i], h / h.pow(2).mean().sqrt())


def test_normalized_residual_backward(lean):
    """The backward maps to the stream, the branch and the learned step against autograd of
    `torch_ops.normalized_residual` (through the RMS norm), incl. tiny inputs where eps matters and a factor * step
    close to 1 (the output is then almost the branch)."""
    gen = torch.Generator().manual_seed(48)
    cases, refs = [], []
    C = 6
    for scale, factor, eps in [(1.0, 1.0, EPS), (1.0, 0.3, EPS), (3.0, 0.05, EPS), (1e-7, 1.0, EPS), (1e-6, 0.5, EPS),
                               (1.0, 0.5, 0.7), (1.0, 20.0, EPS)]:
        x, br = _randn(gen, C) * scale, _randn(gen, C) * scale
        step = _randn(gen, C).abs() + 0.1
        dy = _randn(gen, 1, 1, C)
        cases.append(["normresidual_vjp", str(C), *floats(eps), *floats(factor), *floats(step), *floats(x),
                      *floats(br), *floats(dy)])
        gx, gb, gs = _grad(lambda x_, b_, s_: torch_ops.normalized_residual(x_.view(1, 1, C), b_.view(1, 1, C), s_,
                                                                         factor, eps), [x, br, step], dy, [0, 1, 2])
        refs.append(torch.cat([gx, gb, gs]))
    _check(lean(cases), refs, "normalized residual backward")


def test_lerp(lean):
    gen = torch.Generator().manual_seed(46)
    cases, refs = [], []
    n = 12
    # weights on both sides of torch's |w| < 1/2 switch, exactly at it, and outside [0, 1]
    w = torch.tensor([-1.5, -0.7, -0.5, -0.2, 0.0, 0.2, 0.4999999, 0.5, 0.6, 0.9, 1.0, 2.5], dtype=torch.float64)
    a, b = _randn(gen, n), _randn(gen, n)
    cases.append(["lerp", str(n), *floats(a), *floats(b), *floats(w)])
    refs.append(torch.lerp(a, b, w))
    wu = torch.rand(n, generator=gen, dtype=torch.float64)                 # the learned interpolation weight in [0, 1]
    cases.append(["lerp", str(n), *floats(a), *floats(b), *floats(wu)])
    refs.append(torch.lerp(a, b, wu))
    dy = _randn(gen, n)
    for weight in (w, wu):
        ga, gb, gw = _grad(torch.lerp, [a, b, weight], dy, [0, 1, 2])
        cases.append(["lerp_vjp", str(n), *floats(dy), *floats(a), *floats(b), *floats(weight)])
        refs.append(torch.cat([ga, gb, gw]))
    outs = lean(cases)
    _check(outs, refs, "lerp forward / backward")
    # lerp(a, b, w) interpolates from a (w = 0) to b (w = 1): the argument order is part of the semantics
    assert (outs[0] - torch.lerp(b, a, w)).abs().max() > 1e-3


def test_reindex(lean):
    """reshape / permute / slice as gathers of the flattened features: torch.reshape, a transpose then reshape (the
    index map of a real permutation), and a slice."""
    gen = torch.Generator().manual_seed(49)
    cases, refs = [], []
    heads, hd = 3, 4
    x = _randn(gen, heads * hd)
    identity = torch.arange(heads * hd)
    permutation = torch.arange(heads * hd).view(heads, hd).T.reshape(-1)          # (heads, hd) -> (hd, heads)
    slice_ = torch.arange(heads * hd)[3:9]
    for idx, ref in ((identity, x.view(heads, hd).reshape(-1)), (permutation, x.view(heads, hd).T.reshape(-1)),
                     (slice_, x[3:9])):
        cases.append(["reindex", str(x.numel()), str(idx.numel()), *[str(int(i)) for i in idx], *floats(x)])
        refs.append(ref)
    _check(lean(cases), refs, "reindex")
    # the permutation is not the identity (the comparison would not see an ignored index map otherwise)
    assert (refs[1] - refs[0]).abs().max() > 1e-3


def test_scatter(lean):
    """Selection backward sums repeated indices and leaves unselected coordinates zero."""
    gen = torch.Generator().manual_seed(51)
    cases, refs = [], []
    for n, indices in [(5, [4, 1, 3]), (4, [2, 0, 2, 2, 0]), (1, [0, 0, 0]), (4, [])]:
        idx = torch.tensor(indices, dtype=torch.long)
        x = _randn(gen, n).requires_grad_(True)
        dy = _randn(gen, len(indices))
        (dx,) = torch.autograd.grad(x[idx], x, grad_outputs=dy)
        cases.append(["scatter", str(n), str(len(indices)), *map(str, indices), *floats(dy)])
        refs.append(dx)
    _check(lean(cases), refs, "scatter vs selection backward")


def test_concat_of_k_parts(lean):
    """`Ops.concatParts` (the claim `concat_forward`'s k-ary statement) is the executed `torch.cat` of k parts, in order,
    with empty parts and one part included."""
    gen = torch.Generator().manual_seed(53)
    cases, refs = [], []
    for sizes in [(3, 4, 2), (1,), (2, 0, 3), (1, 1, 1, 1), (5, 2, 4, 3, 1)]:
        parts = [_randn(gen, n) for n in sizes]
        cases.append(["concat_parts", str(len(sizes)), *map(str, sizes), *(f for part in parts for f in floats(part))])
        refs.append(torch.cat(parts))
    outs = lean(cases)
    _check(outs, refs, "concat of k parts")
    a, b, c = _randn(gen, 2), _randn(gen, 3), _randn(gen, 1)
    (out,) = lean([["concat_parts", "3", "2", "3", "1", *floats(a), *floats(b), *floats(c)]])
    assert (out - torch.cat([c, b, a])).abs().max() > 1e-3        # ordered


def test_concat_and_expand(lean):
    gen = torch.Generator().manual_seed(47)
    cases, refs = [], []
    for m, n in [(3, 4), (1, 1), (5, 2)]:
        a, b = _randn(gen, m), _randn(gen, n)
        cases.append(["concat", str(m), str(n), *floats(a), *floats(b)])
        refs.append(torch.cat([a, b]))
    for n, K in [(4, 3), (1, 5), (6, 1)]:
        x = _randn(gen, n)
        cases.append(["expand", str(n), str(K), *floats(x)])
        refs.append(torch.repeat_interleave(x, K))
    outs = lean(cases)
    _check(outs, refs, "concat / expand")
    # expand repeats each feature in place (repeat_interleave), not the whole vector (repeat / tile)
    n, K = 4, 3
    x = _randn(gen, n)
    (out,) = lean([["expand", str(n), str(K), *floats(x)]])
    assert (out - x.repeat(K)).abs().max() > 1e-3
    # concat is ordered
    a, b = _randn(gen, 2), _randn(gen, 3)
    (out,) = lean([["concat", "2", "3", *floats(a), *floats(b)]])
    assert (out - torch.cat([b, a])).abs().max() > 1e-3
