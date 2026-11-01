"""Minimum width (`tensor_engine.min_width`): the width the proved bound `mlp_init_rate` certifies, per parameter.

The number is the least n with M(n) <= delta n (q (1 - F^-2))², M from the claim's evaluator (the expressions its Lean
states); the class matcher is the claim's hypotheses, so everything else is `Undetermined` with the op that breaks them.
"""
import dataclasses
import functools
import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import ADAM, SGD, derive_for, min_width, parameterize
from tensor_engine.constants import act_rms
from tensor_engine.claims import elementwise, rates
from tensor_engine.claims.elementwise import ACT_LIPSCHITZ
from tensor_engine.claims.rates import MLP_INIT_RATE, RateConstants
from tensor_engine.claims.rates_pair import MLP_TRAINING_STEP_RATE
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.netsor import program
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape

from .patching import patch_claim
from .quadrature import gauss_avg

_NUMPY = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh, "sigmoid": lambda z: 1 / (1 + np.exp(-z))}
SETTINGS = ((2.0, 0.25), (1.5, 0.1), (1.1, 0.05))


def model_of(graph, optimizer=SGD, width=64, init_law="gaussian", base_std=None, **base):
    d = derive_for(graph, optimizer)
    shape = Shape({"in": 8, "hidden": width, "out": 4, **base}, {"width": 1.0}, {})
    return GraphModel(graph, d, parameterize(d, optimizer), shape, base_std=base_std, init_law=init_law).double()


def dense_mlp(depth, act="tanh"):
    """The zoo mlp with a dense input and no biases."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in, encoding="dense")
    for i in range(depth):
        h = g.act(g.linear(h, n, f"W{i}"), act, name=f"h{i}")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def lean_constants(model, name, act, q):
    """The claim's M(n) (upper end) at the layer ending in parameter `name`, from the model's weights and the claim's
    constants, with no margin on q."""
    chain = [op for op in model.graph.ops if op.param is not None and op.kind == "linear"]
    last = chain.index(next(op for op in chain if op.param.name == name))
    sigma = [model.weight_std(op) * model.ctx.factor(op) * math.sqrt(model.ctx.numel(op.param.in_dims))
             for op in chain]
    lipschitz = ACT_LIPSCHITZ.value(act)
    phi0 = abs(float(_NUMPY[act](np.array(0.0))))

    def bound(n):
        return MLP_INIT_RATE.evaluate(sigma=sigma[min(last, 1)], lipschitz=lipschitz, phi0=phi0,
                                      kernel=q[:last + 1], width=n).ms[last][1]
    return bound


def reachable(bound, q, n, factor, delta):
    return bound(n) <= Fraction(delta) * n * (Fraction(q) * (1 - Fraction(factor) ** -2)) ** 2


@pytest.mark.parametrize("act", ["relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("factor, delta", SETTINGS)
def test_width_is_the_least_the_claim_certifies(act, factor, delta):
    """Depth 3 (sigmoid has phi(0) != 0): the width satisfies the claim's inequality (at the exact q, so the margin on q
    is safe), every larger width does too, and a width a hair below does not (the margin moves n by ~1e-8 of itself)."""
    model = model_of(mlp(depth=3, act=act))
    rms = model.predicted_rms(1)
    result = min_width.min_widths(model, factor, delta)
    for name in ("W_in", "W_h1", "W_h2"):
        cert = result[name]["init"]
        q = [rms[p][0] ** 2 for p in ("W_in", "W_h1", "W_h2")]
        bound = lean_constants(model, name, act, q)
        level = q[("W_in", "W_h1", "W_h2").index(name)]
        n = cert.width
        assert reachable(bound, level, n, factor, delta), (name, n)
        assert all(reachable(bound, level, m, factor, delta) for m in (n + 1, 2 * n, 10 * n)), (name, n)
        if n > 1:                                               # least, up to the margin on q (1e-9 relative)
            assert not reachable(bound, level, max(1, n - 1 - math.ceil(n * 1e-6)), factor, delta), (name, n)
        assert (cert.tensor, cert.dim, cert.claim) == (name, "hidden", "mlp_init_rate + mse_window")


def test_threshold_is_valid_around_the_reported_window(monkeypatch):
    """The window is centred on the prediction q but the limit lies in [q (1 - m), q (1 + m)]: `mse_window` is applied at
    F'^2 = F^2 q_low / q (its window then lies inside the reported one for every limit in the interval), so the first
    layer's width is 4 q_high^2 / (delta t^2) with t = q_low (1 - F'^-2) = q_low - q / F^2, more than the centred
    q (1 - F^-2) gives (and F near 1 with a large m leaves no room)."""
    model = model_of(mlp(depth=2, act="tanh"))
    factor, delta, m = 2.0, 0.25, Fraction(1, 20)
    monkeypatch.setattr(min_width, "MARGIN", m)
    cert = min_width.min_widths(model, factor, delta)["W_in"]["init"]
    q = Fraction(cert.scale) ** 2
    t = q * (1 - m) - q / 4
    expected = math.ceil(4 * (q * (1 + m)) ** 2 / (Fraction(delta) * t ** 2))
    assert expected <= cert.width <= expected + 1
    assert cert.width > math.ceil(4 / (delta * (1 - factor ** -2) ** 2)) * 1.1
    assert isinstance(min_width.min_widths(model, 1.02, delta)["W_in"]["init"], Undetermined)


def test_width_reads_its_claim(monkeypatch):
    """Scaling the evaluator by k moves the first layer's width to the formula's (q cancels there: M = 4 k q²), and
    a changed Lipschitz constant of the activation changes the deeper widths: nothing is copied from the claims."""
    model = model_of(mlp(depth=2, act="tanh"))
    factor, delta, k = 2.0, 0.25, Fraction(100)
    before = min_width.min_widths(model, factor, delta)
    assert before["W_in"]["init"].width == math.ceil(4 / (delta * (1 - factor ** -2) ** 2))

    def scaled(constants, **inputs):
        base = rates._rate_constants(constants, **inputs)
        return RateConstants(base.post, [(k * lo, k * hi) for lo, hi in base.ms])
    patch_claim(monkeypatch, rates, "MLP_INIT_RATE", dataclasses.replace(MLP_INIT_RATE, evaluator=scaled))
    after = min_width.min_widths(model, factor, delta)
    assert after["W_in"]["init"].width == math.ceil(float(4 * k) / (delta * (1 - factor ** -2) ** 2))
    assert after["W_h1"]["init"].width > before["W_h1"]["init"].width
    monkeypatch.undo()

    constants = tuple((fn, Fraction(2) if fn == "tanh" else v) for fn, v in ACT_LIPSCHITZ.constants)
    patch_claim(monkeypatch, elementwise, "ACT_LIPSCHITZ", dataclasses.replace(ACT_LIPSCHITZ, constants=constants))
    steeper = min_width.min_widths(model, factor, delta)
    assert steeper["W_h1"]["init"].width > before["W_h1"]["init"].width
    assert steeper["W_in"]["init"].width == before["W_in"]["init"].width


def test_window_reads_its_claim(monkeypatch):
    """The window step is the registered reader of `mse_window`, and the claim's name is read, not copied."""
    from tensor_engine import claims
    from tensor_engine.claim_readers import readers
    assert "min_width._Chain.width" in readers()[claims.MSE_WINDOW.name]
    model = model_of(mlp(depth=2, act="tanh"))
    renamed = dataclasses.replace(claims.MSE_WINDOW, name="renamed_window")
    patch_claim(monkeypatch, claims, "MSE_WINDOW", renamed)
    cert = min_width.min_widths(model, 2.0, 0.25)["W_in"]["init"]
    assert cert.claim == "mlp_init_rate + renamed_window"


def kernel(sigma, act, q0, depth):
    """Limits.kernel: q_0 = sigma² ms(x), q_(l+1) = sigma² E act(sqrt(q_l) Z)²."""
    q = [q0]
    for _ in range(depth - 1):
        q.append(sigma ** 2 * gauss_avg(lambda z: _NUMPY[act](z) ** 2, q[-1]))
    return q


_MP_ACT = {"relu": lambda u: max(u, 0), "tanh": mpmath.tanh, "sigmoid": lambda u: 1 / (1 + mpmath.exp(-u)),
           "silu": lambda u: u / (1 + mpmath.exp(-u)), "gelu": lambda u: u * mpmath.erfc(-u / mpmath.sqrt(2)) / 2}


def kernel_reference(act, rms):
    """E act(rms Z)^2, Z ~ N(0, 1), to ~30 digits: mpmath quadrature in u = rms Z on panels of width <= 4 over
    [-12 rms, 12 rms] (the tail beyond is below 1e-30 of the value), split at 0 (relu's kink)."""
    with mpmath.workdps(30):
        r, f = mpmath.mpf(rms), _MP_ACT[act]
        top = 12 * r
        panels = max(1, int(mpmath.ceil(top / 4)))
        edges = [top * i / panels for i in range(panels + 1)]

        def density(u):
            return f(u) ** 2 * mpmath.exp(-u * u / (2 * r * r))
        return float((mpmath.quad(density, edges) + mpmath.quad(lambda u: density(-u), edges))
                     / (r * mpmath.sqrt(2 * mpmath.pi)))


@pytest.mark.parametrize("act", sorted(fn for fn, _ in ACT_LIPSCHITZ.constants if fn in _MP_ACT))
def test_kernel_is_as_accurate_as_the_certificate_assumes(act):
    """`min_width.MARGIN` (1e-9) is the relative widening of every q_l, and its justification is that `predicted_rms`'s q_l is
    accurate to ~1e-15: the predicted mean square after the activation, at pre-activation RMS from 1e-4 to 50, is within
    1e-14 of an independent 30-digit quadrature."""
    model = model_of(dense_mlp(1, act))
    unit = model.predicted_rms(1, inputs={"x": 1.0})["W0"][0]              # linear: the pre-activation RMS is unit * sqrt(ms)
    for rms in (1e-4, 1e-2, 0.3, 1.0, 3.0, 10.0, 50.0):
        pre = model.predicted_rms(1, inputs={"x": (rms / unit) ** 2})
        assert math.isclose(pre["W0"][0], rms, rel_tol=1e-14)
        predicted = pre["h0"][0] ** 2
        reference = kernel_reference(act, rms)
        assert math.isclose(predicted, reference, rel_tol=1e-14), (act, rms, predicted / reference - 1)


@pytest.mark.parametrize("act, rel", [("relu", 1e-12), ("tanh", 1e-6), ("sigmoid", 1e-6)])
def test_scale_is_the_engine_prediction(act, rel):
    """The certified limit is `predicted_rms`, which is the claim's `Limits.kernel` recursion: for a one-hot input, and
    for stated dense inputs (one mean square, and two positions of different mean squares). `rel` is the resolution of
    the Gauss-Hermite reference here; the engine's own accuracy is `test_kernel_is_as_accurate_as_the_certificate_assumes`."""
    one_hot = model_of(mlp(depth=3, act=act, biases=False))
    result = min_width.min_widths(one_hot, 2.0, 0.25)
    rms = one_hot.predicted_rms(1)
    op = {op.param.name: op for op in one_hot.graph.ops if op.param is not None}
    sigma = one_hot.weight_std(op["W_h1"]) * math.sqrt(one_hot.ctx.numel(op["W_h1"].param.in_dims))
    q = kernel(sigma, act, one_hot.weight_std(op["W_in"]) ** 2, 3)
    for k, name in enumerate(("W_in", "W_h1", "W_h2")):
        scale = result[name]["init"].scale
        assert math.isclose(scale, rms[name][0], rel_tol=1e-12)
        assert math.isclose(scale, math.sqrt(q[k]), rel_tol=rel), (name, scale, math.sqrt(q[k]))

    dense = model_of(dense_mlp(3, act))
    sig = {p.param.name: dense.weight_std(p) * math.sqrt(dense.ctx.numel(p.param.in_dims))
           for p in dense.graph.ops if p.param is not None}
    for stated in ([0.5], [0.5, 0.5], [0.5, 2.0]):
        result = min_width.min_widths(dense, 2.0, 0.25, inputs={"x": stated})
        mix = [kernel(sig["W1"], act, sig["W0"] ** 2 * ms, 3) for ms in stated]
        for k, name in enumerate(("W0", "W1", "W2")):
            expected = math.sqrt(sum(m[k] for m in mix) / len(mix))
            assert math.isclose(result[name]["init"].scale, expected, rel_tol=rel), (stated, name)
    single = dense.predicted_rms(1, inputs={"x": 0.5})
    result = min_width.min_widths(dense, 2.0, 0.25, inputs={"x": [0.5]})
    assert math.isclose(result["W2"]["init"].scale, single["W2"][0], rel_tol=1e-12)


def test_outside_the_class_is_undetermined_with_its_reason():
    """The zoo transformer, Adam: every parameter has the keys its Rule has (plus init); embed is certified, every
    other init names the op that breaks the class, and the training coefficients name their missing theorem."""
    graph = transformer(2)
    model = model_of(graph, ADAM, width=32, vocab=50, heads=2, head_dim=16, d_ff=32, d_model=32)
    result = min_width.min_widths(model, 2.0, 0.25)
    assert set(result) == set(graph.params)
    coefficients = {f.name for rule in model.rules.values() for f in dataclasses.fields(rule)
                    if isinstance(getattr(rule, f.name), (Mono, Envelope, Undetermined))} - {"multiplier", "init_std"}
    assert coefficients == set(min_width.OPTIMIZER_FIELDS)
    for name, certificates in result.items():
        rule = model.rules[name]
        assert set(certificates) == {"init"} | {f for f in coefficients if getattr(rule, f) is not None}, name
        assert MLP_TRAINING_STEP_RATE.name in certificates["lr"].reason
        for field in set(certificates) - {"init", "lr"}:
            assert field in certificates[field].reason and isinstance(certificates[field], Undetermined)
    assert isinstance(result["embed"]["init"], min_width.MinWidth)
    assert result["embed"]["init"].tensor == "embed"
    breaks = {"ln_attn0": "ln_attn0", "W_q0": "ln_attn0", "W_k1": "ln_attn1", "W_o0": "merge0", "W_up1": "ln_mlp1",
              "W_down0": "ln_mlp0", "unembed": "ln_f", "ln_f": "ln_f"}
    for name, op in breaks.items():
        assert isinstance(result[name]["init"], Undetermined) and f"'{op}'" in result[name]["init"].reason, name

    chain = model_of(mlp(depth=2, act="relu"))
    out = min_width.min_widths(chain, 2.0, 0.25)["W_out"]["init"]
    assert isinstance(out, Undetermined) and "no dim growing with width" in out.reason


def test_outside_the_class_for_each_hypothesis():
    """An orthogonal init law, a random bias, a hidden base_std override, an unstated dense input, a tied weight and a
    nonlinearity with no proved Lipschitz constant each leave the class, with their own reason."""
    orthogonal = min_width.min_widths(model_of(mlp(depth=2), init_law="orthogonal"), 2.0, 0.25)
    assert "orthogonal" in orthogonal["W_h1"]["init"].reason and "orthogonal" in orthogonal["W_in"]["init"].reason

    biased = min_width.min_widths(model_of(mlp(depth=2, zero_bias=False)), 2.0, 0.25)
    assert "randomly initialised" in biased["W_h1"]["init"].reason
    assert "randomly initialised" in biased["b_in"]["init"].reason

    override = min_width.min_widths(model_of(mlp(depth=3), base_std={"W_h1": 0.2}), 2.0, 0.25)
    assert isinstance(override["W_in"]["init"], min_width.MinWidth)
    assert isinstance(override["W_h1"]["init"], min_width.MinWidth)            # the one sigma after the first layer
    assert "different sigma" in override["W_h2"]["init"].reason
    first = min_width.min_widths(model_of(mlp(depth=3), base_std={"W_in": 0.2}), 2.0, 0.25)
    assert isinstance(first["W_h2"]["init"], min_width.MinWidth)               # the first layer's sigma is absorbed

    model = model_of(dense_mlp(2))
    assert "state the mean square" in min_width.min_widths(model, 2.0, 0.25)["W1"]["init"].reason
    assert isinstance(min_width.min_widths(model, 2.0, 0.25, {"x": [1.0]})["W1"]["init"], min_width.MinWidth)

    g = Graph()
    d, v = g.dim("d_model", width=1), g.dim("vocab")
    h = g.linear(g.input("tokens", v), d, "embed")
    g.loss(g.linear(g.act(h, "sin", name="a"), v, "head", shared="embed"))
    tied = min_width.min_widths(model_of(g, d_model=16, vocab=8), 2.0, 0.25)
    assert "2 ops" in tied["embed"]["init"].reason
    g = Graph()
    d, v = g.dim("d_model", width=1), g.dim("vocab")
    h = g.linear(g.input("tokens", v), d, "embed")
    g.loss(g.linear(g.act(h, "sin", name="a"), d, "W"))
    assert "states no Lipschitz constant for 'sin'" in min_width.min_widths(
        model_of(g, d_model=16, vocab=8), 2.0, 0.25)["W"]["init"].reason


def test_pretrained_parameter_is_not_a_gaussian_draw():
    """A checkpoint parameter is trained state: its op and everything downstream is outside, the layers before it are
    still certified."""
    graph = mlp(depth=2, act="tanh")
    graph.freeze("W_h1", pretrained=True)
    result = min_width.min_widths(model_of(graph), 2.0, 0.25)
    assert isinstance(result["W_in"]["init"], min_width.MinWidth)
    for name in ("W_h1", "W_out"):
        init = result[name]["init"]
        assert isinstance(init, Undetermined) and "pretrained checkpoint state, not a Gaussian draw" in init.reason, name


def test_hidden_scale_growing_with_width_is_undetermined():
    """sigma scaling with n is outside the claim, which holds it fixed: a rule whose init exponent is off by n^(1/2)."""
    model = model_of(mlp(depth=2))
    rule = model.rules["W_h1"]
    model.rules["W_h1"] = dataclasses.replace(rule, init_std=rule.init_std + Mono.of(width=Fraction(1, 2)))
    reason = min_width.min_widths(model, 2.0, 0.25)["W_h1"]["init"].reason
    assert "'W_h1'" in reason and "sigma scales like width^1/2" in reason
    model.rules["W_h1"] = dataclasses.replace(rule, init_std=Envelope(((rule.init_std, Mono.of(width=-1)),)))
    assert "sigma scales like width^" in min_width.min_widths(model, 2.0, 0.25)["W_h1"]["init"].reason


def test_zero_bias_passes_its_input_through():
    """A zero-init bias is the Identity: its output is its input, so its certificate is the upstream chain's, reported on
    the bias's output (not a spurious exact zero); one with no randomness upstream, or on a fixed-dim output, says so."""
    result = min_width.min_widths(model_of(mlp(depth=2)), 2.0, 0.25)
    for bias, matrix in (("b_in", "W_in"), ("b_h1", "W_h1")):
        cert, upstream = result[bias]["init"], result[matrix]["init"]
        assert cert.tensor == bias and cert.scale > 0
        assert dataclasses.replace(cert, tensor=matrix) == upstream
    assert "no dim growing with width" in result["b_out"]["init"].reason
    g = Graph()
    d = g.dim("d", width=1)
    g.loss(g.linear(g.bias(g.input("x", d, encoding="dense"), "b", zero_init=True), d, "W"))
    assert "no random matrix upstream" in min_width.min_widths(model_of(g, d=8), 2.0, 0.25)["b"]["init"].reason


def test_zero_and_degenerate_are_exact():
    """A zero-init matrix and a vanishing limit scale are exact at width 1; phi(0) != 0 revives later layers."""
    g2 = Graph()
    d_in, n, d_out = g2.dim("in"), g2.dim("hidden", width=1), g2.dim("out")
    g2.loss(g2.linear(g2.act(g2.linear(g2.input("x", d_in), n, "W_in"), "relu", name="h"), d_out, "W_out",
                      zero_init=True))
    assert min_width.min_widths(model_of(g2), 2.0, 0.25)["W_out"]["init"].width == 1

    model = model_of(dense_mlp(3, "tanh"))
    zero = min_width.min_widths(model, 2.0, 0.25, inputs={"x": [0.0, 0.0]})
    assert [zero[w]["init"].width for w in ("W0", "W1", "W2")] == [1, 1, 1]
    assert zero["W0"]["init"].scale == 0.0
    model = model_of(dense_mlp(3, "sigmoid"))
    zero = min_width.min_widths(model, 2.0, 0.25, inputs={"x": [0.0, 0.0]})
    assert zero["W0"]["init"].width == 1 and zero["W1"]["init"].width > 1 and zero["W1"]["init"].scale > 0


def unit_scaled(graph):
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": 64, "out": 4}, {"width": 1.0}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape, unit=True, seq_len=1).double()


def test_unit_scaling_constants_are_width_free_or_undetermined():
    """An activation's unit-scaling constant is 1 / act_rms at its pre-activation RMS, a function of q_l alone, so the
    unit-scaled chain is certified (its scale folded into the next sigma); a constant on a matrix has no derived law."""
    graph = mlp(depth=3, act="tanh", biases=False)
    model = unit_scaled(graph)
    h0 = next(op for op in graph.ops if op.output.name == "h0")
    assert model.op_scale[(h0, 0)] == pytest.approx(1 / act_rms("tanh", model.predicted_rms(1)["W_in"][0]))
    result = min_width.min_widths(model, 2.0, 0.25)
    plain = min_width.min_widths(model_of(graph), 2.0, 0.25)
    assert result["W_h2"]["init"].scale == pytest.approx(model.predicted_rms(1)["W_h2"][0])
    assert result["W_h2"]["init"].width > result["W_h1"]["init"].width > 1
    assert result["W_h2"]["init"].width != plain["W_h2"]["init"].width
    w1 = next(op for op in graph.ops if op.output.name == "W_h1")
    model.op_scale[(w1, 0)] = 3.0
    assert "a unit-scaling constant with no derived width law" in min_width.min_widths(model, 2.0, 0.25)["W_h1"][
        "init"].reason


def test_inputs_are_a_distribution_over_positions():
    """`inputs[name]` lists the mean square at each position: equal weights, so [a, a, b] weighs a twice, the order is
    irrelevant, and the certified scale is the RMS over all of them."""
    model = model_of(dense_mlp(2, "relu"))
    sig = model.weight_std(next(op for op in model.graph.ops if op.param.name == "W0")) * math.sqrt(8)
    scales = {}
    for stated in ([0.5, 0.5, 2.0], [2.0, 0.5, 0.5], [0.5, 2.0], [0.5]):
        scales[tuple(stated)] = min_width.min_widths(model, 2.0, 0.25, {"x": stated})["W0"]["init"].scale
        assert math.isclose(scales[tuple(stated)] ** 2, sig ** 2 * sum(stated) / len(stated), rel_tol=1e-12)
    assert scales[(0.5, 0.5, 2.0)] == scales[(2.0, 0.5, 0.5)] != scales[(0.5, 2.0)]


def test_widths_beyond_float_range_are_exact_integers():
    """A bound whose constants overflow float64 or whose width exceeds int64 is evaluated exactly: the width is an int
    the exact claim satisfies, and an input too small for a float or a scale the engine cannot predict is Undetermined."""
    depth = 4
    model = model_of(mlp(depth=depth, act="tanh"), base_std={f"W_h{i}": 1e4 for i in range(1, depth)})
    cert = min_width.min_widths(model, 2.0, 0.25)["W_h3"]["init"]
    assert isinstance(cert.width, int) and cert.width > 2 ** 64
    rms = model.predicted_rms(1)
    q = [rms[p][0] ** 2 for p in ("W_in", "W_h1", "W_h2", "W_h3")]
    bound = lean_constants(model, "W_h3", "tanh", q)
    assert reachable(bound, q[-1], cert.width, 2.0, 0.25)
    assert not reachable(bound, q[-1], cert.width - 1 - cert.width // 10 ** 6, 2.0, 0.25)
    assert bound(1) > 10 ** 40

    assert min_width._least(lambda n: n >= 3 ** 500) == 3 ** 500
    assert min_width._least(lambda n: n >= 3 ** 700) is None
    assert min_width._least(lambda n: True) == 1

    huge = min_width.min_widths(model_of(mlp(depth=3, act="tanh"), base_std={"W_h1": 1e12, "W_h2": 1e12}), 2.0, 0.25)
    assert "cannot be evaluated at this scale" in huge["W_h1"]["init"].reason
    dense = model_of(dense_mlp(2, "tanh"))
    for stated in (1e-300, 1e300):
        reason = min_width.min_widths(dense, 2.0, 0.25, {"x": [stated]})["W1"]["init"].reason
        assert "not a representable" in reason or "cannot be evaluated" in reason, stated


def test_module_constant_init_is_outside():
    """A parameter the traced module initialises to a non-zero constant is not a Gaussian draw: its op is outside, and so
    is everything downstream of it."""
    import torch
    from torch import nn

    from tensor_engine import trace

    class Net(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(8, width, bias=False), nn.Linear(width, width, bias=False)
            nn.init.constant_(self.fc1.weight, 0.5)

        def forward(self, x):
            return self.fc2(torch.tanh(self.fc1(x)))

    traced = trace(Net, lambda m: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    d = derive_for(traced.graph, SGD)
    result = min_width.min_widths_module(traced, {"width": 16}, 2.0, 0.25, parameterize(d, SGD), d, {"x": [1.0]})
    assert "constant 0.5" in result["fc1.weight"]["init"].reason
    assert "constant 0.5" in result["fc2.weight"]["init"].reason


def test_approximations_name_the_numerical_steps():
    """Quadrature for q only where phi has no closed form; stated inputs; the margin always."""
    relu = min_width.min_widths(model_of(mlp(depth=2, act="relu")), 2.0, 0.25)["W_h1"]["init"]
    assert not any("Gauss-Legendre" in a or "stated" in a for a in relu.approximations)
    assert len(relu.approximations) == 1 and "widened by the relative margin 1e-09" in relu.approximations[0]
    tanh = min_width.min_widths(model_of(dense_mlp(2, "tanh")), 2.0, 0.25, {"x": [1.0]})["W1"]["init"]
    assert any("Gauss-Legendre" in a and "tanh" in a for a in tanh.approximations)
    assert any("stated" in a and "'x'" in a for a in tanh.approximations)


def test_module_widths_use_the_traces_base_init():
    """`min_widths_module` on a traced torch MLP: the chain is certified from the trace's recorded base std."""
    import torch
    from torch import nn

    from tensor_engine import trace

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(8, width, bias=False), nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

    traced = trace(MLP, lambda m: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    d = derive_for(traced.graph, SGD)
    result = min_width.min_widths_module(traced, {"width": 16}, 2.0, 0.25, parameterize(d, SGD), d, {"x": [1.0]})
    first, second = result["fc1.weight"]["init"], result["fc2.weight"]["init"]
    base = traced.base_init
    assert math.isclose(first.scale ** 2, (base["fc1.weight"][1] * math.sqrt(8)) ** 2 * 1.0, rel_tol=1e-9)
    assert second.width > first.width > 1
    assert "no dim growing with width" in result["head.weight"]["init"].reason


def test_arguments_are_checked():
    model = model_of(dense_mlp(1))
    for factor, delta in ((1.0, 0.1), (0.5, 0.1), (2.0, 0.0), (2.0, 1.0)):
        with pytest.raises(ValueError):
            min_width.min_widths(model, factor, delta, {"x": [1.0]})
    for bad in ({"x": []}, {"x": [-1.0]}, {"x": [float("nan")]}, {"y": [1.0]}):
        with pytest.raises(ValueError):
            min_width.min_widths(model, 2.0, 0.1, bad)
    with pytest.raises(ValueError, match="only a dense input"):
        model_of(mlp(depth=1)).predicted_rms(1, inputs={"x": 1.0})


# ----- executed networks (slow): the shipped GraphModel with the engine's init, float64 ------------------------------

ALPHA = 1e-3                                                  # level of every binomial test below
TOKENS = {1: torch.tensor([[3]]), 3: torch.tensor([[1, 4, 6]])}


@functools.lru_cache(maxsize=None)
def zoo(depth, act):
    graph = mlp(depth=depth, act=act)
    d = derive_for(graph, SGD)
    return graph, d, parameterize(d, SGD)


def executed(depth, act, width, seed, positions=1):
    """One draw of the zoo mlp at `width` (the engine's init), its forward on `positions` one-hot tokens: the recorded
    tensors."""
    graph, d, rules = zoo(depth, act)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape({"in": 8, "hidden": width, "out": 4}, {"width": 1.0}, {})).double()
    return model(TOKENS[positions], record=True)[1]


def mean_squares(name, act, width, seeds, depth=2, positions=1):
    """Over seeds, the mean square over positions and width of the output of parameter `name`."""
    return np.array([float(executed(depth, act, width, seed, positions)[name][0].pow(2).mean())
                     for seed in range(seeds)])


def outside(x, scale, factor):
    return int(np.sum(~((scale / factor) ** 2 <= x) | ~(x <= (scale * factor) ** 2)))


def not_rejected(fails, seeds, delta):
    """One-sided binomial test of H0: failure probability <= delta, not rejected at ALPHA (the detector the tests use)."""
    return stats.binomtest(fails, seeds, delta, alternative="greater").pvalue >= ALPHA


def certificate(name, act, factor, delta):
    return min_width.min_widths(model_of(mlp(depth=2, act=act), width=16), factor, delta)[name]["init"]


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("name, factor, delta", [("W_in", 2.0, 0.25), ("W_h1", 2.0, 0.25), ("W_in", 1.5, 0.1)])
def test_reported_width_holds_on_executed_networks(act, name, factor, delta):
    """At the reported width and at twice it (200 seeds; 100 and 50 for a layer-1 width, for the CPU) the failure rate
    is consistent with <= delta. The bound is sufficient, so this can reject a width that is too small, not one that is
    too large (see the calibration test)."""
    cert = certificate(name, act, factor, delta)
    for multiple, seeds in ((1, 200 if name == "W_in" else 100), (2, 200 if name == "W_in" else 50)):
        width = multiple * cert.width
        fails = outside(mean_squares(name, act, width, seeds), cert.scale, factor)
        assert not_rejected(fails, seeds, delta), (act, name, width, fails, seeds)


@pytest.mark.slow
def test_failure_statistic_is_calibrated_and_can_fire(monkeypatch):
    """Depth 0: X / q ~ chi2_n / n exactly (one position), so the measured failure rate must match the exact chi2
    probability (two-sided binomial, n = 4 and 16), the detector of the test above must reject a width whose exact
    failure probability exceeds delta, and a certificate from a constant shrunk 32x must be rejected. The detector
    cannot reject a width that is too large: the bound's slack is only visible in the first two checks."""
    factor, delta, seeds = 1.5, 0.1, 400

    def exact(n):
        return stats.chi2.cdf(n / factor ** 2, n) + stats.chi2.sf(n * factor ** 2, n)

    cert = certificate("W_in", "tanh", factor, delta)
    assert cert.scale == 1.0 and exact(cert.width) < delta
    fails = {n: outside(mean_squares("W_in", "tanh", n, seeds), cert.scale, factor) for n in (4, 16)}
    for n, count in fails.items():
        assert stats.binomtest(count, seeds, exact(n)).pvalue >= ALPHA, (n, count / seeds, exact(n))
    assert exact(4) > delta and not not_rejected(fails[4], seeds, delta)

    shrunk = Fraction(1, 32)

    def scaled(constants, **inputs):
        base = rates._rate_constants(constants, **inputs)
        return RateConstants(base.post, [(shrunk * lo, shrunk * hi) for lo, hi in base.ms])
    patch_claim(monkeypatch, rates, "MLP_INIT_RATE", dataclasses.replace(MLP_INIT_RATE, evaluator=scaled))
    small = certificate("W_in", "tanh", factor, delta)
    assert small.width < cert.width and exact(small.width) > delta
    assert not not_rejected(outside(mean_squares("W_in", "tanh", small.width, seeds), small.scale, factor), seeds,
                            delta)


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh", "sigmoid"])
def test_engine_path_mean_square_bound_smoke(act):
    """Smoke check, not validation: at widths 64-1024, where the reported width is out of CPU reach, the sample mean of
    (X - q)² (32 seeds, layers 2 and 3, three positions) is below M(n) / n of `_Chain.bound`, the engine path's bound.
    The bound is 1e1-1e3 times looser than the sample, so this only catches a grossly wrong bound or limit."""
    for n in (64, 256, 1024):
        model = model_of(mlp(depth=4, act=act), width=n)
        runs = [executed(4, act, n, seed, positions=3) for seed in range(32)]
        for name in ("W_h2", "W_h3"):
            tensor = model.graph.tensors[name]
            chain = min_width._analyse(model, program(model, tensor), tensor, {}, min_width._predictor(model))
            q = float(chain.limit())
            mse = np.mean([(float(run[name][0].pow(2).mean()) - q) ** 2 for run in runs])
            assert mse <= float(chain.bound(n)) / n, (act, name, n, mse, float(chain.bound(n)) / n)
