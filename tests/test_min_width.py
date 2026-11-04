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

from tensor_engine import ADAM, SGD, constants, derive_for, min_width, parameterize
from tensor_engine.constants import act_rms
from tensor_engine.claims import elementwise, rates
from tensor_engine.claims.elementwise import ACT_LIPSCHITZ
from tensor_engine.claims.rates import (FIRST_LAYER_RATE, MLP_INIT_RATE, MLP_INIT_RATE_HOMOGENEOUS,
                                        RESIDUAL_INIT_WINDOW, FirstLayerConstants)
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


def residual_mlp(depth, act, alpha=Fraction(1, 2), dense=False, biases=False):
    """The residual MLP of `residual_init_window`, unrolled: an embedding (lookup or dense), then per block act, one
    matrix, the multiplier depth^-alpha and the add to the stream, and a head."""
    g = Graph()
    d = g.dim("hidden", width=1)
    source = g.input("x", g.dim("in"), encoding="dense") if dense else g.input("tokens", g.dim("vocab"))
    h = g.linear(source, d, "embed")
    for l in range(depth):
        branch = g.linear(g.act(h, act, name=f"a{l}"), d, f"W{l}")
        if biases:
            branch = g.bias(branch, f"b{l}", zero_init=True)
        a = alpha[l] if isinstance(alpha, (list, tuple)) else alpha
        h = g.add(h, g.scale(branch, Mono.of(depth=-Fraction(a)), name=f"s{l}"), f"h{l + 1}")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def residual_model(depth, act, alpha=Fraction(1, 2), width=64, dense=False, base_std=None, **kwargs):
    graph = residual_mlp(depth, act, alpha, dense, **kwargs)
    d = derive_for(graph, SGD)
    shape = Shape({"in": 8, "hidden": width, "out": 4, "vocab": 50}, {"width": 1.0, "depth": float(depth)}, {})
    return GraphModel(graph, d, parameterize(d, SGD), shape, base_std=base_std).double()


def chain_sigma(model, name):
    """The sigma of every linear op of the zoo chain up to the one of `name` (std times sqrt fan-in, factor
    included)."""
    chain = [op for op in model.graph.ops if op.param is not None and op.kind == "linear"]
    last = chain.index(next(op for op in chain if op.param.name == name))
    return [model.weight_std(op) * model.ctx.factor(op) * math.sqrt(model.ctx.numel(op.param.in_dims))
            for op in chain][:last + 1]


def lean_constants(model, name, act, q):
    """The generic claim's M(n) (upper end) at the layer ending in parameter `name`, from the model's weights and the
    claim's constants, with no margin on q."""
    sigma = chain_sigma(model, name)
    last = len(sigma) - 1
    lipschitz = ACT_LIPSCHITZ.value(f"lipschitz_{act}")
    phi0 = abs(float(_NUMPY[act](np.array(0.0))))

    def bound(n):
        return MLP_INIT_RATE.evaluate(sigma=sigma[min(last, 1)], lipschitz=lipschitz, phi0=phi0,
                                      kernel=q[:last + 1], width=n).ms[last][1]
    return bound


def homogeneous_constants(model, name, q):
    """The homogeneous claim's M(n) at that layer with relu's closed-form moments (E relu(Z)² = 1/2, E relu(Z)⁴ = 3/2):
    q_0 = the input's mean square, sigma² times it the first pre-activation."""
    sigma = chain_sigma(model, name)
    last = len(sigma) - 1
    s = sigma[min(last, 1)]

    def bound(n):
        return MLP_INIT_RATE_HOMOGENEOUS.evaluate(sigma=s, gain=Fraction(1, 2), fourth=Fraction(3, 2), q0=q[0] / s ** 2,
                                                  width=n, depth=last + 1).ms[last][1]
    return bound


def first_layer_constants(q):
    """The first-layer claim's M (constant in n) at the first layer's limit q_0."""
    def bound(n):
        return FIRST_LAYER_RATE.evaluate(kernel=q[0]).ms[0][1]
    return bound


def reachable(bound, q, n, factor, delta):
    return bound(n) <= Fraction(delta) * n * (Fraction(q) * (1 - Fraction(factor) ** -2)) ** 2


def least_width(bound, q, factor, delta):
    """The least n the claim's inequality holds at (it is antitone in n): doubling, then bisection."""
    lo, hi = 0, 1
    while not reachable(bound, q, hi, factor, delta):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if reachable(bound, q, mid, factor, delta) else (mid, hi)
    return hi


@pytest.mark.parametrize("act", ["relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("factor, delta", SETTINGS)
def test_width_is_the_least_the_claim_certifies(act, factor, delta):
    """Depth 3 (sigmoid has phi(0) != 0): each chain claim's least width from its own evaluator at the exact q (the
    margin on q is safe). The reported width is the least over the claims whose hypotheses hold (the homogeneous claim
    for relu; at the first layer the phi-free first-layer claim alone), it satisfies the inequality of the claim that
    gave it, every larger width does too, and a width a hair below does not (the margin moves n by ~1e-8 of itself). A
    layer the residual-MLP claim covers (a matrix on one nonlinearity of an embedding) may be lower still: its own
    test."""
    model = model_of(mlp(depth=3, act=act))
    rms = model.predicted_rms(1)
    result = min_width.min_widths(model, factor, delta)
    names = ("W_in", "W_h1", "W_h2")
    q = [rms[p][0] ** 2 for p in names]
    for k, name in enumerate(names):
        cert = result[name]["init"]
        bounds = {FIRST_LAYER_RATE.name: first_layer_constants(q)} if k == 0 else {
            MLP_INIT_RATE.name: lean_constants(model, name, act, q)}
        if act == "relu" and k > 0:
            bounds[MLP_INIT_RATE_HOMOGENEOUS.name] = homogeneous_constants(model, name, q)
        least = {claim: least_width(bound, q[k], factor, delta) for claim, bound in bounds.items()}
        claim = cert.claim.split(" + ")[0]
        assert (cert.tensor, cert.dim) == (name, "hidden")
        if claim == RESIDUAL_INIT_WINDOW.name:
            assert cert.width < min(least.values()) and k == 1 and act != "relu", (name, cert.claim)
            continue
        assert cert.claim == f"{claim} + mse_window + mse_window_interval" and claim in least, (name, cert.claim)
        bound, n = bounds[claim], cert.width
        assert reachable(bound, q[k], n, factor, delta), (name, n)
        assert all(reachable(bound, q[k], m, factor, delta) for m in (n + 1, 2 * n, 10 * n)), (name, n)
        if n > 1:                                               # least, up to the margin on q (1e-9 relative)
            assert not reachable(bound, q[k], max(1, n - 1 - math.ceil(n * 1e-6)), factor, delta), (name, n)
        assert n <= min(least.values()) * (1 + 1e-6) + 1, (name, n, least)


def test_homogeneous_chain_is_narrower_and_the_first_layer_is_phi_free():
    """relu: the homogeneous claim beats the generic constant at every later layer (growth linear, not geometric in
    depth); the first layer, whose bound does not involve phi, is certified by the first-layer claim for any activation;
    a tanh chain's later layers keep the generic constant."""
    for act, later in (("relu", MLP_INIT_RATE_HOMOGENEOUS.name), ("tanh", MLP_INIT_RATE.name)):
        model = model_of(mlp(depth=4, act=act))
        result = min_width.min_widths(model, 2.0, 0.25)
        assert result["W_in"]["init"].claim.startswith(FIRST_LAYER_RATE.name)
        assert result["W_h2"]["init"].claim.startswith(later) and result["W_h3"]["init"].claim.startswith(later)
    model = model_of(mlp(depth=4, act="relu"))
    rms = model.predicted_rms(1)
    q = [rms[p][0] ** 2 for p in ("W_in", "W_h1", "W_h2", "W_h3")]
    relu = min_width.min_widths(model, 2.0, 0.25)
    for k, name in enumerate(("W_h1", "W_h2", "W_h3"), start=1):
        generic = least_width(lean_constants(model, name, "relu", q), q[k], 2.0, 0.25)
        assert relu[name]["init"].width < generic / (1 if k == 1 else 10), (name, generic)
    widths = [relu[w]["init"].width for w in ("W_in", "W_h1", "W_h2", "W_h3")]
    assert widths == sorted(widths) and widths[3] < 10 * widths[1]


@pytest.fixture
def generic_only(monkeypatch):
    """Isolate the window step the certificates share: every chain certified by `MLP_INIT_RATE` alone, no used-once
    program."""
    analyse = min_width._analyse
    monkeypatch.setattr(min_width, "_used_once", lambda *args: Undetermined("isolated"))

    def generic(*args):
        chain = analyse(*args)
        return chain if isinstance(chain, Undetermined) else dataclasses.replace(
            chain, certificates=(min_width._Certificate(MLP_INIT_RATE, min_width._generic_ms),))
    monkeypatch.setattr(min_width, "_analyse", generic)


def test_threshold_is_valid_around_the_reported_window(monkeypatch, generic_only):
    """The window is centred on the prediction q but the limit lies in the enclosure of its kernel recursion, q_0 in
    [q (1 - m)², q (1 + m)²] at the first layer (sigma widened by m): `mse_window_interval` is applied at F'^2 = F^2
    q_low / q (its window then lies inside the reported one for every limit in the interval), so the first layer's width
    is 4 q_high^2 / (delta t^2) with t = q_low (1 - F'^-2) = q_low - q / F^2, more than the centred q (1 - F^-2) gives
    (and F near 1 with a large m leaves no room)."""
    model = model_of(mlp(depth=2, act="tanh"))
    factor, delta, m = 2.0, 0.25, Fraction(1, 20)
    monkeypatch.setattr(min_width, "MARGIN", m)
    cert = min_width.min_widths(model, factor, delta)["W_in"]["init"]
    q = Fraction(cert.scale) ** 2
    t = q * (1 - m) ** 2 - q / 4
    expected = math.ceil(4 * (q * (1 + m) ** 2) ** 2 / (Fraction(delta) * t ** 2))
    assert expected <= cert.width <= expected + 1
    assert cert.width > math.ceil(4 / (delta * (1 - factor ** -2) ** 2)) * 1.1
    assert isinstance(min_width.min_widths(model, 1.02, delta)["W_in"]["init"], Undetermined)


def test_moment_enclosure_does_not_assume_monotonicity(monkeypatch):
    """E psi(rZ)² of psi(y) = y exp(-y²/2) (Lipschitz constant 1) is r² / (1 + 2 r²)^(3/2), E psi⁴ = 3 r⁴ / (1 +
    4 r²)^(5/2): both peak inside the root range [0.9, 1.7] (at r = 1 and 0.8), off its midpoint, above both ends. The
    enclosure contains every value over the range, which the hull of the two endpoint values (the old reading) does
    not."""
    second = lambda r: r * r / (1 + 2 * r * r) ** 1.5
    fourth = lambda r: 3 * r ** 4 / (1 + 4 * r * r) ** 2.5
    monkeypatch.setattr(min_width, "act_rms", lambda fn, r: math.sqrt(second(r)))
    monkeypatch.setattr(min_width, "act_moment", lambda fn, p, r: fourth(r))
    phi = min_width.Nonlin("bump", Fraction(1), 0.0)
    q = (Fraction(81, 100), Fraction(289, 100))
    rs = np.linspace(0.9, 1.7, 801)
    for p, f in ((2, second), (4, fourth)):
        low, high = min_width._moment(phi, p, q)
        assert low <= min(f(rs)) and max(f(rs)) <= high, (p, float(low), float(high))
        assert max(f(rs)) > max(f(0.9), f(1.7)) * 1.001
        near = min_width._moment(phi, p, (Fraction(98, 100), Fraction(102, 100)))        # r in [0.99, 1.01]
        assert near[0] <= f(1.0) <= near[1] and float(near[1] - near[0]) < 0.3 * f(1.0)


@pytest.mark.parametrize("act", ["relu", "tanh", "sigmoid", "gelu"])
def test_moment_enclosure_contains_the_quadrature_over_the_range(act):
    """E phi(rZ)^p of the registry's activations at every r of a wide root range lies in `_moment`'s enclosure of it,
    which is only as wide as the Lipschitz radius needs for a narrow range (relative 1e-8 at the margin's own width)."""
    phi = min_width.Nonlin(act, ACT_LIPSCHITZ.value(f"lipschitz_{act}"), abs(float(_NUMPY.get(act, lambda z: z)(np.array(0.0)))))
    margin = Fraction(1, 10 ** 9)
    for q in ((Fraction(1, 4), Fraction(9, 4)), (1 - margin, 1 + margin)):
        for p in (2, 4):
            low, high = min_width._moment(phi, p, q)
            for r in np.linspace(math.sqrt(q[0]), math.sqrt(q[1]), 33):
                assert low <= constants.act_moment(act, p, float(r)) <= high, (act, p, float(r))
    assert float(high - low) <= 1e-7 * float(high)


def test_chain_limit_is_the_claims_kernel_recursion_and_the_prediction_only_the_centre():
    """The limit of a chain is enclosed by the kernel recursion (`Limits.kernel`, from sigma and the activation's
    moments), not by the engine's prediction: the prediction lies in it, and one that disagrees (20% off in RMS)
    widens the hull the window uses, here until the factor leaves no room."""
    model = model_of(mlp(depth=3, act="tanh"))
    tensor = model.graph.tensors["W_h2"]
    chain = min_width._analyse(model, program(model, tensor), tensor, {}, min_width._predictor(model))
    low, high = chain.limit()
    assert low <= chain.predicted() <= high and high - low < 1e-6 * high
    honest = chain.width(2.0, 0.25)
    off = min_width._analyse(model, program(model, tensor), tensor, {}, lambda stated: {
        name: [1.2 * v for v in layers] for name, layers in model.predicted_rms(1).items()})
    assert off.limit() == chain.limit() and off.predicted() > 1.4 * chain.predicted()
    assert off.width(2.0, 0.25).width > honest.width
    assert isinstance(chain.width(1.15, 0.25), min_width.MinWidth) and isinstance(off.width(1.15, 0.25), Undetermined)


def test_exact_zero_limit_needs_a_zero_prediction():
    """A limit of exactly 0 is certified at width 1 only if the engine predicts 0 as well."""
    model = residual_model(2, "tanh", dense=True)
    tensor = model.graph.tensors["W1"]
    steps = program(model, tensor)
    zero = min_width._used_once(model, steps, tensor, {"x": (0.0,)}, lambda stated: {"W1": [0.0]})
    cert = zero.width(2.0, 0.25)
    assert (cert.width, cert.scale) == (1, 0.0)
    off = min_width._used_once(model, steps, tensor, {"x": (0.0,)}, lambda stated: {"W1": [1e-3]})
    disagrees = off.width(2.0, 0.25)
    assert isinstance(disagrees, Undetermined) and "exactly 0 but the engine predicts" in disagrees.reason


def scaled_evaluator(claim, k):
    """The claim's evaluator with its constants multiplied by k (the field named by the evaluator's result type)."""
    def scaled(constants, **inputs):
        base = claim.evaluator(constants, **inputs)
        fields = {name: [(k * lo, k * hi) for lo, hi in getattr(base, name)] for name in ("ms", "read")
                  if hasattr(base, name)}
        return base._replace(**fields)
    return dataclasses.replace(claim, evaluator=scaled)


def test_width_reads_its_claim(monkeypatch):
    """Each certificate reads its claim: scaling the generic evaluator by k moves the deeper widths (the first layer is
    the first-layer claim's), a changed Lipschitz constant of the activation changes the deeper widths; the homogeneous,
    the first-layer (to the formula's width: q cancels, M = 2 k q²) and the residual claim's evaluators likewise move
    the widths they give. Nothing is copied from the claims."""
    from tensor_engine import claims
    model = model_of(mlp(depth=3, act="tanh"))
    factor, delta, k = 2.0, 0.25, Fraction(100)
    before = min_width.min_widths(model, factor, delta)
    assert before["W_h2"]["init"].claim.startswith(MLP_INIT_RATE.name)
    patch_claim(monkeypatch, rates, "MLP_INIT_RATE", scaled_evaluator(MLP_INIT_RATE, k))
    after = min_width.min_widths(model, factor, delta)
    assert after["W_h2"]["init"].width > before["W_h2"]["init"].width
    assert after["W_in"]["init"] == before["W_in"]["init"]                       # the first-layer claim has it
    monkeypatch.undo()

    constants = tuple((key, Fraction(2) if key == "lipschitz_tanh" else v) for key, v in ACT_LIPSCHITZ.constants)
    patch_claim(monkeypatch, elementwise, "ACT_LIPSCHITZ", dataclasses.replace(ACT_LIPSCHITZ, constants=constants))
    steeper = min_width.min_widths(model, factor, delta)
    assert steeper["W_h2"]["init"].width > before["W_h2"]["init"].width
    assert steeper["W_in"]["init"].width == before["W_in"]["init"].width        # phi-free
    monkeypatch.undo()

    relu = model_of(mlp(depth=3, act="relu"))
    before = min_width.min_widths(relu, factor, delta)
    assert before["W_in"]["init"].width == math.ceil(2 / (delta * (1 - factor ** -2) ** 2))              # M = 2 q²
    patch_claim(monkeypatch, rates, "MLP_INIT_RATE_HOMOGENEOUS", scaled_evaluator(MLP_INIT_RATE_HOMOGENEOUS, k))
    after = min_width.min_widths(relu, factor, delta)
    assert after["W_in"]["init"] == before["W_in"]["init"]
    assert after["W_h2"]["init"].width > before["W_h2"]["init"].width
    monkeypatch.undo()
    patch_claim(monkeypatch, rates, "FIRST_LAYER_RATE", scaled_evaluator(FIRST_LAYER_RATE, 2))
    after = min_width.min_widths(relu, factor, delta)
    assert after["W_in"]["init"].claim.startswith(FIRST_LAYER_RATE.name)
    assert after["W_in"]["init"].width == math.ceil(4 / (delta * (1 - factor ** -2) ** 2))                # M = 4 q²
    assert after["W_h2"]["init"] == before["W_h2"]["init"]
    monkeypatch.undo()

    deep = residual_model(3, "tanh")
    before = min_width.min_widths(deep, factor, delta)
    patch_claim(monkeypatch, rates, "USED_ONCE_INIT_RATE", scaled_evaluator(claims.USED_ONCE_INIT_RATE, k))
    after = min_width.min_widths(deep, factor, delta)
    assert after["W2"]["init"].claim == before["W2"]["init"].claim == RESIDUAL_INIT_WINDOW.name
    assert after["W2"]["init"].width == pytest.approx(100 ** 2 * before["W2"]["init"].width, rel=0.01)   # M = read²


def test_window_reads_its_claim(monkeypatch):
    """The window steps are the registered readers of their claims, and the claims' names are read, not copied."""
    from tensor_engine import claims
    from tensor_engine.claim_readers import readers
    assert "min_width._Chain._width" in readers()[claims.MSE_WINDOW.name]
    assert "min_width._Chain._width" in readers()[claims.MSE_WINDOW_INTERVAL.name]
    assert "min_width._UsedOnce.width" in readers()[claims.RESIDUAL_INIT_WINDOW.name]
    model = model_of(mlp(depth=2, act="tanh"))
    patch_claim(monkeypatch, claims, "MSE_WINDOW", dataclasses.replace(claims.MSE_WINDOW, name="renamed_window"))
    cert = min_width.min_widths(model, 2.0, 0.25)["W_h1"]["init"]
    assert cert.claim == RESIDUAL_INIT_WINDOW.name                          # this layer is the residual claim's
    patch_claim(monkeypatch, claims, "RESIDUAL_INIT_WINDOW",
                dataclasses.replace(claims.RESIDUAL_INIT_WINDOW, name="renamed_residual"))
    assert min_width.min_widths(model, 2.0, 0.25)["W_h1"]["init"].claim == "renamed_residual"
    assert min_width.min_widths(model, 2.0, 0.25)["W_in"]["init"].claim.endswith("renamed_window + mse_window_interval")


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


@pytest.mark.parametrize("act", sorted(fn for fn in _MP_ACT if f"lipschitz_{fn}" in dict(ACT_LIPSCHITZ.constants)))
def test_kernel_is_as_accurate_as_the_certificate_assumes(act):
    """`min_width.MARGIN` (1e-9) is the relative widening of every q_l, and its justification is that `predicted_rms`'s
    q_l is accurate to ~1e-15: the predicted mean square after the activation, at pre-activation RMS from 1e-4 to 50, is
    within 1e-14 of an independent 30-digit quadrature."""
    model = model_of(dense_mlp(1, act))
    unit = model.predicted_rms(1, inputs={"x": 1.0})["W0"][0]       # linear: the pre-activation RMS is unit * sqrt(ms)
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
    the Gauss-Hermite reference here; the engine's own accuracy is
    `test_kernel_is_as_accurate_as_the_certificate_assumes`."""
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
    g.loss(g.linear(g.act(h, "softplus", name="a"), d, "W"))
    assert "states no Lipschitz constant for 'softplus'" in min_width.min_widths(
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
        assert isinstance(init, Undetermined), name
        assert "pretrained checkpoint state, not a Gaussian draw" in init.reason, name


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
    """A zero-init bias is the Identity: its output is its input, so its certificate is the upstream chain's, reported
    on the bias's output (not a spurious exact zero); one with no randomness upstream, or on a fixed-dim output, says
    so."""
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


def residual_oracle(model, depth, act, factor, delta):
    """An independent float reading of the residual claim (the recursion of `Rates.uoE` with Gauss-Hermite / closed-form
    moments, not the claim's evaluator): per block l, (the limit RMS sqrt(v_(l+1)), the least width)."""
    ops = {op.param.name: op for op in model.graph.ops if op.param is not None}
    s0 = model.weight_std(ops["embed"]) * model.ctx.factor(ops["embed"])
    sigma = model.weight_std(ops["W0"]) * math.sqrt(model.ctx.numel(ops["W0"].param.in_dims))
    scale = next(op for op in model.graph.ops if op.kind == "scale")
    c = model.ctx.factor(scale)
    lip = float(ACT_LIPSCHITZ.value(f"lipschitz_{act}"))
    if act == "relu":
        moments = lambda q: (q / 2, 1.5 * q ** 2)
    else:
        moments = lambda q: tuple(gauss_avg(lambda z: _NUMPY[act](z) ** p, q, 301) for p in (2, 4))
    v, e, out = [s0 ** 2], [0.0], []
    for k in range(1, depth + 1):
        q = v[0] + c ** 2 * sum(v[1:])
        g, fourth = moments(q)
        x = lip * math.sqrt(e[0] ** 2 + c ** 2 * sum(t ** 2 for t in e[1:])) + math.sqrt(max(fourth - g * g, 0.0) / g)
        v.append(sigma ** 2 * g)
        e.append(sigma * x)
        read = e[k] + math.sqrt(2 * v[k])
        r = math.sqrt(v[k])
        out.append((r, math.ceil(read ** 2 / (delta * (r * (1 - 1 / factor)) ** 2))))
    return out


@pytest.mark.parametrize("act", ["relu", "tanh"])
@pytest.mark.parametrize("alpha", [Fraction(1, 2), Fraction(1)])
@pytest.mark.parametrize("factor, delta", [(2.0, 0.25), (1.5, 0.1)])
def test_residual_width_is_the_least_the_claim_certifies(act, alpha, factor, delta):
    """Every block's matrix of the unrolled residual MLP: the reported width is the least n with uoRead² / n <= delta (r
    (1 - 1/F))², r the limit RMS, from an independent float evaluation of the claim's recursion (to 1e-5: the quadrature
    differs), the scale is the engine's `predicted_rms`, and the claim is the residual one. A layer the homogeneous
    chain claim does not reach is certified by it alone: the chain classes reject the sum."""
    depth = 4
    model = residual_model(depth, act, alpha)
    result = min_width.min_widths(model, factor, delta)
    rms = model.predicted_rms(1)
    for l, (r, expected) in enumerate(residual_oracle(model, depth, act, factor, delta)):
        cert = result[f"W{l}"]["init"]
        assert (cert.tensor, cert.dim) == (f"W{l}", "hidden")
        if cert.claim.startswith(MLP_INIT_RATE_HOMOGENEOUS.name):     # the first block of a relu net is also a chain
            assert act == "relu" and l == 0 and cert.width <= expected, (l, cert.claim)
        else:
            assert cert.claim == RESIDUAL_INIT_WINDOW.name
            assert abs(cert.width - expected) <= max(2, 1e-5 * expected), (l, cert.width, expected)
        assert math.isclose(cert.scale, rms[f"W{l}"][0], rel_tol=1e-12)
        assert math.isclose(cert.scale, r, rel_tol=1e-8), (l, cert.scale, r)                # predicted_rms = sqrt(v_k)
    embed = result["embed"]["init"]
    assert embed.width <= math.ceil(2 / (delta * (1 - 1 / factor) ** 2)) + 1                # <= the first instruction's


def test_residual_stream_is_the_engines_prediction():
    """`predicted_rms` of the stream x_l = g^0 + c sum g^j equals the claim's sqrt(resQ_l) = sqrt(Σ cf² v) at every
    block."""
    depth, act = 4, "relu"
    model = residual_model(depth, act)
    rms = model.predicted_rms(1)
    ops = {op.param.name: op for op in model.graph.ops if op.param is not None}
    v = [(model.weight_std(ops["embed"]) * model.ctx.factor(ops["embed"])) ** 2]
    sigma = model.weight_std(ops["W0"]) * math.sqrt(model.ctx.numel(ops["W0"].param.in_dims))
    c = model.ctx.factor(next(op for op in model.graph.ops if op.kind == "scale"))
    for l in range(depth):
        q = v[0] + c ** 2 * sum(v[1:])
        assert math.isclose(rms[f"h{l}" if l else "embed"][0] ** 2, q, rel_tol=1e-12)
        v.append(sigma ** 2 * q / 2)                                    # relu: E act(√q Z)² = q / 2
        assert math.isclose(rms[f"W{l}"][0] ** 2, v[-1], rel_tol=1e-12)


def two_matrix_blocks():
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.linear(g.input("tokens", g.dim("vocab")), d, "embed")
    for l in range(2):
        b = g.linear(g.act(g.linear(g.act(h, "relu", name=f"a{l}"), d, f"W_a{l}"), "relu", name=f"c{l}"), d, f"W_b{l}")
        h = g.add(h, g.scale(b, Mono.of(depth=-Fraction(1, 2)), name=f"s{l}"), f"h{l + 1}")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def test_other_used_once_shapes_have_no_bridge():
    """A program of used-once matrices that is not the residual MLP of `residual_init_window` (two matrices per block, a
    block with its own branch multiplier or sigma, two nonlinearities, a random bias) is undetermined, and says which
    theorem it lacks; the embedding is still certified (a chain)."""
    graph = two_matrix_blocks()
    d = derive_for(graph, SGD)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"in": 8, "hidden": 64, "out": 4, "vocab": 50},
                                                             {"width": 1.0, "depth": 2.0}, {})).double()
    result = min_width.min_widths(model, 2.0, 0.25)
    assert isinstance(result["embed"]["init"], min_width.MinWidth)
    for name in ("W_a1", "W_b1"):
        reason = result[name]["init"].reason
        assert "no executed-forward bridge" in reason and RESIDUAL_INIT_WINDOW.name in reason, name
    for name in ("W_a0", "W_b0"):
        assert isinstance(result[name]["init"], min_width.MinWidth)           # chains: embed -> act -> W (-> act -> W)

    differs = min_width.min_widths(residual_model(3, "tanh", alpha=[0.5, 1, 0.5]), 2.0, 0.25)
    assert all(isinstance(differs[name]["init"], min_width.MinWidth) for name in ("W0", "W1"))
    assert "weighs matrix" in differs["W2"]["init"].reason                  # the stream's weights differ by block
    other_sigma = min_width.min_widths(residual_model(3, "tanh", base_std={"W2": 0.5}), 2.0, 0.25)
    assert "different nonlinearity, embedding weight or sigma" in other_sigma["W2"]["init"].reason


def test_random_bias_in_a_block_is_outside():
    result = min_width.min_widths(residual_model(2, "relu", biases=True), 2.0, 0.25)
    assert isinstance(result["W0"]["init"], min_width.MinWidth)            # a zero-init bias passes the branch through
    assert isinstance(result["b1"]["init"], min_width.MinWidth) and result["b1"]["init"].scale > 0
    g = residual_mlp(2, "relu")
    d = derive_for(g, SGD)
    model = GraphModel(g, d, parameterize(d, SGD), Shape({"in": 8, "hidden": 64, "out": 4, "vocab": 50},
                                                        {"width": 1.0, "depth": 2.0}, {})).double()
    reason = min_width.min_widths(model, 2.0, 0.25, fixed_init={"W0": "set by the user"})["W1"]["init"].reason
    assert "'W0'" in reason and "set by the user" in reason


def test_dense_embedding_and_positions_of_the_residual_mlp():
    """A dense input (`residual_init_window`: s0 = std sqrt(fan_in ms(x))) needs its mean square stated; positions of
    different mean squares are combined by the weighted RMS (Minkowski for the rates), the scale is the RMS over
    positions, and a stated input of mean square 1 is the lookup's fixed-vector law scaled by sqrt(fan_in) std."""
    model = residual_model(3, "tanh", dense=True)
    assert "state the mean square" in min_width.min_widths(model, 2.0, 0.25)["W1"]["init"].reason
    single = min_width.min_widths(model, 2.0, 0.25, {"x": [1.0]})["W1"]["init"]
    twice = min_width.min_widths(model, 2.0, 0.25, {"x": [1.0, 1.0]})["W1"]["init"]
    assert single == twice
    mixed = min_width.min_widths(model, 2.0, 0.25, {"x": [0.25, 4.0]})["W1"]["init"]
    assert mixed.scale == pytest.approx(math.sqrt((model.predicted_rms(1, inputs={"x": 0.25})["W1"][0] ** 2
                                                   + model.predicted_rms(1, inputs={"x": 4.0})["W1"][0] ** 2) / 2))
    assert any("stated" in a for a in mixed.approximations)
    assert any(RESIDUAL_INIT_WINDOW.name in a for a in mixed.approximations)
    zero = min_width.min_widths(model, 2.0, 0.25, {"x": [0.0]})
    assert zero["embed"]["init"].width == 1 and zero["embed"]["init"].scale == 0.0
    assert zero["W0"]["init"].width == 1                                           # tanh(0) = 0: the stream stays 0


def stream_residual(depth, tie=False):
    """The same residual MLP as a stream with one representative block repeated `depth` times (fresh matrices per layer
    unless tied)."""
    g = Graph()
    d = g.dim("hidden", width=1)
    h = g.stream(g.linear(g.input("tokens", g.dim("vocab")), d, "embed"), "res", Mono.of(depth=1))
    branch = g.linear(g.act(h, "tanh", name="a"), d, "W")
    out = g.residual(h, branch, "res_add", scale=Mono.of(depth=-Fraction(1 if tie else 1, 1 if tie else 2)))
    g.loss(g.linear(out, g.dim("out"), "W_out"))
    if tie:
        g.tie_depth("W")
    return g


def stream_model(depth, tie=False):
    g = stream_residual(depth, tie)
    d = derive_for(g, SGD)
    shape = Shape({"in": 8, "hidden": 64, "out": 4, "vocab": 50}, {"width": 1.0, "depth": float(depth)}, {"res": 1})
    return GraphModel(g, d, parameterize(d, SGD), shape).double()


def test_repeated_block_is_unrolled_layer_by_layer():
    """A stream's block with a fresh matrix per layer is the unrolled residual MLP: its parameter's width is the worst
    layer's, and equals the explicit graph's largest block width; tied across depth it is one matrix used at every
    layer, which no theorem here covers."""
    depth = 4
    unrolled = min_width.min_widths(residual_model(depth, "tanh"), 2.0, 0.25)
    expected = max(unrolled[f"W{l}"]["init"].width for l in range(depth))
    streamed = min_width.min_widths(stream_model(depth), 2.0, 0.25)
    cert = streamed["W"]["init"]
    assert cert.width == expected and cert.layer == depth - 1 and cert.claim == RESIDUAL_INIT_WINDOW.name
    assert streamed["embed"]["init"] == unrolled["embed"]["init"]
    model = stream_model(depth)
    assert math.isclose(cert.scale, model.predicted_rms(1)["W"][depth - 1], rel_tol=1e-12)
    assert math.isclose(cert.scale, unrolled[f"W{depth - 1}"]["init"].scale, rel_tol=1e-12)
    tied = min_width.min_widths(stream_model(depth, tie=True), 2.0, 0.25)["W"]["init"]
    assert isinstance(tied, Undetermined) and "drawn by more than one op" in tied.reason and "'W'" in tied.reason
    one = min_width.min_widths(stream_model(1), 2.0, 0.25)["W"]["init"]
    assert one.layer == 0 and one.width == unrolled["W0"]["init"].width <= cert.width


def test_a_matrix_tied_across_depth_has_no_init_prediction():
    """The stream already holds the tied W's earlier writes, so the residual sum's operands both read W at init
    (findings 2026-10-31 'Writes identical in every block add coherently'): `predicted_rms` has no rule for that op and
    refuses the whole graph, so even the embedding upstream of the stream has no prediction to certify (a limit of
    `predicted_rms`, not a fact about the embedding)."""
    refusal = ("res_add: residual reads res and W as independent at init, but both read 'W' at the same coordinates: "
               "its init moment has no rule for correlated operands")
    with pytest.raises(NotImplementedError, match=refusal):
        stream_model(4, tie=True).predicted_rms(1)
    embed = min_width.min_widths(stream_model(4, tie=True), 2.0, 0.25)["embed"]["init"]
    assert isinstance(embed, Undetermined) and refusal in embed.reason
    assert stream_model(4).predicted_rms(1)["W"][3] > 0


def test_every_parameter_and_coefficient_has_an_entry_or_a_reason():
    """The residual MLP under Adam: each parameter has `init` and the fields its rule has; the matrices of the stream
    are certified, the head (a fixed output dim) and every training coefficient say why not."""
    graph = residual_mlp(3, "relu", biases=True)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"in": 8, "hidden": 32, "out": 4, "vocab": 50},
                                                            {"width": 1.0, "depth": 3.0}, {})).double()
    result = min_width.min_widths(model, 2.0, 0.25)
    assert set(result) == set(graph.params)
    for name, certificates in result.items():
        rule = model.rules[name]
        assert set(certificates) == {"init"} | {f for f in min_width.OPTIMIZER_FIELDS if getattr(rule, f) is not None}
        for field in set(certificates) - {"init"}:
            assert isinstance(certificates[field], Undetermined)
            assert field in certificates[field].reason or field == "lr"
        assert isinstance(certificates["init"], (min_width.MinWidth, Undetermined)), name
    assert all(isinstance(result[n]["init"], min_width.MinWidth) for n in ("embed", "W0", "W1", "W2", "b0", "b2"))
    assert "no dim growing with width" in result["W_out"]["init"].reason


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
    """A bound whose width exceeds int64 is evaluated exactly: the width is an int the exact claim satisfies at the
    enclosures the engine certifies on (sigma, the kernel recursion's q_l: upper ends for M, the lower end in the
    threshold), the least of them to 1e-6, and an input too small for a float or a scale the engine cannot predict is
    Undetermined, as is a chain whose enclosure grows past its value."""
    depth = 4
    model = model_of(mlp(depth=depth, act="tanh"), base_std={f"W_h{i}": 16.0 for i in range(1, depth)})
    cert = min_width.min_widths(model, 2.0, 0.25)["W_h3"]["init"]
    assert isinstance(cert.width, int) and cert.width > 2 ** 64
    tensor = model.graph.tensors["W_h3"]
    chain = min_width._analyse(model, program(model, tensor), tensor, {}, min_width._predictor(model))
    (position,) = chain.positions
    q, (limit_low, limit_high) = chain.predicted(), chain.limit()
    q_low, q_high = min(limit_low, q), max(limit_high, q)                    # the window's hull (MSE_WINDOW_INTERVAL)
    window = Fraction(2.0) ** 2 * min(q_low / q, q / q_high)
    threshold = q_low * (1 - 1 / window)

    def holds(n):
        ms = MLP_INIT_RATE.evaluate(sigma=chain.sigma, lipschitz=chain.lipschitz, phi0=chain.phi0,
                                    kernel=position.kernel, width=n).ms[-1][1]
        return ms <= Fraction(0.25) * n * threshold ** 2
    assert holds(cert.width) and not holds(cert.width - 1 - cert.width // 10 ** 6)
    assert holds(cert.width + 1) and holds(2 * cert.width)

    rms = model.predicted_rms(1)
    points = [rms[p][0] ** 2 for p in ("W_in", "W_h1", "W_h2", "W_h3")]
    bound = lean_constants(model, "W_h3", "tanh", points)
    assert reachable(bound, points[-1], cert.width, 2.0, 0.25)               # the enclosure only widens the point bound
    # the enclosure of the kernel recursion at sigma = 16 is ~1e-4 wide (its Lipschitz radius grows by about L sqrt(q)
    # per layer), which moves the width by about twice that, 2e-4, of the point values' least: under 0.1%
    assert not reachable(bound, points[-1], cert.width - cert.width // 1000, 2.0, 0.25)
    assert bound(1) > 10 ** 30
    wide = model_of(mlp(depth=depth, act="tanh"), base_std={f"W_h{i}": 1e4 for i in range(1, depth)})
    assert "enclosure of the limit q_l" in min_width.min_widths(wide, 2.0, 0.25)["W_h3"]["init"].reason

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
    """A parameter the traced module initialises to a non-zero constant is not a Gaussian draw: its op is outside, and
    so is everything downstream of it."""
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
    relu = min_width.min_widths(model_of(mlp(depth=3, act="relu")), 2.0, 0.25)["W_h2"]["init"]
    assert not any("stated" in a or "E phi(sqrt(q) Z)^2" in a for a in relu.approximations)
    assert len(relu.approximations) == 2 and "widened by the relative margin 1e-09" in relu.approximations[1]
    assert "E phi(Z)^4 of relu" in relu.approximations[0]         # relu's second moment is the claim's, not its fourth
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
    """One-sided binomial test of H0: failure probability <= delta, not rejected at ALPHA (the detector the tests
    use)."""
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
        base = rates._first_layer_constants(constants, **inputs)
        return FirstLayerConstants([(shrunk * lo, shrunk * hi) for lo, hi in base.ms])
    patch_claim(monkeypatch, rates, "FIRST_LAYER_RATE", dataclasses.replace(FIRST_LAYER_RATE, evaluator=scaled))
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
            q = float(chain.predicted())
            mse = np.mean([(float(run[name][0].pow(2).mean()) - q) ** 2 for run in runs])
            for certificate in chain.certificates:
                bound = float(chain.bound(certificate, n))
                assert mse <= bound / n, (act, name, n, certificate.claim.name, mse, bound / n)


@functools.lru_cache(maxsize=None)
def residual_zoo(depth, act, alpha):
    graph = residual_mlp(depth, act, alpha)
    d = derive_for(graph, SGD)
    return graph, d, parameterize(d, SGD)


def executed_residual_rms(name, depth, act, width, seed, alpha=Fraction(1, 2)):
    """The RMS over the width of the output of parameter `name` of the residual MLP at `width` (the engine's init), one
    token."""
    graph, d, rules = residual_zoo(depth, act, alpha)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape({"in": 8, "hidden": width, "out": 4, "vocab": 50},
                                              {"width": 1.0, "depth": float(depth)}, {})).double()
    return float(model(TOKENS[1], record=True)[1][name][0].pow(2).mean().sqrt())


def rms_failures(name, depth, act, width, seeds, scale, factor, alpha=Fraction(1, 2)):
    rms = np.array([executed_residual_rms(name, depth, act, width, seed, alpha) for seed in range(seeds)])
    return int(np.sum((rms < scale / factor) | (rms > scale * factor)))


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
@pytest.mark.parametrize("name, factor, delta", [("W1", 2.0, 0.25), ("W2", 2.0, 0.25), ("W2", 1.5, 0.1)])
def test_reported_width_holds_on_the_executed_residual_mlp(act, name, factor, delta):
    """The residual MLP (three blocks, alpha = 1/2) at the reported width and at twice it (100 seeds): the failure rate
    of the output's RMS leaving [scale / F, scale F] is consistent with <= delta (one-sided binomial; the bound is
    sufficient, so this rejects a width too small, not one too large). The embedding is a lookup, so its RMS is the
    draw's."""
    cert = min_width.min_widths(residual_model(3, act), factor, delta)[name]["init"]
    assert cert.claim == RESIDUAL_INIT_WINDOW.name
    for width in (cert.width, 2 * cert.width):
        fails = rms_failures(name, 3, act, width, 100, cert.scale, factor)
        assert not_rejected(fails, 100, delta), (act, name, width, fails)


@pytest.mark.slow
@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_residual_detector_can_fire(act):
    """The binomial detector rejects a width where the failure probability is above delta: block 2 of the residual MLP
    at width 2 (reported: more than a hundred), and the certified width is not a claim about that smaller one."""
    cert = min_width.min_widths(residual_model(3, act), 2.0, 0.25)["W2"]["init"]
    fails = rms_failures("W2", 3, act, 2, 200, cert.scale, 2.0)
    assert cert.width > 100 and not not_rejected(fails, 200, 0.25), (act, fails)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["W_h1", "W_h2"])
def test_homogeneous_width_holds_on_executed_chains(name):
    """relu, depth 3 (width ~50-90, well below the generic constant's): the failure rate at the reported width and at
    twice it (200 / 100 seeds) is consistent with <= delta, mean square of the executed output against its scale."""
    cert = min_width.min_widths(model_of(mlp(depth=3, act="relu"), width=16), 2.0, 0.25)[name]["init"]
    assert cert.claim.startswith(MLP_INIT_RATE_HOMOGENEOUS.name)
    for multiple, seeds in ((1, 200), (2, 100)):
        width = multiple * cert.width
        fails = outside(mean_squares(name, "relu", width, seeds, depth=3), cert.scale, 2.0)
        assert not_rejected(fails, seeds, 0.25), (name, width, fails, seeds)
