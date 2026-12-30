"""Regression tests for exact normaliser radial VJPs and weighted reads."""
from tensor_engine.objectives import CROSS_ENTROPY
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER, NORM_EPS_NEGLIGIBLE
from tensor_engine.errors import LimitRefusal
from tensor_engine.graph import Reduction
from tensor_engine.primitives import of
from tensor_engine.primitives.norm import _eps, radial_share
from tensor_engine.provenance import source
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Origin, Scalar, Series, Term
from tensor_engine.tp.series import UNDETERMINED, WINDOW
from tensor_engine.tp.tape import Layout, Node, Pull, Tape, _diagnose_radial, _leading_crossover
from tensor_engine.tp.updates import REACH

from .tp_checks import Family, Sizing, limit_vs_finite, norm_on_tape, series_at
from .tp_primitive_cases import mhc



def _norm(kind: str, eps: float):
    g = Graph()
    d = g.dim("d")
    g.norm(g.input("x", d, encoding="dense"), "y", gain=False, kind=kind, eps=eps)
    return g, d, g.ops[-1]


@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_l2_clamp_threshold_series_follow_f_normalize_values_and_vjps(direction):
    graph = Graph()
    d = graph.dim("d")
    graph.norm(graph.input("x", d, encoding="dense"), "norm", gain=False, kind="l2", eps=1.0, clamp=True)
    base = torch.tensor([[[1., 0.]]], dtype=torch.float64)
    correction = torch.tensor([[[float(direction), 0.5 if direction else 0.]]], dtype=torch.float64)
    value = Series.of(base) + Series.of(correction, Fraction(-1, 2))
    x, out, _, tape = norm_on_tape(graph, {"d": 2}, value, base.shape)
    seed = torch.tensor([[[0.7, -0.4]]], dtype=torch.float64)
    tape.backward([(out, Series.of(seed))])
    errors = []
    for ratio in (16384, 65536):
        expected, back = torch.func.vjp(lambda a: torch.nn.functional.normalize(a, dim=-1, eps=1.0),
                                        series_at(value, ratio))
        actual, gradient = series_at(out.value, ratio), series_at(x.cotangent(), ratio)
        torch.testing.assert_close(actual, expected, rtol=0, atol=3e-6)
        torch.testing.assert_close(gradient, back(seed)[0], rtol=0, atol=3e-6)
        errors.append(float((gradient - back(seed)[0]).abs().max()))
    if direction == 1:
        assert errors[1] < errors[0] / 4
    if direction == 0:
        # Persistent equality is clamped (clamp_min passes no gradient at its threshold): the gradient is seed / eps.
        torch.testing.assert_close(series_at(x.cotangent(), 16), seed)


@pytest.mark.parametrize("side", [-1, 1])
def test_l2_clamp_tie_reads_products_below_the_series_window(side):
    graph = Graph()
    d = graph.dim("d")
    graph.norm(graph.input("x", d, encoding="dense"), "norm", gain=False, kind="l2", eps=1.0, clamp=True)
    base = torch.tensor([[[1., 0.]]], dtype=torch.float64)
    tangent = torch.tensor([[[0., 1.]]], dtype=torch.float64)
    second = torch.tensor([[[-0.5, float(side)]]], dtype=torch.float64)
    # The r^-1 energy cancels; 2 * side * r^-3/2 decides the branch, below the input window.
    value = Series.of(base) + Series.of(tangent, Fraction(-1, 2)) + Series.of(second, -1)
    x, out, _, tape = norm_on_tape(graph, {"d": 2}, value, base.shape)
    seed = base.clone()
    tape.backward([(out, Series.of(seed))])
    for ratio in (262144, 1048576):
        expected, back = torch.func.vjp(lambda a: torch.nn.functional.normalize(a, dim=-1, eps=1.0),
                                        series_at(value, ratio))
        torch.testing.assert_close(series_at(out.value, ratio), expected, rtol=0, atol=1e-7)
        torch.testing.assert_close(series_at(x.cotangent(), ratio), back(seed)[0], rtol=0, atol=1e-7)
    if side == 1:
        assert x.cotangent().coef(0) is None
    else:
        torch.testing.assert_close(x.cotangent().coef(0), seed)


def _random(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("kind", ["rms", "layer", "l2"])
@pytest.mark.parametrize("eps", [0.0, 1e-3, 2.8])
def test_radial_share_is_the_executed_norms_radial_derivative(kind, eps):
    """x . J^T g of the executed norm (autograd) is share(x) f(x) . g: exactly zero at eps = 0, the eps term otherwise."""
    _, _, op = _norm(kind, eps)
    x, g = _random((3, 5, 8), 0), _random((3, 5, 8), 1)
    f, back = torch.func.vjp(lambda a: of(op).run(op, [a], None, None), x)
    radial = (x * back(g)[0]).sum(-1, keepdim=True)
    share = radial_share(op, x, _eps(op))
    if eps == 0:
        assert torch.equal(share, torch.zeros_like(share))
        assert float(radial.abs().max()) < 1e-13                 # the executed map's rounding, not a moment
    else:
        torch.testing.assert_close(radial, share * (f * g).sum(-1, keepdim=True), rtol=1e-9, atol=0)


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_grouped_radial_moments_preserve_a_small_epsilon_gate_gradient(kind):
    from tensor_engine import torch_ops

    graph = Graph()
    d = graph.dim("d")
    source = graph.input("x", d, encoding="dense")
    over = Reduction.of(graph, (d,), "norm", ((2,), 3), groups=2)
    graph.norm(source, "norm", gain=False, over=over, kind=kind, eps=1e-12)
    op, axes = graph.ops[-1], ("B", "P", d)
    a = torch.ones(1, 1, 6, dtype=torch.float64) if kind == "rms" else torch.tensor(
        [[[1., 0., -1., 2., -1., -1.]]], dtype=torch.float64)
    seed = torch.tensor([[[1., 3., 2., -2., 5., 4.]]], dtype=torch.float64)
    tape = Tape(Layout(graph, {"d": 6}, 1))
    v = Node(Series.of(a), axes, a.shape, "values")
    w = Node(Series.of(torch.tensor(1.3, dtype=torch.float64)), (), (), "gate")
    x = tape.bilinear(torch.mul, v, w, axes, weighted=1)
    out = tape.smooth(lambda z: of(op).run(op, [z], None, None), [x], [0], axes, odd=True,
                      radial=(lambda z: radial_share(op, z, 1e-12), (2,), (2, 2)))
    tape.backward([(out, Series.of(seed))])
    grouped = (1.3 * a).unflatten(2, (2, 3))
    if kind == "layer":
        grouped = grouped - grouped.mean(-1, keepdim=True)
    share = 1e-12 / (grouped.square().mean(-1, keepdim=True) + 1e-12)
    moment = (series_at(out.value, 1).unflatten(2, (2, 3)) * seed.unflatten(2, (2, 3))).sum(-1, keepdim=True)
    expected = (share * moment).sum() / 1.3
    actual = series_at(w.cotangent(), 1)
    assert abs(float(actual)) > 1e-13
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=0)
    _, back = torch.func.vjp(lambda weight: torch_ops.norm(weight * a, (2,), eps=1e-12, kind=kind, split=(2, 2)),
                            torch.tensor(1.3, dtype=torch.float64))
    torch.testing.assert_close(actual, back(seed)[0], rtol=0, atol=5e-15)


def _orders(shape, seed, exponents):
    """A series whose orders' coefficients are independent draws."""
    return Series({Fraction(e): Term(_random(shape, seed + i), {}) for i, e in enumerate(exponents)})


def _moment(cov: Series, x: Series, e) -> torch.Tensor:
    return sum((cov.terms[a].coef * x.terms[b].coef).sum(-1, keepdim=True)
               for a in cov.terms for b in x.terms if a + b == e)


@pytest.mark.parametrize("kind", ["rms", "layer", "l2"])
def test_the_full_series_vjp_keeps_the_radial_identity_at_every_order(kind):
    """The specialised and general normaliser VJPs have the same radial moments at every order."""
    graph, d, op = _norm(kind, 1e-3)
    layout = Layout(graph, {"d": 8}, 1)
    axes, shape = ("B", "P", d), (2, 3, 8)

    def normalise(a):
        return of(op).run(op, [a], None, None)
    x = Node(_orders(shape, 0, (0, Fraction(-1, 6), Fraction(-1, 3), Fraction(-1, 2))), axes, shape, "x")
    g = _orders(shape, 10, (Fraction(-1, 6),))
    tape = Tape(layout)
    out = tape.smooth(normalise, [x], [0], axes, odd=True, radial=(lambda a: radial_share(op, a, _eps(op)), (2,)))
    out.accept(Pull([(g, None)]))
    (pull,) = tape.entries[-1].vjp(out)
    radial = sum((moment() for moment in pull.rad), Series())
    for e, term in radial.terms.items():
        torch.testing.assert_close(_moment(pull.cov, x.value, e), term.coef, rtol=1e-8, atol=1e-14)
    assert float(radial.terms[Fraction(-1, 2)].coef.abs().max()) > 1e-6
    assert float(radial.terms[Fraction(-2, 3)].coef.abs().max()) > 1e-6
    leading = Tape(layout)
    plain = leading.smooth(normalise, [x], [0], axes, odd=True)
    (gx,) = leading.entries[-1].vjp(g)
    assert plain.value.floor.order == Fraction(-1, 2)     # the third order of the r^-1/6 correction: a second-order expansion's
    decided = {e for e in plain.value.terms if e > plain.value.floor.order}      # below it: incomplete coefficients
    assert decided == {e for e in out.value.terms if e > plain.value.floor.order}
    for e in decided:
        torch.testing.assert_close(plain.value.terms[e].coef, out.value.terms[e].coef, rtol=1e-10, atol=1e-12)
    expected = {e for e in radial.terms if e >= radial.lead - WINDOW}
    represented = {a + b for a in gx.terms for b in x.value.terms}
    assert expected <= represented
    for e in expected:
        torch.testing.assert_close(_moment(gx, x.value, e), radial.terms[e].coef, rtol=1e-8, atol=1e-14)


def _product(*series):
    out = {Fraction(0): torch.ones_like(next(iter(series[0].terms.values())).coef)}
    for value in series:
        product = {}
        for a, ca in out.items():
            for b, tb in value.terms.items():
                product[a + b] = product.get(a + b, 0) + ca * tb.coef
        out = product
    return out


@pytest.mark.parametrize("exponent", [6, 10])
def test_a_shifted_multi_input_linear_vjp_keeps_every_retained_polynomial_order(exponent):
    """A multi-input polynomial VJP retains coefficients and metadata on the enumerated (6) and the directional-JVP
    (10) path."""
    graph = Graph()
    d = graph.dim("d")
    tape = Tape(Layout(graph, {"d": 3}, 1))
    shape, axes = (2, 3), ("B", d)
    x_value = _orders(shape, 20, (Fraction(1, 3), Fraction(1, 6)))
    z_value = _orders(shape, 30, (0, Fraction(-1, 12)))
    x_value.terms[Fraction(1, 6)].origin = Origin.CLT
    x_value.terms[Fraction(1, 6)].parity = source("X")
    z_value.terms[Fraction(-1, 12)].origin = Origin.CLT
    z_value.terms[Fraction(-1, 12)].parity = source("Z")
    x = Node(x_value, axes, shape, "x")
    z = Node(z_value, axes, shape, "z")
    g = _orders(shape, 40, (0, Fraction(-1, 6)))
    out = tape.smooth(lambda a, b: a * b ** exponent, [x, z], [1, exponent], axes,
                      shift=Fraction(-1, 3), linear=0, name="polynomial")
    tape.backward([(out, g)])
    gx, gz = x.grad, z.grad
    expected_x = _product(*([z.value] * exponent), g)
    expected_z = {e: exponent * c for e, c in _product(x.value, *([z.value] * (exponent - 1)), g).items()}
    for actual, expected in ((gx, expected_x), (gz, expected_z)):
        top = max(expected) - Fraction(1, 3)
        expected = {e - Fraction(1, 3): c for e, c in expected.items() if e - Fraction(1, 3) >= top - WINDOW}
        assert actual.terms.keys() == expected.keys()
        for e, coefficient in expected.items():
            torch.testing.assert_close(actual.terms[e].coef, coefficient, rtol=1e-10, atol=1e-12)
    assert gx.terms[Fraction(-5, 6)].origin is Origin.CLT
    assert gx.terms[Fraction(-5, 6)].parity == {"Z": 0, "Z~": 0}


def test_the_directional_jvp_path_matches_the_enumerated_path(monkeypatch):
    """Coefficients, parity and origin agree between the two regimes on a two-input map with mixed roles."""
    from tensor_engine.tp import series
    from tensor_engine.tp.series import smooth

    def inputs():
        x = Series({Fraction(0): Term(torch.tensor(0.3, dtype=torch.float64), source("A")),
                    Fraction(-1, 4): Term(torch.tensor(0.5, dtype=torch.float64), source("X")),
                    Fraction(-1, 2): Term(torch.tensor(0.2, dtype=torch.float64), source("Y"))})
        z = Series({Fraction(0): Term(torch.tensor(0.4, dtype=torch.float64), source("B")),
                    Fraction(-3, 4): Term(torch.tensor(-0.6, dtype=torch.float64), source("Z"))})
        x.terms[Fraction(-1, 4)].origin = Origin.CLT
        z.terms[Fraction(-3, 4)].origin = Origin.CLT
        return [x, z]

    def generic(a, b):
        return torch.tanh(a) * torch.exp(b) + a * b

    def linear_in_first(a, b):
        return a * torch.exp(b)

    cases = ((generic, ["odd", "even"], [None, None]), (generic, [None, None], [1, 2]),
             (linear_in_first, ["linear", None], [None, None]))
    for fn, roles, degrees in cases:
        enumerated = smooth(fn, inputs(), degrees, all_orders=True, roles=roles)
        monkeypatch.setattr(series, "ENUMERATED_DEGREE", 1)
        directional = smooth(fn, inputs(), degrees, all_orders=True, roles=roles)
        monkeypatch.undo()
        assert directional.terms.keys() == enumerated.terms.keys()
        assert len(enumerated.terms) > 3
        for e, term in enumerated.terms.items():
            torch.testing.assert_close(directional.terms[e].coef, term.coef, rtol=1e-10, atol=1e-13)
            assert directional.terms[e].parity == term.parity
            assert directional.terms[e].origin is term.origin


def test_a_fine_gap_sigmoid_names_the_exact_degree_limit():
    """A fine grid rejects explicitly rather than using aliased interpolation or a hidden fallback."""
    from tensor_engine.tp.series import smooth

    base = torch.tensor(0.3, dtype=torch.float64)
    tangent = torch.tensor(0.2, dtype=torch.float64)
    x = Series({Fraction(0): Term(base, {}), Fraction(-1, 50): Term(tangent, {})})
    with pytest.raises(LimitRefusal, match=(
            r"exact Taylor degree 50 for window 1 and gap 1/50 exceeds the directional-JVP budget degree 12 "
            r"with 1 corrections \(cost is exponential in the degree\)")):
        smooth(torch.sigmoid, [x], [None], all_orders=True)


def test_a_rational_map_has_exact_geometric_series_coefficients():
    from tensor_engine.tp.series import smooth

    base = torch.tensor(0.0, dtype=torch.float64)
    tangent = torch.tensor(1.0, dtype=torch.float64)
    x = Series({Fraction(0): Term(base, {}), Fraction(-1, 12): Term(tangent, {})})
    result = smooth(lambda value: 1 / (1 - 0.9 * value), [x], [None], all_orders=True)
    for degree in range(13):
        expected = torch.tensor(0.9 ** degree, dtype=torch.float64)
        torch.testing.assert_close(result.coef(-Fraction(degree, 12)), expected, rtol=1e-12, atol=1e-14)


def _mhc(eps: float, fn: str):
    graph = mhc(fn, random_biases=True)
    for op in graph.ops:
        if op.kind == "norm":
            op.attrs["eps"] = eps
    return graph


def _tokens(positions=6):
    gen = torch.Generator().manual_seed(0)
    return torch.randint(0, 16, (2, positions), generator=gen), torch.randint(0, 16, (2, positions), generator=gen)


MHC_BASE = {"vocab": 16, "d": 16, "n": 4, "d_ff": 32}


@pytest.mark.parametrize("fn", ["relu", "gelu"])
def test_the_first_read_gate_of_copies_has_exactly_no_gradient_at_eps_zero(fn):
    """mHC's first block reads n copies of the embedding, read = (sum A) x, into a norm with eps = 0: the read weights
    A, and the gates that make them, get exactly no gradient and no update at the first step, read from the closed-form
    radial moment (never sampled: no null test on A's sums), while the normaliser's input carries three orders whose
    coefficients are not proportional (the leading-order derivative alone would leave a lower-order residue there).
    Under Adam, whose step would raise any residue to order 1. Block 1's gate is live: a relu leaves it
    undetermined."""
    optimizer, lr = ADAM, 0.02
    graph = _mhc(0.0, fn)
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    tokens, targets = _tokens()
    trace = LimitModel(graph, d, parameterize(d, optimizer), optimizer, MHC_BASE, {"stream": 2}, {"depth": 1.0},
                       base_lr=lr, virtual=32, sample=256, seed=0, base_eps=None).train(tokens, targets, 2)
    read = trace.values[0][("read", 0)]
    assert sorted(read.terms) == [-1, Fraction(-1, 2), 0]
    top, lower = (read.terms[e].coef.flatten() for e in (0, Fraction(-1, 2)))
    assert float(torch.dot(top, lower).abs() / (top.norm() * lower.norm())) < 0.9
    grads, updates = trace.grads[0], trace.updates[0]
    assert all((name, 0) not in grads for name in ("A", "S_pre", "W_pre"))
    assert updates["S_pre__0"] is None and updates["W_pre__0"] is None
    if fn == "relu":        # block 1's gate is behind the relu's mask-error floor (`series.Kink`)
        assert grads[("S_pre", 1)].undetermined and updates["S_pre__1"] is None
    else:
        assert not grads[("S_pre", 1)].undetermined and updates["S_pre__1"] is not None
    # a step carries its gradient's floor into the copies, identical only above it: their zero (which `onset.block_null`
    # derives) is copy exchangeability, which the TP limit cannot prove (not a parity fact): undetermined, refused
    for name in ("A", "S_pre", "W_pre"):
        assert trace.grads[1][(name, 0)].undetermined
        assert f"{name}@0 (gradient): {UNDETERMINED}" in trace.refused[("grad", 1, (name, 0))]
    tested = {name for _, name, _ in trace.resolution.floors}
    assert "A@0" not in tested and "A@1" in tested


@pytest.mark.slow
@pytest.mark.parametrize("fn", ["relu", "gelu"])
def test_the_first_read_gate_gradient_is_the_eps_term(fn):
    """With eps = 1e-2 the first block's read weights get the eps term share(x) f . g / sum A, which is what the finite
    network computes (width ratio 32, a band from the seeds' scatter), at the first step; without the term the gradient is
    zero. Behind a relu the read weights' gradients are undetermined: none is compared."""
    tokens, targets = _tokens()
    graph = mhc(fn)
    for op in graph.ops:
        if op.kind == "norm":
            op.attrs["eps"] = 1e-2
    cmp = limit_vs_finite(graph, ADAM, MHC_BASE, tokens, targets, 2, base_depth={"stream": 2}, other={"depth": 1.0},
                          gradients=True, ratios=(32,), seeds=Sizing(32, 0.65, 4))
    gates = [(name, layer) for name in ("A", "S_pre") for layer in (0, 1)]
    if fn == "relu":
        assert not {(step, (f"grad {name}", layer)) for step in (0, 1) for name, layer in gates} & set(cmp.rows)
        assert {f"{name}@{layer} (gradient): {UNDETERMINED}" for name, layer in gates} <= set(cmp.refusals)
        return
    with Family() as family:
        family.match(cmp, 32, keys=[(0, (f"grad {name}", layer)) for name, layer in gates],
                     refusals=(UNDETERMINED,))
    # the second step reads the mixing gates' undetermined Adam step (`test_hyper_residual_limit`): each gate's gradient
    # is undetermined, refused and not compared
    for name in ("A", "S_pre"):
        for layer in (0, 1):
            assert (1, (f"grad {name}", layer)) not in cmp.rows
            assert f"{name}@{layer} (gradient): {UNDETERMINED}" in cmp.refusals


def _gated(eps: float) -> Graph:
    """A scalar gate on a hidden vector before an RMS norm: one weight per entry."""
    g = Graph()
    vocab, d, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("d_ff", width=1)
    h = g.act(g.linear(g.linear(g.input("tokens", vocab), d, "embed"), d_ff, "W_up"), "relu", name="act")
    y = g.norm(g.gain(g.linear(h, d, "W_down"), "gate", ()), "ln", gain=False, eps=eps)
    g.loss(g.linear(y, vocab, "head"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_a_gate_before_a_norm_is_unstepped(optimizer):
    """d L / d gate = sum_D x . J^T g / gate = R / gate: exactly zero at eps = 0, the eps term otherwise, which
    `NORM_EPS_NEGLIGIBLE` neglects (stated only when there is an eps): the derivation does not step the gate at either
    eps, and the limit holds it at its init while the normaliser's input keeps its gradient."""
    tokens, targets = _tokens()
    for eps in (0.0, 1e-12):
        d = derive_for(_gated(eps), optimizer)
        assert d.unstepped == {"gate": (LOSS_INVARIANT_PARAMETER,)
                               + ((NORM_EPS_NEGLIGIBLE,) if eps else ())}
        trace = LimitModel(d.graph, d, parameterize(d, optimizer), optimizer, {"vocab": 16, "d": 16, "d_ff": 32},
                           base_lr=0.05, virtual=32, sample=256, seed=0, base_eps=None).train(tokens, targets, 3)
        assert [u["gate__0"] for u in trace.updates] == [None] * 3
        assert ("gate", 0) in trace.grads[0]


def _weighted_case(weights):
    """mix(w, v) into an RMS norm over a fixed dim (plain sums, nothing sampled): the weights' gradient through the
    radial moment (``weighted=0``) or executed (None)."""
    graph, d, op = _norm("rms", 1e-3)
    n = graph.dim("n")
    tape = Tape(Layout(graph, {"d": 8, "n": 3}, 1))
    w = Node(Series.of(weights), ("B", "P", n), weights.shape, "w")
    v = Node(Series.of(_random((2, 3, 3, 8), 0)), ("B", "P", n, d), (2, 3, 3, 8), "v")
    return tape, w, v, op, d


@pytest.mark.parametrize("radial", [True, False])
def test_the_weights_gradient_from_the_radial_moment_is_the_executed_one(radial):
    """Over a fixed dim (no sampling) the weights' gradient read from the radial moment and the values' pairwise
    deviations equals the executed one to rounding, for distinct values; where the weights sum to zero, or nearly (no
    conditioned S to divide by), the executed one is taken; a normaliser without its radial moment leaves every slice
    executed."""
    from tensor_engine.primitives.mix import mix
    weights = _random((2, 3, 3), 2)
    weights[0, 1] = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64)          # sum zero, read nonzero
    weights[1, 2] = torch.tensor([0.5, 0.25, -0.75 + 1e-13], dtype=torch.float64)  # a sum 1 / S would amplify
    grads = []
    for declared in (0, None):
        tape, w, v, op, d = _weighted_case(weights)
        x = tape.bilinear(mix, w, v, ("B", "P", d), weighted=declared)
        y = tape.smooth(lambda a: of(op).run(op, [a], None, None), [x], [0], ("B", "P", d), odd=True,
                        radial=(lambda a: radial_share(op, a, _eps(op)), (2,)) if radial else None)
        tape.backward([(y, Series.of(_random((2, 3, 8), 1)))])
        assert (x.cov is not None) == radial
        grads.append(w.grad.terms[0].coef)
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-10, atol=1e-13)


def test_a_zero_weight_uses_the_exact_norm_rule_and_keeps_its_executed_slice():
    """A zero-weight slice is evaluated directly while the other slices use the exact radial identity."""
    graph, d, op = _norm("rms", 1e-6)
    tape = Tape(Layout(graph, {"d": 8}, 1))
    v = Node(Series.of(_random((2, 3, 8), 0)), ("B", "P", d), (2, 3, 8), "v")
    w = Node(Series.of(torch.tensor([[1.0, 0.0, 2.0], [1.0, 3.0, 0.5]], dtype=torch.float64)[..., None]),
             ("B", "P", graph.dim("one")), (2, 3, 1), "w")
    x = tape.bilinear(lambda a, b: a * b, v, w, ("B", "P", d), weighted=1)
    y = tape.smooth(lambda a: of(op).run(op, [a], None, None), [x], [0], ("B", "P", d), odd=True,
                    radial=(lambda a: radial_share(op, a, _eps(op)), (2,)))
    tape.backward([(y, Series.of(_random((2, 3, 8), 1)))])
    assert x.cov is not None
    assert float(w.grad.terms[0].coef[0, 1].abs()) > 1.0


def _copies_case(eps, values, growing=False):
    """mix(w, v) of values ``values`` (B, P, n, d) halved (a scale) into an RMS norm: the weights' gradient."""
    graph, d, op = _norm("rms", eps)
    d, n = graph.dim("dg", width=1) if growing else d, graph.dim("n")
    tape = Tape(Layout(graph, {"dg": 8, "d": 8, "n": 3}, 4 if growing else 1))
    from tensor_engine.primitives.mix import mix
    from tensor_engine.tp.series import Scalar
    shape = values.terms[0].coef.shape
    w = Node(Series.of(_random((2, 3, 3), 2).abs() + 0.1), ("B", "P", n), (2, 3, 3), "w")
    v = Node(values, ("B", "P", n, d), shape, "v")
    x = tape.scale(tape.bilinear(mix, w, v, ("B", "P", d), weighted=0), Scalar(0.5), "x")
    y = tape.smooth(lambda a: of(op).run(op, [a], None, None), [x], [0], ("B", "P", d), odd=True,
                    radial=(lambda a: radial_share(op, a, _eps(op)), (2,)))
    tape.backward([(y, Series.of(_random((2, 3, shape[-1]), 1)))])
    return tape, w


def test_a_scale_between_the_weighted_sum_and_the_norm_keeps_the_radial_moment():
    """x = s mix(w, copies): x . J^T g is unchanged through the scale, so the weights' gradient is still read from the
    radial moment (only the norm's moment is tested, not the weights' sums) and is the eps term."""
    copies = _random((2, 3, 1, 32), 0).expand(2, 3, 3, 32).clone()
    tape, w = _copies_case(1e-3, Series.of(copies), growing=True)
    floors = tape.resolution.floors
    assert w.grad is not None and ("tensor", "w", 0) not in floors and ("tensor", "x", 0) in floors


@pytest.mark.parametrize("eps, reported", [(1e-12, True), (1e-2, False)])
def test_norm_eps_is_always_retained_and_distant_crossovers_are_reported(eps, reported):
    """Copies at order 0 and distinct values at r^-1/2: the deviation moment carries the weights' gradient at r^-1/2 and
    the eps term R / S sits at r^0. Its coefficient-derived crossover is diagnostic and never deletes the term."""
    from tensor_engine.tp.updates import take_unreached
    take_unreached()
    copies = _random((2, 3, 1, 8), 0).expand(2, 3, 3, 8).clone()
    tape, w = _copies_case(eps, Series({Fraction(0): Term(copies, {}),
                                        Fraction(-1, 2): Term(_random((2, 3, 3, 8), 5), {})}))
    unreached = take_unreached()
    assert w.grad.lead == 0
    assert float(w.grad.terms[0].coef.abs().max()) > 0
    assert bool(unreached) == reported and all(r > 1e6 for r in unreached)


@pytest.mark.parametrize("crossover, reported", [(REACH - 1, False), (REACH, False), (REACH + 1, True)])
def test_norm_eps_crossover_reach_boundary(crossover, reported):
    """The reach boundary only controls the crossover diagnostic, never retention."""
    from tensor_engine.tp.updates import take_unreached
    take_unreached()
    radial = Series({Fraction(1, 3): Term(torch.ones(2), {})})
    rest = Series({Fraction(-1, 6): Term(torch.full((2,), crossover ** 0.5), {})})
    assert _leading_crossover(radial, rest) == pytest.approx(crossover)
    _diagnose_radial(radial, rest)
    assert bool(take_unreached()) == reported


@pytest.mark.parametrize("crossover", [REACH - 1, REACH, REACH + 1])
def test_norm_eps_crossover_for_two_thirds_gap(crossover):
    """A two-thirds-order gap raises the coefficient ratio to 3/2 at the inclusive REACH boundary."""
    radial = Series({Fraction(2, 3): Term(torch.ones(2), {})})
    rest = Series({Fraction(0): Term(torch.full((2,), crossover ** (2 / 3)), {})})
    assert _leading_crossover(radial, rest) == pytest.approx(crossover)


def test_norm_eps_retains_the_leading_radial_term_beyond_reach():
    """The exact radial series is retained even when its coefficient crossover is beyond practical reach."""
    from tensor_engine.tp.updates import take_unreached
    take_unreached()
    radial = Series({Fraction(1): Term(torch.ones(1), {})})
    rest = Series({Fraction(0): Term(torch.full((1,), REACH + 1), {})})
    retained = _diagnose_radial(radial, rest)
    assert retained.terms[1].coef.item() == 1
    assert take_unreached() == [REACH + 1]


def test_norm_eps_crossover_handles_zero_series():
    radial = Series({Fraction(2, 3): Term(torch.ones(2), {})})
    assert _leading_crossover(Series(), radial) == float("inf")
    assert _leading_crossover(radial, Series()) == 0.0


def test_norm_eps_crossover_handles_disjoint_radial_support():
    """An entry with no ordinary contribution makes the radial crossover immediate."""
    radial = Series({Fraction(1): Term(torch.tensor([1e-9, 0.0]), {})})
    rest = Series({Fraction(0): Term(torch.tensor([0.0, 1.0]), {})})
    assert _leading_crossover(radial, rest) == 0.0


def test_a_second_normaliser_over_other_axes_is_an_ordinary_contribution():
    """A node normalised over two different sets of axes keeps the first one's covered part and radial moment; the
    second's covered part joins the plain gradient (its moment is over other axes)."""
    _, d, _ = _norm("rms", 0.0)
    node = Node(Series.of(_random((2, 8), 0)), ("B", d), (2, 8), "x")
    first, second = Series.of(_random((2, 8), 1)), Series.of(_random((2, 8), 2))
    node.accept(Pull([], first, [Series], (1,)))
    node.accept(Pull([], second, [Series], (0, 1)))
    assert node.cov is first and node.rad == [Series] and node.over == (1,)
    torch.testing.assert_close(node.grad.terms[0].coef, second.terms[0].coef)


def test_a_purely_radial_cotangent_leaves_no_rounding_gradient():
    """g = 2 f(x) at eps = 0 has J^T g = 0 exactly: the covered cotangent's rounding is flushed against g, as the
    executed path's is, so no residue reaches the input (Adam would normalise it to O(1))."""
    graph, d, op = _norm("rms", 0.0)
    tape = Tape(Layout(graph, {"d": 8}, 1))
    x = Node(Series.of(_random((2, 3, 8), 0)), ("B", "P", d), (2, 3, 8), "x")
    y = tape.smooth(lambda a: of(op).run(op, [a], None, None), [x], [0], ("B", "P", d), odd=True,
                    radial=(lambda a: radial_share(op, a, _eps(op)), (2,)))
    tape.backward([(y, y.value.scale(2.0))])
    assert x.cotangent() is None


def test_a_checkpoint_leaves_a_node_its_block_closes_over_to_the_outer_pass():
    """w is closed over by a checkpointed block (not an input) and read before it too: its whole cotangent, 1 plus a
    pruned floor, is decided, so neither run refuses w's own gradient, and both give it the same value."""
    g = Graph()
    d = g.dim("d")
    one = torch.ones(2, 4, dtype=torch.float64)
    a = torch.randn(2, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    grads = []
    for checkpointed in (False, True):
        t = Tape(Layout(g, {"d": 4}, 1))
        x, w = (Node.leaf(Series.of(v), ("B", d), (2, 4), name) for name, v in (("x", a), ("w", a + 1)))
        u = Node.leaf(Series({Fraction(0): Term(one, {}), Fraction(-5): Term(one, {})}).prune(), ("B", d), (2, 4), "u")
        v = Node.leaf(Series.of(-one), ("B", d), (2, 4), "v")

        before = t.scale(w, Scalar(1.0))        # recorded first, so pulled after the block

        def block(x, u, v):
            m = t.detach(t.add(t.bilinear(torch.mul, x, u, ("B", d)), t.bilinear(torch.mul, x, v, ("B", d))))
            return t.bilinear(torch.mul, m, w, ("B", d))
        y = t.add(t.checkpoint(block, [x, u, v]) if checkpointed else block(x, u, v), before)
        t.backward([(y, Series.of(one))])
        assert not w.grad.undetermined and not any("w (gradient)" in r for r in w.grad_refused), checkpointed
        grads.append(w.grad.coef(Fraction(0)))
    torch.testing.assert_close(*grads, rtol=0, atol=0)
