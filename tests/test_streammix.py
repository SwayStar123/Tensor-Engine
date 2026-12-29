"""Multi-stream residuals (DeepSeek's mHC) as general primitives: mix, sinkhorn, hyper_residual (and expand's execution).


(a) the rules on tiny graphs (coherent vs orthogonal mixes from provenance, Sinkhorn's bounded-input requirement, the
    multi-stream depth bound, the mixing change acting on the stream's deviation, the solver's ordering);
(b) the executor against closed forms (DeepSeek's Sinkhorn order, the update, the copies);
(c) the torch frontend: an mHC model (an attention and an MLP sublayer per block) traced along width and depth and
    derived under Adam and Muon; the MLA pattern (one rope key per position shared by every head).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.assumptions import FORCING_ALONG_THE_MEAN, GradientScale
from tensor_engine.parameterization import coefficient_premises
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, SGD, Assumptions, BroadcastMean, Graph, Mono, bound_types, claims, copies, parameterize,
                           roles, rules)
from tensor_engine.calculus import MUON
from tensor_engine.claims import HYPER_DEPTH_BOUND, HYPER_DEPTH_SUM_COHERENT, attainment, positivity
from tensor_engine.codegen import generate
from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.exponents import ONE, mono_max, mono_min
from tensor_engine.frontend import _build_check_graph, multiplier, trace
from tensor_engine.primitives import of
from tensor_engine.primitives.base import key_axis
from tensor_engine.primitives.expand import expand_copies, placed_sources
from tensor_engine.primitives.hyper_residual import conformance_graph, identity
from tensor_engine.primitives.mix import mix, mix_values
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.torch_ops import hyper_residual, hyper_update, mix_streams, sinkhorn
from tensor_engine.solve import _along_assumptions, _at_other_scale, derive, derive_for, resolve_assumptions
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.verification import Level
from tests.cached import copied
from tests.patching import patch_claim, without_facts

pytestmark = pytest.mark.usefixtures("one_thread")

L = Mono.of(depth=1)
W = Mono.of(width=1)


@copied
def conformance_derivation(optimizer, assumptions=Assumptions(), init_independent_of=(), random_biases=False, eps=0.0,
                           scale=None, tied=False):
    """`derive_for` of `conformance_graph` with these arguments, a fresh copy per call."""
    g = conformance_graph(scale=scale, random_biases=random_biases, eps=eps)
    if tied:
        g.tie_depth(*{op.param.name for op in roles.blocks(g)["stream"].ops if op.param is not None})
    return derive_for(g, optimizer, assumptions, init_independent_of)


# ----- (a) rules -----------------------------------------------------------------------------------------------

class _Ctx:
    channel = "shared"

    def __init__(self, assumptions):
        self.assumptions = assumptions

    def factor(self, op):
        return Mono()

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass


def _mix_graph(shared: bool):
    """A mix over a growing n whose weights are a coordinatewise function of the values (a slice: sharing their
    random source coordinate by coordinate) or of another random projection of the input."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n", width=1), g.dim("m")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    v = g.linear(x, (n, m), "W_v")
    w = g.act(g.slice(v, (n,), "v0") if shared else g.linear(x, (n,), "W_w"), "relu", name="w")
    g.loss(g.linear(g.mix(w, v, n, "mix"), vocab, "head"))
    return g


def test_mix_forward_reads_provenance():
    """Weights from another random projection: E[w_i x_i] = 0 (odd under the values' weight), orthogonal terms (CLT);
    weights a coordinatewise function of the values: a coherent sum (LLN), as a contraction of operands sharing a
    source. (A fresh random projection of the values would not do: its Gaussian part is independent of the values'
    own coordinates, `provenance.source`.)"""
    from tensor_engine.provenance import init_coherence
    assert [c.coherent for c in init_coherence(_mix_graph(False)) if c.kind == "mix"] == [()]
    assert [c.coherent == c.over for c in init_coherence(_mix_graph(True)) if c.kind == "mix"] == [True]
    for shared in (False, True):
        assert derive(_mix_graph(shared)).issues == []


def test_mix_rules_compute_from_the_claims():
    g = Graph()
    n, m = g.dim("n", width=1), g.dim("m", width=1)
    y = g.mix(g.input("w", (n,), encoding="dense"), g.input("x", (n, m), encoding="dense"), n, "y")
    op = y.producer
    ws, xs, gs = Mono.of(width=-1), Mono(), Mono.of(width=-1)
    assert of(op).forward(op, [ws, xs], None, _Ctx(Assumptions(init_coherent=()))) == [Mono.of(width="1/2") + ws]
    every = Assumptions(init_coherent=((op.output, tuple(d.name for d in op.attrs["over"])),))
    assert of(op).forward(op, [ws, xs], None, _Ctx(every)) == [Mono.of(width=1) + ws]
    # change: aligned over n (activation_alignment)
    assert of(op).delta(op, [ws, xs], [ws, None], None, _Ctx(Assumptions())) == [Mono.of(width=1) + ws]
    # backward: the values get s w g; the weights a sum over m (aligned in training, CLT at init)
    gw, gx = of(op).backward(op, [ws, xs], gs, None, Mono(), Assumptions())
    assert gx == gs + ws and gw == gs + Mono.of(width=1)
    gw0, _ = of(op).backward(op, [ws, xs], gs, None, Mono(), Assumptions(gradient_scale="init"))
    assert gw0 == gs + Mono.of(width="1/2")


def test_mix_weights_shape_errors():
    g = Graph()
    n, m = g.dim("n"), g.dim("m", width=1)
    x = g.input("x", (n, m), encoding="dense")
    with pytest.raises(ValueError, match="summed dims"):
        g.mix(g.input("w", (m,), encoding="dense"), x, m, "bad")


def test_sinkhorn_requires_bounded_logits():
    """Like softmax, the projection needs O(1) logits: a logit growing with width is refused."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    logits = g.linear(x, (n, n), "W", scale=Mono.of(width="1/2"))        # an O(sqrt(width)) logit, fixed
    b = g.sinkhorn(logits, n, n, "B", eps=0)
    g.loss(g.linear(g.mix(b, g.linear(x, (n, n, d), "V"), (n, n), "y"), vocab, "head"))
    d_ = derive(g)
    assert d_.params["W"].sigma.get("width") <= -1                         # the engine shrinks W to keep logits O(1)


@pytest.mark.parametrize("eps", [0., np.float32(0)])
def test_exact_columns_annihilate_the_ordinary_mixing_gradient(eps):
    """Mixing x with itself gives x times a unit column sum, independent of W."""
    g = Graph()
    v, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=3)
    x = g.linear(g.input("tokens", v), d, "embed")
    same = g.expand(x, (n, d), "copies", new=(0,))
    b = g.sinkhorn(g.linear(x, (n, n), "W"), n, n, "B", iters=2, eps=eps)
    g.loss(g.linear(g.mix(b, same, n, "mixed"), v, "head"))
    r = derive_for(g, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert r.grad.get("W") is None
    assert any("parameter W's gradient is identically zero at the copies' symmetric point" in str(i) for i in r.issues)
    assert of(b.producer).fixed_sums(b.producer) == copies.exact_axes(g)["mixed"] == {0}


@pytest.mark.parametrize("eps", [float("nan"), float("inf"), None, "bad", -0.5])
def test_standalone_projection_refuses_an_invalid_live_epsilon(eps):
    g = Graph()
    n = g.dim("n", base_size=2)
    x = g.input("x", n, encoding="dense")
    v = g.sinkhorn(g.linear(x, (n, n), "W"), n, n, "V", iters=2, eps=0.)
    g.loss(g.linear(v, n, "head"))
    v.producer.attrs["eps"] = eps
    with pytest.raises(DerivationError, match="V.*eps"):
        derive_for(g, ADAM)


def test_bound_schedule_is_required_even_for_the_forward_rule():
    from tensor_engine.defn import memo

    g = Graph()
    n = g.dim("n", base_size=2)
    op = g.sinkhorn(g.input("x", (n, n), encoding="dense"), n, n, "V", iters=2, eps=0.).producer
    ctx = _Ctx(Assumptions())
    with memo.scope():
        assert rules.forward(op, [ONE], None, ctx) == [ONE]
        op.attrs["eps"] = np.ma.masked
        with pytest.raises(DerivationError, match="V.*eps"):
            rules.forward(op, [ONE], None, ctx)
        op.attrs["eps"] = 0.
        del op.attrs["iters"]
        with pytest.raises(DerivationError, match="V.*(schedule|iter)"):
            rules.forward(op, [ONE], None, ctx)


def test_regularizer_preserves_the_represented_value_across_spellings():
    from types import SimpleNamespace
    from tensor_engine.defn import alternating, memo

    g = Graph()
    n = g.dim("n", base_size=2)
    op = g.sinkhorn(g.input("x", (n, n), encoding="dense"), n, n, "B", iters=2, eps=0.).producer
    ctx = SimpleNamespace(numeric=lambda op, key: op.attrs[key])
    logits = torch.tensor([[0.5, 0.1], [-1., 0.4]], dtype=torch.float64)
    with memo.scope():
        zero = np.array(0.)
        nested = np.empty((), dtype=object)
        nested[()] = zero
        op.attrs["eps"] = nested
        assert of(op).fixed_sums(op) == {0}
        for change in (1., np.nan):
            zero[()] = change
            assert op.attrs["eps"] == 0. and of(op).fixed_sums(op) == {0}
            assert torch.equal(of(op).run(op, [logits], None, ctx), sinkhorn(logits, 2, 0.))
        for eps, exact in [(np.int32(0), 0), (np.array(0.5), Fraction(1, 2)), (Fraction(1, 3), Fraction(1, 3))]:
            op.attrs["eps"] = eps
            p = alternating.read(of(op), op)
            assert p.eps == exact and p.fixed == (exact == 0)
            assert torch.equal(of(op).run(op, [logits], None, ctx), sinkhorn(logits, 2, float(exact)))


@pytest.mark.parametrize("eps", [Fraction(1, 2**1100), 2**1100], ids=["underflow", "overflow"])
def test_unrepresentable_schedule_refuses_before_checking_or_executing(eps):
    from types import SimpleNamespace

    g = Graph()
    n = g.dim("n", base_size=2)
    op = g.sinkhorn(g.input("x", (n, n), encoding="dense"), n, n, "B", iters=2).producer
    op.attrs["eps"] = eps
    with pytest.raises(DerivationError, match="B.*eps"):
        of(op).fixed_sums(op)
    with pytest.raises(DerivationError, match="B.*eps"):
        of(op).run(op, [torch.zeros(2, 2)], None, SimpleNamespace(numeric=lambda op, k: op.attrs[k]))


@pytest.mark.parametrize("transfer", ["underflow", "live"])
def test_a_depth_transfer_cannot_change_the_fixed_sum_law(transfer):
    from types import SimpleNamespace
    from tensor_engine.defn import alternating

    tiny = transfer == "underflow"
    g = conformance_graph(streams=4, eps=np.array(math.ulp(0.)) if tiny else 0.25)
    op = g.tensors["B"].producer
    if not tiny:
        op.attrs["eps"] = np.float32(0.25)
    assert not alternating.read(of(op), op).fixed
    scale = of(op).numeric_scales(op, g)["eps"]
    assert scale[0] == -L
    model = SimpleNamespace(numeric_scales={("B", "eps"): scale}, shape=Shape({}, {"depth": 2}, {}))
    if tiny:
        with pytest.raises(DerivationError, match=r"B\.eps"):
            GraphModel.numeric_constant(model, op, "eps")
    else:
        assert GraphModel.numeric_constant(model, op, "eps") == 0.125


@pytest.mark.parametrize("kind", ["layer", "rms"])
def test_a_standalone_floor_must_survive_conversion_to_the_kernel_argument(kind):
    from tensor_engine.onset import zero_at_init

    g = Graph()
    d = g.dim("d", base_size=1)
    x = g.input("x", d, encoding="dense")
    op = g.norm(x, "normalized", gain=False, kind=kind, eps=Fraction(1, 3)).producer
    row = torch.ones(1, 1, 1, dtype=torch.float64) if kind == "layer" else torch.zeros(1, 1, 1, dtype=torch.float64)
    assert torch.equal(of(op).run(op, [row], None, None), torch.zeros_like(row))
    op.attrs["eps"] = Fraction(1, 2**1100)
    with pytest.raises(DerivationError, match="bad.*eps"):
        g.norm(x, "bad", gain=False, kind=kind, eps=op.attrs["eps"])
    with pytest.raises(DerivationError, match="normalized.*eps"):
        if kind == "layer":
            zero_at_init(g)
        else:
            of(op).divisor_nonzero(op, [True])
    with pytest.raises(DerivationError, match="normalized.*eps"):
        of(op).run(op, [row], None, None)


def test_fixed_width_fraction_components_are_normalized_at_each_literal_boundary():
    from tensor_engine.defn import alternating, laws

    g = Graph()
    n = g.dim("n", base_size=2)
    x = g.input("x", (n, n), encoding="dense")
    third = Fraction(np.int64(1), np.int64(3))
    table = g.offset(x, "shift", table="T", table_value=[[third]]).producer
    proj = g.sinkhorn(x, n, n, "B", eps=third).producer
    norm = g.norm(x, "rms", gain=False, eps=third).producer
    for value in (table.attrs["table_value"][0][0], alternating.read(of(proj), proj).eps,
                  laws.radial(of(norm).defn(norm).out).floor.value):
        assert value == Fraction(1, 3) and type(value.numerator) is type(value.denominator) is int


def test_a_live_extended_floor_binds_exactly():
    g = Graph()
    n = g.dim("n", base_size=2)
    op = g.norm(g.input("x", n, encoding="dense"), "rms", gain=False).producer
    op.attrs["eps"] = np.longdouble("0.25")
    assert rules.forward(op, [ONE], None, _Ctx(Assumptions())) == [ONE]


def test_held_floor_and_radial_share_use_the_executable_value():
    from tensor_engine.primitives.norm import _eps, _normalise, _share

    g = Graph()
    n = g.dim("n", base_size=2)
    op = g.norm(g.input("x", n, encoding="dense"), "rms", gain=False, eps=np.longdouble("0.25")).producer
    row = torch.ones(1, 1, 2, dtype=torch.float64)
    eps = _eps(op)
    assert torch.equal(_normalise(op, row, None, None, eps), torch.rsqrt(row + 0.25))
    assert torch.equal(_share(op, eps)(row), torch.full((1, 1, 1), 0.2, dtype=row.dtype))


@pytest.mark.parametrize("kind,ratio", [("rms", 4.), ("l2", 32.)])
def test_extended_floors_reach_the_constant_reader_and_diagnostics(kind, ratio):
    from tensor_engine.validate import _smallest_ratio
    from tests.test_divisor_zeros import _step

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    op = g.norm(x, "norm", gain=False, kind=kind, clamp=kind == "l2", eps=np.longdouble("0.25")).producer
    row = torch.ones(1, 1, 2, dtype=torch.float64)
    step = _step(op, [row], tuple(row.shape))
    known = of(op).constants(op, step).value
    assert torch.equal(known, of(op).run(op, [row], None, step.ctx))
    assert _smallest_ratio(op, [([row], None, step.ctx)]) == (ratio, 1, 0)


def test_clamp_evidence_and_adjoint_use_the_executed_threshold():
    from types import SimpleNamespace
    from tensor_engine.defn import diff, run, term
    from tensor_engine.validate import _evidence, _smallest_ratio

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    op = g.norm(x, "norm", gain=False, kind="l2", clamp=True, eps=Fraction(1, 10)).producer
    rows = torch.tensor([[[.05, 0.], [.1, 0.], [.2, 0.]]], dtype=torch.float64, requires_grad=True)
    ctx = SimpleNamespace(dtype=rows.dtype)
    actual, = torch.autograd.grad(of(op).run(op, [rows], None, ctx).sum(), rows)
    adjoint = diff.adjoint(of(op).defn(op))[0]
    predicted = run.interpret(term.Defn(adjoint), op, [rows], None, ctx, seed=torch.ones_like(rows))
    assert torch.equal(actual, predicted)
    tie = rows[:, 1:2].detach()
    assert _smallest_ratio(op, [([tie], None, ctx)]) == (1., 1, 0)
    evidence = _evidence(g, {"x": [tie]})
    assert "norm" not in evidence.above_eps(g) and "norm" not in evidence.on_branch(g)


def test_duplicate_affine_operand_refuses_at_the_owner():
    from tensor_engine.defn import fold

    g = conformance_graph(near_identity=True, streams=4)
    g.tensors["S_res"].producer.inputs *= 2
    with pytest.raises(DerivationError, match="S_res.*one input"):
        fold.kept_count(g.tensors["res"].producer, "n")


def test_hyper_residual_needs_a_substochastic_product_bound():
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "s", depth=L)
    c = g.act(g.linear(X, (n,), "Wc"), "sigmoid", name="c")
    m = g.act(g.linear(X, (n, n), "Wm"), "sigmoid", name="m")            # not doubly stochastic
    branch = g.mix(c, X, n, "read")
    with pytest.raises(DerivationError, match=r"hyper_residual res: mixing m lacks a product bound across depth.*"
                                              r"g\.sinkhorn\(logits, n, n, name\) or "
                                              r"torch_ops\.sinkhorn\(logits, eps=self\.eps\) "
                                              r"with a writable float self\.eps"):
        g.hyper_residual(X, m, c, branch, "res")
    bounded = g.sinkhorn(m, n, n, "bounded")
    assert g.hyper_residual(X, bounded, c, branch, "res").producer.inputs[1] is bounded
    with pytest.raises(DerivationError, match="lacks a product bound"):    # a scalar offset adds c J, not I
        g.hyper_residual(X, g.offset(m, "shifted", value=1.0), c, branch, "res2")


@pytest.mark.parametrize("table,why", [
    (None, "records no fixed values"), (1.0, "is not the identity"), ([[1., 1.], [1., 1.]], "is not the identity"),
    ([[2., 0.], [0., 2.]], "is not the identity"), ([[[1., 0.], [0., 1.]]], None)])
def test_a_near_identity_mixing_needs_a_recorded_identity_table(table, why):
    """Only a table recorded as exactly eye(n) (up to the executed layout's leading broadcast axes) is a near-identity
    skip: J, 2I, a one-element buffer or a table without values compound to n^L or 2^L and are refused."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=2)
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "s", depth=L)
    c = g.act(g.linear(X, (n,), "Wc"), "sigmoid", name="c")
    mixing = g.offset(g.linear(X, (n, n), "Wm"), "M", table="T", table_value=table)
    call = lambda: g.hyper_residual(X, mixing, c, g.mix(c, X, n, "read"), "res")
    if why is None:
        op = call().producer
        assert op.attrs["near_identity"] and op.attrs["defect"] == ONE
    else:
        with pytest.raises(DerivationError, match=f"adds fixed table 'T', which {why}"):
            call()


def test_an_offset_adds_a_scalar_or_a_table_not_both():
    """The executor adds a recorded scalar in place of the table (c J, not I): a table check on such an offset would
    pass an eye(n) the run never adds."""
    g = Graph()
    n = g.dim("n", base_size=2)
    with pytest.raises(ValueError, match="M: an offset adds a scalar or a table, not both"):
        g.offset(g.input("x", (n, n), encoding="dense"), "M", value=2.0, table="eye", table_value=[[1., 0.], [0., 1.]])


def _perturbation_graph(source, table):
    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("n", base_size=2)
    x, c = g.input("x", d, encoding="dense"), g.input("c", n, encoding="dense")
    a = g.stream(g.linear(x, (n, n), "W"), "Dstart", depth=ONE)
    g.residual(a, g.linear(a, (n, n), "W2"), "Dfinal", scale=ONE)
    m = g.offset(g.tensors[source], "M", table="eye", table_value=table)
    s = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "stream", depth=L)
    h = g.hyper_residual(s, m, c, x, "res", scale=-L)
    g.loss(g.linear(h, d, "head"))
    return g


@pytest.mark.parametrize("table", [[[1., np.ma.masked], [0., 1.]],
                                  np.ma.array(np.eye(2), mask=[[True, False], [False, False]])])
def test_a_missing_entry_cannot_supply_a_checked_identity(table):
    with pytest.raises(DerivationError, match="M.*table"):
        derive_for(_perturbation_graph("Dfinal", table), ADAM)


@pytest.mark.parametrize("source, nested", [("Dstart", False), ("Dfinal", False), ("Dfinal", True)])
def test_skip_checks_the_executed_perturbation(source, nested):
    """A read outside the earlier block sees its final update, even if written as its start."""
    from tensor_engine.defn import fold

    table = [list(row) for row in np.eye(2)] if nested else np.eye(2).tolist()
    g = _perturbation_graph(source, table)
    result = derive_for(g, ADAM)
    assert not result.issues and result.forward["Dfinal"] == -L
    op = result.graph.tensors["res"].producer
    assert fold.transport(op).product.learned is result.graph.tensors["Dfinal"]
    result.forward["Dfinal"] = ONE
    _, refusal = of(op).post_solve_premises(op, result, {})
    assert "learned part Dfinal" in str(refusal)
    if source == "Dstart":
        result.graph.tensors["M"].producer.inputs = (result.graph.tensors["Dstart"],)
        with pytest.raises(DerivationError, match="product bound"):
            fold.transport(op)


def test_skip_table_preserves_extended_precision_and_rejects_time_intervals():
    from tensor_engine.defn import fold

    g = Graph()
    n = g.dim("n", base_size=2)
    d = g.input("D", (n, n), encoding="dense")

    def product(name, table):
        matrix = g.offset(d, name, table="I", table_value=table)
        return fold.product(matrix, n, L, d)

    eye = np.eye(2, dtype=np.longdouble)
    assert product("extended", [list(row) for row in eye]).learned is d
    assert product("object", np.array([list(row) for row in np.eye(2)], dtype=object)).learned is d
    eye[0, 0] = np.nextafter(eye[0, 0], np.longdouble(2))
    assert isinstance(product("perturbed", eye), str)
    ticks = np.eye(2).astype("timedelta64[ns]")
    with pytest.raises(DerivationError, match="ticks.*table"):
        product("ticks", [list(row) for row in ticks])
    assert product("rational", [[Fraction(1), 0], [0, Fraction(1)]]).learned is d
    assert isinstance(product("near", [[1 + Fraction(1, 2**80), 0], [0, 1]]), str)


def test_long_affine_prefix_keeps_the_row_hypothesis_without_recursion():
    from tensor_engine.assumptions import MIXER_ROW_BOUND

    g = Graph()
    n = g.dim("n", base_size=2)
    x = g.input("x", n, encoding="dense")
    s = g.stream(g.expand(x, (n, n), "copies", new=(0,)), "s", depth=L)
    d = g.linear(g.norm(s, "rms", gain=False), (n, n), "W")
    for i in range(510):
        d = g.scale(d, ONE, f"d{i}")
    m = g.offset(d, "M", table="I", table_value=identity(n))
    op = g.hyper_residual(s, m, x, x, "res", scale=-L).producer
    assert MIXER_ROW_BOUND in of(op).stated(op)


def test_fold_reports_the_drift_hypothesis_even_if_the_primitive_omits_it(monkeypatch):
    g = conformance_graph(near_identity=True, streams=4)
    primitive = of(g.tensors["res"].producer)
    own = primitive.own_stated

    def omit(op, assumptions=None):
        return tuple(s for s in own(op, assumptions) if s != FORCING_ALONG_THE_MEAN)

    monkeypatch.setitem(vars(primitive), "own_stated", omit)
    d = derive_for(g, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    assert not d.issues and d.grad["W_head_pre"] == Mono.of(depth="-1/2", width="-3/2")
    assert FORCING_ALONG_THE_MEAN in d.stated
    assert FORCING_ALONG_THE_MEAN in d.param_stated["W_head_pre"]


@pytest.mark.parametrize("learned, frozen", [("sigmoid", False), ("sinkhorn", False), ("sigmoid", True)])
def test_a_near_identity_mixing_refuses_a_learned_part_order_one_at_init(learned, frozen):
    """I + D with D Theta(1) at init (a sigmoid gate, a Sinkhorn projection) compounds over the L blocks: the skip's
    init check (D's solved init scale times the depth O(1)) fails, so the coefficients reading it are withheld, a
    frozen map's init among them; the affine D of `conformance_graph(near_identity=True)` derives
    (`test_a_near_identity_mixing_derives_its_depth_budget`, no issue)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=2)
    X = g.stream(g.input("streams", (n, d), encoding="dense"), "s", depth=L)
    xh = g.norm(X, "xh", gain=False)
    logits = g.linear(xh, (n, n), "Wm")
    part = g.act(logits, "sigmoid", name="D") if learned == "sigmoid" else g.sinkhorn(logits, n, n, "D", eps=0)
    c = g.act(g.linear(xh, (n,), "Wc"), "sigmoid", name="c")
    X = g.hyper_residual(X, g.offset(part, "M", table="eye", table_value=[[1., 0.], [0., 1.]]), c,
                         g.linear(g.mix(c, X, n, "read"), d, "Wb"), "res")
    g.loss(g.linear(g.mix(c, X, n, "out"), vocab, "head"))
    if frozen:
        g.freeze("Wm")
    (refused,) = [issue for issue in derive_for(g, ADAM).issues
                  if "refuted premise: near-identity mixing" in str(issue)]
    assert "the learned part D of its near-identity mixing is" in str(refused) and "not O(1)" in str(refused)
    assert "Wm" in refused.params


@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_a_near_identity_mixing_derives_its_depth_budget(optimizer):
    """Identity plus RMS-normalised affine logits (hyper-connections): the budget row sums the mixing's per-block
    change over depth to O(1) (HyperDepth.Dynamic.hyper_stack_dynamic_lr, r <= -1 - a - s), its own step and its
    init's response to stream changes; the identity table and the affine producer's row bound are premised
    (projected_cost), the Sinkhorn's consensus is not. Without the row W_res's init is L^-1/2 (the mixing's other
    terms bind its step alone) and the init check refutes the skip. The head read's coefficients, whose gradient reads
    the streams' disagreement projected off their mean, name that projection's premise on every coefficient."""
    d = derive_for(conformance_graph(near_identity=True, streams=4), optimizer)
    assert not d.issues
    for name in ("W_res", "S_res"):
        assert d.params[name].mu.get("depth") == -1
    assert d.params["W_res"].sigma.get("depth") == -1
    stated = {s.name for s in d.stated}
    assert {"near-identity mixing", "mixer row bound"} <= stated
    assert not stated & {"mixer stream sensitivity", "stream consensus"}
    rules = parameterize(d, optimizer)
    for name in ("W_head_pre", "S_head_pre"):
        assert FORCING_ALONG_THE_MEAN in d.param_stated[name] and FORCING_ALONG_THE_MEAN in rules[name].assumes
        assert all(v.level is Level.STATED and FORCING_ALONG_THE_MEAN.name in v.stated
                   for v in rules[name].verification.values())


def test_a_near_identity_copy_deviation_adds_coherently_unless_each_block_s_is_odd_in_its_draws():
    """Each block adds (c_k - mean c) b: with c computed once before the stream and b a ReLU (mean positive) that is the
    same sign in every block, so the blocks' add as L, not sqrt(L) (claims.HYPER_DEVIATION_SUM's orthogonality; the
    conformance graph's: `test_copies.test_a_block_s_added_deviation_sums_over_the_blocks_so_far`)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4)
    e = g.linear(g.input("tokens", vocab), d, "embed")
    c = g.act(g.linear(e, (n,), "Wc"), "sigmoid", name="c")
    X = g.stream(g.expand(e, (n, d), "copies", new=(0,)), "s", depth=L)
    D = g.scale(g.linear(g.norm(X, "xh", gain=False), (n, n), "Wm"), Mono.of(depth=-1), "D")
    branch = g.act(g.linear(g.norm(g.mix(c, X, n, "read"), "h"), d, "W_up"), "relu", name="b")
    X = g.hyper_residual(X, g.offset(D, "M", table="eye", table_value=identity(n)), c, branch, "res")
    g.loss(g.linear(g.mix(c, X, n, "out"), vocab, "head"), CROSS_ENTROPY)
    op = next(o for o in g.ops if o.kind == "hyper_residual")
    assert copies.kept_over_depth(g, op, "n", [ONE], [], Assumptions())[0] == [L]


def test_the_head_read_sees_the_copies_rescaling_through_the_mean_s_drift(monkeypatch):
    """A norm after the collapse sees the copies' rescaling s_k m only through the stream mean's drift over the later
    blocks: at init (the writes summed over depth, small next to the stream) its weights' gradient is below the whole
    deviation's reading; in training the stream's change is the stream's scale, so it is the whole one."""
    def grads(gradient_scale):
        d = derive_for(conformance_graph(near_identity=True, streams=4), SGD,
                       Assumptions(gradient_scale=gradient_scale))
        return [d.grad[name] for name in ("W_head_pre", "S_head_pre")], d

    (init, _), (trained, d) = grads(GradientScale.INIT), grads(GradientScale.TRAINING)
    assert d.delta["res"] == d.forward["res"]
    monkeypatch.setattr(copies, "mean_drift", lambda *args: (ONE, ONE))
    (whole_init, _), (whole_trained, _) = grads(GradientScale.INIT), grads(GradientScale.TRAINING)
    assert all(a.le(b) and a != b for a, b in zip(init, whole_init)) and trained == whole_trained


def test_a_mixing_reading_a_rescaled_stream_is_typed_an_upper_bound():
    """A Sinkhorn update after a near-identity one on the same stream reads copies that deviate along their mean, which
    the head's norm projects out: like the near-identity mixing's, its gradient keeps no independence discount, an
    upper bound along width, not a two-sided prediction."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n", base_size=4)
    X = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "s", depth=L)
    xh = g.norm(X, "xh", gain=False)

    def gate(dims, name):
        return g.bias(g.linear(xh, dims, "W_" + name), "S_" + name, zero_init=True)

    h = g.norm(g.mix(g.act(gate((n,), "pre"), "sigmoid", name="A"), X, n, "read"), "ln")
    for k, mixing in enumerate((g.offset(gate((n, n), "res"), "B", table="identity", table_value=identity(n)),
                                g.sinkhorn(gate((n, n), "res2"), n, n, "B2", eps=0.0))):
        branch = g.linear(g.act(g.linear(h, d, f"W_up{k}"), "relu", name=f"act{k}"), d, f"W_down{k}")
        X = g.hyper_residual(X, mixing, g.act(gate((n,), f"post{k}"), "sigmoid", name=f"C{k}"), branch, f"res{k}")
    pre = g.act(g.linear(g.norm(X, "xf", gain=False), (n,), "W_head_pre"), "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f"), vocab, "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, Assumptions(gradient_scale=GradientScale.INIT))
    types = bound_types.quantity_types(d, ("grad",))
    assert all(t.upper("width") for name in ("B", "B2") for t in types[("grad", name)])


def test_mixer_row_bound_follows_the_projection_not_its_kind(monkeypatch):
    """Aliasing the same map preserves the row premise. Interposing tanh requires general sensitivity."""
    from tensor_engine.defn import fold, memo
    from tensor_engine.primitives import PRIMITIVES

    g = conformance_graph(near_identity=True, streams=4, logit_scale=0.1)
    op = g.tensors["res"].producer
    w = g.tensors["W_res"]
    nonlinear = g.act(w, "tanh", name="nonlinear")
    monkeypatch.setitem(PRIMITIVES, "alias", of(w.producer))
    premises = ["near-identity mixing", "orthogonal block deviations", "forcing along the mean"]

    def reported():
        assert fold.kept_count(op, "n") == L
        return [s.name for s in of(op).stated(op) if s not in of(op).assumes]

    with memo.scope():
        assert reported() == premises + ["mixer row bound"]
        w.producer.kind = "alias"
        assert reported() == premises + ["mixer row bound"]
        rms = g.tensors["xh"].producer
        eps = rms.attrs["eps"]
        rms.attrs["eps"] = lambda ctx: eps
        assert reported() == premises + ["mixer stream sensitivity"]
        rms.attrs["eps"] = eps
        w.producer.inputs = (g.tensors["stream"],)
        assert reported() == premises + ["mixer stream sensitivity"]
        w.producer.inputs = (g.tensors["xh"],)
        assert reported() == premises + ["mixer row bound"]
        g.tensors["S_res"].producer.inputs = (nonlinear,)
        assert reported() == premises + ["mixer stream sensitivity"]


def _assert_sinkhorn_reads_unknown(d, reported=()):
    """No issue but on the ``reported`` parameters, and every Sinkhorn read is neither vanishing nor attained
    nondegenerate (`Derivation.regimes`): its backward is an upper bound only (`SINKHORN_STEP_DERIVATIVE.unattained`),
    so no scale of the logits is attained and the read is never enforced."""
    assert sorted(p for issue in d.issues for p in issue.params) == sorted(reported)
    reads = [read for read in d.reads if read.kind == "sinkhorn"]
    assert reads and {d.regimes()[read] for read in reads} == {"unknown"}
    assert not any(read.enforced for read in reads)


def test_hyper_residual_derived_multiplier_and_depth_rules():
    for opt in (ADAM, MUON):
        d = conformance_derivation(opt)
        _assert_sinkhorn_reads_unknown(d)
        assert d.factors["res"] == Mono.of(depth=-1)
        assert d.params["W_res"].sigma == Mono.of(width=-1)
        assert d.params["W_res"].mu == Mono.of(width=-1)
        assert d.params["W_down"].sigma == Mono.of(width="-1/2")
        assert d.params["W_post"].mu == Mono.of(width=-1)
    d = conformance_derivation(ADAM, init_independent_of=("depth",))
    _assert_sinkhorn_reads_unknown(d)
    assert d.params["W_res"].sigma == Mono.of(width=-1)


def test_tied_hyper_residual_sums_its_writes_coherently():
    """Tied blocks write one vector: the writes' init depth sum (`depth_share`) is the coherent bound
    (claims.HYPER_DEPTH_SUM_COHERENT), the orthogonal one (claims.HYPER_DEPTH_BOUND) untied."""
    for tied, claim in ((False, HYPER_DEPTH_BOUND), (True, HYPER_DEPTH_SUM_COHERENT)):
        derivation = conformance_derivation(ADAM, tied=tied)
        op = derivation.graph.tensors["res"].producer
        forward = derivation.forward
        stream, _, write, branch = (forward[t.name] for t in op.inputs)
        (gap,) = claim.exponent(factor=derivation.factors["res"], depth=op.attrs["depth"], write=write, branch=branch,
                                stream=stream)
        share = of(op).depth_share(op, derivation)
        assert share.init == gap + stream
        assert claim.name.upper() in share.init_reading


def test_hyper_residual_structural_tie_selects_the_stated_prop_policy():
    """The graph-derived selector makes the stated PROP policy aligned for tied blocks and independent otherwise."""
    untied, tied = conformance_derivation(ADAM), conformance_derivation(ADAM, tied=True)
    assert untied.assumptions.depth_tied == ()
    assert tied.assumptions.depth_tied == ("res",)

    cases = (
        (untied, rules.Coherence.INDEPENDENT, Mono.of(depth="-1/2")),
        (tied, rules.Coherence.ALIGNED, Mono()),
    )
    for derivation, coherence, expected in cases:
        op = next(op for op in derivation.graph.ops if op.kind == "hyper_residual")
        assert rules.depth_coherence(rules.Channel.PROP, op, derivation.assumptions) == coherence
        ctx = _Ctx(derivation.assumptions)
        ctx.channel = rules.Channel.PROP
        assert of(op).delta(
            op, [Mono()] * 4, [None, None, None, Mono.of(depth=-1)], None, ctx
        ) == [expected]

    # A solver-visible consequence of the selected independent/aligned depth reading (the read gate's gradient is
    # first order in the streams' deviation from copies, `copies`).
    assert untied.params["W_pre"].grad == Mono.of(depth=-2)
    assert tied.params["W_pre"].grad == Mono.of(depth=-1)


def test_tied_stable_stack_keeps_its_rules():
    """A tied stack the coherent depth bound (claims.HYPER_DEPTH_SUM_COHERENT) accepts derives the rules the orthogonal
    bound gave (the stream-change constraints already forced L^-1 here)."""
    tied = conformance_derivation(ADAM, tied=True)
    assert tied.factors == {"res": Mono.of(depth=-1)}
    expected = {"W_down": ("-1/2", -1, -1), "W_up": ("-1/2", -1, -1), "W_res": (-1, -1, 0), "W_post": (-1, -1, 0)}
    for name, (sigma, mu, grad) in expected.items():
        p = tied.params[name]
        assert (p.sigma, p.mu, p.grad) == (Mono.of(width=sigma), Mono.of(width=mu), Mono.of(width=grad))
    assert tied.params["W_pre"].grad == Mono.of(depth=-1)


def test_hyper_residual_matches_a_residual_without_mixing_structure():
    d = conformance_derivation(ADAM, scale=Mono())
    _assert_sinkhorn_reads_unknown(d)
    assert (d.params["W_down"].sigma, d.params["W_down"].mu) == (
        Mono.of(depth=-1, width="-1/2"), Mono.of(depth=-1, width=-1))

def test_mixing_change_acts_on_the_deviation():
    """Streams started as copies (an expand along the stream dim) are on a copy flow (`copies`): the copies exact, the
    stream deviating through the per-stream gates; the mixing's change reads that deviation (`ctx.deviation`)."""
    from tensor_engine import copies
    g = conformance_graph()
    assert of(g.tensors["copies"].producer).copy_axes(g.tensors["copies"].producer) == (0,)
    (flow,) = copies.flows(g)
    assert flow.axis == "n" and "copies" in flow.exact and {"stream", "res"} <= flow.derived - flow.exact
    d = conformance_derivation(ADAM)
    assert d.deviation[("res", "n")] == Mono.of(depth=-1)


def test_mixing_parameters_are_ordered_after_the_write():
    from tensor_engine.solve import _objective_order
    g = conformance_graph()
    order = [str(v) for v in _objective_order(g, set())]
    assert order.index("alpha[res]") < order.index("sigma[W_res]") < order.index("mu[S_res]")
    assert order.index("mu[W_down]") < order.index("alpha[res]")
    assert order.index("mu[W_pre]") < order.index("alpha[res]")     # the read vector is upstream of the branch


# ----- (b) execution ---------------------------------------------------------------------------------------------

def test_sinkhorn_follows_deepseeks_kernel_order():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 4, 4)
    eps = 0.0
    x = logits.softmax(-1)
    x = x / x.sum(-2, keepdim=True)
    for _ in range(19):
        x = x / x.sum(-1, keepdim=True)
        x = x / x.sum(-2, keepdim=True)
    p = sinkhorn(logits, eps=eps)
    assert torch.allclose(p, x)
    assert torch.allclose(p.sum(-2), torch.ones(3, 5, 4), atol=1e-5)          # columns: exact up to eps
    assert torch.allclose(p.sum(-1), torch.ones(3, 5, 4), atol=1e-3)          # rows: approximately
    assert torch.equal(sinkhorn(logits, eps=eps), p)
    # near-converged entries within [1/(n kappa^2), kappa^2/n] (numeric; the proved bound is claims.SINKHORN_EXECUTED)
    kappa = (logits.amax((-1, -2)) - logits.amin((-1, -2))).exp()[..., None, None]
    assert (p >= 1 / (4 * kappa ** 2) - 1e-6).all() and (p <= kappa ** 2 / 4 + 1e-6).all()


@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_executed_sinkhorn_is_exactly_row_logit_gauge_invariant(eps):
    """The initial row softmax removes one additive constant per logits row, including with positive epsilon."""
    torch.manual_seed(11)
    logits = torch.randn(3, 4, 4, dtype=torch.float64)
    row_shift = torch.randn(3, 4, 1, dtype=torch.float64)
    actual = sinkhorn(logits + row_shift, iters=5, eps=eps)
    expected = sinkhorn(logits, iters=5, eps=eps)
    assert torch.allclose(actual, expected, rtol=2e-14, atol=2e-14)


def test_positive_eps_executed_sinkhorn_has_no_column_logit_gauge():
    """Finite positive-epsilon Sinkhorn does not inherit exact Sinkhorn's additive column-logit gauge."""
    logits = torch.tensor([[0.2, -0.4], [0.7, 0.1]], dtype=torch.float64)
    column_shift = torch.tensor([[0.3, -0.2]], dtype=torch.float64)
    base = sinkhorn(logits, iters=2, eps=0.02)
    shifted = sinkhorn(logits + column_shift, iters=2, eps=0.02)
    assert torch.linalg.vector_norm(shifted - base).item() > 1e-6


def test_copied_stream_mixing_gradient_is_column_constant_not_a_row_softmax_gauge():
    """Copied sources make the mixing cotangent constant over sources, not targets. Exact column normalisation
    kills it; positive epsilon retains a nonzero row-centred logit gradient."""
    torch.manual_seed(41)
    n, d = 3, 5
    stream = torch.randn(d, dtype=torch.float64).expand(n, d).clone()
    upstream = torch.randn(n, d, dtype=torch.float64)
    logits = torch.randn(n, n, dtype=torch.float64, requires_grad=True)
    mixing = sinkhorn(logits, iters=4, eps=1e-3)
    loss = (mix_streams(mixing, stream) * upstream).sum()
    mixing_grad, logit_grad = torch.autograd.grad(loss, (mixing, logits))

    assert torch.allclose(mixing_grad, mixing_grad[:1].expand_as(mixing_grad), atol=1e-14, rtol=0)
    assert not torch.allclose(mixing_grad, mixing_grad[:, :1].expand_as(mixing_grad), atol=1e-14, rtol=0)
    assert torch.allclose(logit_grad.sum(dim=-1), torch.zeros(n, dtype=torch.float64), atol=1e-14, rtol=0)
    assert logit_grad.square().sum().item() > 1e-16

    exact_logits = logits.detach().clone().requires_grad_()
    exact_loss = (mix_streams(sinkhorn(exact_logits, iters=4, eps=0), stream) * upstream).sum()
    (exact_grad,) = torch.autograd.grad(exact_loss, exact_logits)
    assert exact_grad.abs().max().item() < 1e-14


@pytest.mark.parametrize("state", ["uniform", "diagonal"])
def test_permutation_symmetric_logits_keep_a_contracting_copy_defect_only_with_positive_eps(state):
    """Copies are identical, so the loss sees the mixing only through its column sums. At permutation-symmetric logits
    exact normalisation makes the response exactly zero for every iteration count; with eps > 0 the symmetry does not
    (the column sums are s / (s + eps)), and the response is a nonzero defect contracting per iteration (eps C rho^(K-1);
    docs/research/spectral_view.md 1.5)."""
    n = 4
    z0 = torch.zeros(n, n, dtype=torch.float64) if state == "uniform" else 0.7 * torch.eye(n, dtype=torch.float64)
    h = torch.randn(n, dtype=torch.float64, generator=torch.Generator().manual_seed(5))

    def response(iters, eps):
        z = z0.clone().requires_grad_()
        (sinkhorn(z, iters, eps).sum(-2) * h).sum().backward()
        return z.grad.abs().max().item()

    assert [response(k, 0.0) for k in (1, 2, 3, 4, 5)] == [0.0] * 5
    defect = [response(k, 1e-2) for k in (1, 2, 3, 4, 5)]
    assert all(value > 0 for value in defect)
    assert all(later < 0.1 * earlier for earlier, later in zip(defect, defect[1:]))


def _logit_gradient(z, iters, eps, cotangent):
    z = z.clone().requires_grad_()
    (grad,) = torch.autograd.grad((sinkhorn(z, iters, eps) * cotangent).sum(), z)
    return grad


@pytest.mark.parametrize("iters", [1, 2, 5, 20])
@pytest.mark.parametrize("scale", [0.1, 2.0])
def test_exact_sinkhorn_backward_is_the_identity_on_the_weighted_gauge_complement(iters, scale):
    """At eps = 0 every normalisation adds a gauge term to d log S, so J^T M = S * M for every M whose S-weighted rows
    and columns sum to zero, at every iteration count (`SINKHORN_STEP_DERIVATIVE.unattained`: two-sided there)."""
    gen = torch.Generator().manual_seed(int(10 * scale) + iters)
    z = scale * torch.randn(4, 4, dtype=torch.float64, generator=gen)
    u = torch.randn(4, 4, dtype=torch.float64, generator=gen)
    u = u - u.mean(0, keepdim=True) - u.mean(1, keepdim=True) + u.mean()
    assert torch.allclose(_logit_gradient(z, iters, 0.0, u / sinkhorn(z, iters, 0.0)), u, atol=1e-12, rtol=0)


def test_sinkhorn_column_defect_passes_each_balanced_mode_at_eps_times_its_rate():
    """At a doubly stochastic input P = J/3 + s u v^T the column sums' logit gradient along a right singular mode is
    eps (s^2 + eps)^(K-1) up to K-fixed constants, for eps across the crossover eps ~ s^2 = 9e-4; along the zero mode
    it is eps^K (the mode law; `SINKHORN_STEP_DERIVATIVE.unattained`). The bound 4 on the ratio's spread
    over eps: the executed op gives 2.03, 2.50, 3.24 at K = 2, 3, 4 (deterministic), while the eps-only and eps^K
    readings spread by at least 54 and 180, which the test also requires."""
    n, s = 3, 0.03
    u = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64) / 2 ** 0.5
    v = torch.tensor([1.0, 1.0, -2.0], dtype=torch.float64) / 6 ** 0.5
    w = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64) / 2 ** 0.5         # orthogonal to v and to 1
    z = torch.log(torch.full((n, n), 1 / n, dtype=torch.float64) + s * torch.outer(u, v))

    def spread(values):
        return max(values) / min(values)

    for iters in (2, 3, 4):
        def norm(mode, eps):
            return _logit_gradient(z, iters, eps, mode.expand(n, n)).norm().item()
        epsilons = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
        sizes = [norm(v, eps) for eps in epsilons]
        assert spread([g / (eps * (s * s + eps) ** (iters - 1)) for g, eps in zip(sizes, epsilons)]) < 4
        assert min(spread([g / eps for g, eps in zip(sizes, epsilons)]),
                   spread([g / eps ** iters for g, eps in zip(sizes, epsilons)])) > 50
        slope = math.log(norm(w, 1e-3) / norm(w, 1e-4)) / math.log(10)
        assert slope == pytest.approx(iters, abs=0.05)


def test_sinkhorn_states_the_copy_defect_by_the_iteration_declaration(monkeypatch):
    g = Graph()
    n = g.dim("n")
    logits = g.input("logits", (n, n), encoding="dense")
    exact = g.sinkhorn(logits, n, n, "exact", eps=0).producer
    regularised = g.sinkhorn(logits, n, n, "regularised", eps=1e-6, iters=7).producer
    primitive = Sinkhorn()
    names = lambda op, a=None: {s.name: s.statement for s in primitive.stated(op, a)}      # noqa: E731
    assert not {name for name in names(exact) if "iteration" in name}
    decay = Assumptions(sinkhorn_defect_decay=Mono.of(width="1/2"))
    # the proved column-sum sensitivity (SINKHORN_COLUMN_SENSITIVITY) makes a fixed count a consequence
    assert not {name for name in names(regularised) if "iteration" in name}
    declared = names(regularised, decay)
    assert "width: 1/2" in declared["declared Sinkhorn iteration growth"]
    assert "SINKHORN_COLUMN_SENSITIVITY" in declared["declared Sinkhorn iteration growth"]
    # the rule reads the claim: without its column-sum sensitivity there is no derivation
    patch_claim(monkeypatch, claims, "SINKHORN_COLUMN_SENSITIVITY", without_facts(
        claims.SINKHORN_COLUMN_SENSITIVITY, "column_sum_sensitivity"))
    for assumptions in (None, decay):
        with pytest.raises(DerivationError, match="column-sum sensitivity"):
            names(regularised, assumptions)


def test_sinkhorn_defect_bound_reads_the_matrix_size_from_structure():
    """The eps-tightened defect bound (claims.SINKHORN_EXECUTED) needs the size factors constant: a fixed-size matrix
    gets it, a width-growing one the whole-change bound, said in its mixing statement. Neither states an assumption
    about the size; the growing one, whose copy defect the whole gradient bounds, states none about the iteration
    count either."""
    g = Graph()
    fixed, growing = g.dim("n"), g.dim("m", width=1)
    ops = [g.sinkhorn(g.input(f"z_{d.name}", (d, d), encoding="dense"), d, d, f"B_{d.name}", eps=1e-6).producer
           for d in (fixed, growing)]
    stated = [tuple(s.name for s in Sinkhorn().stated(op)) for op in ops]
    assert stated[0] == ("bounded sinkhorn logits", "positive sinkhorn epsilon transfer")
    assert stated[1] == ("bounded sinkhorn logits", "positive sinkhorn epsilon transfer")
    declared = Sinkhorn().stated(ops[1], Assumptions(sinkhorn_defect_decay=Mono.of(width=1)))
    assert "declared Sinkhorn iteration growth" in {s.name for s in declared}      # the bound the decay supplies
    tight, whole = (Sinkhorn().mixing_bound(op, op.attrs["rows"].name, Mono.of(depth=1)) for op in ops)
    assert tight.defect == Mono.of(depth=-1) and "the matrix size is constant" in tight.stated[0].statement
    assert whole.defect == ONE and "the whole-change bound is used" in whole.stated[0].statement


@pytest.mark.parametrize("bad", [Mono.of(width=-1), "width", None])
def test_sinkhorn_defect_decay_must_be_positive_exponents(bad):
    with pytest.raises(ValueError, match="sinkhorn_defect_decay"):
        Assumptions(sinkhorn_defect_decay=bad)


@pytest.mark.parametrize("optimizer", [SGD, ADAM])
@pytest.mark.parametrize("random_biases", [False, True])
def test_depth_transferred_eps_keeps_the_training_reading_and_sizes_adam_eps_at_the_init_defect(optimizer,
                                                                                                random_biases):
    """eps ~ L^-1 (composed depth) puts the copies' source-constant logit cotangent at eps times the cotangent
    (SINKHORN_EXECUTED, fixed size and iters): in training the deviation part's order, so the mixing's gradient and lr
    read as at eps = 0. At init it can exceed the deviation part, and eps, sized at the run's smallest gradient
    (`solve.size_eps`), reads it; a declared growth contracting the defect restores every eps = 0 reading."""
    def scales(eps, decay=Mono()):
        d = conformance_derivation(optimizer, Assumptions(sinkhorn_defect_decay=decay), random_biases=random_biases,
                                   eps=eps)
        r, init = parameterize(d, optimizer), _at_other_scale(d)
        return d, init, {name: (d.params[name].grad, r[name].lr, init.params[name].grad, r[name].eps)
                         for name in ("W_res", "S_res")}

    _, exact_init, exact = scales(0.0)
    assert scales(1e-6, Mono.of(width="1/2"))[2] == exact
    d, _, positive = scales(1e-6)
    defect = d.numeric_scales[("B", "eps")][0] + exact_init.grad["B"]     # Mono + is the product of scales
    for name, (grad, lr, init, eps) in positive.items():
        assert (grad, lr) == exact[name][:2]
        assert init == mono_max([exact[name][2], defect])
        assert eps == (None if exact[name][3] is None else mono_min([grad, init]))


@pytest.mark.parametrize("iters", [1, 2, 4])
def test_executed_copy_defect_logit_gradient_scales_like_eps(iters):
    """A column-constant cotangent (identical copies) reaches the logits only through the final column step's defect
    sensitivity eps / (s + eps)^2: at fixed size and iters the logit gradient is linear in eps (SINKHORN_EXECUTED)."""
    generator = torch.Generator().manual_seed(3)
    z0 = 0.5 * torch.randn(4, 4, dtype=torch.float64, generator=generator)
    cotangent = torch.randn(4, dtype=torch.float64, generator=generator)

    def response(eps):
        z = z0.clone().requires_grad_()
        (sinkhorn(z, iters, eps) * cotangent).sum().backward()
        return z.grad.abs().max().item()

    sizes = [response(eps) for eps in (1e-4, 1e-5, 1e-6)]
    slopes = [math.log10(a / b) for a, b in zip(sizes, sizes[1:])]
    assert all(abs(slope - 1) < 2e-2 for slope in slopes), slopes


def test_sinkhorn_defect_decay_is_refused_where_it_cannot_apply():
    exact = conformance_graph(eps=0.0)
    with pytest.raises(DerivationError, match="no Sinkhorn with eps > 0"):
        derive_for(exact, ADAM, Assumptions(sinkhorn_defect_decay=Mono.of(width=1)))
    with pytest.raises(DerivationError, match="not a scaling axis"):
        derive_for(conformance_graph(eps=1e-6), ADAM, Assumptions(sinkhorn_defect_decay=Mono.of(batch=1)))


@pytest.mark.parametrize("rates, expected", [({"width": Fraction(2), "depth": Fraction(1)}, Mono.of(t=2)),
                                              ({"depth": Fraction(1)}, Mono())])
def test_sinkhorn_defect_decay_projects_onto_the_sampled_ray(rates, expected):
    graph = conformance_graph(eps=1e-6)
    assumptions = Assumptions(sinkhorn_defect_decay=Mono.of(width=1))
    projected = graph.along(rates)
    along = _along_assumptions(resolve_assumptions(graph, assumptions), rates, graph, projected)
    assert along.sinkhorn_defect_decay == expected


def test_overlaps_and_broadcast_means_project_onto_the_sampled_ray():
    """Biases broadcast over copies growing along width keep their sum on the ray: their means map onto it."""
    graph = Graph()
    c, d = graph.dim("c", width=1), graph.dim("d", width=1)
    copies = graph.expand(graph.linear(graph.input("tokens", graph.dim("vocab")), d, "embed"), (c, d), "e", new=(0,))
    for name in ("x", "y"):
        graph.loss(graph.act(graph.bias(copies, name, dims=(d,), zero_init=False), "tanh"), CROSS_ENTROPY)
    assumptions = Assumptions(across_overlaps=(("x", Mono.of(width=-1)),),
                              broadcast_means=(("x", BroadcastMean(Mono.of(width="1/2"))), ("y", BroadcastMean(None))))
    rates = {"width": Fraction(2)}
    along = _along_assumptions(assumptions, rates, graph, graph.along(rates))
    assert along.across_overlaps == (("x", Mono.of(t=-2)),)
    assert along.broadcast_means == (("x", BroadcastMean(Mono.of(t=1))), ("y", BroadcastMean(None)))


@pytest.mark.parametrize("iters", [1, 2, 5, 20])
def test_finite_sinkhorn_obeys_schur_bound(iters):
    torch.manual_seed(10 + iters)
    m = sinkhorn(torch.randn(12, 5, 5) * 2, iters=iters)
    bound = m.sum(-1).amax(-1).sqrt()
    assert torch.all(torch.linalg.matrix_norm(m, ord=2) <= bound + 1e-6)

    x = torch.randn(12, 5, 7)
    x = x - x.mean(-2, keepdim=True)
    mixed = mix_streams(m, x)
    centered = mixed - mixed.mean(-2, keepdim=True)
    ratio = centered.norm(dim=(-2, -1)) / x.norm(dim=(-2, -1))
    assert torch.all(ratio <= bound + 1e-6)


def test_hyper_residual_reports_the_executed_mixing():
    exact = conformance_derivation(ADAM)
    assert "finite Sinkhorn mixing" in {s.name for s in exact.stated}
    derived = conformance_derivation(ADAM, eps=1e-6)
    assert derived.issues == []
    assert "finite Sinkhorn mixing with eps" in {s.name for s in derived.stated}


@pytest.mark.parametrize("iters", [1, 2, 20])
@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_finite_sinkhorn_depth_products_have_uniform_operator_bound(iters, eps):
    torch.manual_seed(123)
    k = 5
    product = torch.eye(k, dtype=torch.float64)
    for depth in range(1, 65):
        logits = torch.randn(k, k, dtype=torch.float64)
        matrix = sinkhorn(logits, iters=iters, eps=eps)
        assert (matrix >= 0).all()
        assert (matrix.sum(0) <= 1 + 1e-12).all()
        if eps == 0:
            assert torch.allclose(matrix.sum(0), torch.ones(k, dtype=torch.float64), atol=1e-12, rtol=0)
        product = matrix @ product
        assert torch.linalg.matrix_norm(product, ord=1) <= 1 + 1e-10
        assert torch.linalg.matrix_norm(product, ord=float("inf")) <= k + 1e-10
        assert torch.linalg.matrix_norm(product, ord=2) <= k ** 0.5 + 1e-10
        if depth in (1, 2, 8, 64) and eps == 0:
            assert torch.allclose(product.sum(0), torch.ones(k, dtype=torch.float64), atol=1e-10, rtol=0)


@pytest.mark.parametrize("iters", [1, 2, 5])
@pytest.mark.parametrize("reverse", [False, True])
def test_varying_finite_sinkhorn_has_two_sided_nonnegative_write_order(iters, reverse):
    """Bounded positive writes have L-order energy under adversarial varying kernels."""
    streams = 5
    base = torch.linspace(-1, 1, streams, dtype=torch.float64)
    patterns = [base[:, None] - base[None, :],
                torch.outer(base, base).roll(1, 0),
                torch.eye(streams, dtype=torch.float64) * 2 - 1]
    energies = []
    for layers in (2, 8, 32, 128):
        logits = [patterns[(3 * layer + (layer // 2)) % len(patterns)] * (-1 if layer % 2 else 1)
                  for layer in range(layers)]
        matrices = [sinkhorn(x, iters=iters, eps=0) for x in logits]
        if reverse:
            matrices.reverse()
        state = torch.zeros(streams, layers, dtype=torch.float64)
        for layer, matrix in enumerate(matrices):
            write = 0.25 + (torch.arange(streams, dtype=torch.float64) + layer) % streams / streams
            branch = torch.zeros(layers, dtype=torch.float64)
            branch[layer] = 1
            state = hyper_update(state, matrix, write, branch)
        energies.append(state.square().sum().item() / layers)

    assert all(streams * 0.25 ** 2 <= energy <= streams * 1.25 ** 2 for energy in energies)


def test_minorised_mixing_geometrically_forgets_worst_case_deviation():
    k, delta, layers = 6, 0.02, 128
    rate = 1 - k * delta
    matrix = rate * torch.eye(k, dtype=torch.float64) + delta * torch.ones(k, k, dtype=torch.float64)
    write = torch.tensor([1.0, -1.0] + [0.0] * (k - 2), dtype=torch.float64)
    state = write.clone()
    for depth in range(1, layers + 1):
        state = matrix.T @ state
        assert torch.allclose(state.abs().sum(), write.abs().sum() * rate ** depth, atol=1e-12, rtol=0)

    state = torch.zeros_like(write)
    for _ in range(layers):
        state = matrix.T @ state + write
    coefficient = state.abs().sum() / write.abs().sum()
    assert coefficient <= 1 / (1 - rate)
    assert coefficient == pytest.approx((1 - rate ** layers) / (1 - rate))


def test_asymmetric_finite_sinkhorn_contracts_only_after_recentering():
    logits = torch.log(torch.tensor([[0.9, 0.2], [0.1, 0.8]], dtype=torch.float64))
    matrix = sinkhorn(logits, iters=1, eps=0)
    one = torch.ones(2, dtype=torch.float64)
    assert torch.allclose(matrix.sum(0), one, atol=1e-15, rtol=0)
    assert not torch.allclose(matrix.sum(1), one, atol=1e-3, rtol=0)

    state = torch.tensor([1.0, -1.0], dtype=torch.float64)
    bound = state.abs().sum()
    rate = 1 - 2 * matrix.min()
    for layer in range(8):
        mixed = mix_streams(matrix, state)
        if layer == 0:
            assert mixed.sum().abs() > 1e-2
        state = mixed - mixed.mean()
        bound *= rate
        assert state.abs().sum() <= bound + 1e-12


def _positive_eps_stream():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing")
    write = g.act(g.input("write_logits", (n,), encoding="dense"), "sigmoid", name="write")
    return g, stream, mixing, write, g.input("branch", (d,), encoding="dense")


def test_positive_epsilon_hyper_residual_leak_budget_holds_at_the_derived_scale():
    g, stream, mixing, write, branch = _positive_eps_stream()
    assert mixing.producer.attrs["eps"] == 1e-6
    result = g.hyper_residual(stream, mixing, write, branch, "res")
    g.loss(result, CROSS_ENTROPY)
    d = derive(g)
    assert d.numeric_scales[("mixing", "eps")][0] == Mono.of(depth=-1)
    op = result.producer
    assert op.attrs["defect"] == Mono.of(depth=-1)
    assert (op.attrs["defect"] + op.attrs["depth"]).le(ONE)


def test_a_fixed_epsilon_scale_over_growing_depth_leaks_the_stream(monkeypatch):
    # not constructible through the public API (the engine always derives eps at the inverse composed depth): the
    # derived scale is replaced by a fixed one
    from tensor_engine.defn import alternating
    monkeypatch.setattr(alternating, "eps_scale", lambda depth: ONE)
    g, stream, mixing, write, branch = _positive_eps_stream()
    g.loss(g.hyper_residual(stream, mixing, write, branch, "res"), CROSS_ENTROPY)
    with pytest.raises(DerivationError) as leak:
        derive(g)
    assert str(leak.value) == ("hyper_residual res: the mixing mixing's column sums fall short of one at scale 1, which "
                               f"leaks the stream over {Mono.of(depth=1)} blocks: its depth transfer is undetermined")


def test_numeric_constant_rejects_conflicting_consumer_depths():
    g, stream, mixing, write, branch = _positive_eps_stream()
    first = g.hyper_residual(stream, mixing, write, branch, "first")
    other = g.stream(g.input("other", stream.dims, encoding="dense"), "other_stream", depth=Mono.of(other_depth=1))
    second = g.hyper_residual(other, mixing, write, branch, "second")
    g.loss(g.add(first, second, "out"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="sinkhorn mixing: conflicting composed-depth requirements"):
        derive(g)


def test_growing_stream_count_is_explicitly_undetermined():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n", width=1)
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    with pytest.raises(DerivationError, match=r"hyper_residual res.*sqrt\(k\).*undetermined"):
        g.hyper_residual(stream, mixing,
                         g.act(g.input("write_logits", (n,), encoding="dense"), "sigmoid", name="write"),
                         g.input("branch", (d,), encoding="dense"), "res")


def test_zero_sum_write_does_not_get_a_two_sided_forward_depth_reading():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    write = g.input("zero_sum_write", (n,), encoding="dense")
    with pytest.raises(DerivationError, match="forward scale coefficient is undetermined.*not copy-constant.*not structurally"):
        g.hyper_residual(stream, mixing, write, g.input("branch", (d,), encoding="dense"), "res")

    matrix = torch.full((2, 2), 0.5)
    assert torch.equal(matrix.T @ torch.tensor([1.0, -1.0]), torch.zeros(2))


def test_noncancelling_write_gets_a_two_sided_forward_depth_reading():
    g = Graph()
    d, n = g.dim("d", width=1), g.dim("n")
    stream = g.stream(g.input("x", (n, d), encoding="dense"), "stream", depth=L)
    mixing = g.sinkhorn(g.input("logits", (n, n), encoding="dense"), n, n, "mixing", eps=0)
    write = g.act(g.input("write_logits", (n,), encoding="dense"), "sigmoid", name="write")
    result = g.hyper_residual(stream, mixing, write, g.input("branch", (d,), encoding="dense"), "res")
    g.loss(result, CROSS_ENTROPY)
    assert derive(g).forward["res"] == Mono()


def test_hyper_update_and_mix_against_einsum():
    torch.manual_seed(2)
    X, M, c, b = torch.randn(2, 3, 4, 5), torch.rand(2, 3, 4, 4), torch.rand(2, 3, 4), torch.randn(2, 3, 5)
    want = torch.einsum("btjk,btjd->btkd", M, X) + 0.5 * c[..., None] * b[..., None, :]
    assert torch.allclose(hyper_update(X, M, c, b, factor=0.5), want, atol=1e-6)
    assert torch.allclose(hyper_residual(X, M, c, b), torch.einsum("btjk,btjd->btkd", M, X) + c[..., None] * b[..., None, :],
                          atol=1e-6)
    w = torch.rand(2, 3, 4)
    assert torch.allclose(mix(w, X), torch.einsum("btj,btjd->btd", w, X), atol=1e-6)
    assert torch.allclose(mix_values(w, X, 1, 2.0), 2 * torch.einsum("btj,btjd->btd", w, X), atol=1e-6)
    assert torch.allclose(mix_values(M, X, 1, n_targets=1), torch.einsum("btjk,btjd->btkd", M, X), atol=1e-6)
    scores = torch.randn(2, 3, 3, 4)                 # (batch, query, key, heads)
    assert torch.allclose(mix_values(w, scores, 1, pairs=True), torch.einsum("bqh,bqkh->bqk", w, scores), atol=1e-6)
    assert torch.allclose(mix(w[:, :, None, :], scores), torch.einsum("bqh,bqkh->bqk", w, scores), atol=1e-6)


def test_expand_executes_copies_and_repeats():
    g = Graph()
    d, n, kv, h = g.dim("d"), g.dim("n"), g.dim("kv"), g.dim("h")
    assert placed_sources(1, 2, (0,)) == [None, 0]
    assert placed_sources(2, 2, ()) == [0, 1]
    assert placed_sources(1, 2, (1,)) == [0, None]
    with pytest.raises(ValueError, match="new axes"):
        placed_sources(2, 2, (0,))
    sizes = {"d": 3, "n": 2, "kv": 2, "h": 4}
    size = lambda dim: sizes[dim.name]      # noqa: E731
    x = torch.randn(2, 5, 3)
    assert torch.equal(expand_copies(x, placed_sources(1, 2, (0,)), (n, d), size), x[:, :, None].expand(2, 5, 2, 3))
    y = torch.randn(2, 5, 2, 3)
    assert torch.equal(expand_copies(y, placed_sources(2, 2, ()), (h, d), size), y.repeat_interleave(2, dim=2))
    # copies of each kv head placed after it, as many as there are kv heads (the same dim): the given new axis decides
    assert torch.equal(expand_copies(y, placed_sources(2, 3, (1,)), (kv, kv, d), size),
                       y[:, :, :, None].expand(2, 5, 2, 2, 3))


def test_conformance_graph_executes():
    d = conformance_derivation(ADAM)
    model = GraphModel(d.graph, d, parameterize(d, ADAM),
                       Shape({"vocab": 64, "d": 32, "n": 4, "d_ff": 64},
                             {"width": 1, "depth": 1}, {"stream": 3}))
    (logits,), rec = model(torch.randint(0, 64, (2, 6)), record=True)
    assert logits.shape == (2, 6, 64) and torch.isfinite(logits).all()
    assert len(rec["res"]) == 3 and rec["copies"][0].shape == (2, 6, 4, 32)

class HyperConnection(nn.Module):
    """One mHC sublayer's coefficients from the normalised stream: a read vector A = sigmoid(.) + eps, a write vector
    C = 2 sigmoid(.) and a Sinkhorn mixing B, each a gated (alpha) projection plus a static bias (DeepSeek-V4)."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n, self.nd = n, n * d
        self.fn = nn.Linear(n * d, (2 + n) * n, bias=False)
        self.alpha_pre, self.alpha_post, self.alpha_res = (nn.Parameter(torch.full((1,), 0.01)) for _ in range(3))
        self.base_pre, self.base_post = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(n))
        self.base_res = nn.Parameter(torch.zeros(n, n))
        self.eps = 1e-6         # the Sinkhorn's, a setting setup writes at depth (`Traced.numeric_writes`)

    def forward(self, X):
        B, T = X.shape[0], X.shape[1]
        n = self.n
        mixes = self.fn(F.rms_norm(X.flatten(-2), (self.nd,)))
        pre = torch.sigmoid(mixes[..., :n] * self.alpha_pre + self.base_pre) + 1e-6
        post = 2 * torch.sigmoid(mixes[..., n:2 * n] * self.alpha_post + self.base_post)
        res = mixes[..., 2 * n:].reshape(B, T, n, n) * self.alpha_res + self.base_res
        return pre, post, sinkhorn(res, 20, self.eps)


class MHCBlock(nn.Module):
    def __init__(self, n: int, d: int, head_dim: int = 16):
        super().__init__()
        self.heads, self.head_dim, self.d = d // head_dim, head_dim, d
        self.hc_attn, self.hc_mlp = HyperConnection(n, d), HyperConnection(n, d)
        self.attn_norm, self.mlp_norm = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def attention(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d, dim=2)
        q = q.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).contiguous().view(B, T, C))

    def forward(self, X):
        pre, post, comb = self.hc_attn(X)
        X = hyper_residual(X, comb, post, self.attention(self.attn_norm(mix(pre, X))))
        pre, post, comb = self.hc_mlp(X)
        return hyper_residual(X, comb, post, self.down(F.relu(self.up(self.mlp_norm(mix(pre, X))))))


class MHC(nn.Module):
    """A miniature mHC language model: the embedding copied into n streams, blocks of (attention, MLP) sublayers
    each with its own hyper-connection, the streams collapsed by a sigmoid-weighted mix, a final norm and the head."""

    def __init__(self, width: int, depth: int = 1, n: int = 4, vocab: int = 64):
        super().__init__()
        self.n, self.nd = n, n * width
        self.embed = nn.Embedding(vocab, width)
        self.h = nn.ModuleList([MHCBlock(n, width) for _ in range(depth)])
        self.head_fn = nn.Linear(n * width, n, bias=False)
        self.head_alpha = nn.Parameter(torch.full((1,), 0.01))
        self.head_base = nn.Parameter(torch.zeros(n))
        self.norm = nn.RMSNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, self.n, -1)
        for block in self.h:
            X = block(X)
        pre = torch.sigmoid(self.head_fn(F.rms_norm(X.flatten(-2), (self.nd,))) * self.head_alpha
                            + self.head_base) + 1e-6
        return self.lm_head(self.norm(mix(pre, X)))


TOKENS = lambda m: (torch.randint(0, 64, (2, 8)),)       # noqa: E731


def traced_mhc():
    return trace(lambda width, depth: MHC(width, depth), TOKENS, None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


@copied
def mhc_derivation(optimizer):
    """`derive_for` of the traced mHC graph, a fresh copy per call."""
    return derive_for(traced_mhc().graph, optimizer)


def test_mhc_model_runs():
    model = MHC(32, depth=2)
    assert model(torch.randint(0, 64, (2, 8))).shape == (2, 8, 64)


def test_mhc_traces_as_a_stream_along_width_and_depth():
    t = traced_mhc()
    assert t.stacks == {"h": "depth"}
    kinds = [op.kind for op in t.graph.ops]
    assert kinds.count("hyper_residual") == 2 and kinds.count("sinkhorn") == 2 and kinds.count("mix") == 3
    assert kinds.count("stream") == 1 and "expand" in kinds and "residual" not in kinds
    sinkhorn_ops = [op for op in t.graph.ops if op.kind == "sinkhorn"]
    assert all(op.attrs["eps"] > 0 for op in sinkhorn_ops)
    from tensor_engine import copies
    (flow,) = copies.flows(t.graph)
    residuals = [op for op in t.graph.ops if op.kind == "hyper_residual"]
    assert flow.exact == frozenset({"expand"})
    assert {op.output.name for op in residuals} <= flow.derived
    assert residuals[0].inputs[0].name == "h.stream"
    assert residuals[1].inputs[0] is residuals[0].output
    (block,) = roles.blocks(t.graph).values()
    assert block.residuals == 2
    assert t.engine_name("h.5.hc_mlp.fn.weight") == "h.0.hc_mlp.fn.weight"
    assert mhc_derivation(ADAM).issues == []


def test_codegen_keeps_derived_sinkhorn_constants_end_to_end():
    traced = traced_mhc()
    derivation = mhc_derivation(ADAM)
    model = MHC(64, depth=4)
    generated = generate(traced, model, parameterize(derivation, ADAM), {"width": 64, "depth": 4}, 1e-3, 1e-8,
                         premises=coefficient_premises(derivation), base_betas=(0.9, 0.99),
                         reference=traced.bases).load()
    constants = generated["NUMERIC_CONSTANTS"]
    assert constants
    for key, value in constants.items():
        assert key.endswith(".eps")
        assert value["value"] == 0.25e-6
        assert value["scale"] == "L^-1"
    hyper = sorted(path for path, module in model.named_modules() if isinstance(module, HyperConnection))
    assert sorted((path, name, value) for path, name, _, value in generated["NUMERIC_WRITES"]) == [
        (path, "eps", 0.25e-6) for path in hyper]
    generated["apply_multipliers"](model)
    assert {model.get_submodule(path).eps for path in hyper} == {0.25e-6}


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_mhc_derives_and_leaves_its_mixing_reads_unknown(opt):
    d = mhc_derivation(opt)
    # Muon: the coefficient projection's slices (gradients L^-2, L^-1, L^-1) move at the rule in Newton-Schulz's band
    # (`ROW_BLOCK_SATURATION`, `parts`)
    _assert_sinkhorn_reads_unknown(d)
    r = parameterize(d, opt)
    n = lambda p: Mono.of(width=p)      # noqa: E731
    # the code's residual adds carry no multiplier (DeepSeek: none): the branches' out-projections take the depth
    # bound in their init and their lr, as for an ordinary pre-norm residual written without a multiplier
    for name in ("h.0.o.weight", "h.0.down.weight"):
        assert r[name].init_std.get("depth") == -1 and r[name].lr.get("depth") == -1, name
    # the coefficient projection reads the normalised stream into a fixed number of outputs: readout-like (muP's
    # 1/width init); one matrix for the read, write and mixing coefficients, so the mixing's depth exponents land on
    # its gate alpha_res and static bias (the mixing contracts the streams' deviation, so they carry no depth exponent)
    assert r["h.0.hc_attn.fn.weight"].init_std == n(-1)
    assert d.params["h.0.hc_attn.alpha_res"].sigma == Mono() and d.params["h.0.hc_attn.alpha_res"].mu == Mono()
    assert d.params["h.0.hc_mlp.base_res"].mu == Mono()
    assert d.params["h.0.hc_attn.alpha_post"].mu == Mono() and d.params["h.0.hc_attn.alpha_pre"].mu == Mono()


class MarkedBlock(nn.Module):
    """`conformance_graph`'s block in torch, its branch under a `multiplier` marker in place of the free scale."""

    def __init__(self, n: int, d: int):
        super().__init__()
        self.n = n
        self.pre, self.post, self.res = nn.Linear(n * d, n), nn.Linear(n * d, n), nn.Linear(n * d, n * n)
        for gate in (self.pre, self.post, self.res):
            nn.init.zeros_(gate.bias)
        self.ln = nn.RMSNorm(d)
        self.up, self.down = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, X):
        xh = F.rms_norm(X.flatten(-2), (X.shape[-2] * X.shape[-1],))
        mixing = sinkhorn(self.res(xh).reshape(X.shape[0], X.shape[1], self.n, self.n))
        branch = self.down(F.relu(self.up(self.ln(mix(torch.sigmoid(self.pre(xh)), X)))))
        return hyper_residual(X, mixing, torch.sigmoid(self.post(xh)), multiplier(branch, "res"))


class MarkedMHC(nn.Module):
    def __init__(self, width: int, depth: int, n: int = 4, vocab: int = 64):
        super().__init__()
        self.n = n
        self.embed = nn.Embedding(vocab, width)
        self.h = nn.ModuleList([MarkedBlock(n, width) for _ in range(depth)])
        self.head_pre = nn.Linear(n * width, n)
        nn.init.zeros_(self.head_pre.bias)
        self.ln_f = nn.RMSNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, self.n, -1)
        for block in self.h:
            X = block(X)
        pre = torch.sigmoid(self.head_pre(F.rms_norm(X.flatten(-2), (X.shape[-2] * X.shape[-1],))))
        return self.head(self.ln_f(mix(pre, X)))


@pytest.mark.parametrize("opt", [ADAM, MUON], ids=lambda o: o.name)
def test_a_marker_on_a_stacked_mhc_branch_derives_the_free_hyper_residual_scale(opt):
    """A `multiplier` marker repeated in every block may depend on depth: it derives the depth exponent the graph's
    own free hyper-residual scale gets."""
    traced = trace(MarkedMHC, TOKENS, None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    reference = conformance_derivation(opt).factors["res"]
    assert "depth" in reference.axes
    assert derive_for(traced.graph, opt).factors == {"res": reference}


class MLAKey(nn.Module):
    """MLA's decoupled rope key: one rope key per position, shared by every head (broadcast), concatenated with the
    per-head no-rope keys."""

    def __init__(self, width: int, head_dim: int = 8, rope: int = 4):
        super().__init__()
        self.heads, self.head_dim, self.rope = width // head_dim, head_dim, rope
        self.emb = nn.Embedding(64, width)
        self.q = nn.Linear(width, width // head_dim * (head_dim + rope), bias=False)
        self.k_nope = nn.Linear(width, width, bias=False)
        self.k_pe = nn.Linear(width, rope, bias=False)
        self.v = nn.Linear(width, width // head_dim * (head_dim + rope), bias=False)
        self.out = nn.Linear(width // head_dim * (head_dim + rope), 64, bias=False)

    def forward(self, idx):
        x = self.emb(idx)
        B, T, _ = x.shape
        H = self.heads
        q = self.q(x).view(B, T, H, self.head_dim + self.rope)
        k_nope = self.k_nope(x).view(B, T, H, self.head_dim)
        k_pe = self.k_pe(x).unsqueeze(2).expand(B, T, H, self.rope)
        k = torch.cat([k_nope, k_pe], dim=-1)
        v = self.v(x).view(B, T, H, self.head_dim + self.rope)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def test_mla_shared_rope_key_derives_without_a_per_copy_gradient():
    from tensor_engine import copies

    t = trace(MLAKey, TOKENS, (32, 64), {"idx": "BT"})
    expands = [op for op in t.graph.ops if op.kind == "expand"]
    assert len(expands) == 1 and of(expands[0]).copy_axes(expands[0]) == (0,)
    heads = expands[0].output.dims[0]
    assert heads.size == Mono.of(width=1)                               # copies along the (growing) heads
    (flow,) = copies.flows(t.graph)
    softmax = next(op for op in t.graph.ops if op.kind == "softmax")
    for opt, shared_lr in ((ADAM, Mono.of(width=-1)), (MUON, Mono.of(width="-1/2"))):
        d = derive_for(t.graph, opt)
        rules = parameterize(d, opt)
        assert d.issues == []
        assert d.deviation[(expands[0].output.name, flow.axis)] is None
        assert d.deviation[(softmax.output.name, flow.axis)] == Mono()
        assert d.params["k_pe.weight"].grad == Mono()
        assert rules["k_pe.weight"].init_std == Mono.of(width=-1)
        assert rules["k_pe.weight"].lr == shared_lr


def test_score_clip_rejects_a_one_sided_decoupled_split():
    """A component decomposition must be represented on both operands."""
    from tensor_engine.score_clip import ScoreClip

    traced = trace(MLAKey, TOKENS, (32, 64), {"idx": "BT"})
    model, _ = _build_check_graph(traced, MLAKey(32))
    (score,) = [op for op in traced.graph.ops if of(op).bilinear_score(op)]
    with pytest.raises(DerivationError, match="contracted feature concatenations must occur on both score operands"):
        ScoreClip(model, tau=1.0)


class Pooled(nn.Module):
    def __init__(self, width: int, inserted: bool):
        super().__init__()
        self.inserted = inserted
        self.emb, self.head = nn.Embedding(64, width), nn.Linear(width, 64)

    def forward(self, idx):
        h = self.emb(idx)                                # no position axis left after the pooling
        x = h.mean(dim=1).unsqueeze(1) if self.inserted else h.mean(dim=1, keepdim=True)
        return self.head(x.expand(-1, 4, -1))            # one head per copy: the copies read as positions


@pytest.mark.parametrize("inserted, why", [(True, "has no position axis"), (False, "selected or reduced position")])
def test_copies_of_a_position_free_value_are_refused_as_ambiguous(inserted, why):
    """A fixed count of copies of a value without positions could be its positions (a broadcast over tokens) or
    features, whether the size-1 axis was inserted or is the pooled position kept."""
    with pytest.raises(FrontendError, match=f"ambiguous .*{why}"):
        trace(lambda w: Pooled(w, inserted), TOKENS, (32, 64), {"idx": "BT"})


def _indexer_graph():
    """A lightning-indexer-style score I = sum_h w_h ReLU(q_h . k) (one key head shared by every query head, weights
    per query position), used as the logits of an attention over the keys."""
    g = Graph(seq=Mono.of(seq=1))
    vocab, d, heads, hd = g.dim("vocab"), g.dim("d", width=1), g.dim("heads", width=1), g.dim("hd")
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    q = g.linear(x, (heads, hd), "W_q")
    k = g.expand(g.linear(x, (hd,), "W_k"), (heads, hd), "k_shared", new=(0,))
    scores = g.act(g.contract(q, k, hd, "scores"), "relu", name="relu")
    w = g.linear(x, (heads,), "W_w")
    index = g.mix(w, scores, heads, "index", scale=None, keys=g.counts.seq)
    o = g.attend(g.softmax(index, "probs"), g.linear(x, (d,), "W_v"), "attn")
    g.loss(g.linear(o, vocab, "head"), CROSS_ENTROPY)
    return g


SCORE_GRADIENT = ("attend", "backward", "attend_backward_probs", 0, "in0: g+x1")    # its mean term needs g aligned with v


def test_head_sum_over_pair_scores_derives_and_executes():
    """The index's change is driven by W_q / W_k / W_w gradients through the attention's score gradient, whose mean term
    is attained conditionally (`SCORE_GRADIENT`, under its stated alignment reading): the softmax read is
    nondegenerate and nothing is unmet."""
    g = _indexer_graph()
    d = derive_for(g, ADAM)
    assert attainment.attains_table()[SCORE_GRADIENT][0] == "conditional"
    assert set(positivity.READINGS[SCORE_GRADIENT]) <= set(d.stated)
    read = next(read for read in d.reads if read.op == "probs")
    assert (read.forward is not None, read.change is not None) == (True, True) and d.regimes()[read] is None
    assert d.unmet() == {}
    model = GraphModel(g, d, parameterize(d, ADAM),
                       Shape({"vocab": 64, "d": 32, "heads": 4, "hd": 8}, {"width": 1, "seq": 1}, {}))
    (logits,), rec = model(torch.randint(0, 64, (2, 5)), record=True)
    assert rec["index"][0].shape == (2, 5, 5) and logits.shape == (2, 5, 64)
    # the weight gradient sums over the keys too (pair-valued values)
    op = next(o for o in g.ops if o.kind == "mix")
    from tensor_engine.primitives.mix import SUMMED
    from tensor_engine.rulelang.semantics import quantity
    assert quantity(SUMMED, op) == g.counts.seq
    # the head sum keeps the pair values' key axis, the attention consumes it (`key_axis`)
    assert key_axis(g.tensors["index"]) is True and key_axis(g.tensors["attn"]) is False


def test_composed_epsilon_cannot_lose_its_transfer_without_the_core(monkeypatch):
    from tensor_engine import core
    g, stream, mixing, write, branch = _positive_eps_stream()
    result = g.hyper_residual(stream, mixing, write, branch, "res")
    g.loss(result, CROSS_ENTROPY)
    assert result.producer.attrs["defect"] == Mono.of(depth=-1)
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="verified core unavailable"):
        of(mixing.producer).numeric_scales(mixing.producer, g)
    with pytest.raises(DerivationError, match="verified core unavailable"):
        derive(g)


def test_an_ineligible_max_is_not_the_executed_row_softmax():
    from dataclasses import replace
    from types import SimpleNamespace
    from tensor_engine.defn import alternating, term
    from tensor_engine.defn.run import interpret
    g = Graph()
    n = g.dim("n")
    op = g.sinkhorn(g.input("x", (n, n), encoding="dense"), n, n, "y", iters=1, eps=0.).producer
    d = of(op).defn(op)
    shifted, denominator = d.out.args
    soft, eps = shifted.args
    exp, total = soft.args
    x, stop = exp.args[0].args
    restricted = term.Stop(replace(stop.arg, first=term.Const((), 0.)))
    ex = term.co("exp", term.co("sub", x, restricted))
    y = term.co("add", term.co("div", ex, replace(total, arg=ex)), eps)
    out = term.co("div", y, term.co("add", replace(denominator.args[0], arg=y), eps))
    ctx = SimpleNamespace(dtype=torch.float64, numeric=lambda op, key: op.attrs[key])
    assert interpret(term.Defn(out), op, [torch.zeros(1, 1, 2, 2)], None, ctx).isnan().all()
    assert alternating.read(of(op), op).fixed
    with pytest.raises(DerivationError, match="invalid alternating schedule"):
        alternating.read(SimpleNamespace(defn=lambda _: term.Defn(out)), op)


def test_read_requests_use_the_entire_alternating_dag():
    from tensor_engine.defn import reads
    g = Graph()
    b, n, m = g.dim("b"), g.dim("n"), g.dim("m")
    op = g.sinkhorn(g.input("x", (b, n, m), encoding="dense"), n, m, "y", iters=200).producer
    d = of(op).defn(op)
    assert of(op).equivariant_at(op, n.name)
    assert of(op).copy_flow(op, [frozenset({1})], True) == {1}
    for query in ("reads.term", "reads.member"):
        assert reads._encode(op, d, query) == reads._wire(op, d, query, None, False)[0]
    assert not reads.covers_members(op, d, 0, b)
    assert reads.covers_members(op, d, 0, n) and reads.covers_members(op, d, 0, m)


def test_rejected_matrix_does_not_consume_the_output_name():
    g = Graph()
    n, m = g.dim("n", base_size=2), g.dim("m", base_size=3)
    bad = g.input("bad", (n, m), encoding="dense")
    with pytest.raises(DerivationError, match="trailing axes"):
        g.sinkhorn(bad, n, m, "p")
    ok = g.input("ok", (n, n), encoding="dense")
    with pytest.raises(DerivationError, match="iteration count"):
        g.sinkhorn(ok, n, n, "p", iters=0)
    assert g.sinkhorn(ok, n, n, "p") is g.tensors["p"]
