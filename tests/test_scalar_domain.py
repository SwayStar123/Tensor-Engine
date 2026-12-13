"""Structural decisions and the conditions needed for their use on a kernel."""

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, core, derive_for, rule_memo
from tensor_engine.defn import keys, scalar, term as t
from tensor_engine.errors import DerivationError
from tensor_engine.graph import Op, Tensor
from tensor_engine.onset import DegenerateInit, eps_dominated, onset, zero_at_init
from tensor_engine.primitives import of
from tensor_engine.primitives.base import Primitive, entry_ceiling, entry_floor, floor_bound
from tests.test_divisor_zeros import _step
from tests.test_norm_exact_invariance import _floor_bound_gate, _norm_op


def _projection(g, zero=False):
    return g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W", zero_init=zero)


@pytest.mark.parametrize("fn", ["sqrt", "exp"])
def test_a_stream_start_does_not_constrain_a_later_read(fn):
    g = Graph()
    h = _projection(g)
    x = (g.act(g.act(h, "tanh"), "sigmoid") if fn == "sqrt"
         else g.scale(g.act(h, "softplus"), Mono(), base_factor=-1.0))
    g.act(x, fn, "initial")
    s = g.stream(x, "stream", Mono.of(depth=1))
    assert entry_floor(s) is None and entry_ceiling(s) is None
    with pytest.raises(DerivationError, match="no positive floor|neither a"):
        g.act(s, fn, "later")


def test_a_partial_has_its_own_key_statistic():
    g = Graph()
    h = _projection(g)
    stack = g.depth_stack(g.act(h, "relu"), "stack", Mono.of(depth=1))
    assert entry_floor(stack) is None
    partial = g.linear(h, h.dims, "partial", zero_init=True)
    y = g.depth_read(stack, "mix", partial=partial)
    assert y.name in eps_dominated(g)
    assert not of(y.producer).eps_dominated(y.producer, [False, False])


def _saddle(eps=None):
    g = Graph()
    h = _projection(g, True)
    y = g.norm(h, "norm", eps=eps) if eps is not None else h
    g.loss(g.linear(y, g.dim("out"), "head", zero_init=True))
    return g


@pytest.mark.parametrize("eps", [1e-12, 1e-8])
def test_small_positive_eps_does_not_revive_a_dead_head(eps):
    g = _saddle(eps)
    assert zero_at_init(g)[1]["norm"]
    with pytest.raises(DegenerateInit):
        onset(g)
    with pytest.raises(DegenerateInit):
        derive_for(g, ADAM)


def test_missing_core_refuses_instead_of_declaring_a_live_path_or_eps_free_scale(monkeypatch):
    saddle, norm = _saddle(), _floor_bound_gate()
    op = _norm_op(norm)
    assert floor_bound(op)
    with pytest.raises(DegenerateInit):
        onset(saddle)
    with rule_memo.scope(fresh=True):
        monkeypatch.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            onset(saddle)
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            floor_bound(op)
        for g in (norm, saddle):
            with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                derive_for(g, ADAM)


@pytest.mark.parametrize("eps", [2**-25, 2**-25 + 2**-51, 2**-25 + 2**-46])
def test_a_floor_survives_the_intermediate_float_conversion(eps):
    g = Graph()
    op = g.norm(_projection(g), "n", gain=False, eps=eps).producer
    x = torch.zeros(1, 1, 3, dtype=torch.float16)
    step = _step(op, [x], x.shape, x.dtype)
    kernel = of(op).run(op, [x], None, step.ctx)
    assert of(op).floored(op, "float16") == bool(kernel.isfinite().all())
    assert bool(torch.as_tensor(of(op).divisor_nonzero(op, [True], step)).all()) == bool(kernel.isfinite().all())


def test_clamped_l2_at_zero_is_floor_set():
    g = Graph()
    op = g.norm(_projection(g), "n", kind="l2", gain=False, clamp=True, eps=1e-4).producer
    assert of(op).forward_zero(op, [True], None) and of(op).eps_dominated(op, [True])


@pytest.mark.parametrize("product", [False, True])
def test_underflowed_gate_has_no_strict_execution_floor(product):
    g = Graph()
    e = g.dim("e", base_size=2)
    s = g.input("x", e, encoding="dense")
    if product:
        y = g.act(s, "bounded_decay")
        for _ in range(2):
            y = g.mul(y, y)
    else:
        y = g.offset(g.act(s, "relu"), "tiny", value=1e-12)
    values = g.input("v", (e, g.dim("d")), encoding="dense")
    route = g.route(y, values, e, Mono(), "route", top_base_size=2).producer
    half = torch.full((1, 2), float("nan"), dtype=torch.float16)
    step = _step(route, [half, torch.zeros(1, 2, 1, dtype=half.dtype)], (1, 1), half.dtype)
    assert entry_floor(y, "float16") == "nonnegative"
    assert not torch.as_tensor(of(route).divisor_nonzero(route, [False, True], step)).any()
    if not product:
        assert entry_floor(y) == entry_floor(y, "float32") == "positive"
        assert of(route).divisor_nonzero(route, [False, True])
        assert of(y.producer).run(y.producer, [torch.zeros_like(half)], None, step.ctx).eq(0).all()


def test_scalar_program_rejects_unbound_slots_and_cycles():
    for q in ("scalar.jet 1 0 1 0 1 1 1 0 1 co sub 2 0 0 0", "scalar.jet 1 0 1 0 1 1 1 0 1 in 8 _ 0 0 0 0",
              "scalar.pass 1 7 0 0 kept", "scalar float16 0 1 0 1 in 7 positive 0 0 0 0 0 0 0 0"):
        assert core.request(q).startswith("error ")


def test_a_row_measurement_belongs_to_its_own_statistic():
    x, y = (t.Input((t.B, t.P), i) for i in range(2))
    a, b = [t.red("mean", (t.P,), t.co("sq", v)) for v in (x, y)]
    op = Op("probe", (Tensor("x", ()), Tensor("y", ())), Tensor("out", ()))
    step = _step(op, [torch.ones(1, 3), torch.zeros(1, 3)], (1,))
    assert not bool(torch.as_tensor(scalar.divisor(op, t.Defn(t.co("div", a, b)), [False, False], step)).any())


def test_scalar_claims_require_their_own_domain():
    op = Op("probe", (Tensor("x", ()),), Tensor("out", ()))
    x = t.Input((t.B, t.P), 0)
    z = t.Const((), 0)
    clamp = t.co("clamp", t.Const((), -1), attr=0)
    for den in (clamp, z, t.red("sum", (t.P,), x), t.red("mean", (t.P,), x)):
        answer = scalar.scalar(op, t.Defn(t.co("div", x, den)), ["positive"])
        assert not answer.safe and not answer.keeps
    power = t.co("pow", t.Const((), 2), x)
    result = scalar.jet(op, t.Defn(power), [False], None, [True], [False])
    assert result.changes and not result.dead[0]
    for how in ("prod", "max"):
        assert not scalar.jet(op, t.Defn(t.red(how, (t.P,), x)), [True], None).zero


def test_a_key_predicate_requires_an_aligned_axis_and_a_finite_row_witness():
    q, k = t.position(Mono()), t.Label("k", t.KEY, count=Mono())
    x = t.Input((t.B, q, k), 0)
    op = Op("probe", (Tensor("x", ()),), Tensor("out", ()))
    def mask(m):
        return t.Co(x.labels, "where", (m, x, t.Const((), -float("inf"))))
    hidden = mask(t.pred(("<", k, 0)))

    class Probe(Primitive):
        def defn(self, op):
            return t.Defn(t.Stop(hidden))

    assert Probe().visible_keys(op).pairs is None
    assert keys.keys(op, t.Defn(t.softmax(hidden, k))).empty
    sel = t.Sel(x.labels, x, q, executed_k=1, finite=True)
    assert keys.keys(op, t.Defn(mask(sel))).cap is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_internal_norms_guard_the_executed_row(dtype):
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    stream = g.stream(x, "s", Mono.of(depth=1))
    r = g.residual(stream, x, "r", normalized="gain")
    read = g.depth_read(g.depth_stack(x, "stack"), "read")
    row = torch.zeros(1, 1, 2, dtype=dtype)
    for result, args in ((r, [row, row]), (read, [row.unsqueeze(2)])):
        op = result.producer
        step = _step(op, args, row.shape, dtype)
        step.ctx.factor = lambda _: 1.0
        z = [True] * len(args)
        assert of(op).divisor_nonzero(op, z)
        actual = of(op).run(op, args, torch.ones_like(row.flatten()), step.ctx)
        assert bool(torch.as_tensor(of(op).divisor_nonzero(op, z, step)).all()) == bool(actual.isfinite().all())


def test_overlapping_or_empty_reduction_support_is_not_positive_evidence():
    f = t.feature(Graph().dim("f", base_size=4))
    x = t.Input((t.B, t.P, f), 0)
    op = Op("probe", (Tensor("x", (f.dim,)),), Tensor("out", (f.dim,)))
    for k, groups in ((0, 1), (1, 2)):
        sel = t.Sel(x.labels, x, f, executed_k=k)
        den = t.red("sum", (f,), t.co("mul", x, sel), groups=groups)
        assert not scalar.scalar(op, t.Defn(t.co("div", x, den)), ["positive"]).safe
    exp = t.co("exp", t.co("sub", x, t.red("max", (f,), x)))
    bad = t.co("div", exp, t.red("sum", (f,), exp, groups=2))
    assert scalar.scalar(op, t.Defn(bad)).bounds is None
    sq = t.co("sq", x)
    rms = t.co("mul", x, t.co("rsqrt", t.co("add", t.red("mean", (f,), sq), sq)))
    assert not scalar.scalar(op, t.Defn(rms)).rms


def test_a_mixed_restriction_cannot_erase_a_possible_mask():
    assert core.request("scalar.pass 2 0 0 0 kept 1 1 1 kept") == "ok mix 1 2"
    assert core.request("scalar.pass 2 0 0 0 _ 1 1 1 kept") == "ok lost 1"


def test_a_batch_statistic_states_its_floor_on_both_sides():
    from tensor_engine import derive
    from tensor_engine.assumptions import floor_attained
    from tensor_engine.graph import Count, Reduction
    from tensor_engine.objectives import MSE

    g = Graph()
    d = g.dim("d", base_size=3, width=1)
    x = g.linear(g.input("x", g.dim("in", base_size=4), encoding="dense"), d, "embed")
    over = Reduction.of(g, (Count(Mono.of(batch=1), "batch"),), "batch", ((0,), 3))
    n = g.norm(x, "n", gain=False, over=over, kind="layer", eps=1.)
    g.loss(g.linear(n, g.dim("out", base_size=2), "head"), MSE)
    assert of(n.producer).eps_dominated(n.producer, [True])
    stated = {a.name for a in derive(g).stated}
    assert "floored divisor floor-bound branch at n" in stated
    for side in ("output", "gradient"):
        premise = floor_attained(side, "n")
        assert {premise.name, premise.remainder.name} <= stated


@pytest.mark.parametrize("eps", [0., 1., 3.])
def test_a_possibly_empty_statistic_keeps_the_floor_but_not_the_divisor_guard(eps):
    from tensor_engine.graph import Count, Reduction

    g = Graph()
    x = g.input("x", g.dim("d", base_size=3), encoding="dense")
    pooled = g.pool(x, x, g.dim("block", base_size=4), "pool", bias=False)
    length = Count(Mono.of(position=1), ("floordiv", None, 4))
    over = Reduction.of(g, (length,), "positions", ((1,), 3))
    op = g.norm(pooled, "n", gain=False, over=over, kind="layer", eps=eps).producer
    p = of(op)
    assert not p.divisor_nonzero(op, [True])
    assert p.floored(op) is (eps > 0)
    moment = p.eps_moment(op, [Mono()], [None])
    assert (None if moment is None else moment[1]) == (eps or None)


@pytest.mark.parametrize("axis,index", [(1, slice(-1, None)), (2, slice(None, None, 2)), (2, (2, 0))])
def test_selecting_unmasked_scores_keeps_their_softmax_plain(axis, index):
    from tensor_engine.primitives.base import visible_keys

    g = Graph()
    d = g.dim("d", base_size=3)
    x = g.input("x", d, encoding="dense")
    scores = g.contract(x, x, over=d, name="scores")
    selected = g.slice(scores, scores.dims, "selected", position_index=(axis, index))
    assert visible_keys(selected) is None
    op = g.softmax(selected, "weights", mask="none").producer
    data = torch.arange(9, dtype=torch.float64).reshape(1, 3, 3)
    row = data[:, index] if axis == 1 else data[:, :, index]
    actual = of(op).run(op, [row], None, None)
    torch.testing.assert_close(actual, row.softmax(2))


def test_even_products_require_the_same_physical_coordinate():
    g = Graph()
    x = _projection(g)
    cube = g.mul(g.mul(x, x), x)
    fourth = g.mul(cube, x)
    assert entry_floor(fourth) == "nonnegative"
    assert entry_floor(cube) is None
    other = g.slice(x, x.dims, "other", position_index=(1, (1, 0)))
    assert entry_floor(g.mul(cube, other)) is None


def test_table_evidence_is_converted_before_claiming_an_entry_floor():
    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.act(g.input("x", d, encoding="dense"), "relu")
    y = g.offset(x, "shift", table="rows")
    y.producer.attrs.update(table_value=[[[1e-12], [1.]]], table_rows=2)
    assert entry_floor(y) == "positive"
    assert entry_floor(y, "float16") == "nonnegative"
    values = torch.zeros(1, 2, 2, dtype=torch.float16)
    shifted = of(y.producer).run(y.producer, [values], None, None)
    assert shifted[0, 0].eq(0).all() and shifted[0, 1].eq(1).all()


def test_a_partial_product_does_not_annihilate_an_infinite_entry():
    g = Graph()
    d = g.dim("d", base_size=3)
    a, b = [g.input(name, d, encoding="dense") for name in ("a", "b")]
    op = g.mul(a, b).producer
    x = torch.zeros(1, 1, 3, dtype=torch.float64)
    y = torch.tensor([[[float("nan"), 2., -float("inf")]]], dtype=x.dtype)
    actual = of(op).run(op, [x, y.nan_to_num(3., neginf=-float("inf"))], None, None)
    known = of(op).constants(op, _step(op, [x, y], x.shape))
    torch.testing.assert_close(known, actual, equal_nan=True)


@pytest.mark.parametrize("axis", [0, 1])
def test_grouped_constants_follow_the_target_axis_and_the_dense_divisor(axis):
    from tests.defn_corpus import grouped_rows

    op = grouped_rows(axis).ops[-1]
    row = torch.zeros(2, 6, 3, dtype=torch.float64)
    row[1, 3, 0] = -torch.inf     # the only logit of group 1 at this batch and feature
    x = row.movedim(1, axis)
    step = _step(op, [x], x.shape)
    actual = of(op).run(op, [x], None, step.ctx)
    known = of(op).constants(op, step)
    assert actual.movedim(axis, 1)[1, :, 0].isnan().all()
    torch.testing.assert_close(known, actual, equal_nan=True)


def test_a_compact_block_diagonal_shares_the_channel_digit_in_both_directions():
    from types import SimpleNamespace
    from tensor_engine.defn import diff
    from tensor_engine.defn.run import interpret
    from tests.test_liveness import conv_graph

    op = next(o for o in conv_graph(groups=2, rank=1).ops if o.output.name == "conv")
    definition = of(op).defn(op)
    ctx = SimpleNamespace(dtype=torch.float64, factor=lambda _: 1.)
    x = torch.arange(36, dtype=ctx.dtype).reshape(1, 4, 9).requires_grad_()
    w = torch.arange(16, dtype=ctx.dtype).reshape(4, 2, 2).requires_grad_()
    actual = of(op).run(op, [x], w, ctx)
    torch.testing.assert_close(interpret(definition, op, [x], w, ctx), actual)
    seed = torch.arange(actual.numel(), dtype=ctx.dtype).reshape_as(actual)
    gradients = torch.autograd.grad(actual, (x, w), seed)
    adjoint = diff.adjoint(definition)
    for slot, gradient in zip((0, None), gradients):
        torch.testing.assert_close(interpret(t.Defn(adjoint[slot]), op, [x], w, ctx, seed=seed), gradient)
