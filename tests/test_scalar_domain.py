"""Structural decisions and the conditions needed for their use on a kernel."""

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, core, derive_for
from tensor_engine.defn import bounds, keys, scalar, term as t
from tensor_engine.graph import Op, Tensor
from tensor_engine.onset import DegenerateInit, eps_dominated, onset, zero_at_init
from tensor_engine.primitives import of
from tensor_engine.primitives.base import Primitive, entry_floor


def _projection(g, zero=False):
    return g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W", zero_init=zero)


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


def test_clamped_l2_at_zero_is_floor_set():
    g = Graph()
    op = g.norm(_projection(g), "n", kind="l2", gain=False, clamp=True, eps=1e-4).producer
    assert of(op).forward_zero(op, [True], None) and of(op).eps_dominated(op, [True])


def test_scalar_program_rejects_unbound_slots_and_cycles():
    for q in ("scalar.jet 1 0 1 0 1 1 1 0 1 co sub 2 0 0 0", "scalar.jet 1 0 1 0 1 1 1 0 1 in 8 _ 0 0 0 0",
              "scalar.pass 1 7 0 0 kept", "scalar float16 0 1 0 1 in 7 positive 0 0 0 0 0 0 0 0"):
        assert core.request(q).startswith("error ")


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


def test_a_floor_belongs_to_a_normalisers_output_not_to_a_read_through_one():
    """A depth read's keys are RMS-normalised inside its softmax mixture: the mixture is no normaliser."""
    from tensor_engine.primitives.depth_read import attnres_graph
    ops = {op.kind: op for op in attnres_graph().ops}
    assert of(ops["depth_read"]).floored(ops["depth_read"]) is None
    g = Graph()
    y = g.norm(_projection(g), "n", kind="rms")
    assert of(y.producer).floored(y.producer) is True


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


def test_a_factor_repeated_through_a_broadcast_product_is_a_repeat():
    g = Graph()
    d = g.dim("d", width=1)
    x, s = g.input("x", d, encoding="dense"), g.input("s", d, encoding="dense")
    x.layout, s.layout = ("batch", 3, d), (d,)                      # s broadcast over the batch and positions
    xy = g.mul(x, s)
    values = of(xy.producer).run(xy.producer, [torch.ones(2, 3, 4), torch.ones(4)], None, None)
    assert values.shape == (2, 3, 4)
    xy.layout = x.layout  # trailing feature vector; record the executed rank for the next product
    op = g.mul(xy, x).producer
    assert scalar.powers(op.inputs, of(op).defn(op).out) == (True, False)  # x twice, s once


@pytest.mark.parametrize("factor,table,divide", [(0., None, False), (1., [1., -1.], False),
                                                  (1., [1., -1.], True), (1., [-2., -1.], True), (1., [1., 0.], False)])
def test_noncancellation_uses_the_executed_multiplier(factor, table, divide):
    from types import SimpleNamespace
    g = Graph()
    h = g.act(g.input("x", g.dim("d", base_size=2), encoding="dense"), "exp")
    op = g.scale(h, Mono(), base_factor=factor).producer
    if table is not None:
        op.attrs.update(table_value=table, table_divide=divide)
    ctx = SimpleNamespace(dtype=torch.float64, factor=lambda op: factor)
    ones = of(h.producer).run(h.producer, [torch.zeros(2, dtype=ctx.dtype)], None, ctx)
    out = of(op).run(op, [ones], None, ctx)
    assert of(op).noncancelling(op) == bool((out > 0).all() or (out < 0).all())


def test_hazards_reach_a_folds_stream_and_a_maxs_first_winner():
    """A relu read only through a fold's stream or a one-key max's first winner makes entries dead and kinked (the
    stream case failed before the fix: `_events` skipped a fold's stream)."""
    k = t.Label("k", t.KEY, extent=1)
    x = t.Input((k,), 0)
    for out in (t.Fold((k,), x, t.co("relu", x), Mono.of(depth=1)), t.red("max", (k,), x, first=t.co("relu", x))):
        assert bounds.hazards(out) == (True, True)
    assert bounds.hazards(t.red("max", (k,), x)) == (False, False)


@pytest.mark.parametrize("reverse", [False, True])
def test_nested_broadcast_preserves_the_odd_factor(reverse):
    """x appears once in u and twice in v. Their rebroadcast product is x³ a² b² c², not a square."""
    from tensor_engine.defn import memo

    g = Graph()
    d = g.dim("d", base_size=2)
    x, a, b, c = (g.input(name, d, encoding="dense") for name in "xabc")
    values = {}
    for leaf, axes in zip((x, a, b, c), ((1, 1, 1), (1, 1, 3), (1, 2, 3), (5, 2, 3)), strict=True):
        leaf.layout = ("batch", *axes, d)
        values[leaf] = torch.ones(1, *axes, 2)
    values[x].neg_()
    u = g.mul(g.mul(x, g.mul(a, a), "xa2"), b, "u")
    v = g.mul(g.mul(x, x), b, "v")
    q = g.mul(v, u) if reverse else g.mul(u, v)
    w = g.mul(g.mul(q, c, "z"), c)
    for op in g.ops:
        values[op.output] = of(op).run(op, [values[t] for t in op.inputs], None, None)
    assert torch.equal(values[w], -torch.ones_like(values[c]))
    with memo.scope():
        assert entry_floor(w) is None
        assert scalar.powers(w.producer.inputs, of(w.producer).defn(w.producer).out) == (True, False)


def test_successive_and_joint_broadcast_match_the_same_leaf_coordinates():
    """Expanding two singleton axes together or separately gives the same product."""
    from tensor_engine import Assumptions
    from tensor_engine.capture import Law, input_laws
    from tensor_engine.exponents import ONE

    g = Graph()
    d = g.dim("d", base_size=2)
    x, y, z = (g.input(name, d, encoding="dense") for name in "xyz")
    x.layout, y.layout, z.layout = (("batch", 2, p, q, d) for p, q in ((1, 1), (1, 3), (4, 3)))
    stages = g.mul(z, g.mul(x, y, "xy"), "stages")
    joint = g.mul(g.mul(x, z, "xz"), y, "joint")
    result = g.mul(stages, joint, "result")
    assert entry_floor(result) == "nonnegative"
    laws = input_laws(g, {n: ONE for n in g.tensors}, assumptions=Assumptions(capture_joint_law="independent"))
    assert laws[result.name] is Law.MEAN


def test_rebroadcast_outer_product_does_not_square_distinct_coordinates(monkeypatch):
    """x[i] * x[j] can be negative, including after a further broadcast over batch and positions."""
    from tensor_engine.defn.run import interpret
    from tensor_engine.primitives import PRIMITIVES

    g = Graph()
    d = g.dim("d", base_size=2)
    i, j = t.features((d, d))

    class Outer(Primitive):
        def defn(self, op):
            return t.Defn(t.co("mul", t.Input((i,), 0), t.Input((j,), 1)))

    monkeypatch.setitem(PRIMITIVES, "outer", Outer())
    x = g.input("x", d, encoding="dense")
    x.layout = (d,)
    outer = Tensor("outer", (d, d), layout=(d, d))
    outer.producer = Op("outer", (x, x), outer)
    y = g.input("y", (d, d), encoding="dense")
    y.layout = ("batch", 3, d, d)
    broadcast = g.mul(outer, y)
    broadcast.layout = y.layout
    result = g.mul(broadcast, y)
    values = torch.tensor([1., -1.])
    matrix = interpret(of(outer.producer).defn(outer.producer), outer.producer, [values, values], None, None)
    ones = torch.ones(2, 3, 2, 2)
    assert (matrix * ones * ones).min() == -1
    assert entry_floor(result) is None
    assert entry_floor(outer) is None


def test_opaque_product_is_one_factor_in_either_operand_order(monkeypatch):
    """x * sin(y) is opaque to the pure-product reader even when x has an unprojectable run."""
    from tensor_engine.defn.run import interpret
    from tensor_engine.primitives import PRIMITIVES

    g = Graph()
    d = g.dim("d", base_size=2)
    labels = (t.B, t.Label("wh", t.POSITION, width=2), t.feature(d))
    x, y, z = (g.input(name, d, encoding="dense") for name in "xyz")
    x.layout = y.layout = z.layout = ("batch", 2, 3, d)
    data = torch.arange(12.).reshape(1, 2, 3, 2)

    class Gate(Primitive):
        def defn(self, op):
            a, b = t.Input(labels, 0), t.co("sin", t.Input(labels, 1))
            return t.Defn(t.co("mul", b, a) if op.attrs["reverse"] else t.co("mul", a, b))

    monkeypatch.setitem(PRIMITIVES, "gate", Gate())
    for reverse in (False, True):
        q = g._op("gate", (x, y), (d,), f"q{reverse}", reverse=reverse)
        actual = interpret(of(q.producer).defn(q.producer), q.producer, [data, data], None, None)
        torch.testing.assert_close(actual, data * data.sin())
        square = g.mul(g.mul(q, z, f"p{reverse}"), g.mul(q, z, f"r{reverse}"))
        assert entry_floor(square) == "nonnegative"


def test_unknown_run_lengths_cannot_identify_two_physical_axes(monkeypatch):
    """The shorter input's position is read along different axes when a run binds zero vs one axis."""
    from tensor_engine import Assumptions, solve
    from tensor_engine.defn.run import interpret
    from tensor_engine.exponents import ONE
    from tensor_engine.graph import AVERAGED
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.primitives.mul import Mul

    g = Graph()
    n = g.dim("n", base_size=2)
    d = g.dim("d", base_size=4, width=1)
    f = g.dim("f", base_size=2)
    a, b, s, r = (g.input(name, n, encoding="dense") for name in "absr")
    a.layout, b.layout, s.layout, r.layout = ("batch", 2, n), ("batch", 2, 2, n), (n,), (n,)
    x, y = g.mul(a, s, "x"), g.mul(b, r, "y")
    h = t.Label("h", t.POSITION, width=1)

    class Product(Mul):
        def defn(self, op):
            first = op.attrs["first"]
            labels = (t.B, *((h, t.P) if first else (t.P, h)), t.feature(n))
            return t.Defn(t.co("mul", t.Input(labels, 0), t.Input(labels, 1)),
                          lambda xs, w, ctx: xs[0].unsqueeze(2 if first else 1) * xs[1])

    monkeypatch.setitem(PRIMITIVES, "product", Product())
    factors = [g._op("product", (x, y), (n,), str(first), first=first) for first in (False, True)]
    scores = g.mul(*factors, "scores")
    values = {a: torch.tensor([[[1., 1.], [-1., -1.]]]), b: torch.ones(1, 2, 2, 2),
              s: torch.ones(2), r: torch.ones(2)}
    for op in g.ops:
        args = [values[t] for t in op.inputs]
        values[op.output] = of(op).run(op, args, None, None)
        if op.output in factors:
            torch.testing.assert_close(values[op.output], interpret(of(op).defn(op), op, args, None, None))
    assert values[scores].min() == -1
    assert entry_floor(scores) is None
    v = g.input("v", (n, d), encoding="dense")
    v.layout = ("batch", 2, 2, n, d)
    o = g.route(scores, g.zero(v), n, ONE, "route", eps=1., top_base_size=1)
    copies = g.expand(o, (d, f), "copies", new=(1,))
    second = g.route(o, copies, d, d, "second", normalize=False)
    g.loss(second)
    resolved = solve.resolve_assumptions(g, Assumptions(depth_tied=()))
    assert resolved.init_coherent == ((second, (AVERAGED,)),)


def test_double_transpose_matches_a_direct_read_through_the_average(monkeypatch):
    """P(z, P(y,x)) and x*P(z,y) read the same entries when P transposes its right argument."""
    from tensor_engine import Assumptions, solve
    from tensor_engine.defn.run import interpret
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives import PRIMITIVES
    from tensor_engine.primitives.mul import Mul

    g = Graph()
    n = g.dim("n", base_size=2)
    d = g.dim("d", width=1, base_size=4)
    f = g.dim("f", base_size=2)
    i, j = (t.Label(k, t.POSITION, width=1) for k in ("i", "j"))

    class Transposed(Mul):
        def defn(self, op):
            left = t.Input((t.B, i, j, t.feature(n)), 0)
            right = t.Input((t.B, j, i, t.feature(n)), 1)
            return t.Defn(t.co("mul", left, right), lambda xs, w, ctx: xs[0] * xs[1].transpose(1, 2))

    monkeypatch.setitem(PRIMITIVES, "transposed", Transposed())

    def product(a, b, name):
        p = g._op("transposed", (a, b), (n,), name)
        p.layout = a.layout
        return p

    x, y, z = (g.input(k, n, encoding="dense") for k in "xyz")
    for v in (x, y, z):
        v.layout = ("batch", 2, 2, n)
    values = {v: torch.arange(-4., 4.).reshape(1, 2, 2, 2) + k for k, v in enumerate([x, y, z])}
    s = product(z, y, "s")
    twice = product(z, product(y, x, "q"), "twice")
    direct = g.mul(x, s, "direct")
    scores = g.mul(g.mul(twice, s, "rs"), x, "scores")
    for op in g.ops:
        args = [values[t] for t in op.inputs]
        values[op.output] = of(op).run(op, args, None, None)
        torch.testing.assert_close(values[op.output], interpret(of(op).defn(op), op, args, None, None))
    torch.testing.assert_close(values[twice], values[direct])
    torch.testing.assert_close(values[scores], values[direct].square())
    assert entry_floor(scores) == "nonnegative"
    v = g.input("v", (n, d), encoding="dense")
    v.layout = ("batch", 2, 2, n, d)
    o = g.route(scores, g.zero(v), n, ONE, "route", eps=1., top_base_size=1)
    copies = g.expand(o, (d, f), "copies", new=(1,))
    g.loss(g.route(o, copies, d, d, "second", normalize=False))
    assert solve.resolve_assumptions(g, Assumptions(depth_tied=())).init_coherent == ()


@pytest.mark.parametrize("outer", [None, "abs", "relu"])
def test_rebroadcast_mask_times_zero_cannot_remove_an_average_premise(outer):
    """The staged and joint broadcasts agree on coordinates but 0 * -inf is not a real factor."""
    from tensor_engine import Assumptions, solve
    from tensor_engine.exponents import ONE
    from tensor_engine.graph import AVERAGED

    g = Graph()
    n = g.dim("n", base_size=2)
    d = g.dim("d", width=1, base_size=4)
    f = g.dim("f", base_size=2)
    s, y, z = (g.input(k, n, encoding="dense") for k in "syz")
    s.layout, y.layout, z.layout = (("batch", 2, 2, p, q, n) for p, q in ((1, 1), (1, 3), (4, 3)))
    x = g.keymask(s, "k", "window", count=1)
    stages = g.mul(z, g.mul(x, y, "xy"), "stages")
    joint = g.mul(g.mul(x, z, "xz"), y, "joint")
    result = g.mul(stages, joint, "result")
    scores = g.stop_gradient(result if outer is None else g.act(result, outer), "stop")
    values = {s: torch.ones(1, 2, 2, 1, 1, 2), y: torch.zeros(1, 2, 2, 1, 3, 2), z: torch.ones(1, 2, 2, 4, 3, 2)}
    for op in g.ops:
        values[op.output] = of(op).run(op, [values[t] for t in op.inputs], None, None)
    assert torch.isnan(values[scores]).sum() == 48
    assert entry_floor(scores) is None and entry_floor(scores, "float32") is None
    v = g.input("v", (n, d), encoding="dense")
    v.layout = ("batch", 2, 2, 4, 3, n, d)
    o = g.route(scores, g.zero(v), n, ONE, "route", eps=1., top_base_size=1)
    assert not scalar.divisor(o.producer, of(o.producer).defn(o.producer), [False, True])
    copies = g.expand(o, (d, f), "copies", new=(1,))
    second = g.route(o, copies, d, d, "second", normalize=False)
    g.loss(second)
    assert solve.resolve_assumptions(g, Assumptions(depth_tied=())).init_coherent == ((second, (AVERAGED,)),)

def test_a_real_product_floor_does_not_certify_an_overflowing_dtype():
    """The real identity x²y²z² >= 0 says nothing about an overflow followed by multiplication by zero."""
    from tensor_engine.assumptions import ZERO_PRODUCTS
    from tensor_engine.primitives.base import floor_evidence

    g = Graph()
    d = g.dim("d", base_size=2)
    x, y, z = (g.input(k, d, encoding="dense") for k in "xyz")
    a, b, c = g.mul(x, y), g.mul(y, z), g.mul(z, x)
    product = g.mul(g.mul(a, b), c)
    values = {t: torch.full((2, 2, 2), v, dtype=torch.float32) for t, v in zip((x, y, z), (1e20, 1e20, 0.))}
    for op in g.ops:
        values[op.output] = of(op).run(op, [values[t] for t in op.inputs], None, None)
    assert torch.isnan(values[product]).all()
    assert entry_floor(product, "float32") is None
    assert entry_floor(product) == "nonnegative"
    assert ZERO_PRODUCTS in floor_evidence(product).stated
    # The guard consumes that conditional sign via the offset. The producer alone need not read it.
    root = g.act(g.offset(product, "shift", 1.), "sqrt").producer
    assert ZERO_PRODUCTS in of(root).stated(root)


def test_product_sign_and_capture_are_unavailable_without_the_core(monkeypatch):
    from tensor_engine.capture import Law, input_laws
    from tensor_engine.exponents import ONE

    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    square = g.mul(x, x, "square")
    monkeypatch.setattr(core, "_LIB", None)
    assert entry_floor(square) is None
    assert input_laws(g, {k: ONE for k in g.tensors})["square"] is Law.UNKNOWN


def test_overflow_is_not_certified_by_respelled_square(monkeypatch):
    """Both square spellings overflow before sin, so abs cannot promise a concrete float32 floor."""
    from tensor_engine.defn.run import interpret
    from tensor_engine.primitives import PRIMITIVES

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")

    class Square(Primitive):
        def defn(self, op):
            return t.Defn(t.co("sq", t.Input((t.B, t.P, t.feature(d)), 0)))

    monkeypatch.setitem(PRIMITIVES, "unary_square", Square())
    values = torch.full((1, 1, 2), 1e20)
    for square in (g.mul(x, x), g._op("unary_square", (x,), (d,), "unary")):
        result = g.act(g.act(square, "sin"), "abs")
        op = square.producer
        executed = interpret(of(op).defn(op), op, [values] * len(op.inputs), None, None)
        assert executed.sin().abs().isnan().all()
        assert entry_floor(result, "float32") is None


def test_a_positive_floor_survives_two_root_guards():
    g = Graph()
    x = g.input("x", g.dim("d", base_size=2), encoding="dense")
    first = g.act(g.offset(g.act(x, "relu"), "shift", 1.), "sqrt", "first")
    assert entry_floor(first) == "positive"
    assert entry_floor(g.act(first, "sqrt", "second")) == "positive"


@pytest.mark.parametrize("selected", [False, True])
def test_an_ordinary_product_sign_reaches_the_final_divisor_premises(selected):
    """Independent ReLUs yield a sign without repeated factors. A root or a selected sum reads it."""
    from tensor_engine.assumptions import ZERO_PRODUCTS
    from tensor_engine.objectives import MSE

    g = Graph()
    d = g.dim("d", base_size=4, width=1)
    i = g.dim("in", base_size=4)
    members = g.dim("members", base_size=4) if selected else d
    a, b, c = (g.act(g.linear(g.input(k, i, encoding="dense"), members, "W" + k), "relu") for k in "xyz")
    product = g.mul(g.mul(a, b), c)
    assert entry_floor(product) == "nonnegative"
    if selected:
        values = g.linear(g.input("v", i, encoding="dense"), (members, d), "values")
        out = g.route(product, values, members, g.dim("top", base_size=2), "route", eps=1.)
    else:
        out = g.act(g.offset(product, "shift", 1.), "sqrt")
    assert of(out.producer).divisor_nonzero(out.producer, [False] * len(out.producer.inputs))
    assert ZERO_PRODUCTS in of(out.producer).stated(out.producer)
    g.loss(g.linear(out, g.dim("out", base_size=2), "head"), MSE)
    result = derive_for(g, ADAM)
    assert not result.issues and not result.unsound and not result.violations
    assert ZERO_PRODUCTS in result.stated


def test_unread_square_sign_does_not_charge_the_derivation():
    from tensor_engine.assumptions import ZERO_PRODUCTS
    from tensor_engine.objectives import MSE

    g = Graph()
    h = _projection(g)
    square = g.mul(h, h)
    assert entry_floor(square) == "nonnegative"
    g.loss(g.linear(square, g.dim("out", base_size=2), "head"), MSE)
    result = derive_for(g, ADAM)
    assert not result.issues and not result.unsound and not result.violations
    assert ZERO_PRODUCTS not in result.stated
