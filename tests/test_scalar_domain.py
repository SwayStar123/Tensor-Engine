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


_EPS = "const 0x119799812DEA11 0x100000000000000000000000 0"
_NORM = ["in 0 _ 0 0 0", "co sq 1 0", "red mean 1 2 1 0 1 1 1 1", _EPS, "co add 2 2 3", "co rsqrt 1 4", "co mul 2 0 5"]
_GATED = ["in 0 _ 0 0 0", "param 1 1 0", "co mul 2 0 1", "co sq 1 2", "red mean 1 2 1 0 1 1 1 3", _EPS, "co add 2 4 5",
          "co rsqrt 1 6", "co mul 2 2 7"]
_WINDOW = ["in 0 _ 0 0 0", "red max 1 0 1 0 1 1 1 0", "co sub 2 0 1", "co exp 1 2", "red sum 1 0 1 0 1 1 1 3",
           "co div 2 3 4", "in 1 _ 0 0 0", "in 2 positive 0 0 0", "co div 2 6 7", "co mul 2 5 8",
           "red sum 1 0 1 0 1 1 1 9"]


def _program(arity, count, nodes, labels):
    return f"{arity} {count} {len(nodes)} {' '.join(nodes)} {' '.join(labels)}"


def _reply(z, program):
    return core.request(f"scalar exact {z} {program} 0 0 0 0").split()[1:4]   # safe, floor, dominated


@pytest.mark.parametrize("divisor, stream, safe", [("0", "co div 2 0 1", "0"), ("2", "co div 2 0 1", "1"),
                                                   ("0", "co reciprocal 1 1", "0")])
def test_a_fold_stream_dividing_by_zero_is_unsafe(divisor, stream, safe):
    """`Primitive.divisor_nonzero` guards every division, not only the root's operands: a fold's stream counts."""
    nodes = ["const 1 1 0", f"const {divisor} 1 0", stream, "const 1 1 0", "fold 2 3 2"]
    assert _reply("0", _program(0, 0, nodes, ["0"] * 5))[0] == safe


@pytest.mark.parametrize("wrap", [["patch 1 2"], ["const 1 1 0", "co where 3 3 2 2"], ["loop 2 2 2"]])
def test_a_zero_product_stays_a_zero_slice_through_a_broadcast_where_or_loop(wrap):
    """`Primitive.eps_dominated`: an RMS norm of a broadcast, `where` or loop of a product with a zero input is set by
    its eps (the product's sign forgets the zero; its zero slice must not)."""
    l3, l2 = "3 0 1 2", "2 0 1"
    x = 2 + len(wrap)
    norm = [f"co sq 1 {x}", f"red mean 1 2 1 0 1 1 1 {x + 1}", _EPS, f"co add 2 {x + 2} {x + 3}",
            f"co rsqrt 1 {x + 4}", f"co mul 2 {x} {x + 5}"]
    labels = [l3, l3, l3, *(["0", l3] if len(wrap) == 2 else [l3]), l3, l2, "0", l2, l2, l3]
    program = _program(2, 3, ["in 0 _ 0 0 0", "in 1 _ 0 0 0", "co mul 2 0 1", *wrap, *norm], labels)
    assert _reply("2 1 0", program)[2] == "1" and _reply("2 0 0", program)[2] == "0"


@pytest.mark.parametrize("arity, nodes, zero, nonzero", [
    (1, ["in 0 _ 0 0 0", "fold 2 0 0", "clamp 1 1000000 1 1"], "1 1", None),
    (1, ["in 0 _ 0 0 0", "co negative 1 0", "clamp 1 1000000 1 1"], "1 1", "1 0"),
    (2, ["in 0 _ 0 0 0", "in 1 _ 0 0 0", "square 2 0 1", "clamp 1 1000000 1 2"], "2 0 1", "2 0 0")])
def test_a_clamp_of_a_fold_stream_a_sign_step_or_a_shared_product_is_eps_set(arity, nodes, zero, nonzero):
    """`Primitive.eps_dominated`: a fold's own stream may be zero; a sign step and either shared-product factor keep a
    zero input's slice."""
    program = _program(arity, 1, nodes, ["1 0"] * len(nodes))
    assert _reply(zero, program)[2] == "1"
    assert nonzero is None or _reply(nonzero, program)[2] == "0"


def _zero_norm(g):
    return g.norm(_projection(g, True), "n", eps=1e-8)


def _zero_partial_read(g):
    """A depth read: its key RMS norm sits under a softmax and a contraction (no floor at its root)."""
    h = _projection(g)
    stack = g.depth_stack(g.act(h, "relu"), "stack", Mono.of(depth=1))
    return g.depth_read(stack, "mix", partial=g.linear(h, h.dims, "partial", zero_init=True))


@pytest.mark.parametrize("build", [_zero_norm, _zero_partial_read])
def test_an_eps_op_with_a_zero_input_read_as_not_eps_set_states_zero_slice_tracking(build, monkeypatch):
    """`ZERO_SLICES_TRACKED`: an op with an epsilon normaliser anywhere and a zero input that `eps_dominated` reports
    not eps-set rests on the core's zero-slice tracking; the real core reports both set, and nothing is stated."""
    from tensor_engine import derive
    g = Graph()
    y = build(g)
    g.loss(g.linear(y, g.dim("out"), "head"))

    def stated():
        return [s.at for s in derive(g).stated if s.name == "zero slices tracked"]
    assert stated() == []
    monkeypatch.setattr(type(of(y.producer)), "eps_dominated", lambda self, op, z: False)
    assert stated() == [(y.name,)]


def test_a_normaliser_set_by_its_eps_is_dominated_anywhere_in_the_program():
    """`Primitive.eps_dominated` at a zero input: a normaliser behind a `where`, or of a product with the input."""
    l3, l2 = "3 0 1 2", "2 0 1"
    behind = _program(1, 3, [*_NORM, "const 0 1 0", "co where 3 0 6 7"], [l3, l3, l2, "0", l2, l2, l3, "0", l3])
    gated = _program(1, 3, _GATED, [l3, "1 2", l3, l3, l2, "0", l2, l2, l3])
    for program in (behind, gated):
        assert _reply("1 1", program)[2] == "1" and _reply("1 0", program)[2] == "0"


@pytest.mark.parametrize("zeros, data, safe", [
    ("3 0 0 1", "co div 2 6 7", "0"), ("3 0 0 0", "co div 2 6 7", "1"), ("3 0 0 0", "co reciprocal 1 6", "0"),
    ("3 0 0 0", "co reciprocal 1 2", "0"), ("3 0 0 0", "co log 1 5", "0"), ("3 0 0 0", "co reciprocal 1 4", "0")])
def test_a_weighted_window_guards_its_data_under_the_zero_flags(zeros, data, safe):
    """`scalar.window`'s answer is every node's own guard: the data dividing by a zero input, a reciprocal (of an input,
    of x - max x or of the row sum) or the log of the weight is unsafe, even read from the row's computation."""
    kq, q = "2 0 1", "1 1"
    program = _program(3, 2, [*_WINDOW[:8], data, *_WINDOW[9:]], [kq, q, kq, kq, q, kq, kq, kq, kq, kq, q])
    assert core.request(f"scalar.window {zeros} {program} 3 0 0 0 0 11 {' '.join(['0'] * 11)}") == f"ok {safe}"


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


def _powers(y):
    op = y.producer
    return scalar.powers(op, of(op).defn(op).out)


def test_a_factor_repeated_through_a_broadcast_product_is_a_repeat():
    """u * c * c and u * (c * c), c broadcast over the positions, are one product: c twice, u once."""
    g = Graph()
    d = g.dim("d", width=1)
    u, c = g.input("u", d, encoding="dense"), g.input("c", d, encoding="dense")
    u.layout, c.layout = ("batch", 3, d), ("batch", 1, d)
    assert _powers(g.mul(g.mul(u, c), c, "twice")) == _powers(g.mul(u, g.mul(c, c), "once")) == (True, False)


@pytest.mark.parametrize("reverse", [False, True])
def test_nested_broadcasts_keep_an_odd_factor_in_either_operand_order(reverse):
    """x once in u and twice in v, through three broadcast levels: u * v * c * c is x^3 a^2 b^2 c^2, negative here."""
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
    w = g.mul(g.mul(g.mul(v, u) if reverse else g.mul(u, v), c), c)
    for op in g.ops:
        values[op.output] = of(op).run(op, [values[t] for t in op.inputs], None, None)
    assert values[w].max() < 0
    assert _powers(w) == (True, False)
    assert entry_floor(w) is None


def test_one_entry_read_through_different_peers_merges():
    """c broadcast against a peer of int extent and one of Dim extent is one entry of c: (u c)(u2 c)(u u2) is a square."""
    g = Graph()
    d, p = g.dim("d", width=1), g.dim("p", base_size=3)
    u, u2, c = (g.input(name, d, encoding="dense") for name in ("u", "u2", "c"))
    u.layout, u2.layout, c.layout = ("batch", 3, d), ("batch", p, d), ("batch", 1, d)
    square = g.mul(g.mul(g.mul(u, c), g.mul(u2, c)), g.mul(u, u2))
    assert _powers(square) == (True, True)
    assert entry_floor(square) == "nonnegative"


def test_an_outer_product_does_not_square_distinct_coordinates(monkeypatch):
    """x[i] * x[j] reads two entries of x: negative for x = (1, -1), also broadcast and multiplied by y twice."""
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
    assert _powers(outer) == (False, False)
    assert _powers(result) == (True, False)
    assert entry_floor(outer) is None and entry_floor(result) is None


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


@pytest.mark.parametrize("shift", ["sigmoid", "softplus", "offset"])
def test_a_layernorm_centres_a_uniform_value_to_zero(shift):
    """W1 = 0 makes sigmoid(h) = 1/2, softplus(h) = log 2 (no exact value) or h + 1 one value at every entry: LayerNorm
    centres it to 0, so W2's gradient is zero at step 1 and the norm's Jacobian is (I - 11^T / n) / sqrt(eps)."""
    torch.manual_seed(0)
    x, w2 = torch.randn(8, 16), torch.randn(4, 32, requires_grad=True)
    w1 = torch.zeros(32, 16, requires_grad=True)
    h = x @ w1.T
    shifted = {"sigmoid": torch.sigmoid, "softplus": torch.nn.functional.softplus, "offset": lambda v: v + 1}[shift](h)
    ln = torch.nn.functional.layer_norm(shifted, (32,))
    ((ln @ w2.T) * torch.randn(8, 4)).sum().backward()
    assert not ln.any() and not w2.grad.any() and w1.grad.any()
    g = Graph()
    h = _projection(g, True)
    shifted = g.offset(h, "shift", value=1.0) if shift == "offset" else g.act(h, shift, "shift")
    g.loss(g.linear(g.norm(shifted, "ln", kind="layer", gain=False), g.dim("out"), "W2"))
    found = onset(g, strict=False)
    assert (found.update, found.nonzero["ln"], found.eps_dominated) == ({"W": 1, "W2": 2}, 1, ["ln"])
