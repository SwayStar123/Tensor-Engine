"""The native reader against executed Defn values. A floor never licenses exact invariance."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Graph, core
from tensor_engine.defn import reads, term as t
from tensor_engine.defn.run import interpret
from tensor_engine.primitives import of
from tensor_engine.primitives.base import spanned

CTX = SimpleNamespace(dtype=torch.float64)
X = torch.tensor([[-2., 1., 3., -4.], [1., -3., 2., 5.]], dtype=CTX.dtype)
Y = torch.tensor([[2., 3., 4., 1.], [4., 1., 3., 2.]], dtype=CTX.dtype)
SCALES = (0.25, 3.)


def unary():
    g = Graph()
    d = g.dim("features", base_size=X.size(1))
    op = g.act(g.input("x", d, encoding="dense"), "relu").producer
    return op, t.Input((t.B, t.feature(d)), 0)


def check(op, definition, xs, w=None):
    degrees = core.degrees(op, definition)
    assert degrees is not None and len(degrees.inputs) == len(xs)
    assert all(isinstance(d, Fraction) for d in degrees.inputs)
    if w is not None:
        assert isinstance(degrees.parameter, Fraction)
    base = interpret(definition, op, xs, w, CTX)
    assert base.isfinite().all() and base.any()
    for c in SCALES:
        for i, d in enumerate(degrees.inputs):
            scaled = list(xs)
            scaled[i] = c * xs[i]
            actual = interpret(definition, op, scaled, w, CTX)
            torch.testing.assert_close(actual, c ** float(d) * base)
        if w is not None:
            actual = interpret(definition, op, xs, c * w, CTX)
            torch.testing.assert_close(actual, c ** float(degrees.parameter) * base)


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_shipped_norm_off_constant_rows(kind):
    g = Graph()
    x = g.input("x", g.dim("features", base_size=X.size(1)), encoding="dense")
    op = g.norm(x, "gain", kind=kind, eps=0.).producer
    check(op, of(op).defn(op), [X], Y[0])


def test_normalizers_by_different_statistics_and_operand_orders():
    op, x = unary()
    axis = x.labels[1:]
    mean_abs = t.red("mean", axis, t.co("abs", x))
    max_abs = t.red("max", axis, t.co("max", x, t.co("neg", x)))
    fourth = t.red("mean", axis, t.co("pow", x, t.Const((), 4)))
    rms = t.red("mean", axis, t.co("mul", x, x))
    for y in (t.co("div", x, mean_abs), t.co("mul", t.co("reciprocal", max_abs), x),
              t.co("div", x, t.co("pow", fourth, t.Const((), 0.25))),
              t.co("mul", t.co("rsqrt", rms), x), t.co("div", x, t.co("sqrt", rms))):
        check(op, t.Defn(y), [X])


def test_shared_input_gate_and_contraction():
    op, x = unary()
    gate = t.co("leaky_relu@0.125", t.Stop(x))
    product = t.co("mul", gate, t.co("relu", x))
    for _ in range(25):  # Shared nodes, not a 2**25-node tree.
        product = t.co("add", product, product)
    check(op, t.Defn(product), [X])
    check(op, t.Defn(t.ein((t.B,), gate, x, x)), [X])


def test_separate_rational_powers():
    g = Graph()
    d = g.dim("channels", base_size=X.size(1))
    op = g.mul(*(g.input(name, d, encoding="dense") for name in ("left", "right"))).producer
    x, y = (t.Input((t.B, t.feature(d)), i) for i in range(2))
    out = t.co("div", t.co("sq", x), t.co("sqrt", y))
    check(op, t.Defn(out), [X, Y])


def test_logits_are_not_scale_invariant():
    op, x = unary()
    for out in (t.co("exp", x), t.softmax(x, x.labels[1]), t.co("add", x, t.co("sq", x))):
        definition = t.Defn(out)
        assert core.degrees(op, definition).inputs == (None,)
        a, b = [interpret(definition, op, [c * X], None, CTX) for c in SCALES]
        assert not torch.allclose(a, b)


@pytest.mark.parametrize("reverse", [False, True])
def test_floor_interpolates_instead_of_granting_a_gauge(reverse):
    op, x = unary()
    s = t.red("mean", x.labels[1:], t.co("sq", x))
    eps = 0.75
    terms = (s, t.Const((), eps))
    floor = t.co("add", *(reversed(terms) if reverse else terms))
    out = t.co("mul", x, t.co("rsqrt", floor))
    definition = t.Defn(out)
    result, = core.degrees(op, definition).inputs
    assert isinstance(result, core.FloorDegree)
    nodes = t.walk(out)
    # Each branch extracts the character of one addend, leaving its edge unshifted.
    assert not result.signal.shifts[nodes.index(floor)][int(reverse)]
    assert not result.dominant.shifts[nodes.index(floor)][int(not reverse)]
    stat = X.square().mean(dim=1, keepdim=True)
    for c in SCALES:
        actual = interpret(definition, op, [c * X], None, CTX)
        assert not torch.allclose(actual, interpret(definition, op, [X], None, CTX))
        for branch in (result.signal, result.dominant):
            left, right = branch.shifts[nodes.index(floor)]
            a, b = (right, left) if reverse else (left, right)
            adjusted = X / (c ** float(a) * stat + c ** float(b) * eps).sqrt()
            torch.testing.assert_close(actual, c ** float(branch.degree) * adjusted)


def test_product_character_requires_no_unproved_cardinality():
    op, x = unary()
    for over in (x.labels[1:], (t.B,)):
        # Even a fixed graph extent is not a proof of the executed operand grid.
        assert core.degrees(op, t.Defn(t.red("prod", over, x))).inputs == (None,)
        sign = t.co("div", x, t.co("abs", x))
        check(op, t.Defn(t.red("prod", over, sign)), [X])


def test_product_count_never_uses_a_resized_labels_original_extent():
    op, x = unary()
    axis = x.labels[1]
    for shorter in (t.Gat(axis, axis, (0, 1)), t.Mod(axis, axis, extent=2)):
        z = t.co("abs", t.move(x.labels, shorter, x))
        product = t.Defn(t.red("prod", (axis,), z))
        assert core.degrees(op, product).inputs == (None,)
        a, b = [interpret(product, op, [c * X], None, CTX) for c in (1, 2)]
        torch.testing.assert_close(b, 4 * a)


def test_packed_roll_and_wide_join():
    op, _ = unary()
    a, b = (t.Label(k, t.FEATURE, extent=2) for k in ("a", "b"))
    ab = t.Label("ab", t.FEATURE, extent=4, packed=(a, b))
    x = t.Input((t.B, ab), 0)
    rolled = t.move(x.labels, t.Mod(ab, ab, shift=1), x)
    check(op, t.Defn(rolled), [X])

    def join(n):
        return t.Defn(t.move(x.labels, t.Cat(ab), *([x] * n)))

    check(op, join(64), [X])
    assert core.degrees(op, t.Defn(t.red("prod", (ab,), join(2).out))).inputs == (None,)
    sizes = [len(reads.valued(op, join(n), "degrees")[0].split()) for n in (32, 64)]
    assert sizes[1] <= 2 * sizes[0]


def test_power_degree_round_trips_above_the_decimal_digit_limit():
    op, x = unary()
    out = t.co("abs", x)
    for _ in range(15):
        out = t.co("pow", out, t.Const((), 1.e-300))
    assert core.degrees(op, t.Defn(out)).inputs == (Fraction(1.e-300) ** 15,)


def test_move_and_selection_at_fixed_draw():
    op, x = unary()
    axis = x.labels[1]
    moved = t.move(x.labels, t.Mod(axis, axis, shift=1), x)
    draw = t.Draw(x.labels, lambda _, like: Y.to(like))
    mask = t.Sel(x.labels, draw, axis, 2)
    check(op, t.Defn(t.co("mul", moved, mask)), [X])
    assert core.degrees(op, t.Defn(t.Sel(x.labels, x, axis, 2))).inputs == (None,)


def test_grouped_and_joined_values_keep_a_common_degree_only():
    op, x = unary()
    axis = x.labels[1]
    grouped = t.red("mean", (axis,), x, groups=2)
    other_read = t.Input(x.labels, 0)
    joined = t.Label("joined", t.ENTRIES)
    ix = t.Cat(joined, (axis, axis))
    check(op, t.Defn(t.move((t.B, joined), ix, grouped, other_read)), [X])
    different = t.move((t.B, joined), ix, grouped, t.co("sq", other_read))
    assert core.degrees(op, t.Defn(different)).inputs == (None,)


def test_nonzero_padding_is_not_a_linear_move():
    op, x = unary()
    axis = x.labels[1]
    out = t.Label("padded", t.ENTRIES)
    for mode in ("zeros", "reflect", "circular", "replicate"):
        moved = t.move((t.B, out), t.Aff(axis, out, lo=1, mode=mode), x)
        check(op, t.Defn(moved), [X])
    padded = t.move((t.B, out), t.Aff(axis, out, lo=1, fill=1.), x)
    assert core.degrees(op, t.Defn(padded)).inputs == (None,)


def test_no_core_does_not_claim_homogeneity(monkeypatch):
    op, x = unary()
    monkeypatch.setattr(core, "_LIB", None)
    assert core.degrees(op, t.Defn(x)) is None
    assert not core.ray(op, t.Defn(x), 0, ())


def test_ray_is_local_to_its_kept_labels():
    op, x = unary()
    b, f = x.labels
    for how in ("mean", "max"):
        def gauge(axis):
            return t.Defn(t.co("div", x, t.red(how, (axis,), t.co("abs", x))))
        local, across = gauge(f), gauge(b)
        assert core.ray(op, local, 0, (b,))
        assert not core.ray(op, across, 0, (b,))
        assert core.ray(op, across, 0, ())
        z = X / X.square().mean(dim=1, keepdim=True).sqrt()
        for d in (local, across):
            same = torch.allclose(*(interpret(d, op, [v], None, CTX) for v in (X, z)))
            assert same == core.ray(op, d, 0, (b,))


def test_long_shared_dag():
    op, x = unary()
    y = x
    for _ in range(4096):
        y = t.co("max", y, y)
        y = t.move(x.labels, t.Mod(x.labels[1], x.labels[1], shift=1), y)
    assert core.degrees(op, t.Defn(y)) == core.degrees(op, t.Defn(x))


def test_group_index_and_clamp_are_part_of_the_row_contract():
    op, x = unary()
    axis = x.labels[1:]
    s = t.red("sum", axis, t.co("sq", x), groups=2)
    root = t.co("sqrt", s)

    def ratio(floor):
        return t.Defn(t.co("div", x, t.co("clamp", root, attr=floor)))

    check(op, ratio(0.), [X])
    assert core.ray(op, ratio(0.), 0, (t.B,))
    assert not core.ray(op, ratio(0.), 0, axis)
    assert not core.ray(op, ratio(10.), 0, (t.B,))
    assert core.degrees(op, ratio(10.)).inputs == (None,)


def test_masked_max_is_not_a_free_reduction():
    op, x = unary()
    eligible = t.co("relu", x)
    masked = t.red("max", x.labels[1:], x, first=eligible)
    assert core.degrees(op, t.Defn(masked)).inputs == (None,)


def test_declared_label_size_is_not_an_input_shape_contract():
    g = Graph()
    d = g.dim("growing", width=1, base_size=8)
    op = g.act(g.input("x", d, encoding="dense"), "relu").producer
    x = t.Input((t.B, t.feature(d, extent=2)), 0)
    product = t.Defn(t.red("prod", x.labels[1:], x))
    assert core.degrees(op, product).inputs == (None,)
    row = torch.ones(1, d.base_size, dtype=CTX.dtype)
    actual = interpret(product, op, [2 * row], None, CTX)
    torch.testing.assert_close(actual, (2 * row).prod(dim=1))


def test_multi_axis_suffix_can_displace_a_product_axis():
    g = Graph()
    d, e = g.dim("d", base_size=2), g.dim("e", base_size=3)
    op = g.act(g.input("x", (d, e), encoding="dense"), "relu").producer
    # The last label absorbs both features, so the preceding label binds positions.
    x = t.Input((t.B, t.feature(d), t.Label("wide", t.FEATURE, e, width=2)), 0)
    product = t.Defn(t.red("prod", x.labels[1:2], x))
    data = torch.ones((1, 4, 2, 3), dtype=CTX.dtype)
    torch.testing.assert_close(interpret(product, op, [data * 2], None, CTX), (data * 2).prod(dim=1))
    assert core.degrees(op, product).inputs == (None,)


def test_differential_reduces_to_its_shape_witness_before_a_product():
    from tensor_engine.defn.diff import Differential

    op, x = unary()
    f = x.labels[1]
    one = t.move(x.labels, t.Gat(f, f, (0,)), x)
    z = Differential(x.labels, (x,), like=one)
    check(op, t.Defn(t.ein(x.labels, x)), [X])
    assert core.degrees(op, t.Defn(z)).inputs == (None,)
    out = t.Defn(t.red("prod", (f,), z))
    torch.testing.assert_close(interpret(out, op, [2 * X], None, CTX), (2 * X).sum(dim=1))
    assert core.degrees(op, out).inputs == (None,)


@pytest.mark.parametrize("target", ["member", "family", "executor"])
def test_a_replacement_executor_does_not_inherit_the_activation_character(monkeypatch, target):
    from dataclasses import replace
    from tensor_engine import torch_ops
    from tensor_engine.activations import ACTIVATIONS

    op, x = unary()
    name = "relu" if target == "executor" else "leaky_relu@0.25"
    y = t.co(name, x)
    ratio = t.Defn(t.co("div", y, x))
    check(op, t.Defn(y), [X])
    assert core.ray(op, ratio, 0, (t.B,))

    if target == "executor":
        monkeypatch.setitem(torch_ops.ACTIVATIONS, name, torch.tanh)
    elif target == "member":
        monkeypatch.setitem(ACTIVATIONS, name, ACTIVATIONS["tanh"])
    else:
        decl = ACTIVATIONS["leaky_relu"]
        parameter = replace(decl.parameter, member=lambda _: ACTIVATIONS["tanh"])
        monkeypatch.setitem(ACTIVATIONS, "leaky_relu", replace(decl, parameter=parameter))
    torch.testing.assert_close(interpret(ratio, op, [X], None, CTX), X.tanh() / X)
    assert core.degrees(op, t.Defn(y)).inputs == (None,)
    assert not core.ray(op, ratio, 0, (t.B,))


def test_a_tensor_attribute_is_not_a_scalar_instruction():
    g = Graph()
    d = g.dim("unit", base_size=1)
    op = g.act(g.input("x", d, encoding="dense"), "relu").producer
    x = t.Input((t.B, t.feature(d)), 0)
    unit = t.co("div", x, x)
    z = t.co("clamp", unit, attr=torch.arange(1., 5., dtype=CTX.dtype))
    data = torch.ones((2, 1), dtype=CTX.dtype)
    product = t.Defn(t.red("prod", x.labels[1:], t.co("mul", x, z)))
    check(op, t.Defn(t.co("clamp", unit, attr=2.)), [data])
    assert core.degrees(op, t.Defn(z)).inputs == (None,)
    actual = [interpret(product, op, [v * data], None, CTX) for v in (1, 2)]
    torch.testing.assert_close(actual[1], 2 ** z.attr.numel() * actual[0])
    assert core.degrees(op, product).inputs == (None,)
    assert not core.ray(op, t.Defn(z), 0, (t.B,))


def test_callable_numeric_floor_is_not_a_literal():
    class Floor(float):
        def __call__(self, ctx):
            return 1.

    op, x = unary()

    def ratio(q):
        return t.Defn(t.co("div", x, t.co("add", x, t.Const((), q))))

    assert core.ray(op, ratio(0.), 0, (t.B,))
    for floor in (Floor(0.), Floor(-float("inf"))):
        out = ratio(floor)
        actual = [interpret(out, op, [v * Y], None, CTX) for v in (1, 2)]
        assert not torch.allclose(*actual)
        assert isinstance(core.degrees(op, out).inputs[0], core.FloorDegree)
        assert not core.ray(op, out, 0, (t.B,))


def test_unregistered_family_member_is_not_a_scalar_law():
    op, x = unary()
    y = t.co("leaky_relu@2", x)
    assert core.degrees(op, t.Defn(y)).inputs == (None,)
    assert not core.ray(op, t.Defn(t.co("div", y, x)), 0, (t.B,))


def test_malformed_family_option_names_why_its_law_is_unavailable():
    from tensor_engine.defn.linear_step import step_rule
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.step_constants import Stat

    op, x = unary()
    y = t.co("leaky_relu@invalid", x)
    reason = "leaky_relu@invalid.*float"
    with pytest.warns(RuntimeWarning, match=reason):
        assert core.degrees(op, t.Defn(y)).inputs == (None,)
    with pytest.warns(RuntimeWarning, match=reason):
        assert not core.ray(op, t.Defn(t.co("div", y, x)), 0, (t.B,))
    with pytest.raises(FirstStepRefused, match=reason):
        step_rule(t.Defn(y), op, [Stat(1.)], SimpleNamespace(ctx=CTX))


def test_reductions_preserve_exactly_the_unreduced_labels():
    g = Graph()
    d, e = g.dim("d", base_size=2), g.dim("e", base_size=3)
    op = g.act(g.input("x", (d, e), encoding="dense"), "relu").producer
    f, h = t.features((d, e))
    x = t.Input((t.B, f, h), 0)
    data = torch.ones((1, 2, 3), dtype=CTX.dtype)

    good = t.red("sum", (f,), x)
    check(op, t.Defn(good), [data])
    assert core.degrees(op, t.Defn(t.red("prod", (h,), good))).inputs == (None,)
    assert core.ray(op, t.Defn(t.co("div", x, good)), 0, (h,))

    bad = t.Red((t.B, f), "sum", (f,), x)  # f was removed; the surviving axis is h.
    assert core.degrees(op, t.Defn(bad)).inputs == (None,)
    product = t.Defn(t.red("prod", (f,), bad))
    ratio = t.Defn(t.co("div", x, t.red("sum", (f,), bad)))
    torch.testing.assert_close(interpret(product, op, [data], None, CTX), data.sum(1).prod(1))
    changed = data.clone()
    changed[:, :, 0] *= 2
    assert not torch.equal(*(interpret(ratio, op, [z], None, CTX)[:, :, 1] for z in (data, changed)))
    assert core.degrees(op, product).inputs == (None,)
    assert not core.ray(op, ratio, 0, (h,))


def test_a_subclass_cannot_promise_its_stored_literal():
    class Offset(t.Const):
        def resolve(self, ctx):
            return self.value + 1.

    op, x = unary()
    out = t.Defn(t.co("div", x, t.co("add", x, Offset((), 0.))))
    torch.testing.assert_close(interpret(out, op, [Y], None, CTX), Y / (Y + 1.))
    assert core.degrees(op, out).inputs == (None,)
    assert not core.ray(op, out, 0, (t.B,))


def test_singleton_gather_broadcasts_its_only_read():
    op, x = unary()
    f = x.labels[1]
    one = t.move(x.labels, t.Gat(f, f, (1,)), x)
    out = t.Defn(t.co("add", x, one))
    torch.testing.assert_close(interpret(out, op, [X], None, CTX), X + X[:, 1:2])
    check(op, out, [X])


def test_a_coordinate_table_on_a_resized_grid_is_fixed_data():
    """The degrees wire reads a predicate as fixed data on its labels, never by recomputing it on a resized grid."""
    op, x = unary()
    f = x.labels[1]
    one = t.move(x.labels, t.Gat(f, f, (1,)), x)
    unit = t.co("div", one, one)
    out = t.Defn(t.co("mul", x, t.co("add", unit, t.coord(f))))
    check(op, out, [X])


def test_one_slot_cannot_supply_two_incompatible_coordinate_maps():
    op, x = unary()
    f = x.labels[1]
    p, q, r, s = (t.Label(k, t.POSITION, width=n) for k, n in zip("pqrs", (2, 1, 1, 2)))
    a = t.Input((t.B, p, q, f), 0)
    b = t.Input((t.B, r, s, f), 0)
    data = torch.ones((1, 2, 2, 2, X.size(-1)), dtype=CTX.dtype)
    data[0, 1, 0, 0] = -1.
    out = t.Defn(t.co("mul", a, b))
    actual = interpret(out, op, [data], None, CTX)
    assert actual[0, 0, 1, 0, 0, 1, 0, 0] == -1.
    assert core.degrees(op, out).inputs == (None,)


def test_broadcasts_project_each_physical_axis_of_a_label_independently():
    from itertools import combinations

    p = t.Label("p", t.POSITION, width=3)
    xs = [t.Input((p,), i) for i in range(3)]
    vectors = [torch.tensor([1., -1.], dtype=CTX.dtype).view(shape)
               for shape in [(2, 1, 1), (1, 2, 1), (1, 1, 2)]]
    signs = [t.co("div", x, t.co("abs", x)) for x in xs]
    products = [t.co("mul", x, y) for x, y in combinations(signs, 2)]
    out = t.Const((), 1.)
    for term in signs + products:
        out = t.co("add", out, t.co("sq", t.red("sum", (p,), term)))
    op = SimpleNamespace(inputs=xs)
    definition = t.Defn(out)
    torch.testing.assert_close(interpret(definition, op, vectors, None, CTX), vectors[0].new_tensor(1.))
    check(op, definition, vectors)
    ratio = t.Defn(products[0])
    assert core.ray(op, ratio, 0, ())
    assert not core.ray(op, ratio, 0, (p,))  # Other carriers may expand this fibre.


def test_a_norm_needs_a_nonempty_set_of_reduced_axes():
    from tensor_engine.graph import Reduction

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    scalar = g.input("scalar", (), encoding="dense")
    for source, over in [(x, Reduction.of(g, (), "empty")), (scalar, None)]:
        with pytest.raises(ValueError, match="at least one reduced axis"):
            g.norm(source, "bad", gain=False, over=over, eps=0.)
    op = g.norm(x, "ok", gain=False, over=(d,), eps=0.).producer
    p = of(op)
    definition = p.defn(op)
    data = torch.ones((1, 2, 2), dtype=CTX.dtype)
    changed = data.clone()
    changed[:, 0] *= 2
    assert core.ray(op, definition, 0, definition.out.labels[:-1])
    expected = p.run(op, [data], None, CTX)
    for row in (data, changed):
        torch.testing.assert_close(p.run(op, [row], None, CTX), expected)
        torch.testing.assert_close(interpret(definition, op, [row], None, CTX), expected)


def test_explicit_norm_axes_are_only_valid_at_the_declared_rank():
    from tensor_engine.graph import Reduction

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding="dense")
    data = torch.ones((1, 2, 2), dtype=CTX.dtype)

    def norm(rank):
        over = Reduction.of(g, (d,), "stat", executed=((rank - 1,), rank))
        return g.norm(x, f"probe_{rank}", gain=False, over=over, eps=0.).producer

    flat, rows = norm(2), norm(3)
    with pytest.raises(ValueError, match="requires rank 2"):
        of(flat).run(flat, [data], None, CTX)
    for op, batch in ((flat, data.squeeze(0)), (rows, data)):
        p = of(op)
        expected = p.run(op, [batch], None, CTX)
        changed = batch.clone()
        changed[..., 0, :] *= 2
        torch.testing.assert_close(p.run(op, [changed], None, CTX), expected)
        torch.testing.assert_close(interpret(p.defn(op), op, [changed], None, CTX), expected)


def test_omitting_a_position_cannot_move_a_trailing_statistic():
    from tensor_engine.graph import Reduction

    g = Graph()
    d = g.dim("features", base_size=2)
    x = g.input("x", d, encoding="dense")
    h = g.reshape(x, (d,), "transpose", order=(0, 2, 1))
    over = Reduction.of(g, (d,), "stat", rank=2)
    op = g.norm(h, "probe", over=over, gain=False, eps=0.).producer
    data = torch.tensor([[[2., 1.], [2., 1.]]], dtype=CTX.dtype)
    with pytest.raises(ValueError, match="requires rank 2"):
        of(op).run(op, [data], None, CTX)
    flat = data[:, :, 0]
    torch.testing.assert_close(of(op).run(op, [flat], None, CTX), interpret(of(op).defn(op), op, [flat], None, CTX))
    explicit = Reduction.of(g, (d,), "stat", executed=((1,), 3))
    ok = g.norm(h, "placed", over=explicit, gain=False, eps=0.).producer
    torch.testing.assert_close(of(ok).run(ok, [data], None, CTX), interpret(of(ok).defn(ok), ok, [data], None, CTX))


def test_a_batch_statistic_keeps_its_role_after_mapping():
    from tensor_engine import Mono
    from tensor_engine.assumptions import BATCH_COUPLED_STATISTICS
    from tensor_engine.graph import Count, Reduction

    g = Graph()
    x = g.input("x", g.dim("f", width=1), encoding="dense")

    def norm(scale):
        over = Reduction.of(g, (Count(scale, "batch"),), "stat", executed=((0,), 3))
        return g.norm(x, "probe", kind="l2", over=over, gain=False, eps=0.).producer

    for wrong in (Mono(), x.dims[0].size):
        with pytest.raises(ValueError, match="batch scale"):
            norm(wrong)
    op = norm(g.batch)
    mapped = g.along({"batch": Fraction(3)})
    for graph, node in ((g, op), (mapped, mapped.ops[-1])):
        assert node.attrs["over"].size == graph.batch
        assert BATCH_COUPLED_STATISTICS in of(node).own_stated(node)


@pytest.mark.parametrize("rank", [3, None, 5])
def test_an_absolute_gain_axis_cannot_follow_a_trailing_rank_change(rank):
    from tensor_engine.graph import Reduction

    g = Graph()
    e, d = (g.dim(name, base_size=2) for name in ("e", "d"))
    x = g.input("x", (e, d), encoding="dense")
    over = Reduction.of(g, (e, d), "stat", rank=rank)
    bound = 3 if rank == 3 else 4
    op = g.norm(x, "probe", over=over, gain_dims=(d,), channel_axis=bound - 1, eps=0.).producer
    data = torch.ones(*(1,) * (bound - 2), 2, 2, dtype=CTX.dtype, requires_grad=True)
    gain = torch.tensor([1., 2.], dtype=CTX.dtype, requires_grad=True)
    with pytest.raises(ValueError, match=f"requires rank {bound}"):
        of(op).run(op, [data.unsqueeze(1)], gain, CTX)
    actual = of(op).run(op, [data], gain, CTX)
    expected = interpret(of(op).defn(op), op, [data], gain, CTX)
    torch.testing.assert_close(actual, expected)
    seed = torch.arange(4, dtype=CTX.dtype).reshape_as(data)
    torch.testing.assert_close(torch.autograd.grad(actual, (data, gain), seed),
                               torch.autograd.grad(expected, (data, gain), seed))


def test_singular_centred_singleton_never_grants_a_gauge():
    from tensor_engine.primitives.base import ANY, SCALE

    g = Graph()
    d = g.dim("unit", base_size=1)
    x = g.input("x", d, encoding="dense")
    for eps in (0., .5):
        op = g.norm(x, f"n{eps}", kind="layer", gain=False, eps=eps).producer
        result = of(op).run(op, [torch.ones(1, 1, 1, dtype=CTX.dtype)], None, CTX)
        kinds, = of(op).invariance(op, frozenset(), [set()])
        if eps:
            assert result.eq(0).all() and ANY in kinds
        else:
            assert result.isnan().all() and not {ANY, SCALE} & kinds
            assert not of(op).rescaling(op).degrees


def test_a_fixed_partition_must_split_the_feature_not_the_product():
    from tensor_engine import Mono
    from tensor_engine.graph import Count, Reduction

    g = Graph()
    d = g.dim("three", base_size=3)
    x = g.input("x", d, encoding="dense")
    for over in (Reduction.of(g, (d,), "stat", groups=2),
                 Reduction.of(g, (d, Count(Mono(), 2)), "stat", ((2, 1), 3), groups=2)):
        with pytest.raises(ValueError, match="divisible"):
            g.norm(x, "bad", kind="layer", over=over)
    good = Reduction.of(g, (d,), "stat", groups=3)
    assert g.norm(x, "ok", kind="layer", over=good).dims == x.dims


@pytest.mark.parametrize("gain", [False, True])
def test_channel_contract_applies_even_without_a_gain(gain):
    from tensor_engine import Mono
    from tensor_engine.graph import Count, Reduction

    g = Graph()
    d = g.dim("features", base_size=2)
    x = g.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="unreduced channel"):
        g.norm(x, "bad", gain=gain, channel_axis=1)
    over = Reduction.of(g, (Count(g.batch, "batch"), Count(Mono())), "stat", ((0, 1), 3))
    valid = (g.norm(x, "feature", gain=gain, channel_axis=2),
             g.norm(x, "batch", gain=gain, channel_axis=2, kind="layer", over=over))
    data = torch.arange(8, dtype=CTX.dtype).view(2, 2, 2)
    weight = torch.tensor([2., 3.], dtype=CTX.dtype) if gain else None
    for y in valid:
        op = y.producer
        p = of(op)
        torch.testing.assert_close(p.run(op, [data], weight, CTX), interpret(p.defn(op), op, [data], weight, CTX))


@pytest.mark.parametrize("shape", [(3, 4), (3, 1, 4), (3, 1, 2, 4)])
def test_a_trailing_relative_channel_survives_position_rank_changes(shape):
    g = Graph()
    d = g.dim("features", base_size=4)
    x = g.input("x", d, encoding="dense")
    op = g.norm(x, "probe", channel_axis=-1, eps=.5).producer
    data = torch.arange(torch.Size(shape).numel(), dtype=CTX.dtype).view(shape)
    gain = Y[0]
    actual = of(op).run(op, [data], gain, CTX)
    torch.testing.assert_close(actual, interpret(of(op).defn(op), op, [data], gain, CTX))


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_constants_do_not_have_real_characters(value):
    op, x = unary()
    source = t.Defn(t.co("mul", x, t.Const((), value)))
    assert core.degrees(op, source).inputs == (None,)
    assert not core.ray(op, t.Defn(t.Const((), value)), 0, ())
    g = Graph()
    d = g.dim("features", base_size=4)
    h = g.input("x", d, encoding="dense")
    with pytest.raises(ValueError, match="finite constant gain"):
        g.norm(h, "probe", constant_gain=value)
    assert not g.params and "probe" not in g.tensors


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("native", [False, True])
def test_a_singular_centred_statistic_never_supplies_a_live_gauge(monkeypatch, grouped, native):
    from tensor_engine import Mono
    from tensor_engine.graph import Count, Reduction
    from tensor_engine.primitives.base import ANY, SCALE

    g = Graph()
    d = g.dim("features", base_size=2)
    x = g.input("x", d, encoding="dense")
    over = (Reduction.of(g, (d,), "stat", groups=2) if grouped else
            Reduction.of(g, (Count(Mono(), 1),), "stat", executed=((1,), 3)))
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    for eps in (0., .5):
        op = g.norm(x, f"n{eps}", over=over, kind="layer", gain=False, eps=eps).producer
        result = of(op).run(op, [torch.ones(1, 1, 2, dtype=CTX.dtype)], None, CTX)
        if eps:
            assert result.eq(0).all()
        else:
            assert result.isnan().all()
            assert not {ANY, SCALE} & of(op).invariance(op, frozenset(), [set()])[0]
            assert not of(op).rescaling(op).degrees


def test_position_scale_needs_feature_roles_not_position_extents(monkeypatch):
    from tensor_engine import Mono
    from tensor_engine.assumptions import NORM_EPS_NEGLIGIBLE
    from tensor_engine.graph import Count, Reduction
    from tensor_engine.primitives.base import FEATURES, SCALE

    g = Graph()
    d = g.dim("features", base_size=2)
    x = g.input("x", d, encoding="dense")
    rows = g.slice(x, x.dims, "stride", position_index=(1, slice(None, None, 2)))
    columns = g.reshape(rows, rows.dims, "transpose", order=(0, 2, 1))
    assert rows.physical_layout is None and columns.physical_layout is None
    local = g.norm(rows, "local", gain=False, eps=0.).producer
    # The last axis is now positions, even though its size happens to equal d.
    axes = Reduction.of(g, (Count(Mono(), 2),), "stat", executed=((2,), 3))
    across = g.norm(columns, "across", over=axes, gain=False, eps=0.).producer
    feature = Reduction.of(g, (d,), "stat", executed=((1,), 3))
    along = g.norm(columns, "along", over=feature, gain=False, eps=0.).producer
    data = torch.tensor([[[1., 2.], [3., 1.]]], dtype=CTX.dtype)
    moved = data.clone()
    moved[:, 1] *= 3
    ctx = SimpleNamespace(size=lambda dim: dim.base_size, dtype=data.dtype)

    def transpose(v):
        return of(columns.producer).run(columns.producer, [v], None, ctx)

    for op in (local, along, across):
        rule = of(op)
        inputs = (data, moved) if op is local else (transpose(data), transpose(moved))
        same = torch.allclose(*(rule.run(op, [v], None, CTX) for v in inputs))
        assert same == (op is not across)
        kinds, = rule.invariance(op, frozenset(), [set()])
        assert (SCALE in kinds) == same
    layer = g.norm(columns, "layer", kind="layer", over=axes, gain=False, eps=0.).producer
    shifted = data.clone()
    shifted[:, 1] += 5
    assert not torch.allclose(*(of(layer).run(layer, [transpose(v)], None, CTX) for v in (data, shifted)))
    assert FEATURES not in of(layer).invariance(layer, frozenset(), [set()])[0]
    # Contradictory declarations fail before they can supply a scale or a centring symmetry.
    wrong = Reduction.of(g, (d,), "stat", executed=((2,), 3))
    for kind in ("layer", "rms"):
        with pytest.raises(ValueError, match="does not hold"):
            g.norm(columns, "bad", kind=kind, over=wrong, gain=False, eps=0.)
    with pytest.raises(ValueError, match="does not hold"):
        g.norm(across.output, "again", gain=False, eps=0.)
    # Plant a stale Python role word. The producer still executes the permutation.
    columns.placement = rows.placement
    torch.testing.assert_close(transpose(data), data.mT)
    with pytest.raises(ValueError, match="does not hold"):
        g.norm(columns, "stale", over=feature, gain=False, eps=0.)
    recorded = g.norm(x, "recorded", gain=False, eps=0.).producer
    assert SCALE in of(recorded).invariance(recorded, frozenset(), [set()])[0]
    monkeypatch.setattr(core, "_LIB", None)
    assert SCALE not in of(recorded).invariance(recorded, frozenset(), [set()])[0]
    # The shipped inferred-layout reading stays conditional without the core.
    assert SCALE in of(local).invariance(local, frozenset(), [set()])[0]
    assert of(local).rescaling(local).stated[0] == (NORM_EPS_NEGLIGIBLE,)


def test_global_character_alone_cannot_cancel_position_scales(monkeypatch):
    from tensor_engine.primitives.base import SCALE

    g = Graph()
    h = g.input("x", g.dim("features", base_size=4), encoding="dense")
    op = g.norm(h, "probe", gain=False, eps=0.).producer
    rule = of(op)
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    s = t.red("mean", (t.P,), t.co("sq", x))
    definition = t.Defn(t.co("mul", x, t.co("rsqrt", t.co("add", s, t.Const((), 0.)))))
    monkeypatch.setattr(rule, "defn", lambda _: definition)
    assert rule.rescaling(op).degrees[x.index] == 0
    data = X.unsqueeze(0)
    moved = data.clone()
    moved[:, 1] *= 3
    assert not torch.allclose(*(interpret(definition, op, [v], None, CTX) for v in (data, moved)))
    assert SCALE not in rule.invariance(op, frozenset(), [set()])[x.index]


def test_joint_rays_scale_the_executed_value():
    """`core.joint` against the interpreter: x + y^2 z (one tie: x's weight is 2 y's plus z's), a fixed-condition
    where with a zero branch and sqrt (the activation's degree 1/2), each ray scaling the value by its degree."""
    g = Graph()
    d = g.dim("channels", base_size=X.size(1))
    parts = [g.input(name, d, encoding="dense") for name in ("x", "y", "z")]
    op = g.concat(parts, (g.dim("joined", base_size=3 * X.size(1)),), "joined").producer
    x, y, z = (t.Input((t.B, t.feature(d)), i) for i in range(3))
    cases = ((t.co("add", x, t.co("mul", t.co("sq", y), z)), [X, Y, X + Y], 2),
             (t.co("where", t.co("relu", y), x, t.Const((), 0)), [X, Y, Y], 2),
             (t.co("sqrt", t.co("abs", x)), [X, Y, Y], 3))
    for out, xs, dimension in cases:
        definition = t.Defn(out)
        rays = core.joint(op, definition, [0, 1, 2])
        assert len(rays) == dimension
        base = interpret(definition, op, xs, None, CTX)
        for weights, degree in rays:
            for c in SCALES:
                scaled = [c ** float(w) * v for w, v in zip(weights, xs)]
                torch.testing.assert_close(interpret(definition, op, scaled, None, CTX), c ** float(degree) * base)


def test_a_span_reads_as_free_tied_and_pinned_slots():
    """`spanned`'s canonical ties, which `roles.keeps_stream` and the gauge sweep read: a sum's summands tied pairwise
    to the first (it carries the degree), a weighted tie in primitive integers, a slot in no ray pinned."""
    op = SimpleNamespace(inputs=(None,) * 4, param=None)
    one, zero = Fraction(1), Fraction(0)
    summed = spanned(op, [((one, one, one, zero, zero), one)])
    assert summed.degrees == {0: 1, 1: 0, 2: 0} and summed.ties == ({3: 1}, {0: 1, 1: -1}, {0: 1, 2: -1})
    weighted = spanned(op, [((one, zero, zero, zero, zero), one), ((zero, one, -2 * one, zero, zero), zero)])
    assert weighted.ties == ({3: 1}, {1: 2, 2: 1}) and weighted.homogeneous == (0,)
    rays = [((one, zero, one, zero, zero), one), ((one, zero, zero, one, zero), one), ((zero, one, one, zero, zero), one)]
    bilinear = spanned(op, rays)
    assert bilinear.degrees == {0: 1, 1: 1, 2: 0, 3: 0} and bilinear.ties == ({0: 1, 1: 1, 2: -1, 3: -1},)


def test_a_detached_read_is_pinned():
    """The gauge sweep reads a rescaling as a gradient identity, which a detach breaks: a slot read through a `Stop` is
    pinned even where the value is homogeneous in it."""
    g = Graph()
    x = g.input("x", g.dim("features", base_size=4), encoding="dense")
    op = g.stop_gradient(x, "held").producer
    assert core.degrees(op, of(op).defn(op)).inputs == (1,)
    assert of(op).rescaling(op).ties == ({0: 1},)
