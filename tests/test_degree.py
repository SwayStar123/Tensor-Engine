"""The native reader against executed Defn values. A floor never licenses exact invariance."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Graph, core
from tensor_engine.defn import reads, term as t
from tensor_engine.defn.run import interpret
from tensor_engine.primitives import of

CTX = SimpleNamespace(dtype=torch.float64)
X = torch.tensor([[-2., 1., 3., -4.], [1., -3., 2., 5.]], dtype=CTX.dtype)
Y = torch.tensor([[2., 3., 4., 1.], [4., 1., 3., 2.]], dtype=CTX.dtype)
SCALES = (0.25, 3.)


def unary():
    g = Graph()
    d = g.dim("features", base_size=X.size(1))
    op = g.act(g.input("x", d, encoding="dense"), "relu").producer
    return op, t.Input((t.B, t.feature(d)), 0)


def check(op, definition, xs, expected, w=None, weight_degree=0):
    degrees = core.degrees(op, definition)
    assert degrees == core.Degrees(expected, weight_degree)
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
    check(op, of(op).defn(op), [X], (0,), Y[0], 1)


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
        check(op, t.Defn(y), [X], (0,))


def test_shared_input_gate_and_contraction():
    op, x = unary()
    gate = t.co("leaky_relu@0.125", t.Stop(x))
    product = t.co("mul", gate, t.co("relu", x))
    for _ in range(25):  # Shared nodes, not a 2**25-node tree.
        product = t.co("add", product, product)
    check(op, t.Defn(product), [X], (2,))
    check(op, t.Defn(t.ein((t.B,), gate, x, x)), [X], (3,))


def test_separate_rational_powers():
    g = Graph()
    d = g.dim("channels", base_size=X.size(1))
    op = g.mul(*(g.input(name, d, encoding="dense") for name in ("left", "right"))).producer
    x, y = (t.Input((t.B, t.feature(d)), i) for i in range(2))
    out = t.co("div", t.co("sq", x), t.co("sqrt", y))
    check(op, t.Defn(out), [X, Y], (2, Fraction(-1, 2)))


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
    assert (result.signal.degree, result.dominant.degree) == (0, 1)
    nodes = t.walk(out)
    stat = X.square().mean(dim=1, keepdim=True)
    for c in SCALES:
        actual = interpret(definition, op, [c * X], None, CTX)
        assert not torch.allclose(actual, interpret(definition, op, [X], None, CTX))
        for branch in (result.signal, result.dominant):
            left, right = branch.shifts[nodes.index(floor)]
            a, b = (right, left) if reverse else (left, right)
            adjusted = X / (c ** float(a) * stat + c ** float(b) * eps).sqrt()
            torch.testing.assert_close(actual, c ** float(branch.degree) * adjusted)


def test_fixed_product_count_and_unfixed_count():
    op, x = unary()
    check(op, t.Defn(t.red("prod", x.labels[1:], x)), [X], (4,))
    assert core.degrees(op, t.Defn(t.red("prod", (t.B,), x))).inputs == (None,)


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
    check(op, t.Defn(rolled), [X], (1,))

    def join(n):
        return t.Defn(t.move(x.labels, t.Cat(ab), *([x] * n)))

    check(op, join(64), [X], (1,))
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
    check(op, t.Defn(t.co("mul", moved, mask)), [X], (1,))
    assert core.degrees(op, t.Defn(t.Sel(x.labels, x, axis, 2))).inputs == (None,)


def test_grouped_and_joined_values_keep_a_common_degree_only():
    op, x = unary()
    axis = x.labels[1]
    grouped = t.red("mean", (axis,), x, groups=2)
    other_read = t.Input(x.labels, 0)
    joined = t.Label("joined", t.ENTRIES)
    ix = t.Cat(joined, (axis, axis))
    check(op, t.Defn(t.move((t.B, joined), ix, grouped, other_read)), [X], (1,))
    different = t.move((t.B, joined), ix, grouped, t.co("sq", other_read))
    assert core.degrees(op, t.Defn(different)).inputs == (None,)


def test_nonzero_padding_is_not_a_linear_move():
    op, x = unary()
    axis = x.labels[1]
    out = t.Label("padded", t.ENTRIES)
    for mode in ("zeros", "reflect", "circular", "replicate"):
        moved = t.move((t.B, out), t.Aff(axis, out, lo=1, mode=mode), x)
        check(op, t.Defn(moved), [X], (1,))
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
    assert core.degrees(op, t.Defn(y)).inputs == (1,)


def test_group_index_and_clamp_are_part_of_the_row_contract():
    op, x = unary()
    axis = x.labels[1:]
    s = t.red("sum", axis, t.co("sq", x), groups=2)
    root = t.co("sqrt", s)

    def ratio(floor):
        return t.Defn(t.co("div", x, t.co("clamp", root, attr=floor)))

    check(op, ratio(0.), [X], (0,))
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
    check(op, t.Defn(y), [X], (1,))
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


@pytest.mark.parametrize("suffix", ["invalid", "2"])
def test_unregistered_family_member_is_not_a_scalar_law(suffix):
    op, x = unary()
    y = t.co("leaky_relu@" + suffix, x)
    assert core.degrees(op, t.Defn(y)).inputs == (None,)
    assert not core.ray(op, t.Defn(t.co("div", y, x)), 0, (t.B,))


def test_reductions_preserve_exactly_the_unreduced_labels():
    g = Graph()
    d, e = g.dim("d", base_size=2), g.dim("e", base_size=3)
    op = g.act(g.input("x", (d, e), encoding="dense"), "relu").producer
    f, h = t.features((d, e))
    x = t.Input((t.B, f, h), 0)
    data = torch.ones((1, 2, 3), dtype=CTX.dtype)

    good = t.red("sum", (f,), x)
    check(op, t.Defn(t.red("prod", (h,), good)), [data], (data.size(-1),))
    assert core.ray(op, t.Defn(t.co("div", x, good)), 0, (h,))

    bad = t.Red((t.B, f), "sum", (f,), x)  # f was removed; the surviving axis is h.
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
    check(op, out, [X], (1,))


def test_a_coordinate_table_on_a_resized_grid_has_no_broadcast_proof():
    op, x = unary()
    f = x.labels[1]
    one = t.move(x.labels, t.Gat(f, f, (1,)), x)
    unit = t.co("div", one, one)
    out = t.Defn(t.co("mul", x, t.co("add", unit, t.coord(f))))
    torch.testing.assert_close(interpret(out, op, [X], None, CTX), X)
    assert core.degrees(op, out).inputs == (None,)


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
    check(op, definition, vectors, (0, 0, 0))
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


def test_a_mixed_feature_is_not_the_equal_sized_position_axis():
    from tensor_engine.graph import Reduction
    from tensor_engine.primitives.base import ANY, SCALE

    g = Graph()
    n, d = g.dim("streams", base_size=2), g.dim("features", base_size=2)
    w = g.input("w", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    x = g.mix(w, v, n, "mixed")

    def norm(axis):
        over = Reduction.of(g, (d,), "stat", executed=((axis,), 3))
        return g.norm(x, f"probe_{axis}", gain=False, over=over, eps=0.).producer

    assert x.physical_layout is None and t.placement(x)[-1] == d
    with pytest.raises(ValueError, match="axis 1 .* does not hold"):
        norm(1)
    op = norm(2)
    mix = x.producer
    # Both mixed operands have storage witnesses; their shared position axis is placed.
    kinds = of(op).invariance(op, frozenset(), [set()])[0]
    assert SCALE in kinds
    assert ANY in of(mix).invariance(mix, kinds, [set(), {0}])[0]
    weights = torch.ones((1, 2, 2), dtype=CTX.dtype, requires_grad=True)
    copies = torch.tensor([1., 2.], dtype=CTX.dtype).expand(1, 2, 2, 2)
    ctx = SimpleNamespace(dtype=CTX.dtype, factor=lambda op: 1.)
    data = of(mix).run(mix, [weights, copies], None, ctx)
    y = of(op).run(op, [data], None, ctx)
    torch.testing.assert_close(interpret(of(op).defn(op), op, [data], None, ctx), y)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), weights)[0], torch.zeros_like(weights))


def test_unplaced_reductions_do_not_supply_their_own_position_witness():
    from tensor_engine.graph import Reduction
    from tensor_engine.primitives.base import SCALE

    g = Graph()
    d = g.dim("features", base_size=2)
    x = g.input("x", d, encoding="dense")
    x.layout = None
    over = Reduction.of(g, (d,), "stat", executed=((1,), 3))
    permuted = g.reshape(x, (d,), "permute", order=(0, 2, 1))
    first = g.norm(x, "first", gain=False, over=over, eps=0.)
    second = g.norm(first, "second", gain=False, over=over, eps=0.)
    trailing = g.norm(permuted, "trailing", gain=False, eps=0.)
    for y in (first, second, trailing):
        assert t.placement(y) is None
        op = y.producer
        assert SCALE not in of(op).invariance(op, frozenset(), [set()])[0]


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


def test_a_pointwise_consumer_cannot_validate_an_unplaced_permutation():
    from tensor_engine.primitives.base import SCALE

    g = Graph()
    d = g.dim("features", base_size=2)
    x = g.input("x", d, encoding="dense")
    control = g.norm(g.act(x, "relu", "known"), "control", gain=False, eps=0.).producer
    u = g.input("u", d, encoding="dense")
    u.layout = None
    h = g.act(g.reshape(u, (d,), "transpose", order=(0, 2, 1)), "relu", "unknown")
    op = g.norm(h, "probe", gain=False, eps=0.).producer
    for node, source, expected in ((control, x, True), (op, u, False)):
        assert (SCALE in of(node).invariance(node, frozenset(), [set()])[0]) == expected
        data = torch.ones((1, 2, 2), dtype=CTX.dtype)
        changed = data.clone()
        changed[:, 0] *= 2

        def run(z):
            v = z if source is x else z.transpose(1, 2)
            return of(node).run(node, [v.relu()], None, CTX)

        assert torch.allclose(run(data), run(changed)) == expected


def test_unplaced_position_cannot_supply_a_growing_l2_coefficient():
    from tensor_engine import Assumptions, DerivationError, Mono
    from tensor_engine.solve import _EvalContext

    g = Graph()
    d = g.dim("features", width=1, base_size=2)
    u = g.input("u", d, encoding="dense")
    u.layout = None
    h = g.act(g.reshape(u, (d,), "transpose", order=(0, 2, 1)), "relu", "unknown")
    bad = g.norm(h, "probe", kind="l2", gain=False, eps=0.).producer
    x = g.act(g.input("x", d, encoding="dense"), "relu", "placed")
    good = g.norm(x, "control", kind="l2", gain=False, eps=0.).producer

    def forward(op):
        result, = of(op).forward(op, [Mono()], None, _EvalContext(g, Assumptions(), {}))
        return result

    def change(op, transpose):
        sizes = []
        for width in (2, 4):
            data = torch.ones((1, 2, width), dtype=CTX.dtype)
            if transpose:
                data = data.transpose(1, 2)
            y = of(op).run(op, [data], None, CTX)
            sizes.append(y.square().mean().sqrt())
        return sizes[1] / sizes[0]

    predicted = change(good, False).new_tensor(forward(good).value({"width": 2}))
    torch.testing.assert_close(change(good, False), predicted)
    assert not torch.allclose(change(bad, True), predicted)
    from tensor_engine.claims import L2_NORM_BACKWARD
    from tensor_engine.defn import normalise, contract_premises
    out = of(bad).defn(bad).out
    assert not normalise.backward_entries(normalise.parts(out), g)
    assert contract_premises.unattained_inputs(of(bad), out, bad, L2_NORM_BACKWARD, g) == {0}
    assert of(bad).entry_tail(bad, []) is None
    with pytest.raises(DerivationError, match="storage axes"):
        forward(bad)


def test_mixed_labels_must_bind_the_values_not_only_the_weights():
    from tensor_engine import Assumptions, DerivationError, Mono
    from tensor_engine.primitives.base import SCALE
    from tensor_engine.solve import _EvalContext

    g = Graph()
    n = g.dim("streams", base_size=3)
    d = g.dim("features", width=1, base_size=2)
    w = g.input("weights", n, encoding="dense")
    v = g.input("values", (n, d), encoding="dense")
    p = g.reshape(v, (n, d), "transpose", order=(0, 3, 2, 1))
    ctx = SimpleNamespace(dtype=CTX.dtype, factor=lambda op: 1.)

    def ratio(values):
        mixed = g.mix(w, values, n, "mix_" + values.name)
        op = g.norm(mixed, "norm_" + values.name, gain=False, kind="l2", eps=0.).producer
        sizes = []
        for width in (2, 4):
            weights = torch.ones((1, 1, 3), dtype=CTX.dtype)
            data = torch.ones((1, 1, 3, width), dtype=CTX.dtype)
            if values is p:
                data = data.permute(0, 3, 2, 1)
            y = of(mixed.producer).run(mixed.producer, [weights, data], None, ctx)
            sizes.append(of(op).run(op, [y], None, ctx).square().mean().sqrt())
        return op, sizes[1] / sizes[0]

    good, expected = ratio(v)
    bad, actual = ratio(p)
    assert not torch.allclose(actual, expected)
    evaluation = _EvalContext(g, Assumptions(), {})
    predicted, = of(good).forward(good, [Mono()], None, evaluation)
    torch.testing.assert_close(expected, expected.new_tensor(predicted.value({"width": 2})))
    assert SCALE not in of(bad).invariance(bad, frozenset(), [set()])[0]
    assert of(bad).entry_tail(bad, []) is None
    with pytest.raises(DerivationError, match="storage axes"):
        of(bad).forward(bad, [Mono()], None, evaluation)


def test_declared_count_must_match_the_reduced_position_axis():
    from tensor_engine import Assumptions, DerivationError, Mono
    from tensor_engine.graph import Count, Reduction
    from tensor_engine.primitives.base import ANY
    from tensor_engine.solve import _EvalContext

    g = Graph()
    d = g.dim("features", base_size=3)
    x = g.input("x", d, encoding="dense")
    h = g.slice(x, (d,), "two", position_index=(1, [0, 1]))

    def norm(name, count):
        over = Reduction.of(g, (count,), name, executed=((1,), 3))
        return g.norm(h, name, kind="layer", over=over, gain=False, eps=1e-6).producer

    good = norm("right", Count(Mono(), 2))
    singleton = norm("wrong", Count(Mono(), 1))
    growing = norm("growing", Count(Mono.of(width=1), 2))
    rows = torch.tensor([0., 2.], dtype=CTX.dtype).view(1, 2, 1).expand(1, 2, 3)
    evaluation = _EvalContext(g, Assumptions(), {})
    for op in (good, singleton, growing):
        rule = of(op)
        assert not torch.equal(*(rule.run(op, [z], None, CTX) for z in (rows, rows.flip(1))))
        assert ANY not in rule.invariance(op, frozenset(), [set()])[0]
        if op is good:
            assert rule.forward(op, [Mono()], None, evaluation)
        else:
            with pytest.raises(DerivationError, match="storage axes"):
                rule.forward(op, [Mono()], None, evaluation)


@pytest.mark.parametrize("project", [True, False])
def test_a_shared_position_run_must_have_one_physical_rank(project):
    from tensor_engine import Assumptions, DerivationError, Mono
    from tensor_engine.primitives.base import ANY, SCALE
    from tensor_engine.solve import _EvalContext

    g = Graph()
    n = g.dim("streams", width=1, base_size=3)
    d = g.dim("features", base_size=1)
    w = g.input("w", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    p = g.slice(v, (n, d), "first", position_index=(1, 0))
    q = g.linear(p, d, "project", over=(d,)) if project else p
    h = g.mix(w, q, n, "mixed")
    bad = g.norm(h, "length", gain=False, kind="l2", eps=0.).producer
    centred = g.norm(h, "centred", gain=False, kind="layer").producer
    ctx = SimpleNamespace(dtype=CTX.dtype, factor=lambda op: 1.)
    sizes = []
    for width in (3, 6):
        weights = torch.ones((1, 1, width), dtype=CTX.dtype)
        values = torch.ones((1, width, 1), dtype=CTX.dtype)
        if project:
            values = of(q.producer).run(q.producer, [values], torch.ones((1, 1), dtype=CTX.dtype), ctx)
        data = of(h.producer).run(h.producer, [weights, values], None, ctx)
        sizes.append(of(bad).run(bad, [data], None, ctx).square().mean().sqrt())
    assert not torch.allclose(*sizes)
    assert of(centred).defn(centred).origins == (0,)
    for op in (bad, centred):
        assert not {ANY, SCALE} & of(op).invariance(op, frozenset(), [set()])[0]
        assert of(op).entry_tail(op, []) is None
        with pytest.raises(DerivationError, match="storage axes"):
            of(op).forward(op, [Mono()], None, _EvalContext(g, Assumptions(), {}))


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


@pytest.mark.parametrize("variant,entries", [("rms", 1), ("l2", 1), ("layer", 2)])
def test_a_growth_scale_is_not_an_exact_backward_count(variant, entries):
    from tensor_engine import Mono
    from tensor_engine.defn import normalise
    from tensor_engine.graph import Count, Reduction

    g = Graph()
    d = g.dim("features", base_size=2)
    x = g.input("x", d, encoding="dense")
    over = Reduction.of(g, (Count(Mono(), entries + 1),), "stat", executed=((1,), 3))
    op = g.norm(x, "probe", kind=variant, over=over, gain=False, eps=0.).producer
    data = torch.arange(1., 1 + entries * 2, dtype=CTX.dtype).view(1, entries, 2).requires_grad_()
    y = of(op).run(op, [data], None, CTX)
    torch.testing.assert_close(torch.autograd.grad(y.sum(), data)[0], torch.zeros_like(data))
    assert not normalise.backward_entries(normalise.parts(of(op).defn(op).out), g)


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


@pytest.mark.parametrize("selected", [(0,), (1, 0)])
def test_a_batch_gather_does_not_certify_full_batch_cardinality(selected):
    from tensor_engine import Assumptions, DerivationError, Mono
    from tensor_engine.assumptions import BATCH_COUPLED_STATISTICS
    from tensor_engine.defn import normalise
    from tensor_engine.graph import Count, Reduction
    from tensor_engine.primitives.norm import reduction_count
    from tensor_engine.solve import _EvalContext
    from tests.plants.refusals_3 import context

    g = Graph()
    d = g.dim("features", base_size=4)
    x = g.input("x", d, encoding="dense")
    h = g.slice(x, (d,), "gather", position_index=(0, selected))
    over = Reduction.of(g, (Count(g.batch, "batch"),), "stat", executed=((0,), 3))
    op = g.norm(h, "length", gain=False, kind="l2", over=over, eps=0.).producer
    assert BATCH_COUPLED_STATISTICS in of(op).own_stated(op)
    assert not normalise.backward_entries(normalise.parts(of(op).defn(op).out), g)
    with pytest.raises(DerivationError, match="storage axes"):
        reduction_count(op, context(batch=8))
    with pytest.raises(DerivationError, match="storage axes"):
        of(op).forward(op, [Mono()], None, _EvalContext(g, Assumptions(), {}))
