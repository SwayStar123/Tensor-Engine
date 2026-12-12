"""A primitive's term (`Primitive.defn`) against its kernel: the term interpreted (`defn.run.interpret`) gives the
output its `executes_as` kernel does, on every op of a kind with a term in `defn_corpus`'s graphs, at float64
(rounding of a different summation order only: 1e-12 of the output's scale)."""
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import Draw, walk
from tensor_engine.primitives import KINDS, of
from tests.defn_corpus import corpus, graph
from tests.lipschitz_harness import build


@pytest.mark.parametrize("make,base,inputs", [pytest.param(*case, id=name) for name, case in corpus(KINDS).items()])
def test_term_runs_as_its_kernel(make, base, inputs):
    g = graph(make)
    own = {name: dim.base_size for name, dim in g.dims.items() if dim.base_size is not None}
    model = build(g, base=own if base is None else base)
    model.tape = []
    torch.manual_seed(1)
    batch = inputs(model)
    state = torch.get_rng_state()
    model(None, inputs=batch)
    torch.set_rng_state(state)     # replay the same draws in tape order
    checked = 0
    for op, layer, xs, out in model.tape:
        defn = of(op).defn(op)
        assert defn is not None, op.kind
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        y = interpret(defn, op, xs, w, ctx)
        # Hidden scores are -inf and must match exactly, not set the tolerance for the visible entries.
        scale = out.masked_fill(out.isneginf(), 0).abs().max().item() if out.numel() else 0.0
        torch.testing.assert_close(y, out, rtol=0, atol=1e-12 * max(scale, 1.0),
                                   msg=lambda m, op=op: f"{op.kind} {op.output.name}: {m}")
        if any(isinstance(t, Draw) for t in walk(defn.out)):
            evaluation = replace(ctx, training=False)
            torch.testing.assert_close(interpret(defn, op, xs, w, evaluation), defn.executes_as(xs, w, evaluation),
                                       rtol=0, atol=0)
        checked += 1
    assert checked, "the model ran no op of a kind with a term"


def test_linearisation_and_pullback():
    """A repeated gather, detached masks, a reduction and a weighted scan exercise both directions of AD."""
    from types import SimpleNamespace
    from tensor_engine.defn import diff, term as t

    b, p = t.B, t.P
    f = t.Label("f", t.FEATURE)
    x = t.Input((b, p, f), 0)
    w = t.Param((f,))
    y = t.move(x.labels, t.Gat(f, f, (0, 1, 0)), x)
    mask = t.Sel(x.labels, y, f, 2)
    a = t.co("mul", t.co("tanh", y), mask)
    z = t.co("sub", a, t.Stop(t.red("max", (f,), a)))
    z = t.co("div", z, t.co("add", t.red("mean", (f,), t.co("sq", z)), t.Const((), 1.)))

    def step(state, slot):
        next_state = t.co("add", t.co("tanh", state), slot)
        return next_state, t.ein((b,), slot, next_state)

    inp = t.co("mul", z, w)
    scan = t.recurrence((inp,), (b, f), (b, p), None, step, "memory")
    d = t.Defn(t.Fold(scan.labels, scan, scan, None), None)
    ctx = SimpleNamespace(dtype=torch.float64)
    gen = torch.Generator().manual_seed(23)

    def draw(*shape):
        return torch.randn(*shape, generator=gen, dtype=ctx.dtype)

    def run(out, u, v, seed=None):
        return interpret(replace(d, out=out), None, [u], v, ctx, seed=seed)

    args = (draw(2, 4, 3).requires_grad_(), draw(3).requires_grad_())
    g = draw(2, 4)
    adj = diff.adjoint(d)
    expected = torch.autograd.grad(run(d.out, *args), args, g)
    for i, x0, grad in zip((0, None), args, expected):
        torch.testing.assert_close(run(adj[i], *args, seed=g), grad, rtol=0, atol=1e-12)
        seed = draw(*x0.shape)
        direction = tuple(seed if x0 is v else torch.zeros_like(v) for v in args)
        _, dy = torch.autograd.functional.jvp(lambda u, v: run(d.out, u, v), args, direction)
        tangent = diff.tangent(d, i)
        torch.testing.assert_close(run(tangent, *args, seed=seed), dy, rtol=0, atol=1e-12)


def test_table_differential_excludes_padding_and_averages_repeats():
    from types import SimpleNamespace
    from tensor_engine.defn import diff
    from tests.defn_corpus import lookup

    op = next(op for op in lookup().ops if "embedding" in op.attrs)
    ctx = SimpleNamespace(dtype=torch.float64, factor=lambda op: 1.)
    xs = [torch.eye(7, dtype=ctx.dtype)[[0, 1, 1]].unsqueeze(0)]
    w = torch.ones(4, 7, dtype=ctx.dtype, requires_grad=True)
    d = of(op).defn(op)
    y = d.executes_as(xs, w, ctx)
    g = torch.ones_like(y)
    expected, = torch.autograd.grad(y, w, g)
    actual = interpret(replace(d, out=diff.adjoint(d)[None]), op, xs, w, ctx, seed=g)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    _, dy = torch.autograd.functional.jvp(lambda v: d.executes_as(xs, v, ctx), w, w)
    torch.testing.assert_close(interpret(replace(d, out=diff.tangent(d, None)), op, xs, w, ctx, seed=w),
                               dy, rtol=0, atol=0)


def test_full_selection_follows_the_executed_count():
    """Selecting every member keeps its coordinate and has exactly its full sum of squared scores."""
    from types import SimpleNamespace
    from tensor_engine import Graph, Mono
    from tensor_engine.defn.laws import Law, Selected
    from tensor_engine.defn.term import Sel
    from tensor_engine.graph import AVERAGED, DENSE

    g = Graph()
    n, d = g.dim("members", base_size=3), g.dim("features", base_size=2)
    s, v = g.input("s", n, encoding=DENSE), g.input("v", (n, d), encoding=DENSE)
    ctx = SimpleNamespace(size=lambda dim: dim.base_size, factor=lambda op: 1., dtype=torch.float64, ratios={},
                          buffer=None)
    xs = [torch.ones(1, 1, 3, dtype=ctx.dtype), torch.arange(6, dtype=ctx.dtype).reshape(1, 1, 3, 2)]
    for k in (3, 2):
        op = g.route(s, v, n, Mono(), f"y{k}", top_base_size=k, normalize=False).producer
        op.attrs["selects_all"] = k != 3
        definition = of(op).defn(op)
        mask, = (t for t in walk(definition.out) if isinstance(t, Sel))
        selected = Selected(mask, Law(1., {}), True).contract(Law(1., {}), 1., ctx)
        total, = of(op).forward_sums(op)
        actual = interpret(definition, op, xs, None, ctx)
        torch.testing.assert_close(actual, of(op).run(op, xs, None, ctx))
        if k == 3:
            assert actual.tolist() == [[[6., 9.]]]
            assert total.axes == (("in", 0, 0),) and total.count_alias == AVERAGED
            assert selected.selected == (3., 3.)
        else:
            assert total.axes is None and total.count_alias is None and selected.selected is None


@pytest.mark.parametrize("config", [{"kind": "max", "kernel_size": 2}, {"kind": "adaptive_max", "output_size": 1}])
def test_max_pool_chooses_first_tied_input_in_row_major_order(config):
    from types import SimpleNamespace
    from tensor_engine import Graph
    from tensor_engine.defn import diff

    graph = Graph()
    d = graph.dim("d", base_size=1)
    source = graph.input("x", d, encoding="dense")
    source.layout = ("batch", d, 2, 2)
    op = graph.spatial_pool(source, "pool", config, input_shape=source.layout).producer
    ctx = SimpleNamespace(dtype=torch.float64)
    x = torch.tensor([[[[0., 1.], [1., 0.]]]], dtype=ctx.dtype, requires_grad=True)
    defn = of(op).defn(op)
    y = defn.executes_as([x], None, ctx)
    g = torch.ones_like(y)
    expected, = torch.autograd.grad(y, x, g)
    actual = interpret(replace(defn, out=diff.adjoint(defn)[0]), op, [x], None, ctx, seed=g)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("growth", [0, 1])
def test_a_statistic_needs_no_display_name_to_count_its_coordinates(growth):
    from tensor_engine import Graph
    from tensor_engine.defn import counts, term
    from tensor_engine.graph import DENSE

    g = Graph()
    d = g.dim("d", base_size=2, width=growth)
    op = g.norm(g.input("x", d, encoding=DENSE), "n", gain=False, eps=1.).producer
    definition = of(op).defn(op)
    square, = (t for t in walk(definition.out) if isinstance(t, term.Red))
    statistic = replace(op, output=replace(op.output, dims=()))
    total, = counts.forward_sums(statistic, term.Defn(replace(square, name=None)), ())
    assert total.axes == (("in", 0, 0),) and total.length == d.size and not total.bounded


@pytest.mark.parametrize("recorded_at_use", [False, True])
def test_fixed_spatial_axes_need_no_scaling_accumulation(recorded_at_use):
    from tensor_engine import Graph, Mono
    from tensor_engine.graph import DENSE

    g = Graph()
    d = g.dim("d", base_size=2)
    x = g.input("x", d, encoding=DENSE)
    shape = ("batch", d, Mono(), Mono())
    x.layout = None if recorded_at_use else shape
    pooled = g.spatial_pool(x, "avg", {"kind": "adaptive_avg", "output_size": (1, 1)},
                            input_shape=shape if recorded_at_use else None)
    assert of(pooled.producer).forward_sums(pooled.producer) == ()
    assert of(pooled.producer).count_dims(pooled.producer) == ()


@pytest.mark.parametrize("alias", ["direct", "identity", "reshape"])
def test_broadcast_pullback_sums_each_copy_and_does_not_claim_identity(alias):
    from types import SimpleNamespace
    from tensor_engine import Assumptions, Graph, Mono
    from tensor_engine.defn import diff, term as t

    graph = Graph(seq=Mono.of(seq=1))
    d = graph.dim("d", base_size=1)
    source = graph.input("x", d, encoding="dense")
    first = graph.slice(source, (d,), "first", position_index=(1, slice(0, 1)))
    if alias == "identity":
        first = graph.act(first, "identity", "alias")
    if alias == "reshape":
        first = graph.reshape(first, (graph.dim("e", base_size=1),), "view")
        first = graph.reshape(first, (d,), "restored")
    op = graph.add(source, first, "broadcast").producer
    ctx = SimpleNamespace(dtype=torch.float64)
    x = torch.arange(3., dtype=ctx.dtype).reshape(1, 3, 1)
    y = x[:, :1].clone().requires_grad_()
    prim = of(op)
    assert prim.index_map(op).inputs[1].positions != "identity"
    reading = SimpleNamespace(graph=graph, assumptions=Assumptions(), grad={first.name: Mono(), "broadcast": Mono()})
    total, = prim.accumulations(op, reading)
    assert not total.forward and total.length == total.gain == graph.seq
    from tensor_engine.defn import accumulate
    dfn = prim.defn(op)
    site, = accumulate.gradients(dfn, lambda i: True, False)
    assert site.port == 1 and site.length == graph.seq and site.what == total.what
    u, v = t.Input(dfn.out.labels, 0), t.Input(dfn.out.labels, 1)
    for definition in (dfn, t.Defn(t.co("add", u, v)), t.Defn(t.ein(u.labels, u, v))):
        out = interpret(definition, op, [x, y], None, ctx)
        g = torch.ones_like(out)
        expected, = torch.autograd.grad(out, y, g)
        actual = interpret(t.Defn(diff.adjoint(definition)[1]), op, [x, y], None, ctx, seed=g)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        tangent = interpret(t.Defn(diff.tangent(definition, 1)), op, [x, y], None, ctx, seed=torch.ones_like(y))
        torch.testing.assert_close(tangent, interpret(definition, op, [x, y + 1], None, ctx) - out, rtol=0, atol=0)
    # The kernel can bind the peer at runtime, but an unrecorded extent cannot give a precision count.
    from tensor_engine.primitives.base import UndeclaredSums
    source.layout = None
    with pytest.raises(UndeclaredSums, match="without a bound extent"):
        prim.accumulations(op, reading)


def test_stacking_entries_never_adds_a_depth_accumulation():
    from tensor_engine import Graph, Mono
    from tensor_engine.graph import DENSE

    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding=DENSE)
    depth = Mono.of(depth=1)
    stack = g.depth_stack(x, "stack", depth)
    push = g.depth_push(stack, x, "push")
    for tensor in (stack, push):
        assert of(tensor.producer).forward_sums(tensor.producer) == ()
    stream = g.stream(x, "stream", depth)
    mapped = g.stream_map(stream, g.norm(stream, "norm"), "mapped")
    for tensor in (stream, mapped):
        assert of(tensor.producer).forward_sums(tensor.producer) == ()
    update = g.residual(stream, x, "update")
    writes, = of(update.producer).forward_sums(update.producer)
    assert writes.length == depth


@pytest.mark.parametrize("growing", [False, True])
@pytest.mark.parametrize("traced", [False, True])
def test_broadcast_gradient_charges_the_copies_in_the_backward_and_in_precision(growing, traced):
    from tensor_engine import Graph, Mono, derive
    from tensor_engine.graph import DENSE
    from tensor_engine.objectives import MSE

    length = Mono.of(seq=1) if growing else Mono()
    g = Graph(seq=length, positions=length)
    d = g.dim("d", width=1)
    data = g.input("data", g.dim("in"), encoding=DENSE)
    if traced:
        g.position_extents["data", 1] = (2, length)
        data.layout = ("batch", ("input", "data", 1), *data.dims)
    x = g.linear(data, d, "x")
    first = g.slice(x, (d,), "first", position_index=(1, slice(0, 1)))
    y = g.add(x, g.act(first, "identity", "alias"), "sum")
    g.loss(g.linear(y, g.dim("out"), "readout"), MSE)
    reading = derive(g)
    p = of(y.producer)
    total, = p.accumulations(y.producer, reading)
    assert not total.forward and total.length == total.gain == length
    assert reading.grad["alias"] == reading.grad["sum"] + length
    for ratio in (1, 2, 4):
        size = 2 * ratio if growing else 2
        h = torch.ones(1, size, 2, requires_grad=True)
        peer = h[:, :1]
        result = p.run(y.producer, [h, peer], None, None)
        gradient, = torch.autograd.grad(result.sum(), peer)
        change = reading.grad["alias"] - reading.grad["sum"]
        torch.testing.assert_close(gradient, torch.full_like(peer, 2 * change.value({"seq": ratio})), rtol=0, atol=0)


def test_a_peer_with_an_unproved_extent_still_refuses_its_gradient():
    from tensor_engine import Assumptions, Graph, Mono
    from tensor_engine.errors import DerivationError
    from tensor_engine.graph import DENSE

    g = Graph()
    d = g.dim("d", base_size=3)
    x, condition = (g.input(name, d, encoding=DENSE) for name in ("x", "condition"))
    g.position_extents["x", 1] = (2, None)
    x.layout = ("batch", ("input", "x", 1), d)
    condition.layout = ("batch", 1, d)
    op = g.mul(x, condition).producer
    with pytest.raises(DerivationError, match="a bound extent for the peer broadcast"):
        of(op).backward(op, [Mono(), Mono()], Mono(), None, None, Assumptions())


def test_conditioner_adam_epsilon_tracks_the_gradient_after_averaging_positions():
    """The condition is used once per example, but its gradient adds every position before loss averaging."""
    from types import SimpleNamespace
    from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
    from tensor_engine.graph import DENSE
    from tensor_engine.objectives import MSE

    length = Mono.of(seq=1)
    graph = Graph(seq=length, positions=length, uses=length)
    features, width = graph.dim("in", base_size=2), graph.dim("d", base_size=2, width=1)
    x = graph.linear(graph.input("data", features, encoding=DENSE), width, "x")
    condition = graph.input("condition", features, encoding=DENSE)
    condition.layout = ("batch", 1, features)
    gate = graph.linear(condition, width, "gate", positions=Mono(), uses=Mono())
    y = graph.mul(x, gate, "product")
    graph.loss(graph.linear(y, graph.dim("out", base_size=2), "head"), MSE)
    reading = derive_for(graph, ADAM)
    eps = parameterize(reading, ADAM)["gate"].eps
    ctx = SimpleNamespace(factor=lambda op: 1.)

    def gradient(ratios):
        size = int(2 * ratios["width"])
        count = int(2 * ratios["seq"])
        weight = torch.ones(size, 2, dtype=torch.float64, requires_grad=True)
        c = of(gate.producer).run(gate.producer, [weight.new_ones((1, 1, 2))], weight, ctx)
        out = of(y.producer).run(y.producer, [weight.new_ones((1, count, size)), c], None, ctx)
        seed = torch.full_like(out, reading.grad[y.name].value(ratios) / count)
        grad, = torch.autograd.grad(out, weight, seed)
        return grad[0, 0].item()

    ratios = {"width": 4, "seq": 4}
    assert gradient(ratios) / gradient({"width": 1, "seq": 1}) == eps.value(ratios)
