"""A primitive's term (`Primitive.defn`) against its kernel: the term interpreted (`defn.run.interpret`) gives the
output its `executes_as` kernel does, on every op of a kind with a term in `defn_corpus`'s graphs, at float64
(rounding of a different summation order only: 1e-12 of the output's scale); and, on ops with two position axes, a
repeated dim, a zero divisor or embedding options (`ADVERSARIAL`), the same value and `axis_links` against the executed
op; a default reduction over a channel-first layout is refused (`REFUSING`; the plants cover the other refusals); a
callable constant grows as its stated scale."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine.defn import diff
from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import Const, Defn, Draw, Rec, walk
from tensor_engine.exponents import ONE
from tensor_engine.graph import Dim
from tensor_engine.primitives import of
from tests.defn_corpus import ADVERSARIAL, REFUSING, corpus, graph, head_selection
from tests.lipschitz_harness import build

KINDS = ("act", "add", "attend", "bias", "concat", "contract", "delta_rule", "depth_push", "depth_read", "depth_stack",
         "dropout", "expand", "feature_reduce", "feature_softmax", "gain", "grouped", "hyper_residual", "keymask",
         "lerp", "linear", "mix", "mul", "norm", "offset", "pool", "position_reduce", "reshape", "residual", "rope",
         "route", "scale", "scan", "score_bias", "shortconv", "sink_softmax", "sinkhorn", "softmax", "spatial_pool",
         "spatial_transform", "stop_gradient", "stream", "stream_map", "unfold", "zero")
GRADIENT_KINDS = ("add",)       # the term differentiates as the kernel does: broadcast inputs get their summed gradient


def gradients(run, xs):
    leaves = [x.detach().clone().requires_grad_() for x in xs]
    y = run(leaves)
    cotangent = torch.randn(y.shape, dtype=y.dtype, generator=torch.Generator().manual_seed(2))
    return torch.autograd.grad(y, leaves, cotangent)


# `corpus` cases the others cover: same lines of `tensor_engine/defn` and every `defn` / `executes_as`, and no attribute
# value of their own that branches in a kernel or moves a term; the other users of `corpus` still run them
COVERED = frozenset("""attention conformance_delta_rule conformance_depth_push conformance_depth_read
conformance_keymask conformance_mix conformance_sinkhorn conformance_spatial_pool conformance_stop_gradient
conformance_unfold conformance_zero contract_over_two depth_random head_selection head_selection_over lookup
modern moe_unnormalized per_head pool_blocks pool_one_slot traced_batch_norm_1d traced_batch_norm_2d traced_layer_norm
transformer""".split())


@pytest.mark.parametrize("make,base,inputs", [pytest.param(*case, id=name) for name, case in corpus(KINDS).items()
                                               if name not in COVERED])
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
        if defn is None:
            continue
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
        if op.kind in GRADIENT_KINDS:
            by_term = gradients(lambda leaves: interpret(defn, op, leaves, w, ctx), xs)
            by_kernel = gradients(lambda leaves: defn.executes_as(leaves, w, ctx), xs)
            for i, (a, b) in enumerate(zip(by_term, by_kernel)):
                torch.testing.assert_close(a, b, rtol=0, atol=1e-12, msg=lambda m, i=i, op=op: (
                    f"{op.kind} {op.output.name} input {i} gradient: {m}"))
        _constant_scales_hold(defn, ctx, g)
        checked += 1
    assert checked, "the model ran no op of a kind with a term"


# The corpus cases holding a recurrence: the first-position prefix sum and each delta-rule variant.
RECURRENT = ("scans", *(name for name in corpus(KINDS) if name.startswith("delta_rule_")))


@pytest.mark.parametrize("name", RECURRENT)
def test_a_recurrences_symbolic_reverse_is_its_kernels_gradient(name):
    """`diff.adjoint`'s reverse scan of a `Rec`, interpreted at a cotangent, is torch autograd of the op's kernel on
    each input: the symbolic reverse the engine reads (Core/TermEval evaluates no Rec)."""
    make, base, inputs = corpus(KINDS)[name]
    g = graph(make)
    own = {n: dim.base_size for n, dim in g.dims.items() if dim.base_size is not None}
    model = build(g, base=own if base is None else base)
    model.tape = []
    torch.manual_seed(1)
    model(None, inputs=inputs(model))
    checked = 0
    for op, layer, xs, _ in model.tape:
        defn = of(op).defn(op)
        if defn is None or not any(isinstance(t, Rec) for t in walk(defn.out)):
            continue
        w = None if op.param is None else model.used_parameter(op, layer).detach()
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        xs = [x.detach() for x in xs]
        leaves = [x.clone().requires_grad_() for x in xs]
        y = defn.executes_as(leaves, w, ctx)
        dy = torch.randn(y.shape, dtype=y.dtype, generator=torch.Generator().manual_seed(2))
        by_kernel = torch.autograd.grad(y, leaves, dy, allow_unused=True)
        adjoints = diff.adjoint(defn)
        for i, (x, want) in enumerate(zip(xs, by_kernel)):
            got = interpret(Defn(adjoints[i]), op, xs, w, ctx, seed=dy) if i in adjoints else torch.zeros_like(x)
            want = torch.zeros_like(x) if want is None else want
            torch.testing.assert_close(got, want, rtol=0, atol=1e-12 * max(want.abs().max().item(), 1.0),
                                       msg=lambda m, op=op, i=i: f"{op.kind} {op.output.name} input {i}: {m}")
        checked += 1
    assert checked, f"{name}: no op's term holds a recurrence"


def _constant_scales_hold(defn, ctx, g):
    """A callable constant's stated growth (`term.Const.scale`, which `defn.accumulate` reads gains off) is its value's
    from the base shape to every scaling axis at 16."""
    ratios = {axis: 16 for axis in g.scaling_axes}
    grown = replace(ctx, ratios=ratios, size=lambda dim: dim.size.count(ratios, ctx.size(dim)))
    for t in walk(defn.out):
        if isinstance(t, Const) and t.scale is not None:
            assert t.resolve(grown) / t.resolve(ctx) == pytest.approx(t.scale.factor(ratios), rel=1e-12), t


def _executed_axes(t, rank: int) -> list[int]:
    """The executed axis of each of ``t``'s dims in a tensor of ``rank`` axes: its layout's (a repeated dim's
    occurrences in order), else the trailing ones."""
    if t.physical_layout is None:
        return list(range(rank - len(t.dims), rank))
    layout = t.physical_layout
    if len(layout) > rank:      # a module's tensor drops the layout's size-1 entries
        layout = tuple(e for e in layout if isinstance(e, (Dim, str)) or e not in (1, ONE))
    homes: dict = {}
    for axis, entry in enumerate(layout):
        if isinstance(entry, Dim):
            homes.setdefault(entry, []).append(axis)
    taken: dict = {}
    axes = []
    for d in t.dims:
        axes.append(homes[d][taken.get(d, 0)])
        taken[d] = taken.get(d, 0) + 1
    return axes


def _param_axis(p, side: str, j: int) -> int:
    """The stored axis of the ``j``-th dim of a side of the parameter (`Param.shape`: group, out, in)."""
    sides = ("group_dims", "out_dims", "in_dims")
    return sum(len(getattr(p, s)) for s in sides[:sides.index(side)]) + j


def _rolled(op, xs, w, y, group):
    """The inputs and parameter with every slot of ``group`` (one coordinate space) shifted by one, and the output axes
    of the group."""
    xs, out = list(xs), []
    for slot in group:
        if slot[0] == "in":
            xs[slot[1]] = xs[slot[1]].roll(1, _executed_axes(op.inputs[slot[1]], xs[slot[1]].dim())[slot[2]])
        elif slot[0] == "param":
            w = w.roll(1, _param_axis(op.param, slot[1], slot[2]))
        else:
            out.append(_executed_axes(op.output, y.dim())[slot[1]])
    return xs, w, out


@pytest.mark.parametrize("name", ADVERSARIAL)
def test_term_and_axis_links_run_as_the_kernel_on_the_adversarial_cases(name):
    op, xs, w = ADVERSARIAL[name]()
    p = of(op)
    defn = p.defn(op)
    ctx = SimpleNamespace(dtype=torch.float64, factor=lambda op: 1.0, size=lambda d: d.base_size, ratios={},
                          buffer=lambda n: None)
    y = p.run(op, xs, w, ctx)
    close = dict(rtol=0, atol=1e-12 * max(y.nan_to_num().abs().max().item(), 1.0), equal_nan=True)
    torch.testing.assert_close(interpret(defn, op, xs, w, ctx), y, **close)
    for group in p.axis_links(op):
        moved, w_moved, out = _rolled(op, xs, w, y, group)
        expected = y
        for axis in out:
            expected = expected.roll(1, axis)
        torch.testing.assert_close(p.run(op, moved, w_moved, ctx), expected, **close)


@pytest.mark.parametrize("name", REFUSING)
def test_a_norm_whose_named_axes_do_not_hold_its_extents_or_gain_is_refused(name):
    build_norm, message = REFUSING[name]
    with pytest.raises(ValueError, match=message):
        op = build_norm()
        of(op).defn(op)


def test_a_slice_without_coordinates_is_a_plain_regroup_only_where_its_feature_count_is_provably_kept():
    """`Reshape._run` refuses a slice that may change the feature count (which positions it folds in is not recorded):
    its term regroups the innermost position axis and the features together; an identical or equally sized feature set
    is a regroup."""
    from tensor_engine.defn.structure import selects
    from tensor_engine.graph import Graph
    g = Graph()
    a, b, c = (g.dim(name, width=1, base_size=size) for name, size in (("a", 4), ("b", 8), ("c", 4)))
    x = g.input("x", (a,), encoding="dense")
    folded, same, resized = (g.slice(x, dims, name).producer for dims, name in (((b,), "f"), ((a,), "s"), ((c,), "r")))

    def positions(op):
        return [l for l in of(op).defn(op).out.labels if l.sort == "p"]
    assert selects(of(folded).defn(folded).out)
    assert len(positions(folded)) == len(positions(same)) == len(positions(resized)) == 1
    assert positions(folded) != positions(same) == positions(resized)


def test_a_sum_broadcast_over_the_batch_adds_no_copies_to_the_gradient_exponent():
    """Gradients are per example: traced GPT's position table, added across the batch, has its token table's gradient
    scale and eps."""
    import torch
    from tensor_engine import ADAM, derive_for, parameterize, trace
    from tensor_engine.model_zoo.torch_models import GPT
    graph = trace(GPT, lambda m: (torch.randint(0, 64, (2, 16)),), (32, 64), {"idx": "BT"}).graph
    d = derive_for(graph, ADAM)
    assert d.grad["wpe.weight"] == d.grad["wte.weight"]
    assert parameterize(d, ADAM)["wpe.weight"].eps == parameterize(d, ADAM)["wte.weight"].eps


def test_a_position_broadcast_path_leaves_the_parameter_behind_the_scatter_as_without_it():
    """The first position's token added to every position: `W_in` has the coefficients it has without the path (the
    token's own gradient is a `seq` sum at one position, an open case)."""
    from tensor_engine import ADAM, SGD, derive_for, parameterize
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import DENSE, Graph
    from tensor_engine.objectives import MSE

    def coefficients(token, optimizer):
        seq = Mono.of(seq=1)
        g = Graph(seq=seq, positions=seq, uses=seq)
        w = g.dim("w", width=1)
        h = g.linear(g.input("x", g.dim("in"), encoding=DENSE), w, "W_in")
        z = g.add(h, g.slice(h, (w,), "token", position_index=(1, slice(0, 1)))) if token else h
        g.loss(g.linear(z, g.dim("out"), "W_out"), MSE)
        rule = parameterize(derive_for(g, optimizer), optimizer)["W_in"]
        return rule.lr, getattr(rule, "eps", None)
    for optimizer in (SGD, ADAM):
        assert coefficients(True, optimizer) == coefficients(False, optimizer)


def test_an_outer_sum_over_two_positions_derives_with_the_sum_noncancellation_stated():
    """a (B,1,T,d) + b (B,T,1,d): the outer sum's positions are the product of the two, not a regrouping."""
    from tensor_engine import SGD, derive_for, parameterize
    from tensor_engine.assumptions import USE_SUM_NONCANCELLATION
    from tensor_engine.exponents import Mono
    from tensor_engine.graph import DENSE, Graph
    from tensor_engine.objectives import CROSS_ENTROPY
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1)
    a, b = g.input("a", d, encoding=DENSE), g.input("b", d, encoding=DENSE)
    a.layout, b.layout = ("batch", 1, g.counts.seq, d), ("batch", g.counts.seq, 1, d)
    g.loss(g.linear(g.add(a, b), g.dim("out"), "W"), CROSS_ENTROPY)
    derived = derive_for(g, SGD)
    assert str(parameterize(derived, SGD)["W"].lr) == "n^-1"
    assert USE_SUM_NONCANCELLATION in derived.param_stated["W"]


def test_a_one_key_top_k_row_caps_the_loss_key_count_at_one():
    """A top-k of one key leaves a singleton row (the term's cap, its mask's count, does not see that), as `shown`
    reads in `loss_key_count`; more than the row's keys stay the selection count."""
    from tensor_engine.primitives.base import loss_key_count
    assert loss_key_count(head_selection(1).tensors["shown"])[0] == 1
    assert loss_key_count(head_selection(8).tensors["shown"])[0].base_size == 8
