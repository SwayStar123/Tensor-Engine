"""A primitive's term (`Primitive.defn`) against its kernel: the term interpreted (`defn.run.interpret`) gives the
output its `executes_as` kernel does, on every op of a kind with a term in `defn_corpus`'s graphs, at float64
(rounding of a different summation order only: 1e-12 of the output's scale); and, on ops with two position axes, a
repeated dim, a zero divisor or a custom backward (`ADVERSARIAL`), the same gradients and the facts its hooks read
from the term (`axis_links`, `divisor_nonzero`) against the executed op."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensor_engine.defn.run import interpret
from tensor_engine.primitives import of
from tensor_engine.index_maps import reads
from tensor_engine.errors import FrontendError
from tests.defn_corpus import ADVERSARIAL, READS, REFUSED, corpus, graph, reads_case
from tests.lipschitz_harness import build

KINDS = ("act", "attend", "delta_rule", "linear", "norm", "route")


@pytest.mark.parametrize("make,base,inputs", [pytest.param(*case, id=name) for name, case in corpus(KINDS).items()])
def test_term_runs_as_its_kernel(make, base, inputs):
    g = graph(make)
    own = {name: dim.base_size for name, dim in g.dims.items() if dim.base_size is not None}
    model = build(g, base=own if base is None else base)
    model.tape = []
    torch.manual_seed(1)
    model(None, inputs=inputs(model))
    checked = 0
    for op, layer, xs, out in model.tape:
        defn = of(op).defn(op)
        if defn is None:
            continue
        w = None if op.param is None else model.used_parameter(op, layer)
        ctx = replace(model.ctx, buffer=lambda n, layer=layer: model.fixed_buffer(n, layer))
        y = interpret(defn, op, xs, w, ctx)
        torch.testing.assert_close(y, out, rtol=0, atol=1e-12 * max(out.abs().max().item(), 1.0),
                                   msg=lambda m, op=op: f"{op.kind} {op.output.name}: {m}")
        checked += 1
    assert checked, "the model ran no op of a kind with a term"


def _executed_axes(t, rank: int) -> list[int]:
    """The executed axis of each of ``t``'s dims at a tensor of ``rank`` axes (its recorded layout's, else the
    trailing ones; a repeated dim's occurrences in order)."""
    if t.physical_layout is None:
        return list(range(rank - len(t.dims), rank))
    seen: dict = {}
    return [[a for a, e in enumerate(t.physical_layout) if e == d][seen.__setitem__(d, seen.get(d, -1) + 1) or seen[d]]
            for d in t.dims]


def _rolled(op, xs, w, y, group):
    """The inputs and parameter with every slot of ``group`` (one coordinate space) shifted by one, and the output axes
    of the group."""
    xs, out = list(xs), []
    for slot in group:
        if slot[0] == "in":
            xs[slot[1]] = xs[slot[1]].roll(1, _executed_axes(op.inputs[slot[1]], xs[slot[1]].dim())[slot[2]])
        elif slot[0] == "param":
            p = op.param
            sides = {"group_dims": 0, "out_dims": len(p.group_dims), "in_dims": len(p.group_dims) + len(p.out_dims)}
            w = w.roll(1, sides[slot[1]] + slot[2])
        else:
            out.append(_executed_axes(op.output, y.dim())[slot[1]])
    return xs, w, out


@pytest.mark.parametrize("name", ADVERSARIAL)
def test_term_runs_as_its_kernel_where_axes_repeat_or_a_divisor_vanishes(name):
    op, xs, w = ADVERSARIAL[name]()
    p = of(op)
    defn = p.defn(op)
    ctx = SimpleNamespace(dtype=torch.float64, factor=lambda op: 1.0, size=lambda d: d.base_size, ratios={},
                          buffer=lambda n: None)
    y = p.run(op, xs, w, ctx)
    scale = max(y.nan_to_num().abs().max().item(), 1.0)
    close = dict(rtol=0, atol=1e-12 * scale, equal_nan=True)
    torch.testing.assert_close(interpret(defn, op, xs, w, ctx), y, **close)
    leaves = [t.clone().requires_grad_() for t in (*xs, *([] if w is None else [w]))]
    seed = torch.randn(y.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    got = [torch.autograd.grad(f(leaves[:len(xs)], None if w is None else leaves[-1], ctx), leaves, seed,
                               allow_unused=True, materialize_grads=True)
           for f in (lambda a, b, c: interpret(defn, op, a, b, c), lambda a, b, c: p.run(op, a, b, c))]
    same = all(torch.allclose(a, b, **{k: v for k, v in close.items() if k != "equal_nan"}, equal_nan=True)
               for a, b in zip(*got))
    assert same == (defn.gradient is None), f"{name}: the term's gradient {'is' if same else 'is not'} the kernel's"
    for group in p.axis_links(op):
        moved, w_moved, out = _rolled(op, xs, w, y, group)
        expected = y
        for axis in out:
            expected = expected.roll(1, axis)
        torch.testing.assert_close(p.run(op, moved, w_moved, ctx), expected, **close)
    if op.kind == "norm":
        step = SimpleNamespace(ctx=ctx, op=op, constants=xs)
        nonzero = torch.as_tensor(p.divisor_nonzero(op, [False], step))
        assert not (nonzero & ~torch.isfinite(y)).any(), f"{name}: a divisor called nonzero where the kernel gives NaN"


def _resolved(index, length: int) -> set[int]:
    return set(range(length)) if index is None else {i % length for i in index}


@pytest.mark.parametrize("name", REFUSED)
def test_the_frontend_refuses_a_composition_whose_reads_it_does_not_model(name):
    with pytest.raises(FrontendError):
        reads_case(name)


@pytest.mark.parametrize("name", [name for name in READS if name not in REFUSED])
def test_derived_reads_match_the_gradient_support_of_compositions(name):
    """Through the shipped path (a traced module, `index_maps.reads`): a position a tensor's read says unread has
    exactly zero gradient, one it must read has some; a feature outside the parts read has none."""
    graph, run = reads_case(name)
    found = reads(graph)[0]
    grads = run()
    lins = [op.output for op in graph.ops if op.kind == "linear"]
    for tensor, grad in zip(lins, grads):
        read = found[tensor]
        length, width = grad.shape[1], grad.shape[-1]
        by_position, by_feature = (grad.abs().sum(a) > 0 for a in ((0, 2), (0, 1)))
        may = _resolved(read.may, length)
        must = _resolved(read.must, length) - _resolved(read.missing, length) if read.must is None else \
            _resolved(read.must, length)
        live = {p for p in range(length) if by_position[p]}
        assert live <= may, f"{name}: {tensor.name} has a gradient at an unread position"
        assert must <= live, f"{name}: {tensor.name} reads a position of zero gradient"
        for _, parts in read.features:
            kept = {f for f in range(width) if any(lo * width <= f < hi * width for lo, hi in parts)}
            live_features = {f for f in range(width) if by_feature[f]}
            assert live_features <= kept, f"{name}: {tensor.name} has a gradient at an unread feature"
