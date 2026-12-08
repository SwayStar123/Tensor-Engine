"""The Tensor Programs limits of the frontier primitives (`Primitive.limit`) against finite-width execution.


Each case trains a graph that uses the primitives in the width limit (`tp.program.LimitModel`) and at finite widths
(`tp.finite`), under the engine's rules, and compares every tensor's RMS at every step (`tests/tp_checks.py`: converged
series only, tolerance from the number of independent entries). The limit of an op is a composition of series
operations (bilinear moments, smooth maps, fixed linear maps, a selection), so this checks the composition, the tape's
backward pass through it and the update rules acting on its parameters at once. The widths are two ratios of a base of
16-32 (the finite side), the particle count of the limit 32 per base unit.
"""
import math
import re
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import FIXED_EPS_PARTICLES, NORMALISER_TAIL
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.physical_layout import PhysicalLayout
from tensor_engine.primitives.rope import rotary

from . import bands
from .cached import cache
from .known_misses import listed
from .tp_checks import Family, Sizing, assert_decided, data, limit_vs_finite, series_at
from tensor_engine.model_zoo.models import dropout_mlp
from tensor_engine.tp.select import UNTRACKED
from tensor_engine.tp.series import UNDETERMINED
from .tp_models import lerp_offset, shared_kv_attention
from tensor_engine.errors import DerivationError, LimitRefusal

pytestmark = pytest.mark.slow


def pairwise_scores(g, heads):
    """A (query, key, heads) score tensor, built as attention builds it."""
    channel = g.dim("channel")
    q, k = (g.input(name, (heads, channel), encoding="dense") for name in "qk")
    return g.contract(q, k, channel, "scores")


# ----- one primitive per case: the repo's own conformance graphs, at small sizes ---------------------------------------


@pytest.mark.parametrize("per_head", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_score_bias_fixed_gather_values_and_vjp(per_head, masked):
    from types import SimpleNamespace

    from tensor_engine import torch_ops
    from tensor_engine.primitives import of
    from tensor_engine.provenance import source
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    g = Graph()
    heads, rows = g.dim("heads"), g.dim("rows", base_size=5)
    x = pairwise_scores(g, heads)
    index = ((0, 1, 0, -1), (2, 0, -1, 2), (1, 1, 0, 2))
    op = g.score_bias(x, "biased", rows, index, (heads,) if per_head else ()).producer
    tape = Tape(Layout(g, {"heads": 3, "rows": 5, "channel": 2}, 1))
    gen = torch.Generator().manual_seed(7)
    values = [torch.randn(2, 3, 4, 3, generator=gen, dtype=torch.float64) for _ in range(3)]
    tables = [torch.randn((5, 3) if per_head else (5,), generator=gen, dtype=torch.float64) for _ in range(3)]
    exponents = (0, Fraction(-1, 2), -1)
    score_series = sum((Series.of(v, e) for e, v in zip(exponents, values)), Series())
    table_parity = source("table")
    tape.layout.add_source("table", op.param.out_dims)
    table_series = sum((Series.of(v, e, table_parity, dependencies={"table_draw"})
                        for e, v in zip(exponents, tables)), Series())
    mask = torch.zeros_like(values[0], dtype=torch.bool) if masked else None
    if masked:
        mask[:, :, 2] = True
    scores = Node(score_series, ("B", "P", "K", heads), values[0].shape, "scores", mask)
    table = Node(table_series, op.param.out_dims, tables[0].shape, "table")
    model = SimpleNamespace(param=lambda op, layer: table, tape=tape, dtype=torch.float64,
                            fixed_map=tape.linear_map)
    out = of(op).limit(op, model, [scores], 0, "biased")
    assert (out.mask is None) if mask is None else torch.equal(out.mask, mask)
    for term in out.value.terms.values():
        assert any(parity == table_parity and "table_draw" in dependencies
                   for _, parity, dependencies in term.parts())
    seed = torch.randn(out.shape, generator=gen, dtype=torch.float64)
    if masked:
        seed = seed.masked_fill(mask, 0)
    tape.backward([(out, Series.of(seed))])
    for ratio in (4, 25):
        finite_x = series_at(score_series, ratio).requires_grad_()
        finite_b = series_at(table_series, ratio).requires_grad_()
        literal = finite_x if mask is None else finite_x.masked_fill(mask, float("-inf"))
        expected = torch_ops.indexed_bias(literal, finite_b, index)
        actual = series_at(out.value, ratio)
        if masked:
            actual = actual.masked_fill(out.mask, float("-inf"))
        torch.testing.assert_close(actual, expected)
        expected.backward(seed)
        torch.testing.assert_close(scores.grad.coef(0), finite_x.grad)
        torch.testing.assert_close(table.grad.coef(0), finite_b.grad)
        assert torch.equal(finite_b.grad[3:], torch.zeros_like(finite_b.grad[3:]))
    torch.testing.assert_close(out.value.coef(0)[:, 0, 3], values[0][:, 0, 3])   # -1 is visible


@pytest.mark.parametrize("pattern", ["constant", "zero_mean"])
def test_score_bias_broadcast_gradient_is_a_true_growing_sum(pattern):
    """The table's gradient sums the growing heads: a constant gradient is a law of large numbers (r^1), a zero-mean
    deterministic one is exactly zero, as the executed vjp's."""
    from types import SimpleNamespace

    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    g = Graph()
    heads, rows = g.dim("heads", width=1), g.dim("rows", base_size=3)
    op = g.score_bias(pairwise_scores(g, heads), "biased", rows, ((0, 0), (1, -1))).producer
    virtual = 7        # the fewest particles whose sum's null test resolves the constant from a zero-mean sum
    tape = Tape(Layout(g, {"heads": 2, "rows": 3, "channel": 2}, virtual))
    scores = Node(Series.of(torch.ones(2, 2, 2, 2 * virtual, dtype=torch.float64)),
                  ("B", "P", "K", heads), (2, 2, 2, 2 * virtual))
    table = Node(Series.of(torch.ones(3, dtype=torch.float64)), (rows,), (3,))
    model = SimpleNamespace(param=lambda op, layer: table, tape=tape, dtype=torch.float64,
                            fixed_map=tape.linear_map)

    def seed(width):
        ones = torch.ones(2, 2, 2, width, dtype=torch.float64)
        return ones if pattern == "constant" else ones * (-1.0) ** torch.arange(width)

    out = of(op).limit(op, model, [scores], 0, "biased")
    tape.backward([(out, Series.of(seed(2 * virtual)))])
    for ratio in (4, 9):
        finite_b = torch.ones(3, dtype=torch.float64, requires_grad=True)
        finite = of(op).run(op, [torch.ones(2, 2, 2, 2 * ratio, dtype=torch.float64)], finite_b, None)
        (finite * seed(2 * ratio)).sum().backward()
        actual = torch.zeros(3, dtype=torch.float64) if table.grad is None else series_at(table.grad, ratio)
        torch.testing.assert_close(actual, finite_b.grad)
    assert (table.grad is None) == (pattern == "zero_mean")


def test_score_bias_constant_softmax_row_has_exactly_zero_table_gradient():
    from types import SimpleNamespace

    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    g = Graph()
    heads, rows = g.dim("heads"), g.dim("rows", base_size=3)
    op = g.score_bias(pairwise_scores(g, heads), "biased", rows,
                      ((0, 0, 0, 0), (1, 1, 1, 1)), (heads,)).producer
    tape = Tape(Layout(g, {"heads": 2, "rows": 3, "channel": 2}, 1))
    scores = Node(Series.of(torch.zeros(2, 2, 4, 2, dtype=torch.float64)),
                  ("B", "P", "K", heads), (2, 2, 4, 2))
    table = Node(Series.of(torch.ones(3, 2, dtype=torch.float64)), (rows, heads), (3, 2))
    model = SimpleNamespace(param=lambda op, layer: table, tape=tape, dtype=torch.float64,
                            fixed_map=tape.linear_map)
    biased = of(op).limit(op, model, [scores], 0, "biased")
    probabilities = tape.smooth(lambda a: a.softmax(2), [biased], [None], biased.axes)
    seed = torch.arange(32, dtype=torch.float64).reshape(scores.shape)
    tape.backward([(probabilities, Series.of(seed))])
    assert table.grad is None or table.grad.is_zero
    finite_b = table.value.coef(0).clone().requires_grad_()
    finite = of(op).run(op, [scores.value.coef(0)], finite_b, None).softmax(2)
    (finite * seed).sum().backward()
    assert torch.equal(finite_b.grad, torch.zeros_like(finite_b))


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("masked", [False, True])
def test_group_softmax_joint_series_values_and_vjp(axis, masked):
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    x = g.input("x", feature, encoding="dense")
    x.layout = (Mono(), "batch", feature) if axis == 0 else ("batch", Mono(), feature)
    output = g.group_softmax(x, axis, (0, 2, 0, 1, 2, 2), "probabilities")
    g.loss(output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 3}, virtual=2, sample=8)
    gen = torch.Generator().manual_seed(12)
    base = torch.randn(2, 1, 3, generator=gen, dtype=torch.float64)
    correlated = base.expand(2, 6, 3) + 0.2 * torch.randn(2, 6, 3, generator=gen, dtype=torch.float64)
    coefficients = [correlated, torch.randn(2, 6, 3, generator=gen, dtype=torch.float64) / 10,
                    torch.randn(2, 6, 3, generator=gen, dtype=torch.float64) / 20]
    if axis == 0:
        coefficients = [c.transpose(0, 1) for c in coefficients]
    series = sum((Series.of(c, e) for e, c in zip((0, Fraction(-1, 2), -1), coefficients)), Series())
    mask = torch.zeros_like(coefficients[0], dtype=torch.bool) if masked else None
    if masked:
        mask.select(axis, 0).fill_(True)          # group 0 now has a single visible member
        mask.select(axis, 4).fill_(True)
    node = Node(series, model.act_axes(x), coefficients[0].shape, "x", mask)
    op = output.producer
    out = of(op).limit(op, model, [node], 0, "probabilities")
    assert out.axes == model.act_axes(output) and out.mask is None
    seed = torch.randn(out.shape, generator=gen, dtype=torch.float64)
    model.tape.backward([(out, Series.of(seed))])
    errors = []
    for ratio in (64, 256):
        value = series_at(series, ratio).requires_grad_()
        literal = value if mask is None else value.masked_fill(mask, float("-inf"))
        expected = of(op).run(op, [literal], None, model.ctx)
        (expected * seed).sum().backward()
        errors.append(max(float((series_at(out.value, ratio) - expected).abs().max()),
                          float((series_at(node.grad, ratio) - value.grad).abs().max())))
        torch.testing.assert_close(out.value.coef(0).select(axis, 3), torch.ones_like(seed.select(axis, 3)))
        for term in node.grad.terms.values():
            assert torch.equal(term.coef.select(axis, 3), torch.zeros_like(seed.select(axis, 3)))
            if masked:
                assert torch.equal(term.coef[mask], torch.zeros_like(term.coef[mask]))
    assert errors[0] < 2e-5 and errors[1] < errors[0] / 4


def test_group_softmax_refuses_the_executors_nan_empty_group():
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    x = g.input("x", g.dim("feature"), encoding="dense")
    x.layout = ("batch", Mono(), x.dims[0])
    output = g.group_softmax(x, 1, (0, 0, 1), "p")
    g.loss(output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 2}, virtual=2, sample=8)
    values = torch.zeros(1, 3, 2, dtype=torch.float64)
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, :2] = True
    node = Node(Series.of(values), model.act_axes(x), values.shape, "x", mask)
    op = output.producer
    assert torch.isnan(of(op).run(op, [values.masked_fill(mask, float("-inf"))], None, model.ctx)).any()
    with pytest.raises(LimitRefusal, match="empty masked softmax group.*NaNs"):
        of(op).limit(op, model, [node], 0, "p")


def test_key_softmax_refuses_a_fully_masked_row():
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    probabilities = g.softmax(pairwise_scores(g, feature), "p", mask="none")
    g.loss(probabilities)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 4, "channel": 2}, virtual=2, sample=8)
    values = torch.randn(2, 3, 4, 4, dtype=torch.float64)
    mask = torch.zeros_like(values, dtype=torch.bool)
    node = Node(Series.of(values), ("B", "P", "K", feature), values.shape, "x", mask)
    op = probabilities.producer
    of(op).limit(op, model, [node], 0, "p")                 # every row has visible keys
    mask[:, 1] = True
    assert torch.isnan(of(op).run(op, [values.masked_fill(mask, float("-inf"))], None, model.ctx)).any()
    with pytest.raises(LimitRefusal, match="fully masked softmax row.*NaNs"):
        of(op).limit(op, model, [node], 0, "p")


def test_causal_softmax_refuses_a_row_visible_only_on_future_keys():
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    probabilities = g.softmax(pairwise_scores(g, feature), "p")
    g.loss(probabilities)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 4, "channel": 2}, virtual=2, sample=8)
    values = torch.randn(2, 3, 4, 4, dtype=torch.float64)
    mask = torch.zeros_like(values, dtype=torch.bool)
    node = Node(Series.of(values), ("B", "P", "K", feature), values.shape, "x", mask)
    op = probabilities.producer
    of(op).limit(op, model, [node], 0, "p")                 # the causal mask leaves every row a visible key
    mask[:, 0, :1] = True                                   # query 0 keeps only future keys
    assert torch.isnan(of(op).run(op, [values.masked_fill(mask, float("-inf"))], None, model.ctx)).any()
    with pytest.raises(LimitRefusal, match="fully masked softmax row.*NaNs"):
        of(op).limit(op, model, [node], 0, "p")


def test_pairwise_reshape_refuses_a_physical_shape_that_regroups_the_position_axes():
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    x = pairwise_scores(g, feature)
    output = g.reshape(x, x.dims, "mapped")
    output.producer.attrs.update(physical_shape=("batch", 6, 2, feature), source_batch_axis=0)
    g.loss(output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 4, "channel": 2}, virtual=2, sample=8)
    values = torch.randn(2, 3, 4, 4, dtype=torch.float64)
    node = Node(Series.of(values), ("B", "P", "K", feature), values.shape, "x")
    op = output.producer
    assert of(op).run(op, [values], None, model.ctx).shape == (2, 6, 2, 4)
    with pytest.raises(LimitRefusal, match="keep the leading"):
        of(op).limit(op, model, [node], 0, "mapped")


def test_score_bias_refuses_scores_that_are_not_pairwise():
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    heads, rows = g.dim("heads"), g.dim("rows", base_size=5)
    x = pairwise_scores(g, heads)
    op = g.score_bias(x, "biased", rows, ((0, 1, 0, -1), (2, 0, -1, 2), (1, 1, 0, 2)), ()).producer
    g.loss(op.output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"heads": 3, "rows": 5, "channel": 2}, virtual=2, sample=8)
    values = torch.randn(2, 3, dtype=torch.float64)
    node = Node(Series.of(values), ("B", heads), values.shape, "x")
    with pytest.raises(LimitRefusal, match="pairwise"):
        of(op).limit(op, model, [node], 0, "biased")


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=lambda o: o.name)
@pytest.mark.parametrize("per_head", [False, True])
@pytest.mark.parametrize("tied", [False, True], ids=["one-read", "tied-reads"])
def test_score_bias_fixed_training_matches_executed_table_updates(optimizer, per_head, tied):
    from tensor_engine.tp.finite import finite_trace
    from tensor_engine.tp.program import LimitModel

    g = Graph()
    heads, channel, classes, rows = (g.dim(name) for name in ("heads", "channel", "classes", "rows"))
    q, k, v = (g.input(name, (heads, channel), encoding="dense") for name in "qkv")
    scores = g.contract(q, k, channel, "scores")
    scores = g.keymask(scores, "masked", "window", count=2)
    index = ((0, -1, 1), (1, 0, 1), (0, 1, 0))
    biased = g.score_bias(scores, "biased", rows, index, (heads,) if per_head else (), param_name="table")
    if tied:        # the table read again at other pairs (two depth blocks of a tied stack): its gradient sums both
        biased = g.score_bias(biased, "again", rows, ((1, 1, 0), (-1, 0, 1), (0, 1, 1)),
                              (heads,) if per_head else (), param_name="table")
    p = g.softmax(biased, "probabilities", mask="none")
    g.loss(g.reshape(g.attend(p, v, "attended"), (classes,), "logits"), CROSS_ENTROPY)
    base = {"heads": 2, "channel": 2, "classes": 4, "rows": 3}
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer)
    gen = torch.Generator().manual_seed(3)
    inputs = {name: torch.randn(2, 3, 2, 2, generator=gen) for name in "qkv"}
    tokens, targets = torch.zeros(2, 3, dtype=torch.long), torch.tensor([[0, 1, 2], [3, 0, 1]])
    finite = finite_trace(g, d, rules, optimizer, base, {"width": 8.0}, tokens, targets, 2,
                          inputs=inputs, base_eps=1e-6)
    model = LimitModel(g, d, rules, optimizer, base, virtual=2, sample=8, base_eps=1e-6)
    for step in range(3):
        values = model.forward(tokens, step=step, inputs=inputs)
        table = model.params["table__0"]
        actual = table.zeros(model.dtype) if table.value.is_zero else series_at(table.value, 8)
        expected = finite["params"][step]["table__0"] * finite["mult"]["table__0"]
        torch.testing.assert_close(actual.float(), expected, atol=0, rtol=1e-5)
        assert torch.equal(actual[2], torch.zeros_like(actual[2]))       # unused bucket stays untouched
        for name in ("biased", "probabilities", "logits"):
            node = values[(name, 0)]
            value = series_at(node.value, 8)
            if node.mask is not None:
                value = value.masked_fill(node.mask, float("-inf"))
            torch.testing.assert_close(value.float(), finite["values"][step][(name, 0)], atol=0, rtol=1e-5)
        if step < 2:
            model.backward(targets)
            model.step(step + 1)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_score_bias_limit_training(optimizer):
    from tensor_engine.primitives.score_bias import conformance_graph

    base = {"feats": 16, "d_model": 32, "heads": 2, "head_dim": 16, "buckets": 4, "classes": 8}
    tokens, targets, inputs = data(positions=5, dense=8)
    # at r = 8 Adam's O(1/r) error of unrelated rows exceeds the band
    cmp = limit_vs_finite(conformance_graph(), optimizer, base, tokens, targets, 2, inputs=inputs, gradients=True,
                          ratios=(16, 32), seeds=Sizing(16, 0.24, 73))
    with Family() as family:
        family.converges(cmp)
        for ratio in cmp.ratios:
            checked = {(step, key[0]) for step, key in family.match(cmp, ratio)}
            assert {(0, "biased"), (1, "biased"), (2, "biased")} <= checked
            # the gradient falls like 1/r, below the default floor at r = 32: compare it at its own scale
            assert (0, ("grad biased", 0)) in family.match(cmp, ratio, {"grad biased"}, floor=0)


@pytest.mark.parametrize("optimizer", [SGD, MUON], ids=lambda o: o.name)
def test_depth_tied_score_table_is_one_parameter_read_by_every_block(optimizer):
    from tensor_engine.tp.program import LimitModel

    g = Graph()
    feats, d, rows = g.dim("feats"), g.dim("d_model", width=1), g.dim("rows", base_size=3)
    heads, head_dim, classes = g.dim("heads", width=1), g.dim("head_dim"), g.dim("classes")
    h = g.stream(g.linear(g.input("x", feats, encoding="dense"), d, "embed"), "stream", depth=Mono.of(depth=1))
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, head_dim, "scores", scale=None, free_axes=("width",))
    biased = g.score_bias(scores, "biased", rows, ((0, -1, 1), (1, 0, 1), (2, 1, 0)), (heads,), zero_init=False,
                          param_name="rel")
    attended = g.reshape(g.attend(g.softmax(biased, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(g.residual(h, g.linear(attended, d, "W_o"), "res"), classes, "W_out"), CROSS_ENTROPY)
    g.tie_depth("rel")
    derivation = derive_for(g, optimizer)
    base = {"feats": 4, "d_model": 4, "heads": 2, "head_dim": 2, "rows": 3, "classes": 3}
    model = LimitModel(g, derivation, parameterize(derivation, optimizer), optimizer, base, {"stream": 3}, virtual=4,
                       sample=8)
    op = next(op for op in g.ops if op.kind == "score_bias")
    assert model.param(op, 0) is model.param(op, 1) is model.param(op, 2)
    trace = model.train(torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, 3, dtype=torch.long), 1,
                        inputs={"x": torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0),
                                                 dtype=torch.float64)})
    assert "rel__1" not in model.params and "rel__0" in trace.updates[0]


@pytest.mark.parametrize("kind", ["bias", "offset", "scale", "reshape", "gather", "expand", "concat"])
def test_masked_score_maps_values_and_vjp(kind):
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    x = pairwise_scores(g, feature)
    # Pairwise scores keep their implicit key axis through views and gathers.
    if kind == "bias":
        output = g.bias(x, "mapped", zero_init=False)
    elif kind == "offset":
        output = g.offset(x, "mapped", value=0.75)
    elif kind == "scale":
        output = g.scale(x, Mono(), "mapped", base_factor=2)
    elif kind == "reshape":
        output = g.reshape(x, (g.dim("left"), g.dim("right")), "mapped")
    elif kind == "gather":
        output = g.slice(x, x.dims, "mapped", position_index=(2, [3, 1, 3, 0]))
    elif kind == "expand":
        output = g.expand(x, (g.dim("copies"), feature), "mapped", new=(0,))
    else:
        output = g.concat([x, x], x.dims, "mapped", along="positions")
    g.loss(output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD,
                       {"feature": 4, "left": 2, "right": 2, "copies": 2, "channel": 2}, virtual=2, sample=8)
    op = output.producer
    values = torch.arange(96, dtype=torch.float64).reshape(2, 3, 4, 4) / 100
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, :, 1] = True
    # Each row has visible entries, including after the repeated gather.
    node = Node(Series.of(values), ("B", "P", "K", feature), values.shape, "x", mask)
    inputs = [node] * len(op.inputs)
    mapped = of(op).limit(op, model, inputs, 0, "mapped")
    finite_x = values.clone().requires_grad_()
    w = None if op.param is None else model.param(op, 0).value.coef(0).detach().requires_grad_()
    if kind == "scale":
        expected = finite_x.masked_fill(mask, float("-inf")) * 2
    else:
        expected = of(op).run(op, [finite_x.masked_fill(mask, float("-inf"))] * len(inputs), w, model.ctx)
    actual = mapped.value.coef(0).masked_fill(mapped.mask, float("-inf"))
    torch.testing.assert_close(actual, expected)
    assert torch.equal(mapped.mask, torch.isneginf(expected))
    # Consume extended-real scores by a softmax, testing its upstream VJP too.
    probabilities = model.tape.smooth(
        lambda a: a.masked_fill(mapped.mask, float("-inf")).softmax(2), [mapped], [None], mapped.axes)
    seed = torch.arange(expected.numel(), dtype=torch.float64).reshape(expected.shape) / expected.numel()
    model.tape.backward([(probabilities, Series.of(seed))])
    (expected.softmax(2) * seed).sum().backward()
    torch.testing.assert_close(node.grad.coef(0), finite_x.grad)
    if w is not None:
        parameter_grad = model.param(op, 0).cotangent()
        actual_grad = torch.zeros_like(w) if parameter_grad is None else parameter_grad.coef(0)
        torch.testing.assert_close(actual_grad, w.grad)


@pytest.mark.parametrize("table", [[0.5, 1.0, 2.0, 3.0], [0.5, 0.0, 2.0, 3.0], [0.5, -1.0, 2.0, 3.0],
                                   [0.5, float("inf"), 2.0, 3.0]], ids=["positive", "zero", "negative", "infinite"])
def test_masked_scale_table_carries_the_mask_or_refuses(table):
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    output = g.scale(pairwise_scores(g, feature), Mono(), "mapped")
    op = output.producer
    op.attrs["table_value"] = table
    g.loss(output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 4, "channel": 2}, virtual=2, sample=8)
    values = torch.arange(96, dtype=torch.float64).reshape(2, 3, 4, 4) / 100
    mask = torch.zeros_like(values, dtype=torch.bool)
    mask[:, :, 1] = True
    node = Node(Series.of(values), ("B", "P", "K", feature), values.shape, "x", mask)
    if table != [0.5, 1.0, 2.0, 3.0]:
        with pytest.raises(LimitRefusal, match="finite positive table"):
            of(op).limit(op, model, [node], 0, "mapped")
        return
    mapped = of(op).limit(op, model, [node], 0, "mapped")
    finite_x = values.clone().requires_grad_()
    expected = of(op).run(op, [finite_x.masked_fill(mask, float("-inf"))], None, model.ctx)
    torch.testing.assert_close(mapped.value.coef(0).masked_fill(mapped.mask, float("-inf")), expected)
    assert torch.equal(mapped.mask, torch.isneginf(expected))
    probabilities = model.tape.smooth(
        lambda a: a.masked_fill(mapped.mask, float("-inf")).softmax(2), [mapped], [None], mapped.axes)
    seed = torch.arange(expected.numel(), dtype=torch.float64).reshape(expected.shape) / expected.numel()
    model.tape.backward([(probabilities, Series.of(seed))])
    (expected.softmax(2) * seed).sum().backward()
    torch.testing.assert_close(node.grad.coef(0), finite_x.grad)


@pytest.mark.parametrize("factor", [0, -1, float("inf"), float("nan")])
def test_masked_scale_refuses_nonpositive_or_nonfinite_multipliers(factor):
    from tensor_engine.tp.series import Scalar, Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    tape = Tape(Layout(Graph(), {}, 1))
    value = torch.ones(1, 2, dtype=torch.float64)
    mask = torch.tensor([[False, True]])
    node = Node(Series.of(value), ("B", "P"), value.shape, mask=mask)
    with pytest.raises(LimitRefusal, match="finite positive scale"):
        tape.scale(node, Scalar(factor))


def test_masked_offset_refuses_nonfinite_constant():
    from types import SimpleNamespace

    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    g = Graph()
    x = g.input("x", ())
    op = g.offset(x, "bad", value=float("inf")).producer
    value = torch.ones(1, 2, dtype=torch.float64)
    node = Node(Series.of(value), ("B", "P"), value.shape, mask=torch.tensor([[False, True]]))
    model = SimpleNamespace(dtype=torch.float64, tape=Tape(Layout(g, {}, 1)))
    with pytest.raises(LimitRefusal, match="finite offset"):
        of(op).limit(op, model, [node], 0, "bad")


def test_unclosed_masked_operation_keeps_the_generic_refusal():
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    x = g.input("x", feature, encoding="dense")
    output = g.mul(x, x, "product")
    g.loss(output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 2}, virtual=2, sample=8)
    value = torch.ones(1, 2, 2, dtype=torch.float64)
    node = Node(Series.of(value), model.act_axes(x), value.shape, mask=torch.zeros_like(value, dtype=torch.bool))
    with pytest.raises(LimitRefusal, match="op's limit does not read the mask"):
        model._run(output.producer, {("x", 0): node}, 0, None)


@pytest.mark.parametrize("keepdim", [False, True])
def test_position_reduce_downstream_growing_matrix_forward_backward(keepdim):
    from tensor_engine import Graph
    from tensor_engine.tp.program import LimitModel

    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    averaged = g.position_reduce(h, "mean", keepdim=keepdim)
    h = g.linear(averaged, width, "W_hidden")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    derivation = derive_for(g, SGD)
    model = LimitModel(g, derivation, parameterize(derivation, SGD), SGD,
                       {"in": 4, "width": 4, "out": 3}, virtual=4, sample=16, seed=0)
    tokens = torch.zeros(2, 3, dtype=torch.long)
    inputs = {"x": torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))}
    values = model.forward(tokens, inputs=inputs)
    mean = values[("mean", 0)]
    expected_axes = ("B", "P", width) if keepdim else ("B", width)
    expected_shape = (2, 1, 16) if keepdim else (2, 16)
    assert mean.axes == expected_axes
    assert mean.shape == expected_shape
    source = values[("W_in", 0)]
    assert mean.value.terms.keys() == source.value.terms.keys()
    for exponent, term in source.value.terms.items():
        torch.testing.assert_close(mean.value.coef(exponent), term.coef.mean(1, keepdim=keepdim))
    targets = torch.tensor([[0], [1]]) if keepdim else torch.tensor([0, 1])
    model.backward(targets)
    for name in ("mean", "W_hidden", "W_out", "W_in"):
        node = values[(name, 0)]
        assert node.grad is not None
        assert all(term.coef.shape == node.shape for term in node.grad.terms.values())
        assert any(term.coef.abs().sum() > 0 for term in node.grad.terms.values())
    updates = model.step(1)
    assert updates["W_hidden__0"] is not None
    assert updates["W_hidden__0"][1] > 0
    assert updates["W_out__0"] is not None
    assert updates["W_out__0"][1] > 0


def test_position_reduce_removed_axis_limit_matches_finite_width():
    from tensor_engine import Graph
    from tensor_engine.exponents import Mono

    g = Graph()
    input_dim = g.dim("in")
    source = g.input("x", input_dim, encoding="dense")
    source.layout = (Mono(), "batch", Mono(), input_dim)
    width = g.dim("width", width=1)
    h = g.linear(source, width, "W_in")
    averaged = g.position_reduce(h, "mean", axes=(0, 2), keepdim=False)
    hidden = g.linear(averaged, width, "W_hidden")
    activated = g.act(hidden, "relu", "relu")
    g.loss(g.linear(activated, g.dim("out"), "W_out"), CROSS_ENTROPY)
    tokens = torch.zeros(2, 1, dtype=torch.long)
    targets = torch.tensor([0, 1])
    inputs = {"x": torch.randn(5, 2, 7, 4, generator=torch.Generator().manual_seed(0))}
    cmp = limit_vs_finite(g, SGD, {"in": 4, "width": 16, "out": 3}, tokens, targets, 1, inputs=inputs,
                          ratios=(32,), gradients=True, seeds=Sizing(32, 0.84, 7))
    expected = {(0, "mean"), (0, "W_hidden"), (0, "grad mean"),
                (0, "grad W_hidden"), (0, "grad W_out"), (1, "W_hidden")}
    with Family() as family:
        assert expected <= {(step, key[0]) for step, key in family.match(cmp, 32, {name for _, name in expected})}


def test_zero_limit_has_exact_values_and_backward_runs():
    from tensor_engine import Graph
    from tensor_engine.tp.program import LimitModel

    g = Graph()
    width = g.dim("width", width=1)
    source = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    zero = g.zero(source, "zero")
    g.loss(g.linear(g.add(source, zero, "out"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    derivation = derive_for(g, SGD)
    model = LimitModel(g, derivation, parameterize(derivation, SGD), SGD,
                       {"in": 4, "width": 4, "classes": 3}, virtual=4, sample=16, seed=0)
    tokens = torch.zeros(2, 3, dtype=torch.long)
    inputs = {"x": torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))}
    values = model.forward(tokens, inputs=inputs)
    assert values[("zero", 0)].value.terms == {}
    model.backward(tokens)
    assert values[("zero", 0)].grad is not None


@pytest.mark.parametrize("width", [2, 4])
def test_bias_shared_storage_slices_match_run_and_limit_with_gradients(width):
    from fractions import Fraction
    from types import SimpleNamespace

    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.torch_model import Shape
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape, Unknown

    g = Graph()
    feature, packed = g.dim("feature"), g.dim("packed")
    source = g.input("x", feature, encoding="dense")
    outputs = [g.bias(source, f"bias_{i}", param_name="packed_bias", param_dims=(packed,),
                      param_slice=(Fraction(i, 3), Fraction(i + 1, 3)))
               for i in range(3)]
    ops = [output.producer for output in outputs]
    stored = torch.arange(1, 3 * width + 1, dtype=torch.float64, requires_grad=True)
    x = torch.zeros(1, 1, width, dtype=torch.float64, requires_grad=True)
    finite = [of(op).run(op, [x], stored, None) for op in ops]
    for i, output in enumerate(finite):
        torch.testing.assert_close(output, stored[i * width:(i + 1) * width].expand_as(output))
    sum(((i + 1) * output).sum() for i, output in enumerate(finite)).backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 6))
    torch.testing.assert_close(stored.grad, torch.cat([torch.full((width,), i + 1, dtype=torch.float64)
                                                       for i in range(3)]))

    tape = Tape(Layout(g, {"feature": width, "packed": 3 * width}, 1), torch.float64)
    x_node = Node(Series.of(x.detach()), ("B", "P", feature), x.shape, "x")
    parameter = Node(Series.of(stored.detach()), (packed,), stored.shape, "packed_bias")
    x_node.set_noise(lambda: Unknown("input_covariance_unproved"))
    parameter.set_noise(lambda: Unknown("parameter_covariance_unproved"))
    shape = Shape({"feature": width, "packed": 3 * width}, {"width": 1.0}, {})
    model = SimpleNamespace(
        param=lambda op, layer: parameter,
        shape=shape,
        graph=g,
        tape=tape,
        fixed_map=lambda node, fn, axes, name="", sums=(): tape.linear_map(node, fn, axes, name, sums),
    )
    limit = [of(op).limit(op, model, [x_node], 0, f"limit_{i}") for i, op in enumerate(ops)]
    for i, output in enumerate(limit):
        torch.testing.assert_close(output.value.coef(0),
                                   stored.detach()[i * width:(i + 1) * width].expand_as(x))
        assert isinstance(output.noise(), Unknown)
        assert "covariance_unproved" in output.noise().where
    tape.backward([(output, Series.of(torch.full_like(x, i + 1))) for i, output in enumerate(limit)])
    torch.testing.assert_close(x_node.grad.coef(0), torch.full_like(x, 6))
    torch.testing.assert_close(parameter.grad.coef(0),
                               torch.cat([torch.full((width,), i + 1, dtype=torch.float64) for i in range(3)]))


def test_noise_carries_through_a_short_convolution_and_a_dropout_mask():
    """Convolution and masking preserve the named uncertainty of their input."""
    from types import SimpleNamespace

    from tensor_engine.primitives import of
    from tensor_engine.primitives.dropout import _masked
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape, Unknown, exact
    g = Graph()
    feature, kernel = g.dim("feature"), g.dim("kernel")
    op = g.shortconv(g.input("x", feature, encoding="dense"), kernel, "conv").producer
    tape = Tape(Layout(g, {"feature": 2, "kernel": 2}, 1), torch.float64)
    gen = torch.Generator().manual_seed(0)
    x, w = torch.randn(1, 3, 2, generator=gen, dtype=torch.float64), torch.randn(2, 2, generator=gen,
                                                                                  dtype=torch.float64)
    x_node = Node(Series.of(x), ("B", "P", feature), x.shape, "x")
    x_node.set_noise(lambda: Unknown("input_covariance_unproved"))
    weight = Node(Series.of(w), (feature, kernel), w.shape, "conv")
    weight.set_noise(exact)
    model = SimpleNamespace(tape=tape, fn=lambda op: lambda a, b: of(op).run(op, [a], b, None),
                            param=lambda op, layer: weight, act_axes=lambda t: ("B", "P", feature))
    conv = of(op).limit(op, model, [x_node], 0, "conv")
    assert conv.noise() == Unknown("input_covariance_unproved")
    mask = torch.tensor([[[2.0, 0.0]]], dtype=torch.float64)
    assert _masked(model, x_node, Series.of(mask), mask.shape, "drop").noise() == Unknown("input_covariance_unproved")


@pytest.mark.parametrize("kind", ["linear", "position_reduce", "expand", "feature_reduce", "reshape",
                                  "physical_reshape", "rope"])
def test_fixed_linear_map_rejects_mismatched_axis_order(kind):
    from tensor_engine import Graph, derive_for, parameterize
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    source_dim = graph.dim("in")
    source = graph.input("x", source_dim, encoding="dense")
    if kind == "linear":
        output = graph.linear(source, graph.dim("out"), "mapped")
    elif kind == "position_reduce":
        output = graph.position_reduce(source, "mapped", keepdim=True)
    elif kind == "expand":
        output = graph.expand(source, (graph.dim("copies"), source_dim), "mapped", new=(0,))
    elif kind == "feature_reduce":
        output = graph.feature_reduce(
            source, source_dim, graph.dim("one", base_size=1), "mapped", "mean", (2,), True
        )
    elif kind in ("reshape", "physical_reshape"):
        output = graph.reshape(source, source.dims, "mapped")
        if kind == "physical_reshape":
            output.producer.attrs.update(physical_shape=("batch", graph.seq, source_dim), source_batch_axis=0)
    else:
        output = graph.rope(source, "mapped", over=source_dim)
    graph.loss(output)
    op = output.producer
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"in": 4, "out": 2, "copies": 2, "one": 1}, virtual=2, sample=8)
    value = torch.randn(2, 4, 3, dtype=torch.float64)
    node = Node(Series.of(value), ("B", source_dim, "P"), value.shape, "x")
    with pytest.raises(ValueError, match=rf"{op.kind} mapped@0.*axis order.*input 'x'"):
        of(op).limit(op, model, [node], 0, "mapped@0")


@pytest.mark.parametrize("kind", ["position_reduce", "expand", "feature_reduce", "reshape",
                                  "physical_identity", "physical_shape", "rope"])
def test_fixed_linear_map_preserves_noncanonical_layout_and_vjp(kind):
    from tensor_engine import Graph
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    source = graph.input("x", feature, encoding="dense")
    source.layout = (ONE, "batch", feature) if kind == "rope" else (ONE, "batch", ONE, feature)
    if kind == "position_reduce":
        output = graph.position_reduce(source, "mapped", axes=(2,), keepdim=False)
    elif kind == "expand":
        output = graph.expand(source, (graph.dim("copies"), feature), "mapped", new=(0,))
    elif kind == "feature_reduce":
        output = graph.feature_reduce(
            source, feature, graph.dim("one", base_size=1), "mapped", "mean", (3,), True
        )
    elif kind in ("reshape", "physical_identity", "physical_shape"):
        dims = (graph.dim("left"), graph.dim("right")) if kind == "reshape" else source.dims
        output = graph.reshape(source, dims, "mapped")
        if kind == "physical_identity":
            output.producer.attrs["physical_identity"] = True
        elif kind == "physical_shape":
            output.producer.attrs.update(
                physical_shape=(("input", "x", 2), "batch", 1, feature), source_batch_axis=1)
    else:
        output = graph.rope(source, "mapped", over=feature)
    consumer = graph.linear(output, graph.dim("out"), "consumer")
    graph.loss(consumer)
    derivation = derive_for(graph, SGD)
    sizes = {"feature": 4, "copies": 2, "one": 1, "left": 2, "right": 2, "out": 2}
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, sizes, virtual=2, sample=8)
    shape = (3, 2, 4) if kind == "rope" else (1, 2, 3, 4)
    value = torch.arange(24, dtype=torch.float64).reshape(shape).requires_grad_()
    model._runtime_shapes = {"x": shape}
    axes = (("P", 0), "B", feature) if kind == "rope" else (("P", 0), "B", ("P", 2), feature)
    node = Node(Series.of(value.detach()), axes, value.shape, "x")
    op = output.producer
    mapped = of(op).limit(op, model, [node], 0, "mapped@0")
    expected_axes = model.act_axes(output)
    assert mapped.axes == expected_axes
    model.validate_axes(mapped, consumer.producer.inputs[0], consumer.producer, "consumer@0")

    expected = of(op).run(op, [value], None, model.ctx)
    torch.testing.assert_close(mapped.value.coef(0), expected.detach())
    seed = torch.arange(expected.numel(), dtype=torch.float64).reshape(expected.shape) + 1
    model.tape.backward([(mapped, Series.of(seed))])
    (expected * seed).sum().backward()
    torch.testing.assert_close(node.grad.coef(0), value.grad)


@pytest.mark.parametrize("kind", ["expand", "reshape"])
def test_zero_feature_layout_transform_value_and_vjp(kind):
    from tensor_engine import Graph
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    source = graph.input("x", (), encoding="dense")
    source.layout = ("batch", ONE)
    if kind == "expand":
        output = graph.expand(source, (graph.dim("copies"),), "mapped", new=(0,))
    else:
        output = graph.reshape(source, (), "mapped")
    graph.loss(output)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"copies": 3}, virtual=2, sample=8)
    value = torch.arange(6, dtype=torch.float64).reshape(2, 3).requires_grad_()
    model._runtime_shapes = {"x": tuple(value.shape)}
    node = Node(Series.of(value.detach()), ("B", "P"), value.shape, "x")
    mapped = of(output.producer).limit(output.producer, model, [node], 0, "mapped@0")
    expected = of(output.producer).run(output.producer, [value], None, model.ctx)
    assert mapped.axes == model.act_axes(output)
    torch.testing.assert_close(mapped.value.coef(0), expected.detach())
    seed = torch.arange(expected.numel(), dtype=torch.float64).reshape(expected.shape) + 1
    model.tape.backward([(mapped, Series.of(seed))])
    (expected * seed).sum().backward()
    torch.testing.assert_close(node.grad.coef(0), value.grad)


def test_layout_preserving_chain_keeps_noncanonical_axes_and_vjp():
    from tensor_engine import Graph
    from tensor_engine.exponents import ONE
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    feature = graph.dim("feature")
    source = graph.input("x", feature, encoding="dense")
    source.layout = (ONE, "batch", feature)
    stream = graph.stream(source, "stream", ONE)
    normalised = graph.norm(stream, "norm", gain=False)
    gained = graph.gain(normalised, "gain", (feature,))
    activated = graph.act(gained, "relu", "activated")
    product = graph.mul(gained, activated, "product")
    summed = graph.add(product, gained, "summed")
    scaled = graph.scale(summed, ONE, "scaled")
    stopped = graph.stop_gradient(scaled, "stopped")
    residual = graph.residual(stream, scaled, "residual", scale=ONE)
    output = graph.linear(residual, graph.dim("classes"), "head")
    graph.loss(output, CROSS_ENTROPY)
    for tensor in (stream, normalised, gained, activated, product, summed, scaled, stopped, residual):
        assert tensor.physical_layout == source.physical_layout
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"feature": 4, "classes": 3}, {"stream": 1}, virtual=2, sample=8, seed=0)
    value = torch.randn(3, 2, 4, generator=torch.Generator().manual_seed(0))
    values = model.forward(torch.zeros(2, 1, dtype=torch.long), inputs={"x": value})
    expected_axes = (("P", 0), "B", feature)
    for tensor in (stream, normalised, gained, activated, product, summed, scaled, stopped, residual):
        assert values[(tensor.name, 0)].axes == expected_axes
    model.backward(torch.randint(0, 3, (3, 2), generator=torch.Generator().manual_seed(1)))
    assert values[("norm", 0)].grad is not None
    assert values[("gain", 0)].grad is not None
    assert values[("product", 0)].grad is not None


def test_layout_validation_checks_every_operand():
    from tensor_engine import Graph
    from tensor_engine.exponents import ONE
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    left = graph.input("left", feature, encoding="dense")
    right = graph.input("right", feature, encoding="dense")
    left.layout = right.layout = (ONE, "batch", feature)
    output = graph.mul(left, right, "product")
    graph.loss(output)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"feature": 4}, virtual=2, sample=8)
    value = torch.randn(3, 2, 4, dtype=torch.float64)
    values = {
        ("left", 0): Node(Series.of(value), (("P", 0), "B", feature), value.shape, "left"),
        ("right", 0): Node(Series.of(value), ("B", ("P", 1), feature), value.shape, "right"),
    }
    with pytest.raises(ValueError, match=r"mul product@0.*input 'right'.*expected"):
        model._run(output.producer, values, 0, None)


def test_pool_linear_map_rejects_incorrect_axis_count():
    from tensor_engine import Graph
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape

    tape = Tape(Layout(Graph(), {}, 4), torch.float64)
    x = torch.randn(2, 4, 3, dtype=torch.float64)
    node = Node(Series.of(x), ("B", "P", "F"), tuple(x.shape), "x")
    with pytest.raises(ValueError, match=r"pool_layout.*physical rank"):
        tape.linear_map(node, lambda value: value.reshape(2, 3, 2, 2), node.axes, "pool_layout")


def test_sink_softmax_limit():
    from tensor_engine.primitives.sink_softmax import conformance_graph
    tokens, targets, inputs = data(positions=8, dense=8)
    base = {"feats": 16, "d": 16, "heads": 2, "head_dim": 8, "classes": 8}
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 2, inputs=inputs,
                          seeds=Sizing(32, 0.12, 44))
    with Family() as family:
        family.match(cmp, 32, at_least=6)
        family.converges(cmp)


def test_mix_limit():
    from tensor_engine.primitives.mix import _conformance_graph
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d": 16, "n": 4, "m": 16}
    cmp = limit_vs_finite(_conformance_graph(), ADAM, base, tokens, targets, 2, ratios=(32,),
                          seeds=Sizing(32, 0.06, 12))
    with Family() as family:
        family.match(cmp, 32, names={"weights", "mix", "ln_y", "W_v"}, at_least=4)


def test_sinkhorn_limit():
    from tensor_engine.primitives.sinkhorn import _conformance_graph
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d": 16, "n": 4, "m": 16}
    cmp = limit_vs_finite(_conformance_graph(), ADAM, base, tokens, targets, 2, ratios=(32,),
                          seeds=Sizing(32, 0.04, 12))
    with Family() as family:
        family.match(cmp, 32, names={"B", "read", "ln_y", "W_v"}, at_least=4)


def test_shortconv_limit():
    from tensor_engine.primitives.shortconv import conformance_graph
    tokens, targets, inputs = data(positions=8, dense=8)
    base = {"in": 16, "d": 16, "kernel": 4, "out": 8}
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 2, ratios=(32,), inputs=inputs,
                          seeds=Sizing(32, 0.09, 10))
    with Family() as family:
        family.match(cmp, 32, at_least=4)


@cache
def _hyper_residual_limit():
    """mHC: copies of the embedding in n streams, a sigmoid read, a sigmoid write and a Sinkhorn mixing per block, the
    streams collapsed by a mix: expand, mix, sinkhorn, hyper_residual and the stream machinery together. With zero static
    biases the streams stay identical copies and the first block's gates have an exactly zero gradient
    (`test_identical_stream_copies_give_the_first_read_gate_no_gradient`); Adam would normalise the finite network's rounding
    noise there into full steps, so both sides run with a damping of 1e-6 (far above rounding, far below the gradients)."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    tokens, targets, _ = data(positions=6)
    graph = conformance_graph()
    return graph, limit_vs_finite(graph, ADAM, {"vocab": 16, "d": 16, "n": 4, "d_ff": 32}, tokens, targets, 2,
                                  base_depth={"stream": 2}, eps=1e-6, ratios=(32,), other={"depth": 1.0},
                                  gradients=True, seeds=Sizing(32, 0.20, 14))


def _refusals(cmp) -> dict:
    """The limit's refusals by (subject, phase), the subject keeping its layer (`name@layer`, `name__block`)."""
    pattern = re.compile(r"(.*?)(?: \((gradient|update \d|change \d)\))?: no decided order.*")
    return {(m[1], m[2] or "value"): i for i, m in ((i, pattern.fullmatch(i)) for i in cmp.refusals)}


def test_hyper_residual_limit():
    """The limit matches the finite mHC where it decides. Its refusals are exactly the ones below, per layer and phase;
    a row some draw refuses is not compared in any (`Comparison.partial`)."""
    from tensor_engine.onset import invariant_layers
    graph, cmp = _hyper_residual_limit()
    with Family() as family:
        family.match(cmp, 32, names={"res", "read", "collapse", "ln_f", "xh", "xf", "B", "head"}, at_least=8,
                     refusals=(UNDETERMINED,))
    refused = _refusals(cmp)
    # `onset.block_null` is "zero in some block"; `invariant_layers` says which: the mixing gates in block 0 only
    gates = ("S_res", "W_res")
    assert all(invariant_layers(graph)[g].layers == (True, False) for g in gates)

    def per(names, *suffixes):
        return {(n + x) for n in names for x in suffixes}
    # no exact-zero certificate for copy exchangeability (docs/todo.md): block 0's gate gradients are zeros the limit
    # cannot certify, so the Adam steps they feed are undetermined, and so is block 1's (live, read downstream of it):
    # the first change is undetermined at B@0 (and B@1), then every tensor reading the gates' steps
    gradient = per(gates, "@0", "@1", "__0", "__1")
    after = {"A@1", "B@0", "B@1", "C@1", "act@1", "collapse@0", "head@0", "head_pre@0", "ln@1", "ln_f@0", "read@1",
             "res@0", "res@1", "xf@0", "xh@1", "W_down@1", "W_up@1", "W_pre@1", "S_pre@1", "W_post@1", "S_post@1",
             "W_head_pre@0", "S_head_pre@0"} | per(gates, "@0", "@1")
    expected = ({(n, "gradient") for n in gradient} | {(n, f"update {k}") for n in per(gates, "__0", "__1") for k in (1, 2)}
                | {(n, "change 1") for n in per(gates, "@0", "@1") | {"B@0", "B@1"}} | {(n, "change 2") for n in after}
                | {(n, "value") for n in after | per(gates, "__0", "__1") | {
                    "an op on B@0, copies@0", "an op on B@1, res@0", "an op on C@1, W_down@1", "an op on unnamed values"}})
    # the head's pre-gate step-1 gradient (finite width's in every seed): the limit refuses it, with what it feeds and
    # what reaches it, in some draws only (`listed`: it decides it on the draw's sampled residue)
    head = per(("W_head_pre", "S_head_pre"), "__0")
    missed = ({(n, "gradient") for n in head | per(("W_head_pre", "S_head_pre"), "@0") | {"head_pre@0", "xf@0"}}
              | {(n, ph) for n in head for ph in ("update 2", "value")})
    assert listed("tp limit hyper residual") and set(refused) == expected | missed
    draws = tuple(range(cmp.sizing.seeds))
    assert all(cmp.refused_in[refused[pair]] == draws for pair in expected)
    some = {cmp.refused_in[refused[pair]] for pair in missed}
    assert all(d and set(d) < set(draws) for d in some), some
    # every draw, those that compute it (r^-1 or zero to rounding) included, leaves that gradient undetermined: the
    # expected refusals upstream mark it, so no draw reports a value finite width would contradict
    for name in ("W_head_pre", "S_head_pre", "head_pre", "xf"):
        limit, finite = cmp.partial[(1, (f"grad {name}", 0))][32]
        assert limit == [None] * len(draws) and min(finite) > 0, (name, limit, finite)


def test_identical_stream_copies_give_the_first_read_gate_only_the_eps_term():
    """The first block of an mHC reads n identical copies of the embedding: whatever the gates, A X is (sum A) x, the
    read weights' gradient <g, x> is the same for every stream and, the mix feeding a normalisation, (sum A) <g, x> is the
    norm's radial moment share(x) f . g, share = eps / (ms + eps): the limit reads it in closed form (`Tape._weighted`),
    so the first-layer read gates get only the eps term, at every step (eps = 0 gives exactly none,
    `tests/test_tp_exact_zeros.py`). The mixing gates' zero (a Sinkhorn projection of column-constant gradients) is still
    the executed path's (`Series.flush`). The finite float32 network has rounding (1e-3 of the next block's gradient,
    whose streams the first write made generic)."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.tp.finite import finite_trace
    from tensor_engine.tp.program import LimitModel
    from .tp_checks import series_at
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d": 16, "n": 4, "d_ff": 32}
    graph = conformance_graph(random_biases=True, eps=0.0)
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    trace = LimitModel(graph, d, rules, ADAM, base, {"stream": 2}, {"depth": 1.0}, base_lr=0.02, virtual=32, sample=256,
                       seed=0, base_eps=None).train(tokens, targets, 2)
    fin = finite_trace(graph, d, rules, ADAM, base, {"width": 16.0, "depth": 1.0}, tokens, targets, 1,
                       base_depth={"stream": 2}, base_lr=0.02, base_eps=None, seed=0)
    from tensor_engine.onset import block_null
    null = block_null(graph)          # derived by the engine from the graph (`onset`): the read and, with exact
    assert null == {"S_pre", "W_pre", "S_res", "W_res"}     # column sums (eps = 0), the mixing gates
    grads = trace.grads[0]
    # the mixing gates' zero is exchangeability of the copies, not a parity: below the floor it is undetermined
    assert all(grads[(name, 0)].undetermined for name in ("S_res", "W_res"))
    first, second = (float(series_at(grads[("S_pre", layer)], 16).pow(2).mean().sqrt()) for layer in (0, 1))
    assert 0 < first < 1e-9 * second
    # Adam (no eps) steps those gates by an unknown O(lr): every later gradient is undetermined and refused
    assert all(g.undetermined and ("grad", 1, key) in trace.refused for key, g in trace.grads[1].items())
    first, second = (float(fin["grads"][0][("S_pre", layer)].double().pow(2).mean().sqrt()) for layer in (0, 1))
    assert first < 1e-3 * second


MHC_VIRTUAL = 32       # particles per base unit of the mHC comparisons: none of its Gaussian bases saturates (at 4: below)


@cache
def _mhc_compare(virtual: int = MHC_VIRTUAL):
    """(derivation, `compare` rows) of the eps = 0 mHC graph after two Adam steps, shared by the tests that only read
    them."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.tp.compare import compare

    tokens, targets, _ = data(positions=4)
    graph = conformance_graph(eps=0.0)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rows = compare(
        graph, derivation, parameterize(derivation, ADAM), ADAM,
        {"vocab": 16, "d": 8, "n": 4, "d_ff": 16}, tokens, targets, 2,
        base_depth={"stream": 2}, ratios={"depth": 1.0}, base_lr=0.02,
        virtual=virtual, sample=64, seed=0, base_eps=None,
    )
    return derivation, rows


def test_the_cached_mhc_comparison_equals_a_fresh_one():
    cached = _mhc_compare()
    fresh = _mhc_compare.__wrapped__()
    assert parameterize(cached[0], ADAM) == parameterize(fresh[0], ADAM)      # graphs compare by identity
    assert repr(cached[1]) == repr(fresh[1])        # rows carry NaNs, which are unequal to themselves


def test_a_saturated_side_refuses_the_rows_it_feeds_and_no_other():
    """At 4 particles per base unit, d_ff's 64 particles are spanned by W_up's and W_down's Gaussian bases within the
    run (`GaussianMatrix.fill`): the rows reading their products from a full basis are refused with `program.SATURATED`
    (W_down__1's fill only with its last product: it refuses none); the init forward reads none and stays decided, as
    every row does at `MHC_VIRTUAL`."""
    from tensor_engine.tp.program import SATURATED
    _, rows = _mhc_compare(4)
    def refused(rows):
        return {(r.quantity, r.name, r.step): r.note for r in rows if r.kind == "refused" and r.quantity != "limit"}
    saturated, clean = refused(rows), refused(_mhc_compare()[1])
    # every row after the first step reads the mixing gates' undetermined Adam step (`test_hyper_residual_limit`), at
    # either count; saturation refuses no other row, the init forward none, and only W_up__0's products before it
    assert saturated.keys() == clean.keys() and all(UNDETERMINED in note for note in clean.values())
    assert all(SATURATED not in note for note in clean.values())
    assert any(SATURATED in note for note in saturated.values())
    assert {r.verdict.split(":")[1].strip() for r in rows if r.name == "refusal" and SATURATED in r.verdict} == {
        "W_up__0"}
    assert_decided([r for r in rows if r.quantity == "forward" and r.step == 0 and r.kind != "convention"])


def test_ready_copy_deviation_orders_are_reported():
    """Ready copy deviations (the stream start's is a convention row, kept for audit), each refused by name."""
    _, rows = _mhc_compare()
    deviations = [(row.name, row.step, row.engine, row.tp, row.verdict)
                  for row in rows if row.quantity == "deviation" and row.kind != "convention"]
    # the copies' deviation cancels above their floor (identical copies: exchangeability, which the TP limit cannot
    # prove, not a parity fact); every other one reads the mixing gates' undetermined Adam step (`test_hyper_residual_limit`)
    smaller = [(name, step) for name in ("xh@n", "W_pre@n", "S_pre@n", "A@n", "W_post@n", "S_post@n", "C@n", "W_res@n",
                                         "S_res@n", "B@n", "res@n", "xf@n", "W_head_pre@n", "S_head_pre@n", "head_pre@n")
               for step in (1, 2)]
    read = {("W_pre@n", 1), ("S_pre@n", 1), ("A@n", 1)}     # the orders read before the refusal
    # C@n's step-1 order rests on a rounding-scale cancellation (W_up's unit gain squared times its fan-in, 1 +- 1 ulp):
    # -1/2 or undecided by one ulp of that gain (docs/todo.md, TP pruning at roundoff)
    noise = ("C@n", 1)
    assert {row[3] for row in deviations if row[:2] == noise} <= {Fraction(-1, 2), None}
    assert [row[:3] + row[4:] if row[:2] == noise else row for row in deviations] == [
        ("copies@n", 1, None, None, "open (limit refused): agree"),
        ("copies@n", 2, None, None, "open (limit refused): agree"),
        ("stream@n", 2, Fraction(0), None, "open (limit refused): TP smaller"),
        *((name, step, Fraction(0), *(() if (name, step) == noise else
                                      (Fraction(-1, 2) if (name, step) in read else None,)),
           "open (limit refused): TP smaller") for name, step in smaller)]


def test_a_deviation_row_resting_on_the_trained_alignment_cites_it(monkeypatch):
    """A real deviation row cites `TRAINED_ALIGNMENT` exactly when a dependency's order rests on it
    (`Orders.rests_on_alignment`): planted on every order, the rows the limit finds smaller cite it (refused here: they read
    the undetermined mixing gates' step, `test_ready_copy_deviation_orders_are_reported`), the copies' agreeing rows do
    not."""
    from tensor_engine.onset import Orders
    from tensor_engine.tp.compare import ALIGNMENT_NOTE

    def deviations(rows):
        return {(r.name, r.step): r for r in rows if r.quantity == "deviation" and r.kind != "convention"}
    assert not any(ALIGNMENT_NOTE in r.note for r in deviations(_mhc_compare()[1]).values())
    monkeypatch.setattr(Orders, "rests_on_alignment", lambda self, quantity, name: True)
    planted = deviations(_mhc_compare.__wrapped__()[1])
    smaller = {("stream@n", 2)} | {(name, step) for name in (
        "xh@n", "W_pre@n", "S_pre@n", "A@n", "W_post@n", "S_post@n", "C@n", "W_res@n", "S_res@n", "B@n", "res@n", "xf@n",
        "W_head_pre@n", "S_head_pre@n", "head_pre@n") for step in (1, 2)}
    assert {key for key, r in planted.items() if ALIGNMENT_NOTE in r.note} == smaller
    assert {key for key, r in planted.items() if r.verdict.endswith("TP smaller")} == smaller


@pytest.mark.slow
def test_frozen_per_copy_parameter_has_no_update_readiness_dependency():
    """A frozen random per-copy weight contributes its init deviation without an update."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.tp.compare import compare

    tokens, targets, _ = data(positions=4)
    graph = conformance_graph(eps=0.0)
    graph.freeze("W_pre")
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rows = compare(
        graph, derivation, parameterize(derivation, ADAM), ADAM,
        {"vocab": 16, "d": 8, "n": 4, "d_ff": 16}, tokens, targets, 2,
        base_depth={"stream": 2}, ratios={"depth": 1.0}, base_lr=0.02,
        virtual=MHC_VIRTUAL, sample=64, seed=0, base_eps=None,
    )

    assert derivation.params["W_pre"].mu is None
    deviations = [row for row in rows if row.quantity == "deviation" and row.name == "W_pre@n"]
    assert [(row.name, row.step, row.engine) for row in deviations] == [("W_pre@n", 1, Fraction(0)),
                                                                        ("W_pre@n", 2, Fraction(0))]
    # they read the mixing gates' undetermined step (`test_ready_copy_deviation_orders_are_reported`)
    assert all(row.kind == "refused" and UNDETERMINED in row.note for row in deviations)


def test_copy_deviation_reports_unavailable_fixed_point_dependency(monkeypatch):
    """Only changing values and updates read by a deviation can block its comparison, and a late fixed point is
    reported; a row that consulted the transient orders names `TRANSIENT_PROPAGATION`, one with no dependency does
    not."""
    from types import SimpleNamespace

    import torch

    from tensor_engine.exponents import Mono
    from tensor_engine.onset import TRANSIENT_PROPAGATION
    import tensor_engine.tp.compare as compare_module
    from tensor_engine.tp.series import Series

    def first(quantity, name):
        return {("update", "required"): None, ("delta", "moving"): None, ("delta", "late"): 5}.get(
            (quantity, name), 1 if name not in {"settled"} else None)

    ahead = SimpleNamespace(first=first, stated=(TRANSIENT_PROPAGATION,),
                            rests_on_alignment=lambda quantity, name: False)
    dims = [SimpleNamespace(name="width")]
    required = SimpleNamespace(name="required")
    unrelated_op = SimpleNamespace(inputs=(), param=required)
    tensors = {name: SimpleNamespace(name=name, dims=dims, producer=unrelated_op if name == "unrelated" else None)
               for name in ("copied", "unrelated", "moving", "settled", "ready", "late")}
    series = Series.of(torch.tensor([[[1.0, -1.0]]]))
    trace = SimpleNamespace(values=[{}, {(name, 0): series for name in ("copied", "settled", "ready")}])
    graph = SimpleNamespace(tensors=tensors, ops=[])
    zero, grown = Mono.of(width=0), Mono.of(width=1)
    # `moving` and `late` change (delta above forward); `settled` has delta equal to forward and never reaches a step
    derivation = SimpleNamespace(
        deviation={(name, "width"): Mono.of(width=-1 if name == "unrelated" else 0) for name in tensors},
        forward={name: zero for name in tensors},
        delta={"copied": None, "unrelated": None, "moving": grown, "settled": zero, "ready": grown, "late": grown},
        params={"required": SimpleNamespace(mu=zero)})
    flow = SimpleNamespace(axis="width", tensors=set(tensors), derived={"unrelated"}, per_copy={"required": True})
    monkeypatch.setattr(compare_module, "flows", lambda _: (flow,))

    rows = compare_module.copy_deviation_rows(graph, trace, derivation, ahead)

    assert [(row.quantity, row.name, row.step, row.engine, row.tp, row.coef,
             row.verdict, row.note) for row in rows] == [
        ("deviation", "copied@width", 1, Fraction(0), Fraction(0), 1.0, "agree", ""),
        ("deviation", "unrelated@width", 1, Fraction(-1), None, 0.0, "unavailable",
         "fixed point unavailable: update required do not reach their steady orders at a fixed step; "
         "steady-state transient propagation"),
        ("deviation", "moving@width", 1, Fraction(0), None, 0.0, "unavailable",
         "fixed point unavailable: delta moving do not reach their steady orders at a fixed step; "
         "steady-state transient propagation"),
        ("deviation", "settled@width", 1, Fraction(0), Fraction(0), 1.0, "agree", ""),
        ("deviation", "ready@width", 1, Fraction(0), Fraction(0), 1.0, "agree", "steady-state transient propagation"),
        ("deviation", "late@width", 1, Fraction(0), None, 0.0, "unavailable",
         "dependencies reach their steady orders at step 5, after trace step 1; steady-state transient propagation"),
    ]


def test_residual_gate_transient_disagreements_are_reported():
    """The TP gradient steps align with onset steps plus one; the residual gate's gradient cancels in every kept order
    above its floor, so its rows are refused: undetermined (at finite width block 1's falls like r^-1.43 from r = 8 to
    128, so the r^-3/2 the limit read before its floor was the order with an incomplete coefficient)."""
    from tensor_engine.onset import orders
    from tensor_engine.tp.compare import scalar_exp

    derivation, rows = _mhc_compare()
    ahead = orders(derivation, ADAM, damping=False)
    gate_rows = {(row.name, row.step): row for row in rows
                 if row.quantity == "grad" and row.name == "S_res"}

    assert scalar_exp(ahead.at("tensor_grad", "S_res", 1)) == Fraction(-1, 2)
    assert scalar_exp(ahead.at("tensor_grad", "S_res", 2)) == Fraction(0)
    for step in (0, 1):
        row = gate_rows[("S_res", step)]
        assert (row.engine, row.tp, row.kind) == (Fraction(0), None, "refused") and UNDETERMINED in row.note


def test_expand_over_growing_heads_limit():
    """A key and value shared by every query head (multi-query attention, width in the heads): the backward pass of
    `expand` sums over the growing axis of copies, a law of large numbers for an even gradient and a CLT fluctuation for
    one that is odd under a source (`Tape._summed`)."""
    tokens, targets, _ = data(batch=4, positions=8)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8}
    # 32 particles per base unit, so the limit's sum over the heads is rescaled (r = 16, 64 times the base) rather than
    # equal to the finite sum by coincidence (8 per unit saturated W_o's regression basis, 128 of 128: `SATURATED`); the
    # gradient of the shared value is the row the backward sum decides
    # without the sum's factor the shared value's gradient is 59% off at r = 16: the band must exclude that
    cmp = limit_vs_finite(shared_kv_attention(), SGD, base, tokens, targets, 1, ratios=(16, 64), virtual=32,
                          seeds=Sizing(16, 0.38, 31, faults=(1.59,)), gradients=True)
    with Family() as family:
        family.match(cmp, 64, at_least=2, misses=listed("tp limit expand over"))
        family.match(cmp, 16, {"grad W_v"}, faults=(1.59,))


def test_expand_repeating_a_fixed_kv_dim_sums_the_gradient_over_the_growing_heads():
    """GQA with a fixed number of kv heads: the query heads (growing) repeat the one kv head, so the shared key's and value's
    gradient is a sum over the growing repetition. Without that sum the limit's gradient falls like r^-1 against the finite
    network's r^-1/2 (2.7 times too small at r = 64). Block 0's gradients pass through block 1's query norm over head_dim = 8
    (order 8, SGD's threshold 8), whose eps the limit keeps, bounding every derivative (`norm._tail_guard`,
    `FIXED_EPS_PARTICLES`): nothing is refused, and both blocks are compared where every limit seed has converged (block
    1's key at r = 64 has not in one of the eight). The seeds a side let the band exclude the missing sum."""
    from tensor_engine.model_zoo.models import deep_transformer
    tokens, targets, _ = data(vocab=16, positions=6)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "kv_heads": 1}
    cmp = limit_vs_finite(deep_transformer(kv_groups=True), SGD, base, tokens, targets, 1, ratios=(64, 128), virtual=8,
                          base_depth={"stream": 2}, seeds=Sizing(64, 0.44, 4, faults=(2.7,)), gradients=True, lr=0.05)
    with Family() as family:     # the controls: the missing sum
        assert {(r, key) for r, names in ((64, {"grad W_k", "grad W_v"}), (128, {"grad W_v"}))
                for key in family.match(cmp, r, names, faults=(2.7 * (r / 64) ** 0.5,),
                                        stated=(FIXED_EPS_PARTICLES,))} == {     # q_norm's eps
            (64, (0, ("grad W_k", 0))), (64, (0, ("grad W_v", 1))), (128, (0, ("grad W_v", 0))),
            (128, (0, ("grad W_v", 1)))}
    assert cmp.rows[(0, ("grad W_v", 0))]["lim"][128] > 1e-3     # block 0's value gradient: a converged nonzero limit
    assert not any(r.startswith("q_norm@") for r in cmp.refusals), cmp.refusals


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_scan_limit_training_matches_finite_width(optimizer):
    from tensor_engine.primitives.scan import conformance_graph

    tokens, targets, inputs = data(positions=4, dense=8)
    cmp = limit_vs_finite(conformance_graph(), optimizer, {"in": 16, "width": 16, "state": 4, "out": 8},
                          tokens, targets, 1, inputs=inputs, gradients=True, ratios=(16, 64),
                          seeds=Sizing(16, 0.07, 11))
    scans = {"cumsum_positions", "cumprod_positions", "cumsum_state"}
    grads = {f"grad {name}" for name in scans | {"W_in", "W_grid"}}
    # the gradients shrink with the width: compared below the default floor
    with Family() as family:
        for ratio, names, steps, floor in ((64, scans, (0, 1), 1e-3), (16, grads, (0,), 0.0)):
            assert {(step, name) for step, (name, _) in family.match(cmp, ratio, names, floor=floor)} == \
                {(step, name) for step in steps for name in names}


@pytest.mark.parametrize("fn", ["sum", "prod"])
@pytest.mark.parametrize("axis,noncanonical", [(1, False), (-1, False), (0, True), (-1, True)])
@pytest.mark.parametrize("orders", ["constant", "mixed", "vanishing", "separated"])
def test_scan_limit_values_and_vjps(fn, axis, noncanonical, orders):
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    source = graph.input("x", feature, encoding="dense")
    if noncanonical:
        source.layout = (Mono(), "batch", feature)
    output = graph.scan(source, "prefix", fn, axis)
    graph.loss(graph.linear(output, graph.dim("out"), "W_out"))
    d = derive_for(graph, SGD)
    model = LimitModel(graph, d, parameterize(d, SGD), SGD, {"feature": 4, "out": 3}, virtual=2, sample=8)
    shape = (4, 2, 4) if noncanonical else (2, 4, 4)
    # Negative and zero factors, including lines with two zeros on either scanned axis.
    leading = torch.tensor([[-1., 0., 2., -0.5], [0., -2., 0., 1.],
                            [0., -1., 2., 3.], [1., 2., -0.5, 4.]], dtype=torch.float64)[None].repeat(2, 1, 1)
    if noncanonical:
        leading = leading.transpose(0, 1)
    exponent = {"vanishing": Fraction(-1, 4), "separated": Fraction(-1)}.get(orders, 0)
    value = Series.of(leading, exponent)
    if orders == "mixed":
        value.add_term(Fraction(-1, 8), torch.full(shape, 0.25, dtype=torch.float64), {})
        value.add_term(Fraction(-1, 4), leading.flip(axis) / 4, {})
    node = Node(value, model.act_axes(source), shape, "x")
    node.refused = frozenset({"upstream refusal"})
    actual = of(output.producer).limit(output.producer, model, [node], 0, "prefix@0")
    assert "upstream refusal" in actual.refused
    assert actual.axes == model.act_axes(output)
    assert actual.shape == shape and actual.name == "prefix@0"
    seed = torch.linspace(-1, 1, 32, dtype=torch.float64).reshape(shape)
    if orders == "separated" and fn == "prod":
        # a gradient row mixing prefixes further apart than the window is truncated by design: read the last only
        seed = seed * torch.zeros(shape[axis]).index_fill_(0, torch.tensor([-1]), 1).reshape(
            [-1 if i == axis % 3 else 1 for i in range(3)])
    model.tape.backward([(actual, Series.of(seed))])
    for ratio in (1, 4, 16):
        executed_input = series_at(value, ratio).detach().requires_grad_()
        expected = getattr(torch, "cum" + fn)(executed_input, axis)
        torch.testing.assert_close(series_at(actual.value, ratio), expected)
        gradient, = torch.autograd.grad(expected, executed_input, seed)
        torch.testing.assert_close(series_at(node.grad, ratio), gradient)


def test_scan_prod_gradient_truncation_error_shrinks_at_the_window_rate():
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    source = graph.input("x", feature, encoding="dense")
    output = graph.scan(source, "prefix", "prod", 1)
    graph.loss(graph.linear(output, graph.dim("out"), "W_out"))
    d = derive_for(graph, SGD)
    model = LimitModel(graph, d, parameterize(d, SGD), SGD, {"feature": 1, "out": 3}, virtual=1, sample=8)
    array = torch.tensor([1., -2., 3., 4.], dtype=torch.float64).reshape(1, 4, 1)
    value = Series.of(array, -1)
    node = Node(value, model.act_axes(source), array.shape, "x")
    actual = of(output.producer).limit(output.producer, model, [node], 0, "prefix@0")
    seed = torch.linspace(-1, 1, 4, dtype=torch.float64).reshape(1, 4, 1)
    model.tape.backward([(actual, Series.of(seed))])
    errors = []
    for ratio in (16, 64, 256):
        executed_input = series_at(value, ratio).detach().requires_grad_()
        gradient, = torch.autograd.grad(executed_input.cumprod(1), executed_input, seed)
        errors.append(((series_at(node.grad, ratio) - gradient).abs() / gradient.abs()).flatten())
    # rows 0 and 1 drop terms two or more orders below their lead: the relative error falls like r^-2 (a factor 16 per
    # width factor of 4, up to O(1) coefficients); rows 2 and 3 keep every order
    for row in range(2):
        assert errors[1][row] < errors[0][row] / 8 and errors[2][row] < errors[1][row] / 8
    assert max(e[2:].max() for e in errors) < 1e-12


def test_series_prune_keeps_each_coordinates_leading_window():
    from tensor_engine.tp.series import WINDOW, Series

    far = Fraction(-3) * WINDOW
    # coordinate 0 leads at 0 and has a term beyond its window; coordinate 1 first appears at `far`
    series = Series.of(torch.tensor([1., 0.], dtype=torch.float64), 0)
    series.add_term(far, torch.tensor([5., 7.], dtype=torch.float64), {})
    series.prune()
    assert sorted(series.terms) == [far, 0]
    assert series.terms[far].coef.tolist() == [0., 7.]      # coordinate 0's own window has passed: zeroed
    alone = Series.of(torch.tensor([1., 1.], dtype=torch.float64), 0)
    alone.add_term(far, torch.tensor([5., 7.], dtype=torch.float64), {})
    assert sorted(alone.prune().terms) == [0]
    deeper = Series.of(torch.tensor([1., 0.], dtype=torch.float64), 0)
    deeper.add_term(far, torch.tensor([0., 7.], dtype=torch.float64), {})
    deeper.add_term(far - 2 * WINDOW, torch.tensor([3., 9.], dtype=torch.float64), {})
    assert sorted(deeper.prune().terms) == [far, 0]       # coordinate 1's window ends at far - WINDOW


def test_a_per_coordinate_prune_floors_only_the_coordinates_it_cut():
    """`Series.prune` records what it cuts as a floor on those coordinates: a deeper coordinate it kept stays decided,
    alone too (a slice, `Series.map`); a cancellation of the cut coordinate's kept orders is undetermined, not zero."""
    from tensor_engine.tp.series import WINDOW, Series

    far = Fraction(-3) * WINDOW
    series = Series.of(torch.tensor([1., 0.], dtype=torch.float64), 0)
    series.add_term(far, torch.tensor([5., 7.], dtype=torch.float64), {})
    series.prune()
    assert series.floor.order == far and series.floor.support.tolist() == [True, False]
    deep = series.map(lambda c: c[1:])
    assert deep.floor is None and deep.lead == far
    shallow = series.map(lambda c: c[:1])
    assert shallow.floor.order == far and shallow.lead == 0
    cancelled = shallow - Series.of(torch.tensor([1.], dtype=torch.float64), 0)
    assert cancelled.undetermined and cancelled.floor.order == far


def test_a_floor_on_some_coordinates_leaves_only_their_slices_undetermined():
    """A floor with a support (an unrepresented CLT's: where it is nonzero, `Tape._add_sum`) at a deep coordinate's
    lead leaves that coordinate's slice undetermined; off it, or below its lead, the slice stays decided."""
    from tensor_engine.tp.series import WINDOW, Floor, Series

    far = Fraction(-3) * WINDOW
    deep, shallow = torch.tensor([False, True]), torch.tensor([True, False])
    for order, support, undetermined in ((far, deep, True), (far, shallow, False), (far - WINDOW / 2, deep, False)):
        value = Series.of(torch.tensor([1., 0.], dtype=torch.float64), 0)
        value.add_term(far, torch.tensor([0., 7.], dtype=torch.float64), {})
        value.prune().floored(Floor(order, support=support))
        assert value.lead == 0
        assert value.map(lambda c: c[1:]).undetermined == undetermined


def test_scan_later_prefix_survives_selection_and_vjp_beyond_the_series_window():
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    source = graph.input("x", feature, encoding="dense")
    output = graph.scan(source, "prefix", "prod", 1)
    graph.loss(graph.linear(output, graph.dim("out"), "W_out"))
    d = derive_for(graph, SGD)
    model = LimitModel(graph, d, parameterize(d, SGD), SGD, {"feature": 1, "out": 3}, virtual=1, sample=8)
    array = torch.tensor([1., -2., 3., 4.], dtype=torch.float64).reshape(1, 4, 1)
    value = Series.of(array, -1)
    node = Node(value, model.act_axes(source), array.shape, "x")
    prefixes = of(output.producer).limit(output.producer, model, [node], 0, "prefix@0")
    selected = model.fixed_map(prefixes, lambda a: a[:, -1:], prefixes.axes, "last")
    model.tape.backward([(selected, Series.of(torch.ones(selected.shape, dtype=torch.float64)))])
    for ratio in (1, 4, 16):
        executed_input = series_at(value, ratio).detach().requires_grad_()
        expected = executed_input.cumprod(1)[:, -1:]
        gradient, = torch.autograd.grad(expected.sum(), executed_input)
        torch.testing.assert_close(series_at(selected.value, ratio), expected)
        torch.testing.assert_close(series_at(node.grad, ratio), gradient)


@pytest.mark.parametrize("fn", ["sum", "prod"])
def test_scan_limit_preserves_joint_gaussian_moments(fn):
    import math
    import numpy as np

    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    width = graph.dim("width", width=1)
    source = graph.input("x", width, encoding="dense")
    output = graph.scan(source, "prefix", fn, 1)
    graph.loss(graph.linear(output, graph.dim("out"), "W_out"))
    d = derive_for(graph, SGD)
    model = LimitModel(graph, d, parameterize(d, SGD), SGD, {"width": 8, "out": 3}, virtual=1, sample=8)
    # Exact Gaussian quadrature: every position reads the same normal variable, with a signed scale.
    points, weights = np.polynomial.hermite.hermgauss(8)
    z = torch.tensor(points * math.sqrt(2), dtype=torch.float64)
    weights = torch.tensor(weights / math.sqrt(math.pi), dtype=torch.float64)
    scales = torch.tensor([1., -2., 0.5, 3.], dtype=torch.float64)
    array = (scales[:, None] * z)[None]
    model.layout.add_source("shared", (width,))
    node = Node(Series.of(array, parity={"shared": -1}), model.act_axes(source), array.shape, "x")
    actual = of(output.producer).limit(output.producer, model, [node], 0, "prefix@0")
    values = actual.value.coef(0)[0]

    def normal_moment(degree):
        return 0 if degree % 2 else math.prod(range(1, degree, 2))

    degrees = [1] * 4 if fn == "sum" else list(range(1, 5))
    factors = scales.cumsum(0) if fn == "sum" else scales.cumprod(0)
    mean = torch.tensor([factors[i] * normal_moment(k) for i, k in enumerate(degrees)], dtype=torch.float64)
    covariance = torch.tensor([
        [factors[i] * factors[j] * (normal_moment(k + l) - normal_moment(k) * normal_moment(l))
         for j, l in enumerate(degrees)] for i, k in enumerate(degrees)
    ], dtype=torch.float64)
    measured_mean = values @ weights
    centered = values - measured_mean[:, None]
    torch.testing.assert_close(measured_mean, mean)
    torch.testing.assert_close((centered * weights) @ centered.T, covariance)


def test_delta_rule_limit():
    """The scan unrolled into series operations: a short memory of T = 6 positions, q and k L2-normalised over the
    growing key dim, a sigmoid write strength and a per-channel bounded decay."""
    from tensor_engine.primitives.delta_rule import conformance_graph
    tokens, targets, inputs = data(positions=6, dense=8)
    base = {"in": 16, "d": 16, "heads": 2, "dk": 8, "dv": 8, "hv": 16, "out": 8}
    # the read's entries share their few scalar scores (positions x heads of them): its sampling error is that of those
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 2, ratios=(32,), inputs=inputs,
                          seeds=Sizing(32, 0.28, 16))
    with Family() as family:
        family.match(cmp, 32, names={"o", "merge", "beta", "decay", "q", "k"}, at_least=4)


def _gdn_head(eps: float) -> Graph:
    """A GDN head: l2-normalised q, k, a sigmoid write strength and per-head decay, the delta rule's output RMS-normed
    over dv at ``eps``, then read out."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    beta, decay = (g.act(g.linear(h, (heads,), f"W_{n}"), "sigmoid", name=n) for n in ("beta", "decay"))
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "v"), decay, beta, "o")
    g.loss(g.linear(g.reshape(g.norm(o, "on", gain=False, over=(dv,), eps=eps), (g.dim("hv", width=1),), "merge"),
                    g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _gdn_backward(eps: float):
    from tensor_engine.tp.program import LimitModel
    g = _gdn_head(eps)
    d = derive_for(g, ADAM)
    base = {"in": 16, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}
    limit = LimitModel(g, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0)
    tokens, targets, inputs = data(positions=1, dense=8)
    limit.forward(tokens, inputs=inputs)
    limit.backward(targets)
    return limit


def test_the_first_positions_query_cotangent_through_a_fixed_eps_norm_is_exact():
    """o_0 = beta (q . k) v from the zero state, y = o / sqrt(s + eps) (s its mean square over dv): dL/dq =
    beta eps (g . v) k / (s + eps)^(3/2) per head, g = dL/dy. At eps 1e-2 (order 0, eps kept by the limit) the tape's q
    cotangent is that, to float64 rounding, under `FIXED_EPS_PARTICLES`; at eps 0 (eps-free, order 1) it is refused."""
    eps = 1e-2
    limit = _gdn_backward(eps)
    values = {name: limit.values[name, 0] for name in ("q", "k", "v", "beta", "o", "on")}
    assert not values["on"].grad_refused and ("on", FIXED_EPS_PARTICLES) in limit.stated
    q, k, v, beta, o = (values[n].value.coef(0) for n in ("q", "k", "v", "beta", "o"))
    s = o.pow(2).mean(-1, keepdim=True)
    g = values["on"].grad
    assert set(values["q"].grad.terms) == set(g.terms) and g.terms
    for e in g.terms:
        expected = beta.unsqueeze(-1) * eps * (g.coef(e) * v).sum(-1, keepdim=True) * k / (s + eps) ** 1.5
        torch.testing.assert_close(values["q"].grad.coef(e), expected, rtol=1e-10, atol=0.0)
    free = _gdn_backward(0.0)
    assert any("vanishes with order 1" in why for why in free.values["q", 0].grad_refused)


def test_compressed_attention_limit():
    """Window and top-k key masks, block softmax pooling, a joint softmax over two key sets and an indexer trained by an
    objective of its own (stop_gradient, concat, keymask, pool, softmax, attend together). The top-k selection reads
    sampled contractions from init on, so only the two top-k masks' refusals are checked there: the branches past the
    selections and every trained value (step 1) are not compared with execution."""
    from tensor_engine.primitives.keymask import conformance_graph
    tokens, targets, inputs = data(positions=8, dense=8)
    base = {"feats": 16, "d": 16, "heads": 4, "head_dim": 8, "index_dim": 8, "block": 2, "classes": 8}
    cmp = limit_vs_finite(conformance_graph(), ADAM, base, tokens, targets, 1, ratios=(32,), inputs=inputs,
                          seeds=Sizing(32, 0.43, 17))
    # the top-k's selector reads sampled indexer contractions (W_zi's at init, the trained W_qi's after), whose noise is
    # not tracked: the selection and every value reading it (all of step 1: the loss reads it) are refused, not compared
    assert [i.split(":")[0] for i in cmp.refusals] == ["far", "grouped", "far", "grouped"]
    assert not {"far", "grouped", "scores", "probs", "attended", "W_out"} & {name for _, (name, _) in cmp.rows}
    assert {t for t, _ in cmp.rows} == {0}
    with Family() as family:
        family.match(cmp, 32, names={"near", "values", "kv_pooled", "scores_near", "scores_far"}, at_least=5,
                     stated=(NORMALISER_TAIL,), refusals=(UNTRACKED,))


def test_attnres_limit():
    """Block AttnRes: depth_stack, depth_push and zero-initialised depth_read queries that learn."""
    from tensor_engine.primitives.depth_read import attnres_graph
    tokens, targets, _ = data(positions=6)
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    graph = attnres_graph(layers=1)     # its stack is a residual stream: its entries' init depends on depth (fixed here)
    cmp = limit_vs_finite(graph, ADAM, base, tokens, targets, 2, ratios=(32,), base_depth={"stack": 2},
                          other={"depth": 1.0}, derivation=derive_for(graph, ADAM), seeds=Sizing(32, 0.07, 12))
    with Family() as family:
        family.match(cmp, 32, names={"read_attn0", "read_mlp0", "read_out", "push", "sum_mlp0", "attn0", "ln_f"},
                     at_least=8, stated=(NORMALISER_TAIL, FIXED_EPS_PARTICLES), refusals=(UNDETERMINED,))   # qk norms
    # the first read's zero-init query reads a one-entry stack: its gradient is exactly zero (finite width: 0 at
    # r = 8, 32, 128) but cancels above its floor (the TP limit cannot prove it: a one-entry softmax's zero derivative
    # is not a parity fact), and Adam steps it by an unknown O(lr)
    assert f"read_attn0__0 (gradient): {UNDETERMINED}" in cmp.refusals


@pytest.mark.parametrize("case", ["attnres", "moe", "delta_rule"])
def test_gradients_match_finite_width(case):
    """The backward pass of the limit through depth reads, a top-k route and the unrolled delta rule: every converged
    gradient tensor (RMS over its entries) at r = 16 times the base, with eight particles per base unit so that the sums
    over growing dims are rescaled, against finite width (mean of four seeds)."""
    if case == "attnres":
        from tensor_engine.primitives.depth_read import attnres_graph
        tokens, targets, _ = data(positions=6)
        graph, base = attnres_graph(layers=1), {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
        extra = {"base_depth": {"stack": 2}, "other": {"depth": 1.0}, "derivation": derive_for(graph, ADAM)}
        seeds = Sizing(16, 0.20, 11)
        stated, refusals = (FIXED_EPS_PARTICLES,), (UNDETERMINED,)     # qk norms; the first read's zero-init query
    elif case == "moe":
        from tensor_engine.primitives.route import moe_block
        tokens, targets, _ = data(positions=8)
        graph = moe_block("sqrt_softplus", shared_act="softplus")
        base, extra = {"vocab": 16, "d_model": 16, "ff": 16, "experts": 4, "topk": 2, "shared_ff": 16}, {}
        seeds = Sizing(16, 0.41, 2)
        stated, refusals = (), (UNTRACKED,)     # the route's selection noise
    else:
        from tensor_engine.primitives.delta_rule import conformance_graph
        tokens, targets, inputs = data(positions=6, dense=8)
        graph, extra = conformance_graph(), {"inputs": inputs}
        base = {"in": 16, "d": 16, "heads": 2, "dk": 8, "dv": 8, "hv": 16, "out": 8}
        seeds = Sizing(16, 0.75, 4)     # the few shared scores scatter most
        stated, refusals = (), ()
    cmp = limit_vs_finite(graph, ADAM, base, tokens, targets, 1, ratios=(16,), virtual=8, gradients=True, seeds=seeds,
                          **extra)
    grads = {name for _, (name, _) in cmp.compared(16) if name.startswith("grad")}
    # (the routed block has two gradient tensors that have converged at this ratio, the others three or more)
    with Family() as family:
        family.match(cmp, 16, grads, at_least=2 if case == "moe" else 3, stated=stated, refusals=refusals)


def test_lerp_and_offset_limits():
    """A learned per-channel interpolation (random weight, bilinear against the difference) and a fixed offset."""
    tokens, targets, _ = data(positions=6)
    cmp = limit_vs_finite(lerp_offset(), ADAM, {"vocab": 16, "d": 16}, tokens, targets, 2, ratios=(32,),
                          seeds=Sizing(32, 0.04, 12))
    with Family() as family:
        family.match(cmp, 32, names={"skip", "shifted", "ln_f", "u"}, at_least=4)


def test_offset_table_is_a_fixed_width_zero_series_at_three_widths():
    from tensor_engine import Graph
    from tensor_engine.primitives.offset import Offset
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Layout, Node, Tape
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    width, fixed = graph.dim("width", width=1), graph.dim("fixed")
    x = graph.input("x", (width, fixed), encoding="dense")
    y = graph.offset(x, "shifted", table="fixed_table")
    y.producer.attrs["table_value"] = [1.0, -2.0, 3.0]
    table = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)

    for ratio in (1, 2, 4):
        tape = Tape(Layout(graph, {"width": 2, "fixed": 3}, ratio))
        values = torch.arange(2 * ratio * 3, dtype=torch.float64).reshape(2 * ratio, 3)
        node = Node(Series.of(values), (width, fixed), values.shape)
        model = type("Limit", (), {"dtype": torch.float64, "tape": tape, "buffers": {}, "layout": tape.layout,
                                   "context": lambda self, op: None, "check_table": LimitModel.check_table,
                                   "declared_family": LimitModel.declared_family})()
        out = Offset().limit(y.producer, model, [node], 0, "shifted")
        assert out.axes == (width, fixed)
        assert out.value.lead == 0
        torch.testing.assert_close(out.value.terms[0].coef, values + table)


def _buffer_limit_model(kind, attrs, *, growing=False, buffers=None, virtual=4):
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    source = graph.input("x", graph.dim("in"), encoding="dense")
    base = {"in": 6, "classes": 3}
    if growing:
        source = graph.linear(source, graph.dim("width", width=1), "lift")
        base["width"] = 2
    if kind == "rope":
        output = graph.rope(source, "mapped", over=source.dims[-1], **attrs)
    elif kind == "scale":
        output = graph.scale(source, Mono.of(width=Fraction(-1, 4)), "mapped", base_factor=1.7)
        output.producer.attrs.update(attrs)
    else:
        output = graph.offset(source, "mapped", table="table")
        output.producer.attrs.update(attrs)
    graph.loss(graph.linear(output, graph.dim("classes"), "readout"))
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, base,
                       buffers=buffers, virtual=virtual, sample=16)
    return model, model.graph.tensors["mapped"].producer


@pytest.mark.parametrize("kind,divide,rsqrt", [("offset", False, False), ("scale", False, False),
                                            ("scale", True, False), ("scale", False, True)])
@pytest.mark.parametrize("storage", ["recorded", "buffer"])
@pytest.mark.parametrize("broadcast", ["feature", "position"])
def test_fixed_table_values_and_broadcast_vjps(kind, divide, rsqrt, storage, broadcast):
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    table = torch.linspace(0.3, 2.1, 6 if broadcast == "feature" else 18, dtype=torch.float64)
    if broadcast == "position":
        table = table.reshape(3, 6)
    attrs = {"table_divide": divide}
    if rsqrt:
        attrs["buffer_rsqrt_shift"] = 0.2
    if storage == "recorded":
        attrs["table_value"] = table.tolist()
        buffers = None
    else:
        attrs.update(buffer="table", physical_rank=3, buffer_order=(0, 1, 2))
        buffers = {"table": table}
    model, op = _buffer_limit_model(kind, attrs, buffers=buffers)
    gen = torch.Generator().manual_seed(41)
    value = Series()
    seed = Series()
    for exponent in (0, Fraction(-1, 2), -1):
        value.add_term(exponent, torch.randn(2, 3, 6, generator=gen, dtype=torch.float64), {})
        seed.add_term(exponent, torch.randn(2, 3, 6, generator=gen, dtype=torch.float64), {})
    x = Node(value, model.act_axes(op.inputs[0]), (2, 3, 6), "source")
    actual = of(op).limit(op, model, [x], 0, "mapped")
    model.tape.backward([(actual, seed)])
    for ratio in (1, 4, 16):
        physical = series_at(value, ratio).requires_grad_()
        if kind == "offset":
            expected = physical + table
        else:
            multiplier = (table + 0.2).rsqrt() if rsqrt else table
            expected = physical / multiplier if divide else physical * multiplier
            expected = expected * (1.7 * ratio ** (-1 / 4))
        grad, = torch.autograd.grad(expected, physical, series_at(seed, ratio))
        torch.testing.assert_close(series_at(actual.value, ratio), expected)
        torch.testing.assert_close(series_at(x.grad, ratio), grad)


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("family", [False, True])
def test_buffer_rope_values_and_vjps(inverse, family):
    from tensor_engine.buffers import RotaryFrequencies
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    law = RotaryFrequencies(base=37.0)
    frequencies = torch.tensor([0.8, 0.3, 0.07], dtype=torch.float64)
    model, op = _buffer_limit_model("rope", {"buffer": "omega", "inverse": inverse, "position_scale": 1.5},
                                    growing=family, buffers={"omega": law if family else frequencies})
    size = model.layout.vsize(op.attrs["over"])
    if family:
        frequencies = 37.0 ** (-torch.arange(0, size, 2, dtype=torch.float64) / size)
    gen = torch.Generator().manual_seed(17)
    value, seed = Series(), Series()
    for exponent in (0, Fraction(-1, 2), -1):
        value.add_term(exponent, torch.randn(2, 3, size, generator=gen, dtype=torch.float64), {})
        seed.add_term(exponent, torch.randn(2, 3, size, generator=gen, dtype=torch.float64), {})
    x = Node(value, model.act_axes(op.inputs[0]), (2, 3, size), "source")
    actual = of(op).limit(op, model, [x], 0, "mapped")
    model.tape.backward([(actual, seed)])
    for ratio in (1, 4, 16):
        physical = series_at(value, ratio).requires_grad_()
        expected = rotary(physical, inverse=inverse, position_scale=1.5, frequencies=frequencies)
        grad, = torch.autograd.grad(expected, physical, series_at(seed, ratio))
        torch.testing.assert_close(series_at(actual.value, ratio), expected)
        torch.testing.assert_close(series_at(x.grad, ratio), grad)


@pytest.mark.parametrize("kind", ["scale", "offset", "rope"])
def test_growing_buffer_without_joint_law_is_refused(kind):
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    attrs = {"buffer": "table"}
    if kind != "rope":
        attrs.update(physical_rank=3, buffer_axis=2)
    model, op = _buffer_limit_model(kind, attrs, growing=True,
                                    buffers={"table": torch.ones(4 if kind == "rope" else 8)})
    x = Node(Series.of(torch.ones(2, 3, 8, dtype=torch.float64)), model.act_axes(op.inputs[0]), (2, 3, 8))
    with pytest.raises(LimitRefusal, match="table.*declared joint width family"):
        of(op).limit(op, model, [x], 0, "mapped")


@pytest.mark.parametrize("kind", ["scale", "offset"])
def test_fixed_array_with_a_wrong_size_on_a_fixed_axis_is_a_value_error(kind):
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    model, op = _buffer_limit_model(kind, {"buffer": "table", "physical_rank": 3, "buffer_axis": 2},
                                    buffers={"table": torch.ones(4)})
    x = Node(Series.of(torch.ones(2, 3, 6, dtype=torch.float64)), model.act_axes(op.inputs[0]), (2, 3, 6))
    with pytest.raises(ValueError, match="buffer/table 'table' has size 4 on axis .*not its extent 6 or 1"):
        of(op).limit(op, model, [x], 0, "mapped")


def test_default_rope_records_the_assumed_frequency_law():
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    model, op = _buffer_limit_model("rope", {})
    x = Node(Series.of(torch.ones(2, 3, 6, dtype=torch.float64)), model.act_axes(op.inputs[0]), (2, 3, 6))
    of(op).limit(op, model, [x], 0, "mapped")
    law = "assumed joint buffer law: rotary frequencies 10000.0**(-u)"
    assert any(law in stated.statement for _, stated in model.stated)


@pytest.mark.parametrize("kind", ["scale", "offset"])
@pytest.mark.parametrize("sample", ["scalar", "unit", "short", "long", "fixed"])
def test_family_sample_without_one_value_per_coordinate_is_refused(kind, sample):
    from tensor_engine.buffers import BufferFamily
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    growing = sample != "fixed"

    def draw(op, ctx):
        size = ctx.size(op.inputs[0].dims[-1])
        size = {"scalar": 1, "unit": 1, "short": size - 1, "long": size + 1, "fixed": size - 1}[sample]
        value = torch.full((size,), 3.0, dtype=torch.float64)
        return value[0] if sample == "scalar" else value

    family = BufferFamily("constant three", draw)
    model, op = _buffer_limit_model(kind, {"buffer": "table", "physical_rank": 3, "buffer_axis": 2},
                                    growing=growing, buffers={"table": family})
    size = 8 if growing else 6
    x = Node(Series.of(torch.ones(2, 3, size, dtype=torch.float64)), model.act_axes(op.inputs[0]), (2, 3, size))
    with pytest.raises(ValueError, match="constant three"):
        of(op).limit(op, model, [x], 0, "mapped")


@pytest.mark.parametrize("kind", ["scale", "offset"])
def test_coupled_buffer_profile_preserves_coordinate_order(kind):
    from tensor_engine.buffers import BufferFamily
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    def profile(op, ctx):
        return torch.linspace(0.5, 1.5, ctx.size(op.inputs[0].dims[-1]), dtype=torch.float64)

    family = BufferFamily("uniform profile on [0.5, 1.5], feature equals profile squared", profile)
    model, op = _buffer_limit_model(kind, {"buffer": "table", "physical_rank": 3, "buffer_axis": 2},
                                    growing=True, buffers={"table": family})
    table = profile(op, model.ctx)
    value = table.square().expand(2, 3, -1)
    x = Node(Series.of(value), model.act_axes(op.inputs[0]), value.shape)
    actual = of(op).limit(op, model, [x], 0, "mapped")
    expected = value + table if kind == "offset" else value * table * 1.7
    torch.testing.assert_close(series_at(actual.value, 1), expected)
    model.tape.backward([(actual, Series.of(torch.ones_like(value)))])
    torch.testing.assert_close(series_at(x.grad, 1), torch.ones_like(value) if kind == "offset"
                               else (table * 1.7).expand_as(value))
    assert any(family.law in stated.statement for _, stated in model.stated)


def test_generated_frequency_family_joint_position_covariance():
    import math
    import numpy as np
    from tensor_engine import RotaryFrequencies
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    base, position_scale = 37.0, 1.5
    nodes, weights = np.polynomial.legendre.leggauss(128)
    frequencies = torch.from_numpy(base ** (-(nodes + 1) / 2))
    differences = position_scale * (torch.arange(3)[:, None] - torch.arange(3)[None, :])
    expected = (torch.cos(differences[..., None] * frequencies) * torch.from_numpy(weights / 2)).sum(-1)
    for virtual in (64, 256):
        model, op = _buffer_limit_model("rope", {"buffer": "omega", "position_scale": position_scale},
                                        growing=True, buffers={"omega": RotaryFrequencies(base)}, virtual=virtual)
        size = model.layout.vsize(op.attrs["over"])
        a = torch.cat([torch.ones(size // 2), torch.zeros(size // 2)]).double().expand(1, 3, -1)
        b = 1 - a
        rotated = []
        for value in (a, b):
            x = Node(Series.of(value), model.act_axes(op.inputs[0]), value.shape)
            actual = of(op).limit(op, model, [x], 0, "mapped").value.coef(0)
            omega = base ** (-torch.arange(0, size, 2, dtype=torch.float64) / size)
            torch.testing.assert_close(actual, rotary(value, position_scale=position_scale, frequencies=omega))
            rotated.append(actual[0])
        # The two basis responses give the exact covariance of shared independent N(0,1) pair entries.
        covariance = sum(value @ value.T for value in rotated) / size
        # a left Riemann sum over size // 2 cells of u in [0, 1] of cos(lag omega(u)), Lipschitz with (max lag) ln(base):
        # off the integral by at most half of that per cell
        error_bound = differences.abs().max().item() * math.log(base) / (size // 2) / 2
        torch.testing.assert_close(covariance, expected, atol=error_bound, rtol=0)


@pytest.mark.parametrize("declared_base", [37.0, 19.0])
def test_traced_rotary_preserves_declared_frequency_family(declared_base):
    from torch import nn
    from tensor_engine import FrontendError, RotaryFrequencies
    from tensor_engine.frontend import trace
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series

    class Rotary(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj = nn.Linear(4, width, bias=False)
            self.out = nn.Linear(width, 3, bias=False)
            self.register_buffer("inv_freq", 37.0 ** (-torch.arange(0, width, 2, dtype=torch.float64) / width))
            self.tensor_engine_buffer_families = {"inv_freq": RotaryFrequencies(declared_base)}

        def forward(self, x):
            return self.out(rotary(self.proj(x), inverse=True, position_scale=1.5, frequencies=self.inv_freq))

    example = lambda _: (torch.randn(2, 3, 4),)  # noqa: E731
    if declared_base != 37.0:
        with pytest.raises(FrontendError, match="differs from its declared family"):
            trace(Rotary, example, (8, 16), {"x": "BTF"}, check=True)
        return
    traced = trace(Rotary, example, (8, 16), {"x": "BTF"}, check=True)
    rope, = [op for op in traced.graph.ops if op.kind == "rope"]
    assert rope.attrs["buffer_family"] == RotaryFrequencies(37.0)
    derivation = derive_for(traced.graph, SGD)
    model = LimitModel(traced.graph, derivation, parameterize(derivation, SGD), SGD, dict(traced.base_sizes),
                       virtual=4, sample=16)
    gen = torch.Generator().manual_seed(19)
    tokens = torch.zeros(2, 3, dtype=torch.long)
    inputs = {"x": torch.randn(2, 3, 4, generator=gen, dtype=torch.float64)}
    values = model.forward(tokens, inputs=inputs)
    source = values[(rope.inputs[0].name, 0)]
    actual = values[(rope.output.name, 0)]
    width = source.shape[-1]
    physical = series_at(source.value, 1).requires_grad_()
    omega = Rotary(width).inv_freq
    expected = rotary(physical, inverse=True, position_scale=1.5, frequencies=omega)
    torch.testing.assert_close(series_at(actual.value, 1), expected)
    seed = torch.randn(actual.shape, generator=gen, dtype=torch.float64)
    model.tape.backward([(actual, Series.of(seed))])
    grad, = torch.autograd.grad(expected, physical, seed)
    torch.testing.assert_close(series_at(source.cotangent(), 1), grad)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
@pytest.mark.parametrize("positions", [2, 4])
def test_fixed_buffer_training_matches_graph_model(optimizer, positions):
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, loss_fn, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    x = graph.input("x", graph.dim("in"), encoding="dense")
    hidden = graph.linear(x, graph.dim("hidden"), "hidden")
    rotated = graph.rope(hidden, "rotated", over=hidden.dims[-1], buffer="omega", inverse=True, position_scale=0.5)
    scaled = graph.scale(rotated, Mono(), "scaled", base_factor=1.3)
    shifted = graph.offset(scaled, "shifted", table="table")
    selection = (("getitem", (slice(None, ("input", "x", 1)),)), ("unsqueeze", (0,)))
    for node in (scaled, shifted):
        node.producer.attrs.update(buffer="table", table_selection=selection)
    scaled.producer.attrs["table_divide"] = True
    graph.loss(graph.linear(shifted, graph.dim("out"), "readout"), CROSS_ENTROPY)
    base = {"in": 4, "hidden": 6, "out": 3}
    buffers = {"omega": torch.tensor([0.8, 0.3, 0.02], dtype=torch.float64),
               "table": torch.linspace(0.4, 1.7, 36, dtype=torch.float64).reshape(6, 6)}
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    model = LimitModel(graph, derivation, rules, optimizer, base, buffers=buffers,
                       base_lr=0.02, base_eps=0.03, virtual=4, sample=16)
    finite = GraphModel(graph, derivation, rules, Shape(base, AxisRatios({"width": 1}), {})).double()
    with torch.no_grad():
        for key, value in model.params.items():
            finite.params[key].copy_(series_at(value.value, 1) / finite.multiplier(key.rsplit("__", 1)[0]))
        for (name, _), storage in finite._fixed_buffer_names.items():
            setattr(finite, storage, buffers[name].clone())
    opt = EngineOptimizer(param_groups(finite, 0.02, 0.03, optimizer=optimizer, base_betas=(0.9, 0.99)))
    gen = torch.Generator().manual_seed(42)
    tokens = torch.zeros(2, positions, dtype=torch.long)
    targets = torch.randint(0, 3, tokens.shape, generator=gen)
    inputs = {"x": torch.randn(2, positions, 4, generator=gen, dtype=torch.float64)}
    for step in range(3):
        actual = model.forward(tokens, step=step, inputs=inputs)
        logits, recorded = finite(tokens, record=True, retain_grad=True, inputs=inputs)
        for name in ("hidden", "rotated", "scaled", "shifted", "readout"):
            torch.testing.assert_close(series_at(actual[(name, 0)].value, 1), recorded[name][0])
        model.backward(targets)
        opt.zero_grad()
        loss_fn(logits, targets).backward()
        for name in ("hidden", "rotated", "scaled", "shifted", "readout"):
            torch.testing.assert_close(series_at(actual[(name, 0)].cotangent(), 1), recorded[name][0].grad)
        model.step(step + 1)
        opt.step()
        for key, value in model.params.items():
            torch.testing.assert_close(series_at(value.value, 1),
                                       finite.params[key] * finite.multiplier(key.rsplit("__", 1)[0]))


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_traced_position_table_offset_limit(optimizer):
    """A traced module adding a fixed (positions, vocab) table to its logits: the frontend records it in
    (batch, position, feature) order, which the limit aligns with the tape's axes, and it matches finite width."""
    from torch import nn
    from tensor_engine.frontend import trace
    from tensor_engine.tp.program import LimitModel

    class Biased(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(16, width)
            self.out = nn.Linear(width, 16, bias=False)
            self.register_buffer("table", 2 * torch.randn(8, 16, generator=torch.Generator().manual_seed(1)))

        def forward(self, tokens):
            return self.out(self.embed(tokens)) + self.table

    traced = trace(Biased, lambda _m: (torch.randint(0, 16, (2, 8)),), (8, 16), {"tokens": "BT"},
                   objective=CROSS_ENTROPY)
    (offset,) = [op for op in traced.graph.ops if op.kind == "offset"]
    assert torch.tensor(offset.attrs["table_value"]).shape == (1, 8, 16)
    tokens, targets, _ = data(positions=8)
    derivation = derive_for(traced.graph, optimizer)
    model = LimitModel(traced.graph, derivation, parameterize(derivation, optimizer), optimizer,
                       dict(traced.base_sizes), virtual=4, sample=16, seed=0)
    logits = model.forward(tokens)[("add", 0)]
    expected = torch.tensor(offset.attrs["table_value"], dtype=logits.value.terms[0].coef.dtype).expand(2, 8, 16)
    torch.testing.assert_close(logits.value.terms[0].coef, expected)      # entry (b, t, v) adds table[t, v]
    cmp = limit_vs_finite(traced.graph, optimizer, dict(traced.base_sizes), tokens, targets, 2, ratios=(32,), lr=0.1,
                          seeds=Sizing(32, 0.02, 3))
    with Family() as family:
        family.match(cmp, 32, names={"add"}, at_least=2)


@pytest.mark.parametrize("operation", ["offset", "multiply", "divide"])
def test_runtime_selected_table_affine_limit_at_two_extents(operation):
    """The real module's table[:T] is selected at each runtime extent, in values and VJPs."""
    from torch import nn
    from tensor_engine.frontend import trace
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series

    class Cropped(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(16, width)
            self.out = nn.Linear(width, 16, bias=False)
            self.register_buffer("table", 2 * torch.randn(8, 16, generator=torch.Generator().manual_seed(1)))

        def forward(self, tokens):
            x = self.out(self.embed(tokens))
            table = self.table[: tokens.shape[1]]
            if operation == "offset":
                return x + table
            return x / table if operation == "divide" else x * table

    traced = trace(Cropped, lambda _m: (torch.randint(0, 16, (2, 6)),), (8, 16), {"tokens": "BT"})
    (mapped,) = [op for op in traced.graph.ops if "table_selection" in op.attrs]
    derivation = derive_for(traced.graph, ADAM)
    model = LimitModel(traced.graph, derivation, parameterize(derivation, ADAM), ADAM, dict(traced.base_sizes),
                       virtual=4, sample=16, seed=0)
    for positions in (6, 3):
        tokens, _, _ = data(positions=positions)
        values = model.forward(tokens)
        source, actual = values[(mapped.inputs[0].name, 0)], values[(mapped.output.name, 0)]
        seed = torch.linspace(-1, 1, 2 * positions * 16, dtype=model.dtype).reshape(actual.shape)
        model.tape.backward([(actual, Series.of(seed))])
        for ratio in (1, 4):
            physical = series_at(source.value, ratio).requires_grad_()
            table = Cropped(8).table[:positions].to(model.dtype)
            if operation == "offset":
                expected = physical + table
            else:
                expected = physical / table if operation == "divide" else physical * table
            torch.testing.assert_close(series_at(actual.value, ratio), expected)
            grad, = torch.autograd.grad(expected, physical, seed)
            torch.testing.assert_close(series_at(source.cotangent(), ratio), grad)


@pytest.mark.parametrize("per", ["coordinate", "example"])
def test_dropout_limit(per):
    """The mask is a fresh i.i.d. vector of the program every pass (per-example: one value per example): the
    network's RMS with the masks drawn, through training, against finite width. A per-example mask is a few random
    numbers (one per example), so its tolerance is the sampling error of that many. Per example the batch is 128: the
    loss seed's expansion over the logits' series (orders 0, -1/2, -1) gives each matrix about 3 x 128 backward columns
    per step, which at 32 particles per unit (512 hidden) span all of them (`SATURATED`, reported); 64 per unit leave
    the regressions about half the particles."""
    from tensor_engine.tp.program import SATURATED, LimitModel
    gen = torch.Generator().manual_seed(0)
    batch = 128 if per == "example" else 4
    x = torch.randn(batch, 1, 8, generator=gen)
    tokens, targets = torch.zeros(batch, 1, dtype=torch.long), torch.randint(0, 4, (batch, 1), generator=gen)
    graph, base, virtual = dropout_mlp(p=0.3, per=per), {"in": 8, "hidden": 16, "out": 4}, 64 if per == "example" else 32
    cmp = limit_vs_finite(graph, ADAM, base, tokens, targets, 2, ratios=(32,), inputs={"x": x},
                          seeds=Sizing(32, 0.17, 12), virtual=virtual)
    with Family() as family:
        family.match(cmp, 32, names={"h0", "drop0", "h1", "drop1"}, at_least=8)
    if per == "example":
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        saturated = LimitModel(graph, d, parameterize(d, ADAM), ADAM, base, base_lr=0.02, virtual=32, sample=256).train(
            tokens, targets, 2, {"x": x})
        assert [i.split(": ", 1)[1] for i in saturated.refusals] == [SATURATED]


def test_stream_map_returns_the_mapped_value():
    """`StreamMap.limit` and `run` return input 1 (the map's value), not input 0 (the stream it continues)."""
    from tensor_engine.primitives.stream_map import StreamMap, conformance_graph
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node
    op = conformance_graph().tensors["map1"].producer
    stream, value = torch.zeros(3, dtype=torch.float64), torch.arange(1, 4, dtype=torch.float64)
    nodes = [Node(Series.of(t), op.output.dims, t.shape) for t in (stream, value)]
    assert StreamMap().limit(op, None, nodes, 0, "map1") is nodes[1]
    assert StreamMap().run(op, [stream, value], None, None) is value


def test_stream_map_limit():
    """A post-norm stack (`stream_map.conformance_graph`, its matrices stepping too): the limit's network against
    finite width at both maps, each row the mapped value's (``b{k}``) and away from the stream it maps (``res{k}``)."""
    from tensor_engine.primitives.stream_map import conformance_graph
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(4, 1, 8, generator=gen)
    tokens, targets = torch.zeros(4, 1, dtype=torch.long), torch.randint(0, 8, (4, 1), generator=gen)
    cmp = limit_vs_finite(conformance_graph(weights=True), ADAM, {"in": 8, "d_model": 16, "d_ff": 32, "out": 8},
                          tokens, targets, 2, ratios=(32,), inputs={"x": x}, base_depth={"stream": 2},
                          seeds=Sizing(32, 0.01, 12))
    with Family() as family:
        family.match(cmp, 32, names={"map1", "map2"}, at_least=4)
    maps = [(t, key) for t, key in cmp.rows if key[0] in ("map1", "map2")]
    assert {key[0] for _, key in maps} == {"map1", "map2"}
    for t, (name, layer) in maps:
        row, value, stream = (cmp.rows[t, (n, layer)] for n in (name, f"b{name[-1]}", f"res{name[-1]}"))
        for side in ("lim", "fin"):
            assert row[side][32] == value[side][32]
            assert abs(row[side][32] - stream[side][32]) > 0.1 * stream[side][32]


# ----- routing (stacks of matrices and routed experts: tests/test_tp_grouped.py) ----------------------------------------

@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_fixed_mono_route_matches_dim_and_torch_values_and_vjps(normalize, k):
    from tensor_engine import torch_ops
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    gen = torch.Generator().manual_seed(18)
    scores = torch.rand(2, 3, 4, generator=gen, dtype=torch.float64) + 1
    values = torch.randn(2, 3, 4, 3, generator=gen, dtype=torch.float64)
    correction = torch.randn(values.shape, generator=gen, dtype=torch.float64)
    seed = torch.randn(2, 3, 3, generator=gen, dtype=torch.float64)
    for mono in (False, True):
        g = Graph()
        over, feature = g.dim("members", base_size=4), g.dim("feature")
        s = g.input("scores", over, encoding="dense")
        v = g.input("values", (over, feature), encoding="dense")
        top = Mono() if mono else g.dim("top", base_size=k)
        routed = g.route(s, v, over, top, "routed", normalize=normalize, base_scale=1.5,
                         scale=Mono.of(width=Fraction(-1, 2)), **({"top_base_size": k} if mono else {}))
        g.loss(g.linear(routed, g.dim("out"), "W_out"))
        d = derive_for(g, SGD)
        base = {"members": 4, "feature": 3, "out": 2, **({} if mono else {"top": k})}
        model = LimitModel(g, d, parameterize(d, SGD), SGD, base, virtual=2, sample=8)
        sn = Node.leaf(Series.of(scores), ("B", "P", over), scores.shape, "scores")
        vn = Node.leaf(Series.of(values) + Series.of(correction, Fraction(-1, 2)),
                  ("B", "P", over, feature), values.shape, "values")
        output = of(routed.producer).limit(routed.producer, model, [sn, vn], 0, "routed@0")
        model.tape.backward([(output, Series.of(seed))])
        for ratio in (4, 16):
            finite_scores = scores.clone().requires_grad_()
            finite_values = (values + correction * ratio ** -0.5).requires_grad_()
            expected = torch_ops.route(finite_scores, finite_values, k, normalize, 1.5 * ratio ** -0.5)
            torch.testing.assert_close(series_at(output.value, ratio), expected)
            (expected * seed).sum().backward()
            for node, finite in ((sn, finite_scores), (vn, finite_values)):
                grad = None if node.grad is None else series_at(node.grad, ratio)
                torch.testing.assert_close(torch.zeros_like(finite) if grad is None else grad, finite.grad)


def mono_route(top, reference=3):
    g = Graph()
    over, feature = g.dim("members", base_size=4, width=1), g.dim("feature")
    scores = g.input("scores", over, encoding="dense")
    values = g.input("values", (over, feature), encoding="dense")
    return g.route(scores, values, over, top, "routed", top_base_size=reference).producer


@pytest.mark.parametrize("top, ratios, members, message", [
    (Mono.of(width=Fraction(-1, 2)), {"width": 2}, 4, "2.12.*not an integer"),
    (Mono.of(width=-1), {"width": 4}, 4, "0.75.*not an integer"),
    (Mono.of(width=-1), {"width": 12}, 4, "0.25.*not an integer"),
    (Mono.of(width=1), {"width": 2}, 4, "k = 6.*4 members"),
    (Mono.of(width=1), {}, 4, "axis 'width'.*no ratio"),
], ids=["fractional", "below-one", "far-below-one", "above-members", "missing-axis"])
def test_mono_route_refuses_an_unexecutable_top_count(top, ratios, members, message):
    from types import SimpleNamespace
    from tensor_engine.primitives.route import executed_k

    ctx = SimpleNamespace(size=lambda d: members, ratios=ratios)
    with pytest.raises(ValueError, match=f"route routed.*{message}"):
        executed_k(mono_route(top), ctx)


def test_mono_route_executes_an_integer_count_and_dim_count_above_members_is_refused():
    from types import SimpleNamespace
    from tensor_engine.primitives.route import executed_k

    ctx = SimpleNamespace(size=lambda d: 8, ratios={"width": 2})
    assert executed_k(mono_route(Mono.of(width=1)), ctx) == 6
    ctx = SimpleNamespace(size=lambda d: 64, ratios={"width": 512.0})
    assert executed_k(mono_route(Mono.of(width=Fraction(1, 3))), ctx) == 24      # 512 ** (1/3) is not exactly 8
    ctx = SimpleNamespace(size=lambda d: 64, ratios={"width": 7.0})              # 3 * 7 ** (1/3) = 5.74
    with pytest.raises(ValueError, match="not an integer"):
        executed_k(mono_route(Mono.of(width=Fraction(1, 3))), ctx)
    g = Graph()
    over, feature = g.dim("members", base_size=4), g.dim("feature")
    routed = g.route(g.input("scores", over, encoding="dense"), g.input("values", (over, feature), encoding="dense"),
                     over, g.dim("top", base_size=3), "routed")
    ctx = SimpleNamespace(size=lambda d: {"members": 2, "top": 3}[d.name], ratios={})
    with pytest.raises(ValueError, match="k = 3.*2 members"):
        executed_k(routed.producer, ctx)


def test_mono_route_scales_recorded_count_and_refuses_growing_width_limit():
    from tensor_engine import torch_ops
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    over, feature = g.dim("members", base_size=4, width=1), g.dim("feature")
    scores = g.input("scores", over, encoding="dense")
    values = g.input("values", (over, feature), encoding="dense")
    routed = g.route(scores, values, over, Mono.of(width=1), "routed", top_base_size=2)
    g.loss(g.linear(routed, g.dim("out"), "W_out"))
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD,
                       {"members": 4, "feature": 3, "out": 2}, virtual=2, sample=8)
    s = torch.arange(1, 9, dtype=torch.float64).reshape(1, 1, 8)
    v = torch.arange(24, dtype=torch.float64).reshape(1, 1, 8, 3)
    model.ctx.ratios = {"width": 2}
    torch.testing.assert_close(of(routed.producer).run(routed.producer, [s, v], None, model.ctx),
                               torch_ops.route(s, v, 4, True, 1.0))
    sn = Node.leaf(Series.of(s), ("B", "P", over), s.shape)
    vn = Node.leaf(Series.of(v), ("B", "P", over, feature), v.shape)
    with pytest.raises(LimitRefusal, match="growing-member limit rule"):
        of(routed.producer).limit(routed.producer, model, [sn, vn], 0, "routed@0")


@pytest.mark.parametrize("normalize, optimizer", [(True, MUON), (False, ADAM)], ids=["renormalised-muon", "raw-adam"])
def test_feature_softmax_limit(normalize, optimizer):
    """A router's probabilities over a fixed number of experts, renormalised over the selection or read raw. Read raw,
    the selected weights carry the logits' r^-1/2 fluctuation, a finite-width correction whose measured error halves
    from r = 8 to 32, so the raw-adam comparison uses r = 32. After a step, the selection reads untracked router noise
    and the limit refuses it (`select.UNTRACKED`). The renormalised case also checks convergence between widths."""
    from tensor_engine.primitives.route import moe_block
    tokens, targets, _ = data(positions=8)
    base = {"vocab": 16, "d_model": 16, "ff": 16, "experts": 4, "topk": 2, "shared_ff": 16}
    graph = moe_block("softmax", shared_act="softplus", normalize=normalize)
    cmp = limit_vs_finite(graph, optimizer, base, tokens, targets, 2, ratios=(8, 32) if normalize else (32,),
                          seeds=Sizing(32, 0.06, 54 if normalize else 10))
    names = {"scores", "gate", "glu", "W_down", "moe", "res"} | ({"routed"} if normalize else set())
    with Family() as family:
        family.match(cmp, 32, names=names, at_least=8, refusals=(UNTRACKED,))
        if normalize:
            family.converges(cmp)
            return
    # after a step the trained router's scores sample untracked means: the selection, so the routed sum, is refused
    assert [i.split(":")[0] for i in cmp.refusals] == ["routed"]
    assert {t for t, (name, _) in cmp.rows if name == "routed"} == {0}


def _feature_reduce_graph(act):
    g = Graph()
    width, one, out = g.dim("width", width=1), g.dim("one", base_size=1), g.dim("out")
    hidden = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    if act is not None:
        hidden = g.act(hidden, act, "act")
    for operation in ("mean", "sum"):
        reduced = g.feature_reduce(hidden, width, one, operation, operation, (2,), True)
        g.loss(g.linear(reduced, out, f"W_{operation}"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("act", [None, "relu"], ids=["centred", "non-centred"])
def test_feature_reduce_limit(act):
    """A mean and a sum over the growing width of a centred input (a CLT sum: its LLN limit is exactly zero, kept as its
    fluctuation) and of a non-centred one (an LLN sum): the limit's leading order is the engine's and its values match
    finite width at both ratios (one of them the particle count, where a missing count factor cancels); the gradients
    too where the readouts' gradient converges (non-centred: logits O(1); centred they vanish like r^-1/2)."""
    from tensor_engine.tp.program import LimitModel

    g = _feature_reduce_graph(act)
    tokens, targets, inputs = data(batch=8, positions=4, dense=8)
    base = {"in": 16, "width": 16, "one": 1, "out": 64}
    d = derive_for(g, SGD, init_independent_of=("depth",))
    values = LimitModel(g, d, parameterize(d, SGD), SGD, base, virtual=32).forward(tokens, inputs=inputs)
    assert {name: values[(name, 0)].value.lead for name in ("mean", "sum")} == {
        name: d.forward[name].get("width") for name in ("mean", "sum")}
    cmp = limit_vs_finite(g, SGD, base, tokens, targets, 1, inputs=inputs, derivation=d, gradients=act is not None,
                          seeds=Sizing(8, 0.58, 11) if act else Sizing(8, 0.6, 4))
    with Family() as family:
        for ratio in cmp.ratios:
            family.match(cmp, ratio, names=["mean", "sum"], at_least=2 if act is None else 4)
        if act is not None:
            family.match(cmp, 32, names=["grad act", "grad mean", "grad sum"], at_least=3)


@pytest.mark.parametrize("operation", ["mean", "sum"])
def test_feature_reduce_over_a_copied_growing_dim_is_lln_there_and_clt_along_its_source(operation):
    """A centred hidden vector copied along a second growing dim and reduced over both: a CLT sum along width (its odd
    source varies there), a law of large numbers along the copies (`Layout.sum_of`), matching finite width."""
    g = Graph()
    width, copies, one = g.dim("width", width=1), g.dim("copies", width=1), g.dim("one", base_size=1)
    hidden = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    copied = g.expand(hidden, (width, copies), "copied", new=(1,))
    reduced = g.feature_reduce(copied, (width, copies), (one, one), "reduced", operation, (2, 3), True)
    g.loss(g.linear(reduced, g.dim("out"), "W_out"))
    tokens, targets, inputs = data(batch=8, positions=4, dense=8)
    cmp = limit_vs_finite(g, SGD, {"in": 16, "width": 16, "copies": 8, "one": 1, "out": 8}, tokens, targets, 0,
                          inputs=inputs, seeds=Sizing(8, 0.54, 2))
    with Family() as family:
        for ratio in cmp.ratios:
            family.match(cmp, ratio, names=["reduced"])


@pytest.mark.parametrize("branch", [None, "regroup", "regroup and a weight onto b", "regroup read by a square matrix"])
def test_a_sum_over_copies_stays_lln_beside_an_unrelated_regroup_of_its_dims(branch):
    """A sum over b of a centred source of a copied along b is n times it (LLN), also when another branch reshapes an
    a-tensor into b: that regroup maps only the tensors it carries (`Layout.regrouped`), not every source of a, also
    beside a weight onto b, and when a square b x b matrix reads it (its output side is another index space,
    `spaces.split`). The limit matches finite width, and the engine's order."""
    from experiments.tp_engine_check import base_lr
    from tensor_engine import limit_reference

    g = Graph()
    a, b, one, out = g.dim("a", width=1), g.dim("b", width=1), g.dim("one", base_size=1), g.dim("out")
    x = g.input("x", g.dim("in"), encoding="dense")
    copied = g.expand(g.linear(x, a, "W_in"), (a, b), "copied", new=(1,))
    logits = g.linear(g.feature_reduce(copied, (b,), (a, one), "reduced", "sum", (3,), True), out, "W_out")
    if branch:
        r = g.reshape(g.linear(x, a, "W_r"), (b,), "r")
        r = g.linear(r, b, "W_bb") if branch == "regroup read by a square matrix" else r
        logits = g.add(logits, g.linear(r, out, "W_rout"), "logits")
    if branch == "regroup and a weight onto b":
        logits = g.add(logits, g.linear(g.linear(x, b, "W_b"), out, "W_bout"), "both")
    g.loss(logits, CROSS_ENTROPY)
    base = {"in": 16, "a": 8, "b": 8, "one": 1, "out": 8}
    tokens, targets, inputs = data(batch=8, positions=4, dense=8)
    cmp = limit_vs_finite(g, SGD, base, tokens, targets, 0, inputs=inputs, seeds=Sizing(8, 0.17, 2))
    with Family() as family:
        for ratio in cmp.ratios:
            family.match(cmp, ratio, names=["reduced"])
    d = derive_for(g, SGD)
    result = limit_reference(d, base, lr=base_lr(g, SGD), steps=1, robust=0, virtual=32, sample=128)
    rows = [r for r in result.rows if r.name == "reduced"]
    assert {r.quantity for r in rows} == {"forward", "grad", "delta"}
    assert all(r.kind == "agree" for r in rows), rows


def test_feature_reduce_gradient_copies_the_true_sums():
    """The input's gradient in the limit is the mean's gradient over n = base r plus the sum's, copied along width."""
    from tensor_engine.tp.program import LimitModel

    g = _feature_reduce_graph(None)
    tokens, targets, inputs = data(positions=3, dense=8)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"in": 16, "width": 4, "one": 1, "out": 8}, virtual=4)
    values = model.forward(tokens, inputs=inputs)
    model.backward(targets)
    hidden, mean, total = (values[(name, 0)] for name in ("W_in", "mean", "sum"))
    for r in (1.0, 8.0):
        expected = (series_at(mean.grad, r) / (4 * r) + series_at(total.grad, r)).expand(hidden.shape)
        torch.testing.assert_close(series_at(hidden.grad, r), expected)


FLUCTUATION_SEEDS = 64      # seeds of the full limit whose fluctuation's mean square is read (its entries are not independent):
# the squares are skewed (~1.6-2.3), so their band is the bootstrap-t's, which needs 64 rows


def test_feature_reduce_without_fluctuations_records_its_growing_clt_sum_and_carries_one_alike():
    """Without fluctuations in the series, the centred sums over width are exactly zero and record their CLT fluctuation:
    the order and RMS (over seeds) the full limit gives them. Carrying the input's own per-coordinate fluctuation
    through the op (`limit_fluctuation`, the independent-coordinates reading, exact for W x across width) gives the
    same."""
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import INDEPENDENT_COORDINATES, LimitModel

    g = _feature_reduce_graph(None)
    tokens, _, inputs = data(batch=8, positions=4, dense=8)
    d = derive_for(g, SGD)

    def model(fluctuations, seed=0):
        return LimitModel(g, d, parameterize(d, SGD), SGD, {"in": 16, "width": 16, "one": 1, "out": 8}, virtual=32,
                          seed=seed, fluctuations=fluctuations)
    lln = model(False)
    values = lln.forward(tokens, inputs=inputs)
    hidden = values[("W_in", 0)].value
    fulls = [model(True, seed).forward(tokens, inputs=inputs) for seed in range(FLUCTUATION_SEEDS)]
    for name in ("mean", "sum"):
        assert values[(name, 0)].value.is_zero
        exponent, coef = lln.fluctuations[f"{name}@0"]
        full = [v[(name, 0)].value for v in fulls]
        assert {value.lead for value in full} == {exponent}
        squares = [value.rms()[exponent] ** 2 for value in full]       # one seed is one replicate (entries share weights)
        low, high = bands.ratio_bootstrap(squares, np.ones(FLUCTUATION_SEEDS), coef ** 2, tests=2)
        assert low <= np.mean(squares) <= high, (name, np.mean(squares), coef ** 2)
        op = g.tensors[name].producer
        carried = of(op).limit_fluctuation(op, lln, 0, hidden.lead, hidden.rms()[hidden.lead])
        assert carried[0] == exponent
        assert carried[1] == pytest.approx(coef, rel=1e-9)
    assert sorted(name for name, _ in lln.stated) == sorted(("mean@0", "sum@0", "mean", "sum"))
    assert {s for _, s in lln.stated} == {INDEPENDENT_COORDINATES}
    # the readouts of the zero-limit sums: no rule carries a fluctuation through a random matrix, so they are refused
    assert sorted(lln.refusals) == [f"W_{name}@0: linear has no rule for the init fluctuation of inputs [0]"
                                    for name in ("mean", "sum")]


def test_feature_reduce_carries_a_zero_limit_input_fluctuation_as_an_independent_sum():
    """Without fluctuations in the series, a mean over the fixed logits of a muP readout (zero LLN limit) carries their
    recorded fluctuation as a mean of independent coordinates: the order and RMS (over seeds) the full limit gives it."""
    from tensor_engine.tp.program import INDEPENDENT_COORDINATES, LimitModel

    g = Graph()
    width = g.dim("width", width=1)
    logits = g.linear(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in"), g.dim("out"), "W_out")
    g.loss(g.feature_reduce(logits, logits.dims[0], g.dim("one", base_size=1), "mean", "mean", (2,), True))
    tokens, _, inputs = data(positions=3, dense=8)
    d = derive_for(g, SGD)

    def model(fluctuations, seed=0):
        return LimitModel(g, d, parameterize(d, SGD), SGD, {"in": 16, "width": 16, "out": 8, "one": 1}, virtual=32,
                          seed=seed, fluctuations=fluctuations)
    carried = model(False)
    assert carried.forward(tokens, inputs=inputs)[("mean", 0)].value.is_zero
    exponent, coef = carried.fluctuations["mean@0"]
    assert ("mean", INDEPENDENT_COORDINATES) in carried.stated
    full = [model(True, seed).forward(tokens, inputs=inputs)[("mean", 0)].value for seed in range(FLUCTUATION_SEEDS)]
    assert {value.lead for value in full} == {exponent}
    squares = [value.rms()[exponent] ** 2 for value in full]
    low, high = bands.ratio_bootstrap(squares, np.ones(FLUCTUATION_SEEDS), coef ** 2)
    assert low <= np.mean(squares) <= high, (np.mean(squares), coef ** 2)


def test_feature_reduce_of_a_centred_normalised_tensor_is_exactly_zero():
    """A layer norm's output has mean zero over its features exactly: the limit reads it as zero (every entry counted as
    roundoff), not as a CLT sum, and records no init fluctuation for it, with or without fluctuations."""
    from tensor_engine.tp.program import LimitModel

    g = Graph()
    width, one = g.dim("width", width=1), g.dim("one", base_size=1)
    hidden = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in"), "ln", gain=False,
                    kind="layer")
    g.loss(g.linear(g.feature_reduce(hidden, width, one, "mean", "mean", (2,), True), g.dim("out"), "W_out"))
    tokens, _, inputs = data(positions=3, dense=8)
    d = derive_for(g, SGD)
    for fluctuations in (True, False):
        model = LimitModel(g, d, parameterize(d, SGD), SGD, {"in": 16, "width": 16, "one": 1, "out": 8}, virtual=32,
                           fluctuations=fluctuations)
        values = model.forward(tokens, inputs=inputs)
        assert not values[("ln", 0)].value.is_zero
        assert values[("mean", 0)].value.is_zero
        assert "mean@0" not in model.fluctuations and model.refusals == model.stated == []
        assert model.resolution.roundoff["mean@0"] == values[("mean", 0)].shape[0] * values[("mean", 0)].shape[1]


@pytest.mark.parametrize("axis", [0, 1])
def test_feature_reduce_rejects_nonfeature_physical_axis(axis):
    from tensor_engine import Graph
    from tensor_engine.exponents import ONE

    graph = Graph()
    feature = graph.dim("feature")
    source = graph.input("x", feature, encoding="dense")
    source.layout = (ONE, "batch", ONE, feature)
    with pytest.raises(ValueError, match=rf"reduced: feature reduction axes \({axis},\).*not declared"):
        graph.feature_reduce(
            source, feature, graph.dim("one", base_size=1), "reduced", "mean", (axis,), True
        )


def test_feature_reduce_rejects_output_that_misstates_retained_layout():
    from tensor_engine import Graph

    graph = Graph()
    left, right = graph.dim("left"), graph.dim("right")
    source = graph.input("x", (left, right), encoding="dense")
    source.layout = (left, "batch", right)
    with pytest.raises(ValueError, match="reduced: feature reduction output.*retained dimensions"):
        graph.feature_reduce(source, right, right, "reduced", "sum", (2,), False)


def test_feature_reduce_keepdim_rejects_non_singleton_output_extent():
    from tensor_engine import Graph

    graph = Graph()
    feature = graph.dim("feature")
    source = graph.input("x", feature, encoding="dense")
    with pytest.raises(ValueError, match="reduced: feature reduction output.*retained dimensions"):
        graph.feature_reduce(
            source, feature, graph.dim("seven"), "reduced", "mean", (2,), True
        )


@pytest.mark.parametrize("operation", ["mean", "sum"])
def test_feature_reduce_keepdim_executes_singleton_at_declared_layout(operation):
    from tensor_engine import Graph
    from tensor_engine.exponents import ONE
    from tensor_engine.primitives import of
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    feature = graph.dim("feature")
    one = graph.dim("one", base_size=1)
    source = graph.input("x", feature, encoding="dense")
    source.layout = (ONE, "batch", ONE, feature)
    output = graph.feature_reduce(source, feature, one, "reduced", operation, (3,), True)
    graph.loss(output)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"feature": 4, "one": 1}, virtual=2, sample=8)
    op = output.producer
    value = torch.arange(24, dtype=torch.float64).reshape(1, 2, 3, 4)
    executed = of(op).run(op, [value], None, model.ctx)
    assert output.layout == (ONE, "batch", ONE, one)
    assert executed.shape == (1, 2, 3, 1)
    assert executed.shape[output.layout.index(one)] == one.extent


def test_exact_dimension_extent_rejects_mismatched_tp_base_size():
    from tensor_engine import Graph
    from tensor_engine.tp.tape import Layout

    graph = Graph()
    graph.dim("singleton", base_size=1)
    with pytest.raises(ValueError, match="'singleton' has exact extent 1, not base size 7"):
        Layout(graph, {"singleton": 7}, virtual=1)


def test_exact_dimension_extent_rejects_mismatched_executor_base_size():
    from tensor_engine import Graph
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    singleton = graph.dim("singleton", base_size=1)
    graph.loss(graph.input("x", singleton, encoding="dense"))
    with pytest.raises(ValueError, match="'singleton' has exact extent 1, not base size 7"):
        GraphModel(graph, None, {}, Shape({"singleton": 7}, {}, {}))


# ----- coverage: every registered primitive has a limit, and a value check against finite width ---------------------

# Executed value comparisons: kind -> test.
VALUE_CHECKED = {
    "feature_reduce": "test_feature_reduce_limit",
    "zero": "test_zero_limit_has_exact_values_and_backward_runs",
    "position_reduce": "test_position_reduce_limit",
    "spatial_pool": "test_spatial_pool_tp_physical_layout_matches_torch",
    "spatial_transform": "test_spatial_transform_tp_physical_layout_matches_torch",
    "unfold": "test_unfold_limit_matches_torch",
    "linear": "tests/test_tp_limit.py", "bias": "tests/test_tp_limit.py", "act": "tests/test_tp_limit.py",
    "norm": "tests/test_tp_limit.py::test_norm_limit_executed_axes_and_groups_match_torch_values_and_vjps",
    "add": "tests/test_tp_limit.py", "gain": "tests/test_tp_limit.py",
    "mul": "tests/test_tp_limit.py", "scale": "tests/test_tp_limit.py; test_fixed_table_values_and_broadcast_vjps",
    "rope": "tests/test_tp_limit.py; test_buffer_rope_values_and_vjps",
    "stream": "tests/test_tp_limit.py", "reshape": "tests/test_tp_limit.py", "contract": "tests/test_tp_limit.py",
    "softmax": "tests/test_tp_limit.py", "attend": "tests/test_tp_limit.py", "residual": "tests/test_tp_limit.py",
    "sink_softmax": "test_sink_softmax_limit", "mix": "test_mix_limit", "sinkhorn": "test_sinkhorn_limit",
    "shortconv": "test_shortconv_limit", "hyper_residual": "test_hyper_residual_limit",
    "expand": "test_expand_over_growing_heads_limit", "delta_rule": "test_delta_rule_limit",
    "keymask": "test_compressed_attention_limit", "pool": "test_compressed_attention_limit",
    "concat": "test_compressed_attention_limit", "stop_gradient": "test_compressed_attention_limit",
    "depth_stack": "test_attnres_limit", "depth_push": "test_attnres_limit", "depth_read": "test_attnres_limit",
    "route": "test_moe_limit; test_fixed_mono_route_matches_dim_and_torch_values_and_vjps",
    "grouped": "test_grouped_stack_limit", "dropout": "test_dropout_limit",
    "lerp": "test_lerp_and_offset_limits",
    "offset": "test_lerp_and_offset_limits; test_fixed_table_values_and_broadcast_vjps",
    "feature_softmax": "test_feature_softmax_limit; test_group_softmax_joint_series_values_and_vjp",
    "scan": "test_scan_limit_values_and_vjps",
    "score_bias": "test_score_bias_limit_training",
    "stream_map": "test_stream_map_limit; test_stream_map_returns_the_mapped_value",
}
def test_every_primitive_has_a_limit():
    from tensor_engine.primitives import PRIMITIVES, Primitive
    assert sorted(kind for kind, p in PRIMITIVES.items() if type(p).limit is Primitive.limit) == []


def test_every_primitive_limit_has_a_value_check():
    """Register each primitive's finite-width comparison or explicit TP rejection test."""
    from tensor_engine.primitives import PRIMITIVES
    assert sorted(set(PRIMITIVES) - set(VALUE_CHECKED)) == []
    assert sorted(set(VALUE_CHECKED) - set(PRIMITIVES)) == []


def test_a_normalised_first_position_read_has_an_infinite_second_moment_gradient():
    """The delta rule's read at the first position is o_0 = beta (k_0 . q_0) v_0 for unit k, q: the scalar k . q has a density
    at zero, so the head-wise RMSNorm after it (gradient g / |o|) has E[1 / |o|^2] = infinity. The mean square of the gradient
    over n heads is then set by the smallest |o| (min |k . q| ~ 1 / n, so a single head contributes ~ n^2 / n) and grows
    like n^(1/2) instead of staying at the bulk's value; the median stays at it. This is why a second-moment (RMS) comparison of
    Kimi-style replicas shows a gradient that grows with width where the engine's bulk exponent (the median's) falls like
    r^-1/2, and why SGD on the projections that feed it saturates (`docs/findings_log.md`, finding on K3)."""
    gen = torch.Generator().manual_seed(0)
    rows = []
    for n in (10 ** 3, 10 ** 4, 10 ** 5):
        k = torch.nn.functional.normalize(torch.randn(n, 16, generator=gen, dtype=torch.double), dim=-1)
        q = torch.nn.functional.normalize(torch.randn(n, 16, generator=gen, dtype=torch.double), dim=-1)
        grad = ((k * q).sum(-1)).abs().reciprocal()           # |g_in| for unit g_out and |v| = 1: 1 / |o|
        rows.append((grad.pow(2).mean().sqrt().item(), grad.median().item()))
    assert rows[2][0] > 3 * rows[0][0]                        # the RMS grows with n
    assert rows[2][1] < 1.2 * rows[0][1]                      # the median does not


def _fixed_map_model(graph, base):
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.tape import Layout, Tape

    model = LimitModel.__new__(LimitModel)
    model.layout = Layout(graph, base, 1)
    model.tape = Tape(model.layout, torch.float64)
    model.ctx = None
    model.stated = []
    return model


@pytest.mark.parametrize("config", [
    {"kind": "tensor", "dimension": -2, "size": 2, "step": 2},
    *[{"kind": "spatial", "kernel_size": (2, 3), "stride": (1, 2), "padding": (1, 1),
       "dilation": (2, 1), "split_taps": split} for split in (False, True)],
])
def test_unfold_limit_matches_torch(config):
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    x = graph.input("x", feature, encoding="dense")
    spatial = config["kind"] == "spatial"
    if spatial:
        x.layout = ("batch", feature, 3, 5)
        shape, count = (2, 2, 3, 5), 6
    else:
        x.layout = ("batch", 7, feature)
        shape, count = (2, 7, 2), config["size"]
    output = graph.unfold(x, (feature, taps), "windows", config)
    model = _fixed_map_model(graph, {"feature": 2, "taps": count})
    leading = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape) / 7
    lower = leading.flip(-1) - 2
    value = Series.of(leading)
    value.add_term(Fraction(-1, 2), lower, {})
    node = Node(value, model.act_axes(x), shape, "x")
    actual = of(output.producer).limit(output.producer, model, [node], 0, "windows@0")

    def executed(value):
        if not spatial:
            return value.unfold(config["dimension"], config["size"], config["step"])
        kwargs = {k: v for k, v in config.items() if k not in ("kind", "split_taps")}
        result = torch.nn.functional.unfold(value, **kwargs)
        return result.reshape(result.shape[0], 2, count, -1)

    for ratio in (4, 25):
        expected = executed(leading + lower / math.sqrt(ratio))
        retained = sum(float(ratio) ** float(e) * t.coef for e, t in actual.value.items())
        torch.testing.assert_close(retained, expected)
    seed = torch.arange(math.prod(actual.shape), dtype=torch.float64).reshape(actual.shape) / 13
    model.tape.backward([(actual, Series.of(seed))])
    physical = leading.clone().requires_grad_()
    (executed(physical) * seed).sum().backward()
    torch.testing.assert_close(node.grad.coef(0), physical.grad)


UNFOLD_CONFIGS = [{"kind": "tensor", "dimension": 1, "size": 3, "step": 1},
                  {"kind": "spatial", "kernel_size": 2, "split_taps": False}]


@pytest.mark.parametrize("config", UNFOLD_CONFIGS, ids=lambda c: c["kind"])
def test_unfold_with_unrecorded_input_layout_is_unverified_and_refused(config):
    from tensor_engine.primitives import of

    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    x = graph.input("x", feature, encoding="dense")
    x.layout = None
    output = graph.unfold(x, (feature, taps), "windows", config)
    op, rule = output.producer, of(output.producer)
    assert output.physical_layout is None
    message = "windows: the unfold's executed layouts are not recorded"
    with pytest.raises(DerivationError, match=re.escape(message)):
        rule.axis_links(op)
    with pytest.raises(LimitRefusal, match=re.escape(message)):
        rule.limit(op, None, [None], 0, "windows@0")


def test_unfold_keeps_its_other_hooks_refusals():
    from tensor_engine.primitives import of
    from tensor_engine.primitives.unfold import conformance_graph

    op = next(op for op in conformance_graph().ops if op.kind == "unfold")
    rule = of(op)
    covariance = "sliding-window position covariance"
    calls = {
        "predict": (lambda: rule.predict(op, [], None),
                    f"{op.output.name}: unfold moment statistics are not implemented"),
        "first_step": (lambda: rule.first_step(op, [], None, None), "unfold requires first-step gradient statistics"),
        "limit_fluctuation": (lambda: rule.limit_fluctuation(op, None, 0, None, None),
                              f"{op.output.name}: unfold fluctuation requires {covariance} statistics"),
    }
    for hook, (call, message) in calls.items():
        refusal = LimitRefusal if hook.startswith("limit") else DerivationError
        with pytest.raises(refusal, match=re.escape(message)):
            call()


def test_unfold_joint_covariance_preserves_overlapping_coordinates():
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    x = graph.input("x", feature, encoding="dense")
    out = graph.unfold(x, (feature, taps), "windows", {
        "kind": "tensor", "dimension": 1, "size": 2, "step": 1})
    model = _fixed_map_model(graph, {"feature": 6, "taps": 2})
    root = torch.tensor([[1., 0., 0.], [0.5, 1., 0.], [1., -1., 2.]], dtype=torch.float64)
    points = math.sqrt(3) * torch.cat([torch.eye(3), -torch.eye(3)], dim=1).double()
    coordinates = (root @ points).unsqueeze(0)
    node = Node(Series.of(coordinates), model.act_axes(x), tuple(coordinates.shape))
    actual = of(out.producer).limit(out.producer, model, [node], 0, "windows@0")
    samples = actual.value.coef(0).permute(0, 1, 3, 2).reshape(4, 6)
    gather = torch.eye(3, dtype=torch.float64)[torch.tensor([0, 1, 1, 2])]
    torch.testing.assert_close(samples @ samples.T / 6, gather @ root @ root.T @ gather.T)


@pytest.mark.parametrize("split", [False, True])
def test_spatial_unfold_full_model_keeps_channel_tap_storage(split):
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series

    graph = Graph()
    width, taps = graph.dim("width", width=1), graph.dim("taps", base_size=4)
    hidden = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), width, "W_in")
    spatial = graph.reshape(hidden, hidden.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 3, 3), source_batch_axis=0)
    windows = graph.unfold(spatial, (width, taps), "windows", {
        "kind": "spatial", "kernel_size": 2, "stride": 1, "split_taps": split})
    order = (0, 3, 1, 2) if split else (0, 2, 1)
    moved = graph.reshape(windows, windows.dims, "moved", order=order)
    if not split:
        combined = graph.dim("combined", width=1)
        moved = graph.reshape(moved, (combined,), "combined_view")
        moved.producer.attrs["physical_identity"] = True
        moved.layout = ("batch", 4, combined)
    graph.loss(graph.linear(moved, graph.dim("out"), "W_out"))
    base = {"in": 16, "width": 2, "taps": 4, "out": 2}
    if not split:
        base["combined"] = 8
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, base, virtual=1)
    tokens, _, inputs = data(positions=9, dense=3)
    values = model.forward(tokens, inputs=inputs)
    physical = values[("spatial", 0)].value.coef(0)
    gathered = torch.nn.functional.unfold(physical, 2)
    expected = gathered.reshape(physical.shape[0], physical.shape[1], 4, 4)
    torch.testing.assert_close(values[("windows", 0)].value.coef(0), expected)
    actual = values[("combined_view" if not split else "moved", 0)]
    expected = gathered.transpose(1, 2) if not split else expected.permute(order)
    torch.testing.assert_close(actual.value.coef(0), expected)
    seed = torch.arange(math.prod(actual.shape), dtype=torch.float64).reshape(actual.shape)
    model.tape.backward([(actual, Series.of(seed))])
    oracle = physical.clone().requires_grad_()
    result = torch.nn.functional.unfold(oracle, 2)
    result = (result.reshape(oracle.shape[0], oracle.shape[1], 4, 4).permute(order) if split
              else result.transpose(1, 2))
    (result * seed).sum().backward()
    torch.testing.assert_close(values[("spatial", 0)].grad.coef(0), oracle.grad)


def test_spatial_unfold_without_verified_storage_is_refused():
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    width, taps = graph.dim("width", width=1), graph.dim("taps", base_size=4)
    hidden = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), width, "W_in")
    windows = graph.unfold(hidden, (width, taps), "windows", {"kind": "spatial", "kernel_size": 2})
    graph.loss(graph.linear(windows, graph.dim("out"), "W_out"))
    derivation = derive_for(graph, SGD)
    with pytest.raises(DerivationError, match="windows: the unfold's executed layouts are not recorded"):
        model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                           {"in": 16, "width": 2, "taps": 4, "out": 2}, virtual=1)
        tokens, _, inputs = data(positions=9, dense=3)
        model.forward(tokens, inputs=inputs)


def test_traced_merged_spatial_unfold_limit_matches_executed_storage():
    from torch import nn

    from tensor_engine.frontend import trace
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series

    class Windows(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.projection = nn.Conv2d(3, width, 1, bias=False)
            self.head = nn.Linear(4 * width, 2, bias=False)

        def forward(self, x):
            return self.head(torch.nn.functional.unfold(self.projection(x), 2).transpose(1, 2))

    traced = trace(Windows, lambda _: (torch.randn(2, 3, 3, 3),), (4, 8), {"x": "BCHW"})
    graph = traced.graph
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       dict(traced.base_sizes), virtual=1)
    tokens, _, _ = data(positions=9)
    values = model.forward(tokens, inputs={"x": torch.randn(2, 3, 3, 3)})
    gather = next(op for op in graph.ops if op.kind == "unfold")
    view = next(op for op in graph.ops if op.inputs == (gather.output,))
    source = values[(gather.inputs[0].name, 0)]
    actual = values[(view.output.name, 0)]
    physical = source.value.coef(0)
    torch.testing.assert_close(actual.value.coef(0), torch.nn.functional.unfold(physical, 2))
    seed = torch.arange(math.prod(actual.shape), dtype=torch.float64).reshape(actual.shape)
    model.tape.backward([(actual, Series.of(seed))])
    oracle = physical.clone().requires_grad_()
    (torch.nn.functional.unfold(oracle, 2) * seed).sum().backward()
    torch.testing.assert_close(source.grad.coef(0), oracle.grad)


def test_position_reduce_limit():
    positions = Mono()
    graph = Graph(seq=positions, positions=positions)
    width = graph.dim("width", width=1)
    hidden = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), width, "W_in")
    graph.freeze("W_in")
    hidden = graph.bias(hidden, "b")
    out = graph.dim("out")
    for operation in ("mean", "sum"):
        reduced = graph.position_reduce(hidden, operation, keepdim=True, operation=operation)
        graph.loss(graph.linear(reduced, out, f"W_{operation}"), CROSS_ENTROPY)

    tokens, targets, inputs = data(positions=3, dense=8)
    cmp = limit_vs_finite(graph, SGD, {"in": 16, "width": 16, "out": 8},
                          tokens, targets[:, :1], 1, ratios=(32,), inputs=inputs, gradients=True,
                          seeds=Sizing(32, 0.10, 7))
    with Family() as family:
        for name in ("mean", "sum", "grad mean", "grad sum", "grad b"):
            family.match(cmp, 32, names=[name])


def test_position_reduce_lln_only_limit_rejects_unknown_fluctuation_covariance():
    """A zero LLN input reaches the mean's fluctuation hook; a fixed count alone does not determine its RMS."""
    from tensor_engine import Graph
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    hidden = graph.dim("hidden", width=1)
    h = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), hidden, "W_in")
    logits = graph.linear(h, graph.dim("out"), "W_out")
    graph.loss(graph.position_reduce(logits, "mean", keepdim=True))
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"in": 16, "hidden": 16, "out": 8}, virtual=16, fluctuations=False)
    tokens, _, inputs = data(positions=3, dense=8)
    with pytest.raises(LimitRefusal, match="mean: position_reduce fluctuation requires position covariance"):
        model.forward(tokens, inputs=inputs)


@pytest.mark.parametrize("kind,config", [
    ("avg", {"kernel_size": (2, 3), "stride": (1, 2), "padding": (1, 0), "count_include_pad": False}),
    ("max", {"kernel_size": (2, 2), "stride": (1, 2), "padding": (1, 0), "dilation": (1, 1),
             "ceil_mode": True}),
    ("adaptive_avg", {"output_size": (2, 3)}),
    ("adaptive_max", {"output_size": (2, 3)}),
])
def test_spatial_pool_tp_physical_layout_matches_torch(kind, config):
    from tensor_engine import Graph
    from tensor_engine.tp.program import LimitModel

    height, width = 3, 5
    graph = Graph()
    features = graph.dim("width", width=1)
    hidden = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), features, "W_in")
    spatial = graph.reshape(hidden, hidden.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", features, height, width), source_batch_axis=0)
    pooled = graph.spatial_pool(spatial, "pool", {"kind": kind, **config},
                                input_sizes=(2, 16, height, width))
    tokens_out = graph.reshape(pooled, pooled.dims, "tokens", order=(0, 2, 3, 1))
    graph.loss(graph.linear(tokens_out, graph.dim("out"), "W_out"))
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"in": 16, "width": 16, "out": 8}, virtual=2, sample=16)
    tokens, _, inputs = data(positions=height * width, dense=16)
    values = model.forward(tokens, inputs=inputs)
    source = values[("spatial", 0)]
    actual = values[("pool", 0)]
    functions = {
        "avg": torch.nn.functional.avg_pool2d,
        "max": torch.nn.functional.max_pool2d,
        "adaptive_avg": torch.nn.functional.adaptive_avg_pool2d,
        "adaptive_max": torch.nn.functional.adaptive_max_pool2d,
    }
    for exponent, term in source.value.terms.items():
        expected = functions[kind](term.coef, **config)
        torch.testing.assert_close(actual.value.coef(exponent), expected)


@pytest.mark.parametrize("transform", [
    ("interpolate", (2, 3)),
    ("interpolate", (1.5, 0.75)),
    ("pad", (-1, 2, 1, -1), 0),
    ("pad", (-1, 2, 1, -1), 0.25),
])
def test_spatial_transform_tp_physical_layout_matches_torch(transform):
    from fractions import Fraction

    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    height, width = 3, 4
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, height, width)
    output = graph.spatial_transform(x, "transform", transform,
                                     input_shape=("batch", feature, height, width),
                                     input_sizes=(1, 2, height, width))
    leading = torch.arange(24, dtype=torch.float64).reshape(1, 2, height, width)
    lower = torch.arange(24, 48, dtype=torch.float64).reshape_as(leading)
    value = Series.of(leading)
    value.add_term(Fraction(-1), lower, {})
    model = _fixed_map_model(graph, {"feature": 2})
    node = Node.leaf(value, model.act_axes(x), tuple(leading.shape), "x")
    tape = model.tape

    actual = of(output.producer).limit(output.producer, model, [node], 0, "transform@0")
    physical_leading = leading
    physical_lower = lower
    if transform[0] == "interpolate":
        expected_leading = torch.nn.functional.interpolate(
            physical_leading, scale_factor=transform[1], mode="nearest")
        expected_lower = torch.nn.functional.interpolate(
            physical_lower, scale_factor=transform[1], mode="nearest")
    else:
        expected_leading = torch.nn.functional.pad(physical_leading, transform[1], value=transform[2])
        expected_lower = torch.nn.functional.pad(physical_lower, transform[1], value=0)
    torch.testing.assert_close(actual.value.coef(0), expected_leading)
    torch.testing.assert_close(actual.value.coef(-1), expected_lower)

    tape.backward([(actual, Series.of(torch.ones_like(expected_leading)))])
    physical = physical_leading.clone().requires_grad_()
    if transform[0] == "interpolate":
        expected = torch.nn.functional.interpolate(physical, scale_factor=transform[1], mode="nearest")
    else:
        expected = torch.nn.functional.pad(physical, transform[1], value=transform[2])
    expected.sum().backward()
    expected_grad = physical.grad
    torch.testing.assert_close(node.grad.coef(0), expected_grad)
    for ratio in (4, 16):
        torch.testing.assert_close(series_at(actual.value, ratio), expected_leading + expected_lower / ratio)


@pytest.mark.parametrize("kind", ["max", "adaptive_max"])
def test_spatial_max_pool_tp_tied_leading_winner_matches_torch(kind):
    from fractions import Fraction

    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 2, 2)
    config = {"kind": kind, "output_size": 1} if kind == "adaptive_max" else {
        "kind": kind, "kernel_size": 2}
    pooled = graph.spatial_pool(x, "pool", config, input_shape=("batch", feature, 2, 2),
                                input_sizes=(1, 1, 2, 2))
    leading = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    lower = torch.tensor([1, 2, 3, 4], dtype=torch.float64).reshape(1, 1, 2, 2)
    value = Series.of(leading)
    value.add_term(Fraction(-1), lower, {})
    model = _fixed_map_model(graph, {"feature": 1})
    node = Node.leaf(value, model.act_axes(x), tuple(leading.shape), "x")
    tape = model.tape

    actual = of(pooled.producer).limit(pooled.producer, model, [node], 0, "pool@0")
    assert not model.stated      # the lower order separates the tie
    torch.testing.assert_close(actual.value.coef(0), torch.ones(1, 1, 1, 1, dtype=torch.float64))
    torch.testing.assert_close(actual.value.coef(-1), torch.full((1, 1, 1, 1), 4., dtype=torch.float64))
    tape.backward([(actual, Series.of(torch.ones(actual.shape, dtype=torch.float64)))])
    torch.testing.assert_close(node.grad.coef(0), lower.eq(4).double())

    physical_leading = leading.clone().requires_grad_()
    physical_lower = lower
    fn = torch.nn.functional.adaptive_max_pool2d if kind == "adaptive_max" else torch.nn.functional.max_pool2d
    kwargs = {"output_size": 1} if kind == "adaptive_max" else {"kernel_size": 2}
    for ratio in (10, 100, 1000):
        actual = ratio * (fn(physical_leading + physical_lower / ratio, **kwargs) - fn(physical_leading, **kwargs))
        torch.testing.assert_close(actual, torch.tensor([[[[4.]]]], dtype=torch.float64))
    fn(physical_leading + physical_lower / 10, **kwargs).backward()
    expected_gradient = torch.tensor([0, 0, 0, 1], dtype=torch.float64).reshape(1, 1, 2, 2)
    torch.testing.assert_close(physical_leading.grad, expected_gradient)


@pytest.mark.parametrize("kind,config", [
    ("max", {"kernel_size": (2, 3), "stride": (1, 2), "padding": (1, 1),
             "dilation": (2, 1), "ceil_mode": True}),
    ("max", {"kernel_size": [2, 3], "stride": [1, 2], "padding": [0, 0], "dilation": [1, 1], "ceil_mode": False}),
    ("adaptive_max", {"output_size": (3, 2)}),
])
@pytest.mark.parametrize("tied", [False, True])
def test_vectorized_max_pool_winners_match_torch(kind, config, tied):
    from tensor_engine.primitives.spatial_pool import _max_pool_winners
    from tensor_engine.tp.series import Series

    torch.manual_seed(1234)
    value = torch.randn(2, 3, 5, 6, dtype=torch.float64)
    if tied:
        value[0, 0].zero_()

    fn = torch.nn.functional.adaptive_max_pool2d if kind == "adaptive_max" else torch.nn.functional.max_pool2d
    output, expected = fn(value, return_indices=True, **config)
    actual, shape, _, ties = _max_pool_winners(Series.of(value), lambda a: a, value.shape, config,
                                               kind == "adaptive_max")
    assert shape == output.shape
    torch.testing.assert_close(actual.reshape_as(expected), expected)
    assert (ties > 0) == tied      # the zeroed channel ties in every window the padding does not empty



@pytest.mark.parametrize("kind", ["max", "adaptive_max"])
def test_spatial_max_pool_tp_unique_winner_forward_and_backward_oracle(kind):
    from fractions import Fraction

    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 2, 2)
    config = {"kind": kind, "output_size": 1} if kind == "adaptive_max" else {
        "kind": kind, "kernel_size": 2}
    pooled = graph.spatial_pool(x, "pool", config, input_shape=("batch", feature, 2, 2),
                                input_sizes=(1, 1, 2, 2))
    leading = torch.tensor([4, 3, 2, 1], dtype=torch.float64).reshape(1, 1, 2, 2)
    lower = torch.tensor([1, 2, 3, 9], dtype=torch.float64).reshape(1, 1, 2, 2)
    value = Series.of(leading)
    value.add_term(Fraction(-1), lower, {})
    model = _fixed_map_model(graph, {"feature": 1})
    node = Node.leaf(value, model.act_axes(x), tuple(leading.shape), "x")
    tape = model.tape

    actual = of(pooled.producer).limit(pooled.producer, model, [node], 0, "pool@0")
    torch.testing.assert_close(actual.value.coef(0), torch.tensor([[[[4.]]]], dtype=torch.float64))
    torch.testing.assert_close(actual.value.coef(-1), torch.tensor([[[[1.]]]], dtype=torch.float64))
    tape.backward([(actual, Series.of(torch.ones_like(actual.value.coef(0))))])
    expected_gradient = torch.tensor([1, 0, 0, 0], dtype=torch.float64).reshape(1, 1, 2, 2)
    torch.testing.assert_close(node.grad.coef(0), expected_gradient)


@pytest.mark.parametrize("kind", ["avg", "max", "adaptive_avg", "adaptive_max"])
def test_spatial_pool_tp_rejects_unknown_fluctuation_covariance(kind):
    from tensor_engine import Graph
    from tensor_engine.tp.program import LimitModel

    graph = Graph()
    hidden = graph.dim("hidden", width=1)
    h = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), hidden, "W_in")
    out = graph.dim("out")
    logits = graph.linear(h, out, "W_out")
    spatial = graph.reshape(logits, logits.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", out, 3, 5), source_batch_axis=0)
    config = {"kind": kind, "output_size": (2, 2)} if "adaptive" in kind else {
        "kind": kind, "kernel_size": 2}
    pooled = graph.spatial_pool(spatial, "pool", config, input_sizes=(2, 8, 3, 5))
    graph.loss(pooled)
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD,
                       {"in": 16, "hidden": 16, "out": 8}, virtual=2, sample=16, fluctuations=False)
    tokens, _, inputs = data(positions=15, dense=16)
    message = "pool: spatial_pool fluctuation requires position covariance"
    with pytest.raises(LimitRefusal, match=message):
        model.forward(tokens, inputs=inputs)


@pytest.mark.parametrize("kind,config", [
    ("max", {"kernel_size": (2, 3), "stride": 1, "padding": (1, 1), "dilation": (2, 1), "ceil_mode": True}),
    ("adaptive_max", {"output_size": (3, 4)}),
])
@pytest.mark.parametrize("tie", ["later", "persistent", "zero"])
def test_spatial_pool_lexicographic_series_and_scatter(kind, config, tie):
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 3, 5)
    out = graph.spatial_pool(x, "pool", {"kind": kind, **config})
    model = _fixed_map_model(graph, {"feature": 2})
    shape = (1, 2, 3, 5)
    value = Series()
    if tie != "zero":
        value = Series.of(torch.ones(shape, dtype=torch.float64))
        value.add_term(Fraction(-1, 4), torch.full(shape, 2., dtype=torch.float64), {})
        value.add_term(Fraction(-1, 2), torch.full(shape, -3., dtype=torch.float64), {})
        last = torch.arange(30, dtype=torch.float64).reshape(shape).flip(-1)
        if tie == "persistent":
            last.fill_(4)
        value.add_term(Fraction(-3, 4), last, {})
    node = Node.leaf(value, model.act_axes(x), shape, "x")
    actual = of(out.producer).limit(out.producer, model, [node], 0, "pool@0")
    fn = torch.nn.functional.max_pool2d if kind == "max" else torch.nn.functional.adaptive_max_pool2d
    seed = torch.arange(1, math.prod(actual.shape) + 1, dtype=torch.float64).reshape(actual.shape)
    model.tape.backward([(actual, Series.of(seed))])
    for ratio in (16, 256):
        physical = (series_at(value, ratio) if value.terms else torch.zeros(shape, dtype=torch.float64))
        physical = physical.clone().requires_grad_()
        expected = fn(physical, **config)
        retained = series_at(actual.value, ratio)
        if retained is None:
            retained = torch.zeros(actual.shape, dtype=torch.float64)
        torch.testing.assert_close(retained, expected)
        (expected * seed).sum().backward()
        torch.testing.assert_close(node.grad.coef(0), physical.grad)


def test_spatial_max_pool_selection_keeps_nonlinear_source_metadata():
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Families, Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature", width=1)
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 1, 2)
    out = graph.spatial_pool(x, "pool", {"kind": "max", "kernel_size": (1, 2)})
    model = _fixed_map_model(graph, {"feature": 2})
    model.layout.add_source("z", (feature,))
    coefficients = torch.tensor([[[[-1., 1.]], [[1., -1.]]]], dtype=torch.float64)
    value = Series.of(coefficients, parity={"z": -1}, dependencies=Families.of({"family"}))
    node = Node.leaf(value, model.act_axes(x), tuple(coefficients.shape))
    actual = of(out.producer).limit(out.producer, model, [node], 0, "pool@0")
    torch.testing.assert_close(actual.value.coef(0), torch.ones(actual.shape, dtype=torch.float64))
    assert dict(actual.value.terms[0].parity) == {"z": 0}
    assert actual.value.terms[0].dependencies == Families.of({"family"})
    model.tape.backward([(actual, Series.of(torch.ones(actual.shape, dtype=torch.float64)))])
    assert dict(node.grad.terms[0].parity) == {"z": 0}
    torch.testing.assert_close(node.grad.coef(0), coefficients.gt(0).double())


def test_spatial_pool_ignores_noise_below_a_separated_winner():
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Families, Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 1, 2)
    out = graph.spatial_pool(x, "pool", {"kind": "max", "kernel_size": (1, 2)})
    model = _fixed_map_model(graph, {"feature": 1})
    leading = torch.tensor([[[[2., 1.]]]], dtype=torch.float64)
    value = Series.of(leading)
    value.add_term(Fraction(-1), leading.flip(-1), {"noise": -1}, dependencies=Families.of({"noise"}))
    node = Node.leaf(value, model.act_axes(x), tuple(leading.shape))
    actual = of(out.producer).limit(out.producer, model, [node], 0, "pool@0")
    assert not actual.value.terms[0].parity
    assert not actual.value.terms[0].dependencies
    assert dict(actual.value.terms[-1].parity) == {"noise": -1}
    model.tape.backward([(actual, Series.of(torch.ones(actual.shape, dtype=torch.float64)))])
    assert not node.grad.terms[0].parity
    assert not node.grad.terms[0].dependencies


def test_spatial_pool_all_padding_window_is_explicitly_unsupported():
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 1, 1)
    out = graph.spatial_pool(x, "pool", {"kind": "max", "kernel_size": 2, "dilation": 2, "padding": 1})
    model = _fixed_map_model(graph, {"feature": 1})
    value = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    assert torch.isneginf(torch.nn.functional.max_pool2d(value, 2, dilation=2, padding=1)).all()
    node = Node.leaf(Series.of(value), model.act_axes(x), tuple(value.shape))
    with pytest.raises(LimitRefusal, match="all-padding window"):
        of(out.producer).limit(out.producer, model, [node], 0, "pool@0")


@pytest.mark.parametrize("kind", ["nearest", "avg", "max", "adaptive_avg", "adaptive_max"])
def test_spatial_map_then_physical_reshape_preserves_executed_order(kind):
    from types import SimpleNamespace

    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 2, 3)
    if kind == "nearest":
        mapped = graph.spatial_transform(x, "mapped", ("interpolate", (1, 1)))
        fn = lambda value: torch.nn.functional.interpolate(value, scale_factor=(1, 1), mode="nearest")
    else:
        config = {"output_size": (2, 3)} if "adaptive" in kind else {"kernel_size": 1}
        mapped = graph.spatial_pool(x, "mapped", {"kind": kind, **config})
        functions = {"avg": torch.nn.functional.avg_pool2d, "max": torch.nn.functional.max_pool2d,
                     "adaptive_avg": torch.nn.functional.adaptive_avg_pool2d,
                     "adaptive_max": torch.nn.functional.adaptive_max_pool2d}
        fn = lambda value: functions[kind](value, **config)
    output = graph.reshape(mapped, mapped.dims, "tokens")
    output.producer.attrs.update(physical_shape=("batch", 6, feature), source_batch_axis=0)
    model = _fixed_map_model(graph, {"feature": 2})
    model.ctx = SimpleNamespace(size=model.layout.vsize)
    coefficients = torch.arange(12, dtype=torch.float64).reshape(1, 2, 2, 3)
    node = Node.leaf(Series.of(coefficients), model.act_axes(x), tuple(coefficients.shape))
    intermediate = of(mapped.producer).limit(mapped.producer, model, [node], 0, "mapped@0")
    actual = of(output.producer).limit(output.producer, model, [intermediate], 0, "tokens@0")
    oracle = coefficients.clone().requires_grad_()
    expected = fn(oracle).reshape(1, 6, 2)
    torch.testing.assert_close(actual.value.coef(0), expected)
    seed = torch.arange(12, dtype=torch.float64).reshape(1, 6, 2)
    model.tape.backward([(actual, Series.of(seed))])
    (expected * seed).sum().backward()
    torch.testing.assert_close(node.grad.coef(0), oracle.grad)


def test_spatial_map_rejects_conflicting_verified_storage():
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    out = graph.spatial_transform(x, "pad", ("pad", (1, 1), 0),
                                  input_shape=("batch", feature, 1, 2), input_sizes=(1, 2, 1, 2))
    model = _fixed_map_model(graph, {"feature": 2})
    coefficients = torch.ones(1, 2, 2, dtype=torch.float64)
    node = Node.leaf(Series.of(coefficients), model.act_axes(x), tuple(coefficients.shape))
    with pytest.raises(ValueError, match="physical layout disagrees"):
        of(out.producer).limit(out.producer, model, [node], 0, "pad@0")


@pytest.mark.parametrize("transform", [("pad", (1, 1), 0), ("pad", (0, 0), 0)])
def test_spatial_transform_with_unrecorded_layout_is_refused_by_name(transform):
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = _stored(None, feature)
    out = graph.spatial_transform(x, "pad", transform)
    model = _fixed_map_model(graph, {"feature": 2})
    coefficients = torch.ones(1, 2, 2, dtype=torch.float64)
    node = Node.leaf(Series.of(coefficients), model.act_axes(x), tuple(coefficients.shape))
    with pytest.raises(LimitRefusal, match="x: the physical layout is not recorded"):
        of(out.producer).limit(out.producer, model, [node], 0, "pad@0")


def test_spatial_unfold_over_a_non_spatial_recorded_layout_is_refused():
    from tensor_engine.primitives import of

    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    output = graph.unfold(_stored(("batch", 7, feature), feature), (feature, taps), "windows",
                          {"kind": "spatial", "kernel_size": 2})
    assert output.physical_layout is None
    with pytest.raises(DerivationError, match="windows: the unfold's executed layouts are not recorded"):
        of(output.producer).axis_links(output.producer)


def test_resize_layout_uses_executed_float_rounding():
    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 10, 10)
    out = graph.spatial_transform(x, "resize", ("interpolate", (0.7, 0.7)))
    executed = torch.nn.functional.interpolate(torch.zeros(1, 2, 10, 10), scale_factor=(0.7, 0.7), mode="nearest")
    assert out.physical_layout[2:] == executed.shape[2:]


def test_fixed_extent_folds_concrete_arithmetic_and_keeps_only_runtime_leaves():
    from tensor_engine.physical_layout import fixed_extent

    assert fixed_extent(("add", ("mul", 3, 4), 2)) == 14
    runtime = ("add", ("input", "x", 2), 2)
    assert fixed_extent(runtime) == runtime
    for malformed in (("bogus", 3), ("slice", 10, None, None, 0)):
        with pytest.raises(ValueError):
            fixed_extent(malformed)


def _stored(layout, *dims):
    graph = Graph()
    x = graph.input("x", dims, encoding="dense")
    x.layout = layout
    return x


def _extents(**sizes):
    from types import SimpleNamespace

    return SimpleNamespace(layout=SimpleNamespace(vsize=lambda dim: sizes[dim.name]))


def _physical_layout_cases():
    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    grid = _stored(("batch", feature, 3, 5), feature)
    packed = _stored(("batch", ("mul", feature, taps), 6), feature, taps)
    bare = _stored(None, feature)
    model = _extents(feature=2, taps=3)
    zeros = lambda *shape: torch.zeros(shape, dtype=torch.float64)       # noqa: E731
    return [
        ("malformed physical layout", lambda: PhysicalLayout(_stored(("batch", "batch", feature), feature), model)),
        ("malformed physical layout", lambda: PhysicalLayout(_stored(("batch", 3), feature), model)),
        ("disagrees with the executed shape",
         lambda: PhysicalLayout(grid, model, ("batch", feature, 5, 3))),
        ("disagrees with the executed shape",
         lambda: PhysicalLayout(grid, model, ("batch", 15, feature))),
        ("physical extent 4 disagrees with 5", lambda: PhysicalLayout(grid, model).pack(zeros(2, 2, 3, 4))),
        ("physical layout rank does not match TP coordinates",
         lambda: PhysicalLayout(grid, model).pack(zeros(2, 2, 3, 5, 1))),
        ("physical feature extent 3 disagrees with", lambda: PhysicalLayout(grid, model).unpack(zeros(2, 3, 3, 5))),
        ("packed feature extent 7 does not match", lambda: PhysicalLayout(packed, model).unpack(zeros(2, 7, 6))),
        ("physical rank does not match its layout", lambda: PhysicalLayout(grid, model).unpack(zeros(2, 2, 3))),
        ("physical position extents are unverified",
         lambda: PhysicalLayout(bare, model, ("batch", feature, 3, 5)).physical(zeros(2, 15, 2))),
        ("physical positions do not match TP position count",
         lambda: PhysicalLayout(bare, model, ("batch", feature, 3, 5), (2, 2, 3, 5)).physical(zeros(2, 14, 2))),
    ]


@pytest.mark.parametrize("index", range(11))
def test_physical_layout_refusals(index):
    message, call = _physical_layout_cases()[index]
    with pytest.raises(LimitRefusal if message == "physical position extents are unverified" else ValueError,
                       match=re.escape(message)):
        call()


@pytest.mark.parametrize("dimension", [0, 2])
def test_tensor_unfold_requires_a_fixed_position_axis(dimension):
    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    x = _stored(("batch", 7, feature), feature)
    with pytest.raises(DerivationError, match="windows: unfold requires a fixed position axis"):
        graph.unfold(x, (feature, taps), "windows", {"kind": "tensor", "dimension": dimension, "size": 2, "step": 1})


def test_spatial_pool_refuses_unverified_reduction_layouts():
    graph = Graph()
    feature = graph.dim("feature")
    x = _stored(("batch", feature, 4, 4), feature)
    config = {"kind": "avg", "kernel_size": 2}
    with pytest.raises(ValueError, match="pool: unverified reduction layout for x"):
        graph.spatial_pool(_stored(None, feature), "pool", config)
    with pytest.raises(ValueError, match="pool: spatial_pool unverified reduction layout for x"):
        graph.spatial_pool(x, "pool", config, input_shape=("batch", 3, 4, 4))


def test_linked_axes_packed_on_one_side_only_are_refused():
    from tensor_engine.primitives.reshape import _linked

    graph = Graph()
    feature, taps = graph.dim("feature"), graph.dim("taps")
    op = graph.unfold(_stored(("batch", feature, 3, 5), feature), (feature, taps), "windows",
                      {"kind": "spatial", "kernel_size": 2, "split_taps": False}).producer
    with pytest.raises(DerivationError, match="windows: executed axis 1 .* packed on one side only"):
        _linked(op, ("batch", ("mul", feature, taps)), ("batch", feature), [(1, 1)])


def pairwise_view_graph(kind: str) -> Graph:
    """Causal-free attention whose pairwise scores, a growing number of heads, go through a regroup (``reshape``: heads
    split into growing groups of a fixed pair and merged back) or a shared fixed kv score repeated to the heads
    (``expand``)."""
    g = Graph()
    feats, d, classes = g.dim("feats"), g.dim("d_model", width=1), g.dim("classes")
    head_dim, heads = g.dim("head_dim"), g.dim("heads", width=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "embed")
    if kind == "reshape":
        q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
        scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
        groups, pair = g.dim("groups", width=1), g.dim("pair")
        scores = g.reshape(g.reshape(scores, (groups, pair), "split"), (heads,), "merged")
    else:
        kv = g.dim("kv_heads")
        q, k, v = (g.linear(h, (kv, head_dim), f"W_{c}") for c in "qkv")
        scores = g.contract(q, k, over=head_dim, name="scores", scale=None)
        scores = g.expand(scores, (heads,), "repeated", new=())
        v = g.expand(v, (heads, head_dim), "values", new=())
    out = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(g.reshape(out, (d,), "merge"), classes, "W_o"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("kind", ["reshape", "expand"])
def test_pairwise_scores_through_growing_regroups_and_copies_match_finite_width(kind):
    names = {"grad scores", "grad W_q", "grad W_k", "grad probs"}
    base = {"feats": 16, "d_model": 32, "heads": 4, "head_dim": 8, "kv_heads": 4, "groups": 2, "pair": 2,
            "classes": 32}
    tokens, targets, inputs = data(positions=5, dense=8)
    cmp = limit_vs_finite(pairwise_view_graph(kind), SGD, base, tokens, targets, 1, inputs=inputs, gradients=True,
                          ratios=(32, 64), seeds=Sizing(32, 0.40 if kind == "expand" else 0.10, 8))
    with Family() as family:
        for ratio in cmp.ratios:
            # the gradients fall below the default floor; under expand probs' step-1 change is undetermined
            compared = family.match(cmp, ratio, names, at_least=3, floor=0,
                                    refusals=(UNDETERMINED,) if kind == "expand" else ())
            assert {(0, "grad scores")} <= {(step, key[0]) for step, key in compared}


def reshape_on_pairwise_scores(**kwargs):
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    g = Graph()
    feature = g.dim("feature")
    x = pairwise_scores(g, feature)
    output = g.slice(x, x.dims, "mapped", **kwargs) if "position_index" in kwargs else g.reshape(x, x.dims, "mapped",
                                                                                              **kwargs)
    g.loss(output)
    d = derive_for(g, SGD)
    model = LimitModel(g, d, parameterize(d, SGD), SGD, {"feature": 4, "channel": 2}, virtual=2, sample=8)
    values = torch.arange(96, dtype=torch.float64).reshape(2, 3, 4, 4) / 100
    return output.producer, model, Node(Series.of(values), ("B", "P", "K", feature), values.shape, "x")


@pytest.mark.parametrize("index", [2, np.int64(2)])
def test_pairwise_integer_position_selection_removes_its_axis_and_matches_the_executed_op(index):
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series

    op, model, node = reshape_on_pairwise_scores(position_index=(2, index))
    out = of(op).limit(op, model, [node], 0, "mapped")
    assert out.axes == ("B", "P", *op.output.dims)
    finite = node.value.coef(0).clone().requires_grad_()
    expected = of(op).run(op, [finite], None, model.ctx)
    torch.testing.assert_close(out.value.coef(0), expected.detach())
    seed = torch.arange(expected.numel(), dtype=torch.float64).reshape(expected.shape)
    model.tape.backward([(out, Series.of(seed))])
    (expected * seed).sum().backward()
    torch.testing.assert_close(node.grad.coef(0), finite.grad)


def test_pairwise_reshape_refuses_a_moved_position_axis():
    from tensor_engine.primitives import of

    op, model, node = reshape_on_pairwise_scores(order=(0, 2, 1))
    with pytest.raises(LimitRefusal, match="moving pairwise position axes"):
        of(op).limit(op, model, [node], 0, "mapped")


def test_pairwise_reshape_refuses_a_physical_index():
    from tensor_engine.primitives import of

    op, model, node = reshape_on_pairwise_scores()
    op.attrs["physical_index"] = (2, 1)
    with pytest.raises(LimitRefusal, match="physical index requires a physical layout"):
        of(op).limit(op, model, [node], 0, "mapped")


def _max_pool_limit(coefficients, noise=None):
    """The limit of a 2x2 max pool over ``coefficients`` ({order: array}); (model, input node, output node)."""
    from tensor_engine import Graph
    from tensor_engine.primitives import of
    from tensor_engine.tp.series import Series
    from tensor_engine.tp.tape import Node

    graph = Graph()
    feature = graph.dim("feature")
    x = graph.input("x", feature, encoding="dense")
    x.layout = ("batch", feature, 2, 2)
    pooled = graph.spatial_pool(x, "pool", {"kind": "max", "kernel_size": 2}, input_shape=("batch", feature, 2, 2),
                                input_sizes=(1, 1, 2, 2))
    value = Series()
    for e, coef in coefficients.items():
        value.add_term(e, coef, {})
    model = _fixed_map_model(graph, {"feature": 1})
    node = Node.leaf(value, model.act_axes(x), (1, 1, 2, 2))
    if noise is not None:
        node.set_noise(lambda: noise)
    return model, node, of(pooled.producer).limit(pooled.producer, model, [node], 0, "pool@0")


@pytest.mark.parametrize("coefficients", [
    {Fraction(0): torch.ones(1, 1, 2, 2, dtype=torch.float64)},
    {Fraction(0): torch.tensor([1., 1., 0., 0.], dtype=torch.float64).reshape(1, 1, 2, 2),
     Fraction(-1): torch.tensor([3., 3., 5., 5.], dtype=torch.float64).reshape(1, 1, 2, 2)},
], ids=["one-order", "two-orders"])
def test_spatial_max_pool_tie_through_every_kept_order_is_refused(coefficients):
    model, node, actual = _max_pool_limit(coefficients)
    assert any("selection ties" in r for r in model.refusals) and not model.stated
    assert actual.refused


def test_spatial_max_pool_rounding_level_difference_is_a_tie():
    leading = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    leading[0, 0, 0, 1] += 1e-13      # below `ROUNDING` of the entries: the limit does not decide it
    model, _, actual = _max_pool_limit({Fraction(0): leading})
    assert any("selection ties" in r for r in model.refusals) and actual.refused


def test_spatial_max_pool_separated_winner_is_not_refused():
    leading = torch.tensor([1., 2., 0., 0.], dtype=torch.float64).reshape(1, 1, 2, 2)
    model, _, actual = _max_pool_limit({Fraction(0): leading})
    assert not model.refusals and not actual.refused


def test_spatial_max_pool_untracked_noise_is_refused():
    from tensor_engine.tp.tape import Unknown

    leading = torch.tensor([1., 2., 0., 0.], dtype=torch.float64).reshape(1, 1, 2, 2)
    model, _, actual = _max_pool_limit({Fraction(0): leading}, noise=Unknown("a test sum"))
    assert any("not tracked" in r for r in model.refusals) and actual.refused


def test_spatial_max_pool_nan_entry_is_not_decided():
    leading = torch.tensor([1., float("nan"), 0., 0.], dtype=torch.float64).reshape(1, 1, 2, 2)
    with pytest.raises(LimitRefusal, match="non-finite"):
        _max_pool_limit({Fraction(0): leading})


ALIBI_BASE = {"vocab": 16, "d": 16, "heads": 2, "head_dim": 8}


def _alibi_attention(family=None):
    """Causal attention whose scores add the ALiBi bias, declared as a buffer with its width family."""
    from tensor_engine.buffers import AlibiSlopes

    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(x, (heads, head_dim), f"W_{name}") for name in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=Mono.of(width=-1))
    family = family or AlibiSlopes(("tokens", 1))
    scores = g.offset(scores, "scores_alibi", buffer="alibi", family=family, physical_rank=4)
    o = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "readout"), CROSS_ENTROPY)
    return g


def _alibi_table(heads, positions):
    """Press et al. (arXiv 2108.12409, section 3): bias m_h [-(i-1), ..., 0] for query i, slopes 2^(-8 (h+1)/H)."""
    slopes = torch.tensor([2.0 ** (-8 * (h + 1) / heads) for h in range(heads)], dtype=torch.float64)
    return torch.tensor([[[-m * (i - j) for m in slopes] for j in range(positions)] for i in range(positions)],
                        dtype=torch.float64)


@pytest.mark.parametrize("ratio", [1, 4, 16])
def test_alibi_family_buffer_values_and_vjps_in_the_finite_executor(ratio):
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape, loss_fn

    graph = _alibi_attention()
    derivation = derive_for(graph, SGD)
    shape = Shape(ALIBI_BASE, AxisRatios({"width": ratio}), {})
    finite = GraphModel(graph, derivation, parameterize(derivation, SGD), shape).double()
    tokens, targets, _ = data(positions=6)
    logits, recorded = finite(tokens, record=True, retain_grad=True)
    loss_fn(logits, targets).backward()
    scores, biased = recorded["scores"][0], recorded["scores_alibi"][0]
    torch.testing.assert_close(biased - scores, _alibi_table(2 * ratio, 6).expand_as(scores))
    torch.testing.assert_close(biased.grad, scores.grad)


def test_loaded_buffer_must_equal_its_declared_family_at_the_current_sizes():
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape

    graph = _alibi_attention()
    derivation = derive_for(graph, SGD)
    shape = Shape(ALIBI_BASE, AxisRatios({"width": 2}), {})
    finite = GraphModel(graph, derivation, parameterize(derivation, SGD), shape).double()
    tokens, _, _ = data(positions=6)
    finite(tokens)
    finite._fixed_buffer_0 = _alibi_table(4, 6)
    finite(tokens)
    finite._fixed_buffer_0 = _alibi_table(4, 6) * 1.5
    with pytest.raises(ValueError, match="differs from its declared family"):
        finite(tokens)


@pytest.mark.parametrize("virtual", [4, 16, 64])
def test_alibi_family_buffer_values_and_vjps_in_the_limit(virtual):
    from tensor_engine.tp.program import LimitModel

    graph = _alibi_attention()
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, ALIBI_BASE, virtual=virtual, sample=16)
    tokens, targets, _ = data(positions=6)
    values = model.forward(tokens)
    scores, biased = values[("scores", 0)], values[("scores_alibi", 0)]
    heads = scores.shape[-1]
    torch.testing.assert_close(series_at(biased.value, 1) - series_at(scores.value, 1),
                               _alibi_table(heads, 6).expand(scores.shape))
    model.backward(targets)
    torch.testing.assert_close(series_at(biased.cotangent(), 1), series_at(scores.cotangent(), 1))


@pytest.mark.parametrize("virtual", [16, 64, 256])
def test_alibi_position_pair_statistics_converge_within_the_quadrature_bound(virtual):
    """The limit's joint law of the bias over the heads: its position-pair mean and second moment against the integral
    over u ~ U(0, 1] of f(2^(-8u) (j - i)), within L / (2H) for f Lipschitz in u (`AlibiSlopes`)."""
    import math
    from tensor_engine.tp.program import LimitModel

    graph = _alibi_attention()
    derivation = derive_for(graph, SGD)
    model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, ALIBI_BASE, virtual=virtual, sample=16)
    tokens, _, _ = data(positions=6)
    model.forward(tokens)
    table = model.buffer("alibi", graph.tensors["scores_alibi"].producer)
    heads = table.shape[-1]
    distance = (torch.arange(6)[None, :] - torch.arange(6)[:, None]).abs().double()
    ln2 = math.log(2.0)
    for power, bound in ((1, 4 * ln2 / heads * distance), (2, 8 * ln2 / heads * distance ** 2)):
        exact = distance ** power * (1 - 2.0 ** (-8 * power)) / (8 * power * ln2)
        error = ((table.abs() ** power).mean(-1) - exact).abs()
        assert (error <= bound + 1e-12).all()
    assert any("ALiBi slopes" in stated.statement for _, stated in model.stated)


def test_alibi_family_refusals():
    from tensor_engine.buffers import AlibiSlopes, BufferFamily
    from tensor_engine.tp.program import LimitModel

    tokens, _, _ = data(positions=6)

    def refused(family, error, message):
        graph = _alibi_attention(family)
        derivation = derive_for(graph, SGD)
        model = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, ALIBI_BASE, virtual=4, sample=16)
        with pytest.raises(error, match=message):
            model.forward(tokens)

    refused(AlibiSlopes(("other", 1)), ValueError, "runtime extent source input 'other'")
    refused(BufferFamily("one slope per head", lambda op, ctx: torch.ones(6, 6, 3, dtype=torch.float64)), ValueError,
            "one slope per head.*shape")
    refused(BufferFamily("one slope", lambda op, ctx: torch.ones((), dtype=torch.float64)), ValueError,
            "one slope.*has shape \\(1, 1, 1, 1\\)")
    with pytest.raises(ValueError, match="needs its name, family and physical rank together"):
        Graph().offset(Graph().input("x", Graph().dim("n")), "shifted", buffer="alibi")
    with pytest.raises(ValueError, match="positive"):
        AlibiSlopes(("tokens", 1), span=0.0)
