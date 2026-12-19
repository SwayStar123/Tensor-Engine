"""First-pass boundary to the actual compiled packet; replace the shim fixture by core.ask at switch."""
import json
import math
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tensor_engine import Graph, core, lipschitz as L
from tensor_engine.defn import memo, norm_bounds as W, term
from tensor_engine.exponents import ONE
from tensor_engine.primitives import of
from tensor_engine.torch_ops import Context
from tests import defn_corpus as dc
from tests import test_lipschitz as harness
from tests.lipschitz_harness import OpCheck, build
from tools import build_core

ROOT = Path(__file__).parents[1]
HOOKS = json.loads((ROOT / "tests/primitive_hooks.json").read_text())["hooks"]
KINDS = set(HOOKS["lipschitz"])


@pytest.fixture(scope="module")
def query(tmp_path_factory):
    """Use the unregistered parser from lean_cache.py build TensorEngine.Core.NormBounds:dynlib."""
    name = "TensorEngine.Core.NormBounds"
    ir = ROOT / "formal/.lake/build/ir"
    pin = (ROOT / "formal/lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path.home() / ".elan/toolchains" / pin
    tmp = tmp_path_factory.mktemp("norms")
    shim = tmp / "shim.o"
    subprocess.run(["cc", "-c", "-fPIC", "-DLEAN_EXPORTING", "-Dte_core_call=te_norm_bounds",
                    "-Dinitialize_TensorEngine_TensorEngine_Core_Api=initialize_TensorEngine_TensorEngine_Core_NormBounds",
                    "-I", prefix / "include", build_core.SHIM, "-o", shim], check=True)
    lib = tmp / "bounds.so"
    with patch.object(build_core, "ROOT_MODULE", name):
        objects = [ir / (m.replace(".", "/") + ".c.o.export") for m in build_core.modules()]
    subprocess.run(["c++", "-shared", "-o", lib, shim, *objects, *build_core._unix_link(prefix)], check=True)
    with patch.object(core, "LIBRARY", lib):
        packet = core._load()

    def ask(text: str) -> str:
        with patch.object(core, "_LIB", packet):
            return core.ask(text)
    return ask


def balls(op, ctx):
    return [L.Measured("max", L.UNIT_BOUND, L.extent(ctx, t.dims), L.const(ctx.seq_len)) for t in op.inputs]


def run(op, ctx, query):
    w = None if op.param is None else L.UNIT_BOUND
    return W.read(of(op), op, balls(op, ctx), w, ctx, query)


def compare(op, ctx, query):
    xs = balls(op, ctx)
    with patch.object(core, "_LIB", None):
        top = run(op, ctx, query)
        assert not top.layouts and not top.bound.size.bounded and not top.bound.also
        assert all(not c.bounded for c in top.bound.inputs)
        assert op.param is None or not top.bound.weight.bounded
        assert core.UNAVAILABLE.name in str(top.bound.size)
    try:
        old = L.op_bound(op, xs, None if op.param is None else L.UNIT_BOUND, ctx)
    except ValueError as error:
        # dim_lead: master cannot place the extra Dim; the max never groups it as a feature.
        assert op.kind == "linear" and "does not place" in str(error)
        b = run(op, ctx, query).bound
        assert b.norm == "max" and b.size.bounded
        x = torch.ones(1, 2, 3, 4)
        w = torch.eye(2, 4)
        assert of(op).weight_norm(op, w, ctx) <= 2
        y = of(op).run(op, [x], w / 2, ctx)
        assert 0 < y.abs().max().item() <= b.size.evaluate({})
        return
    ans = run(op, ctx, query)
    b = ans.bound
    if not b.size.bounded:
        assert not ans.layouts and not any(i.bounded for i in b.inputs)
        assert b.weight is None or not b.weight.bounded
        return
    assert b.norm == "max" and b.reads == ("max",) * len(xs) and ans.layouts
    if not old.size.bounded:
        # RMS layout refusals bypassed only by an entrywise theorem (torch probes below).
        assert (op.kind, op.output.name) in {("unfold", "packed"), ("grouped", "conv.weight")}
        return
    out = L.convert("max", old.norm, L.extent(ctx, op.output.dims), old.keys)

    def weaker(now, before):
        rhs = before.evaluate(dict.fromkeys(before.symbols(), math.inf))
        assert (now * out).evaluate({}) * (1 + 1e-12) >= rhs, (op.kind, op.output.name, b, old)

    weaker(b.size, old.size)
    for x, read, new, prev in zip(xs, old.reads, b.inputs, old.inputs, strict=True):
        weaker(new * L.convert(read, "max", x.numel, x.keys), prev)
    if op.param is not None:
        weaker(b.weight, old.weight)


def context(g, base=None, seq=5, evaluating=False):
    """Same finite balls, factors and shapes on both sides; no solver needed for a local bound."""
    def size(d):
        return (base or {}).get(d.name, d.extent or d.base_size or 6)
    return Context(size, size, lambda op: 1., None, None, None, {}, training=not evaluating,
                   position_extents=g.counts.position_extents, seq_len=seq,
                   ratios=dict.fromkeys(g.scaling_axes, 1.), factor_scale=lambda op: ONE)


def local_cases():
    def case(make, base=None, seq=5, evaluating=False):
        def local():
            g = dc.graph(make)
            return g, context(g, base, seq, evaluating)
        return local
    with patch.object(harness, "graph_case", case):
        cases = harness.corpus()
    return {f"lip_{name}": fn for name, fn in cases.items()} | {
        f"term_{name}": case(make, base) for name, (make, base, _) in dc.corpus(KINDS).items()}


@pytest.mark.parametrize("case", [pytest.param(case, id=name) for name, case in local_cases().items()])
def test_corpus(case, query):
    data = case()
    if isinstance(data, harness.Made):
        g, ctx = data.model.graph, replace(data.model.ctx, seq_len=data.seq)
    else:
        g, ctx = data
    with memo.scope():
        for op in g.ops:
            if op.kind in KINDS:
                compare(op, ctx, query)


@pytest.mark.parametrize("rounds,eps", [(1, 0.), (1, 1.e-6), (20, 0.), (20, 1.e-6)])
def test_complete_rounds(rounds, eps, query):
    g = Graph()
    i, j = g.dim("a", base_size=3), g.dim("b", base_size=3)
    x = g.input("x", (i, j), encoding="dense")
    op = g.sinkhorn(x, i, j, "s", rounds, eps).producer
    ctx = context(g)
    with memo.scope():
        cold = run(op, ctx, query).bound
        warm = run(op, ctx, query).bound
        nodes = term.walk(memo.term_for(of(op), op).out)
        assert len(query(W._wire(op, memo.term_for(of(op), op), ctx)[0]).split(";")) == len(nodes)
    for bound in cold, warm:
        assert bound.size.evaluate({}) == 1
        assert bound.inputs[0].evaluate({}) == 2 * 4**rounds
    # Regularizer is a callable observation, not a forever-positive tag on the term.
    assert not run(op, replace(ctx, constant=lambda op, key: -1.), query).bound.size.bounded


def test_selecting_every_member_removes_the_jump(query):
    g = Graph()
    d, n = g.dim("d", base_size=3), g.dim("member", base_size=2)
    s = g.input("s", n, encoding="dense")
    v = g.input("v", (n, d), encoding="dense")
    ctx = context(g)
    for k in (1, 2):
        op = g.route(s, v, n, ONE, f"use{k}", normalize=False, top_base_size=k).producer
        b = run(op, ctx, query).bound
        x = torch.tensor([[[1., 1.]]])
        values = torch.tensor([[[[1., 0., 0.], [-1., 0., 0.]]]])
        sides = [of(op).run(op, [x + sign * torch.tensor([1.e-4, 0.]), values], None, ctx)
                 for sign in (-1, 1)]
        diff = (sides[0] - sides[1]).abs().max()
        if k == 1:
            assert not b.size.bounded and diff > 1
        else:
            assert b.size.evaluate({}) == 2 and diff < 1.e-3


def test_slice_is_not_full_storage(query):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=3), encoding="dense")
    op = g.linear(x, g.dim("out", base_size=2), "map").producer
    ctx = context(g)
    result = run(op, ctx, query)
    assert result.bound.weight.evaluate({}) == 18
    op.attrs["param_slice"] = (0, 1)
    assert not run(op, ctx, query).bound.weight.bounded


def test_shared_diamond_and_final_instruction(query):
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    op = g.add(x, x).producer
    a = term.Input((term.B, term.P, term.feature(d)), 1)
    for _ in range(240):
        a = term.co("add", a, a)
    with patch.object(of(op), "defn", return_value=term.Defn(a)):
        calls = []

        def counted(wire):
            reply = query(wire)
            calls.append(len(reply.split(";")))
            return reply
        with memo.scope():
            for _ in range(2):
                b = run(op, context(g), counted).bound
                assert [v.evaluate({}) for v in b.inputs] == [0, 2**240]
        assert calls == [241, 241]


def test_max_bound_without_a_key_count_shortcut(query):
    g = dc.per_head()
    op = g.ops[-1]
    ctx = context(g, {"feature": 9})
    master = L.op_bound(op, balls(op, ctx), None, ctx)
    assert master.inputs[0].evaluate({}) == pytest.approx(1 / 3)
    assert run(op, ctx, query).bound.inputs[0].evaluate({}) == 4
    with patch.object(core, "_LIB", None):
        shipped = L.op_bound(op, balls(op, ctx), None, ctx)
        assert shipped.inputs[0].evaluate({}) == pytest.approx(1 / 3)
        result = run(op, ctx, query)
        assert not result.layouts and not result.bound.inputs[0].bounded
        assert core.UNAVAILABLE.name in str(result.bound.size)
    assert not run(op, ctx, lambda _: "?").bound.size.bounded


def test_reordered_and_aliased_ports_through_certify(query):
    g = Graph()
    d = g.dim("width", base_size=3)
    a, b = [g.input(s, d, encoding="dense") for s in ("a", "b")]
    labs = (term.B, term.P, term.feature(d))
    x, y = term.Input(labs, 1), term.Input(labs, 0)
    out = g.define(term.Defn(term.co("mul", x, y)), (a, b), "other")
    # Define refuses an aliased product (joint fourth moment), but the sum has both edges.
    twice = g.add(out, out, "twice")
    g.loss(g.linear(twice, g.dim("out", base_size=2), "readout"))
    model = build(g, {"width": 3, "out": 2})

    def switched(op, xs, w, ctx):
        return W.read(of(op), op, xs, w, ctx, query).bound
    with patch.object(L, "op_bound", switched):
        state = L.certify(model, 5, {"a": 1., "b": 2.}).tensors["twice"]
        assert state.norm == "max"
        assert state.size.evaluate({}) == pytest.approx(12)
        assert {k: v.evaluate({}) for k, v in state.sources.items()} == pytest.approx(
            {"input:a": 12, "input:b": 6})
        with patch.object(core, "_LIB", None):
            assert not L.certify(model, 5).tensors["twice"].size.bounded
            cold = dc.per_head()
            assert not run(cold.ops[-1], context(cold), query).bound.size.bounded


@pytest.mark.parametrize("name", ["packed", "patches"])
def test_nontrailing_spatial_window(name, query):
    graph = dc.moves()
    op = graph.tensors[name].producer
    ctx = context(graph)
    one = torch.ones(1, 6, 3, 4)
    other = -one
    lo, hi = [of(op).run(op, [x], None, ctx) for x in (one, other)]
    assert lo.ndim == (3 if name == "packed" else 4)
    assert (lo - hi).abs().max() == 2
    b = run(op, ctx, query).bound
    assert b.norm == "max" and b.inputs[0].evaluate({}) == b.size.evaluate({}) == 1
    assert L.op_bound(op, balls(op, ctx), None, ctx).size.bounded == (name == "patches")


def test_harness_on_nonsquare_weight(query):
    g = Graph()
    d, out = g.dim("d", base_size=3), g.dim("out", base_size=2)
    x = g.input("x", d, encoding="dense")
    g.loss(g.linear(x, out, "nonsquare"))
    model = build(g, {"d": 3, "out": 2})
    op, = g.ops
    values = {"x": torch.linspace(-1., 1., 15, dtype=torch.float64).reshape(1, 5, 3)}
    check = OpCheck(model, op, values, L.certify(model, 5), 5)
    with patch.object(L, "op_bound", lambda op, xs, w, ctx: W.read(of(op), op, xs, w, ctx, query).bound):
        assert not check.unbounded()
        change, size = check.worst(trials=2, steps=0)
        assert 0 < change <= 1 and 0 < size <= 1


def test_packed_grouped_convolution(query):
    case = harness.made("traced_grouped_convolution")
    model = case.model
    op = model.graph.tensors["conv.weight"].producer
    ctx = replace(model.ctx, seq_len=case.seq)
    x = case.values[op.inputs[0].name]
    w = model.used_parameter(op, 0)
    weight = L.const(of(op).weight_norm(op, w.detach(), ctx))
    xs = [L.Measured("max", L.const(x.abs().max().item()), L.extent(ctx, op.inputs[0].dims))]
    assert not L.op_bound(op, xs, weight, ctx).size.bounded
    b = W.read(of(op), op, xs, weight, ctx, query).bound
    a, z = (of(op).run(op, [arg], w, ctx) for arg in (x, -x))
    assert 0 < a.abs().max() <= b.size.evaluate({}) < math.inf
    assert (a - z).abs().max() <= b.inputs[0].evaluate({}) * (2 * x).abs().max()
