"""First-pass FX/SurfaceMatch boundary, without changing dispatch or consumer code."""
import os
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import fx, nn

from tensor_engine import core
from tensor_engine.defn import memo, surface_bindings as sb, term
from tensor_engine.defn.surface_bindings import Binding, Literal
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import Axis, ParameterMap, Value, _Builder
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.grouped import grouped_linear
from tests.defn_corpus import corpus, graph
from tests.test_primitive_hooks import ALLOWED

P = "tensor_engine.primitives."
# Integration: attach these records directly to their respective primitive classes.
SURFACES = {
    "depth_stack": (Binding(P + "depth_stack.depth_stack", ("x",), leading=("batch", "pos"), insert=2),),
    "depth_push": (Binding(P + "depth_push.depth_push", ("stack", "entry")),),
    "depth_read": (Binding(P + "depth_read.depth_read", ("stack", "partial"), ("query", "query"),
                           counted=True, drop_axis=("stack", 2), implicit=("eps",), literals=(Literal("eps"),)),),
    "grouped": (Binding(P + "grouped.grouped_linear", ("x",), ("weight", "param_name"),
                        dims=(("group", 0), ("out", 1)), shared=True, counted=True, switch=("batched", "group", "out")),),
    "keymask": (Binding(P + "keymask.keymask", ("scores", "selector"), pairs=True, fixed_counts=("count",),
                        sizes=(("count", "count"), ("block", "block"))),
                Binding(P + "keymask.objective", ("x",), effect="objective")),
    "sink_softmax": (Binding(P + "sink_softmax.sink_softmax", ("scores",), ("sink", "sink"),
                             mask="causal", pairs=True, rename=(("scores", "x"),)),),
    "mix": (Binding(P + "mix.mix", ("weights", "values"), axes=(("over", "weights", -1),),
                    broadcast=("weights", "values"), drop_axis=("values", "weights")),),
    "pool": (Binding(P + "pool.pool", ("values", "logits"), ("bias", "bias"), sizes=(("ratio", "block"),),
                     blocked=(1, "ratio", "overlap"), zero_like=("logits", "values"), use_at="logits"),),
    "rope": (Binding(P + "rope.rotary", ("x",), axes=(("over", "x", -1),), leading=("batch", "pos"),
                     literals=(Literal("position_scale", "position_scale"), Literal("base", "position_scale", "frequencies")),
                     even=("x", -1), buffer=("frequencies", "x", -1, 2, False)),),
    "route": (Binding(P + "route.route", ("scores", "values"), axes=(("over", "scores", -1),),
                      sizes=(("k", "top"),), factors=("scale",), literals=(Literal("eps", "normalize"), Literal("scale")),
                      drop_axis=("values", -2),
                      required=(("configuration", None), ("token_ids", None), ("update_state", False)),
                      buffer=("bias", "scores", -1, 1, True)),),
    "dropout": (Binding("torch.nn.functional.dropout", ("input",), effect="coordinate",
                        required=(("inplace", False),)),
                Binding(P + "dropout.drop_path", ("x",), effect="example"),
                Binding("timm.layers.drop.drop_path", ("x",), optional=True, effect="example",
                        rate="drop_prob", required=(("scale_by_keep", True),)),
                Binding("torchvision.ops.stochastic_depth.stochastic_depth", ("input",), optional=True,
                        effect="example", required=(("mode", "row"),))),
}


@pytest.fixture(scope="module", autouse=True)
def native(tmp_path_factory):
    """Link the packet C artifact from lean_cache; Queries does not dispatch it yet."""
    from tools import build_core as build
    tmp = tmp_path_factory.mktemp("surface")
    toolchain = (build.FORMAL / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path(os.getenv("ELAN_HOME", Path.home() / ".elan")) / "toolchains" / toolchain
    shim = tmp / "shim.c"
    shim.write_text(build.SHIM.read_text().replace("Core_Api", "Core_SurfaceMatch").replace(
        "te_core_call", "lp_TensorEngine_TensorEngine_Core_SurfaceMatch_query"))
    src = build.FORMAL / ".lake/build/ir/TensorEngine/Core/SurfaceMatch.c"
    subprocess.run(["gcc", "-c", "-fPIC", f"-I{prefix}/include", src, shim], cwd=tmp, check=True)
    lib = tmp / "surface.so"
    subprocess.run(["g++", "-shared", "-o", lib, *tmp.glob("*.o"), *build._unix_link(prefix)], check=True)
    with patch.object(core, "LIBRARY", lib):
        packet = core._load()
    assert packet is not None
    request = core.request

    def dispatch(text):
        if text.startswith("surface.match ") and core.available():
            with patch.object(core, "_LIB", packet):
                return request(text)
        return request(text)

    with patch.object(core, "request", dispatch):
        yield


@contextmanager
def staging(b):
    """Integration fixture for the transaction owner, including upstream side effects."""
    changes = []
    objects = (b, b.g, b.traced, *b.g.ops, *b.g.params.values(), b.read_log)
    for obj in objects:
        for name, value in vars(obj).items():
            if isinstance(value, (list, dict, set)):
                changes.append((value, value.copy()))
    fields = [(op, op.own_pairs) for op in b.g.ops]
    tied = [(p, p.tied, p.init_use) for p in b.g.params.values()]
    try:
        yield
    except Exception:
        for value, snapshot in reversed(changes):
            value.clear()
            (value.extend if isinstance(value, list) else value.update)(snapshot)
        for op, pairs in fields:
            op.own_pairs = pairs
        for p, flag, init in tied:
            p.tied, p.init_use = flag, init
        memo.invalidate()
        raise


# Shapes in FX order. 'd' is the only growing axis. The other sizes stay fixed.
CASES = {
    "depth_stack": (["btd"], "bt1d", {}),
    "depth_push": (["bt1d", "btd"], "bt2d", {}),
    "depth_read": (["bt1d", "@d", "btd"], "btd", {}),
    "grouped": (["btd", "@53d"], "bt53", {}),
    "batched": (["bt5d", "@53d"], "bt53", {"batched": True}),
    "keymask": (["b5tt", "window"], "b5tt", {"count": 2}),
    "blocks": (["b5tt", "blocks"], "b5tt", {"block": 2}),
    "objective": (["btd"], "btd", {}),
    "sink_softmax": (["b5tt", "@5"], "b5tt", {"causal": True}),
    "mix": (["bt5", "bt5d"], "btd", {}),
    "pool": (["btd", "btd", 2], "bhd", {}),
    "biased": (["btd", "btd", 2, "@2d"], "bhd", {}),
    "rope": (["btd"], "btd", {}),
    "frequencies": (["btd"], "btd", {"frequencies": "buf"}),
    "unnormalized": (["bt5", "bt5d", 2], "btd", {"normalize": False}),
    "route": (["bt5", "bt5d", 2], "btd", {"scale": 1.5}),
    "buffer": (["bt5", "bt5d", 2], "btd", {"bias": "buf"}),
    "dropout": (["btd"], "btd", {}),
    "drop_path": (["btd"], "btd", {"training": True}),
    "eval": (["btd"], "btd", {"training": False}),
}
OWNER = {"objective": "keymask", "drop_path": "dropout", "eval": "dropout", "batched": "grouped",
         "buffer": "route", "biased": "pool", "blocks": "keymask", "frequencies": "rope",
         "unnormalized": "route"}


def call(case, widths=(4, 8, 16)):
    generator = torch.Generator().manual_seed(22)
    specs, result, kwargs = CASES[case]
    kind = OWNER.get(case, case)
    primitive = PRIMITIVES[kind]
    fn = SURFACES[kind][int(case in ("drop_path", "eval", "objective"))].resolve()
    records, nodes, models = [], [], []

    def shape(spec, d):
        return tuple({"b": 2, "t": 6, "h": 3, "d": d}.get(c, int(c) if c.isdigit() else 0) for c in spec)

    for d in widths:
        model, g, record, args = nn.Module(), fx.Graph(), {}, []
        for j, spec in enumerate(specs):
            if not isinstance(spec, str) or spec in ("window", "blocks"):
                args.append(spec)
                continue
            if spec.startswith("@"):
                model.w = nn.Parameter(torch.randn(shape(spec[1:], d), generator=generator))
                raw = g.get_attr("w")
                record[raw.name] = model.w
            else:
                raw = g.placeholder(f"x{j}")
                record[raw.name] = torch.randn(shape(spec, d))
            args.append(raw)
        kw = dict(kwargs)
        if "frequencies" in kw:
            model.register_buffer("buf", torch.randn(d // 2))
            kw["frequencies"] = g.get_attr("buf")
            record["buf"] = model.buf
        if "bias" in kw:
            model.register_buffer("buf", torch.randn(5))
            kw["bias"] = g.get_attr("buf")
            record["buf"] = model.buf
        n = g.call_function(fn, tuple(args), kw)
        record[n.name] = torch.randn(shape(result, d))
        records.append(record)
        models.append(model)
        nodes.append(n)
    redraw = {k: torch.randn(p.shape, generator=generator) for k, p in models[0].named_parameters()}
    b = _Builder({"width": widths}, models, [fx.GraphModule(m, n.graph) for m, n in zip(models, nodes)],
                 records, records, {}, (), {}, {}, {}, redraw, {})
    node = nodes[0]
    b.groups[node.name] = nodes
    for raw, spec in zip(node.args, specs):
        if isinstance(raw, fx.Node):
            b.groups[raw.name] = [n.args[node.args.index(raw)] for n in nodes]
            if spec.startswith("@"):
                b.values[raw.name] = Value(None, [], "param", "w")
                continue
            axes = [Axis("batch") if c == "b" else Axis("pos") if c in "t1" else
                    Axis("feat", b.dim(*(shape(c, d)[0] for d in widths))) for c in spec]
            dims = b.feat_dims(axes)
            t = b.g.input(raw.name, dims, encoding="dense")
            t.layout = ("batch", *((b.g.counts.seq,) * spec.count("t")), *dims)
            if "1" in spec:
                t = b.g.depth_stack(t, "stack")
            b.values[raw.name] = Value(t, axes)
    return primitive, b, node


def run(p, b, n):
    return sb.trace(p, SURFACES[p.kind], b, n, lambda: staging(b))


def shipped(p, b, n):
    return p.trace(b, n, [b.val(x) for x in n.args])


def snapshot(b, y):
    return (y.tensor.name, y.axes, [(o.kind, o.output.name, tuple(x.name for x in o.inputs),
            o.param and o.param.name, dict(o.attrs)) for o in b.g.ops], b.g.base_uses, b.traced.base_init,
            b.traced.objective_tensors, b.traced.loss_roles, [x.name for x in b.g.loss_inputs])


@pytest.mark.parametrize("case", CASES)
def test_trace(case):
    p, b, n = call(case)
    before = snapshot(b, shipped(p, b, n))
    p, b, n = call(case)
    y = run(p, b, n)
    assert snapshot(b, y) == before
    _compare_marker(p, b, n, y)


def _compare_marker(p, b, n, y):
    """Run the actual declared marker and the emitted kernel with the same draw and cotangent."""
    surface, = (s for s in SURFACES[p.kind] if s.resolve() is n.target)
    op = y.tensor.producer
    data = sb._arguments(surface, b, n)
    for k, record in enumerate(b.records):
        values = {key: t.detach().double().requires_grad_(key != "buf") for key, t in record.items()}
        actual = {name: values[a[k].name] if isinstance(a[k], fx.Node) else a[k] for name, a in data.items()}
        xs = [actual[name] for name in surface.tensors if actual[name] is not None]
        w = actual[surface.param[0]] if surface.param else None
        leaves = xs + ([w] if w is not None else [])
        sizes = {d: built[k] for built, d in b.dims.items()}
        ctx = SimpleNamespace(training=True, factor=lambda op: 1.0, size=sizes.__getitem__,
                              buffer=values.__getitem__)
        with torch.random.fork_rng(devices=[]):
            state = torch.get_rng_state()
            reference = n.target(**actual)
            torch.set_rng_state(state)
            if surface.pairs:
                xs = [x.movedim((-2, -1), (1, 2)) for x in xs]
            emitted = p.run(op, xs, w, ctx) if op is not None else xs[0]
            if surface.pairs:
                emitted = emitted.movedim((1, 2), (-2, -1))
        torch.testing.assert_close(emitted, reference, rtol=0, atol=0)
        dy = torch.randn_like(reference)
        a = torch.autograd.grad(reference, leaves, dy)
        z = torch.autograd.grad(emitted, leaves, dy)
        torch.testing.assert_close(z, a, rtol=0, atol=0)


def test_registry_without_core_and_late_import():
    with patch.object(core, "_LIB", None), patch.dict(sys.modules, {"timm.layers.drop": None}):
        for hook in ("trace", "traced"):
            assert sorted(SURFACES) == sorted(ALLOWED["hooks"][hook])
        for kind, declarations in SURFACES.items():
            assert sb.traced(declarations) == PRIMITIVES[kind].traced()
        sys.modules["timm.layers.drop"] = SimpleNamespace(drop_path=lambda x: x)
        assert sb.traced(SURFACES["dropout"]) == PRIMITIVES["dropout"].traced()


@pytest.mark.parametrize("case", ["grouped", "objective", "drop_path", "rope"])
def test_failed_binding_does_not_commit_and_can_retry(case):
    p, b, n = call(case)
    before = (list(b.g.ops), dict(b.g.tensors), dict(b.g.params), dict(b.g.base_uses))
    with patch.object(core, "ask", side_effect=lambda text, ask=core.ask:
                      "unknown" if text.startswith("surface.match ") else ask(text)):
        with pytest.raises(FrontendError, match="unverified"):
            run(p, b, n)
    assert (b.g.ops, b.g.tensors, b.g.params, b.g.base_uses) == before
    assert not b.g.loss_inputs and not b.traced.base_init
    run(p, b, n)
    with patch.object(core, "_LIB", None):
        with pytest.raises(FrontendError, match=core.UNAVAILABLE.name):
            run(p, b, n)


def fault(case):
    p, b, n = call(case)
    last = b.groups[n.name][-1]
    if case == "rope":
        b.records[-1][n.name] = b.records[-1]["x0"] = torch.randn(2, 6, 15)
    if case == "sink_softmax":
        last.kwargs = {}   # explicitly causal at base, default False at the last build
    if case == "depth_read":
        for build in b.groups[n.name]:
            build.kwargs = {"eps": 1.0}
    if case == "buffer":
        b.records[-1]["buf"] = torch.randn(6)
    if case == "grouped":
        shipped(p, b, n)  # a second use in reversed group order, unchanged shape
        b.values["w"].parameter_map = ParameterMap(1., 1., lambda w: w.flip(0))
        for record in b.records:
            record["w"] = record["w"].flip(0)
    return p, b, n


@pytest.mark.parametrize("case", ["rope", "sink_softmax", "depth_read", "buffer", "grouped"])
def test_all_builds_and_direct_storage(case):
    if case == "rope":
        with pytest.raises(ValueError, match="even"):
            shipped(*fault(case))
    else:
        shipped(*fault(case))   # reproduces master's unchecked acceptance
    p, b, n = fault(case)
    with pytest.raises(FrontendError, match="unverified"):
        run(p, b, n)
    if case == "grouped":
        assert not b.g.params["w"].tied
        b.values["w"].parameter_map = None
        for record in b.records:
            record["w"] = record["w"].flip(0)
        assert run(p, b, n).tensor.producer.param.tied


def test_program_size_and_shared_edges():
    from tensor_engine import Graph
    g = Graph()
    d = g.dim("d", base_size=4)
    t = g.input("x", (d, d), encoding="dense")
    op = g.sinkhorn(t, d, d, "sink", iters=20).producer
    sink = memo.term_for(PRIMITIVES[op.kind], op).out
    x = term.Input((term.B, term.P, term.feature(d)), 0)
    diamond = x
    for _ in range(1200):
        diamond = term.co("add", diamond, diamond)
    for out in (diamond, sink):
        with memo.scope():
            for _ in range(2):
                visits = []
                text = sb.program(out, lambda l: visits.append(l) or 4)
                nodes = term.walk(out, auxiliary=True)
                assert len(visits) == sum(len(n.labels) for n in nodes)
                assert len(text.split(";")) == len(nodes)
                labels = [("feat" if l.dim else sb.ROLES[l.sort], l.dim, 4) for l in out.labels]
                with pytest.raises(FrontendError, match="unverified"):
                    sb._submit("bad", [], sb._port("out", "y", "y", labels), text, [])
                sb._submit("ok", [sb._port("i0", "x", "x", labels)],
                           sb._port("out", "y", "y", labels), text, [])


def test_corpus_fx_calls():
    """Graph-only cases have no FX call. Compare every call reached while constructing the corpus."""
    from tensor_engine.primitives import of
    seen = set()
    for name, (make, _, _) in corpus(SURFACES).items():
        def read(use_packet):
            observed = []

            def dispatch(p, b, n, args):
                y = run(p, b, n) if use_packet else originals[p.kind](b, n, args)
                observed.append((n.name, p.kind, y.tensor.name, y.axes, tuple(b.g.base_uses.items())))
                return y

            originals = {k: PRIMITIVES[k].trace for k in SURFACES}
            with ExitStack() as stack:
                for k in SURFACES:
                    stack.enter_context(patch.object(type(PRIMITIVES[k]), "trace", dispatch))
                built = graph(make)
                for op in built.ops:
                    if op.kind in SURFACES:
                        seen.add(op.kind)
                        assert sb.traced(SURFACES[op.kind]) == of(op).traced()
                return observed
        assert read(True) == read(False), name
    assert seen == set(SURFACES)


@pytest.mark.parametrize("alias", [True, False])
def test_renamed_permuted_ports(alias):
    from tensor_engine.primitives import of
    _, b, node = call("pool")
    u, v = node.args[:2]
    first = b.val(u)
    second = first if alias else b.val(v)
    ls = (term.B, term.P, *term.features(first.tensor.dims))
    a, z = term.Input(ls, 1), term.Input(ls, 0)
    expr = term.co("add", a, term.co("mul", term.Param(()), term.co("sub", z, a)))
    y = b.g.define(term.Defn(expr), (first.tensor, second.tensor), "strange")
    assert y.producer.inputs == (second.tensor, first.tensor)
    contract = Binding("fixture", ("right", "left"), ("gate", "parameter"))
    gate = node.graph.placeholder("gate")
    for record, params in zip(b.records, b.params, strict=True):
        record[gate.name] = params["strange"] = nn.Parameter(torch.zeros(()))
    for record in b.records:
        record[node.name] = record[u.name]
    data = {"right": [u if alias else v], "left": [u], "gate": [gate]}
    sb._bind(contract, of(y.producer), b, node, data, [[], [], []], {"right": second, "left": first},
             Value(y, first.axes), "strange", [12]*3, [], [])
    if not alias:
        with pytest.raises(FrontendError, match="unverified"):
            sb._bind(contract, of(y.producer), b, node, data, [[], [], []], {"right": first, "left": second},
                     Value(y, first.axes), "strange", [12]*3, [], [])


def test_auxiliary_sources_are_not_silent():
    d = term.Label("f", term.FEATURE)
    x = term.Input((d,), 0)
    w = term.Param((d,), (("out_dims", 0),), differential=term.Buf((), moving=True))
    out = term.red("max", (d,), term.co("mul", x, w), first=term.Input((d,), 1))
    dag = sb.program(out, lambda l: 2)
    axes = [("feat", None, 2)]
    ports = [sb._port("i0", "x", "x", axes), sb._port(sb._param(w.slots), "w", "w", axes),
             sb._port("buf1", "state", "state", []), sb._port("i1", "mask", "mask", axes)]
    result = sb._port("out", "z", "z", [])
    sb._submit("complete", ports, result, dag, [])
    for i in range(len(ports)):
        with pytest.raises(FrontendError, match="unverified"):
            sb._submit("missing", ports[:i] + ports[i+1:], result, dag, [])


def test_public_grouped_trace_without_and_with_core():
    from tensor_engine import trace
    from tensor_engine.objectives import CROSS_ENTROPY

    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(5, width, width))

        def forward(self, x):
            return grouped_linear(x, self.weight)

    def build():
        return trace(Projection, lambda m: (torch.randn(2, 6, m.weight.shape[-1]),),
                     (4, 8), {"x": "BTF"}, objective=CROSS_ENTROPY)

    cls = type(PRIMITIVES["grouped"])
    with patch.object(cls, "trace", lambda p, b, n, args: run(p, b, n)):
        for _ in range(2):
            with patch.object(core, "_LIB", None), pytest.raises(FrontendError, match=core.UNAVAILABLE.name):
                build()
            assert build().graph.base_uses["weight"] == 12
