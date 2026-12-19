"""Value-order reader vs master's unswitched hooks and the tensor execution."""
import os
import subprocess
from dataclasses import dataclass
from types import SimpleNamespace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tensor_engine import Graph, core
from tensor_engine.defn import memo, term, value_order
from tensor_engine.errors import DerivationError
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph


def _standalone(directory):
    """First-pass Linux fixture: link lean_cache's C output to the stock shim without changing Queries."""
    from tools import build_core

    base = build_core.FORMAL
    toolchain = (base / "lean-toolchain").read_text().strip().replace("/", "--").replace(":", "---")
    prefix = Path(os.getenv("ELAN_HOME", Path.home() / ".elan")) / "toolchains" / toolchain
    shim = directory / "shim.c"
    shim.write_text(build_core.SHIM.read_text().replace("Core_Api", "Core_ValueOrder").replace(
        "te_core_call", "lp_TensorEngine_TensorEngine_Core_ValueOrder_query"))
    with patch.object(build_core, "ROOT_MODULE", "TensorEngine.Core.ValueOrder"):
        sources = [base / ".lake/build/ir" / (m.replace(".", "/") + ".c") for m in build_core.modules()]
    objects = []
    for src in [*sources, shim]:
        obj = directory / (src.name + ".o")
        subprocess.run(["gcc", "-c", "-fPIC", f"-I{prefix}/include", src, "-o", obj], check=True)
        objects.append(obj)
    library = directory / "order.so"
    subprocess.run(["g++", "-shared", "-o", library, *objects, *build_core._unix_link(prefix)], check=True)
    return library


@pytest.fixture(scope="module", autouse=True)
def _packet_core(tmp_path_factory):
    """Only until Queries dispatches value.order. Use the real Lean module, never a Python recogniser."""
    library = os.getenv("TE_VALUE_ORDER") or _standalone(tmp_path_factory.mktemp("order"))
    with patch.object(core, "LIBRARY", Path(library)):
        packet = core._load()
    assert packet is not None
    request = core.request

    def dispatch(text):
        if text.startswith("value.order ") and core.available():
            with patch.object(core, "_LIB", packet):
                return request(text)
        return request(text)

    with patch.object(core, "request", dispatch):
        yield


ZERO = {"position_reduce", "rope", "scan", "spatial_transform"}
AFFINE = {"position_reduce", "spatial_transform"}
CHANGE = {"hyper_residual", "shortconv"}
ORDER = {"contract", "depth_push", "depth_read", "depth_stack", "hyper_residual", "keymask", "mix", "rope", "scan"}


def test_corpus():
    seen = set()
    for name, (make, _, _) in corpus(ZERO | ORDER | CHANGE).items():
        with memo.scope():
            for op in graph(make).ops:
                k = op.kind
                if k not in ZERO | ORDER | CHANGE:
                    continue
                p = of(op)
                seen.add(k)
                with patch.object(core, "_LIB", None):
                    absent = value_order.read(p, op)
                    assert absent == value_order.Reply(reason=core.UNAVAILABLE.name)
                    if k in ZERO:
                        assert absent.zero <= p.forward_zero(op, [True], None)
                    if k in CHANGE:
                        unchanged = [False] * len(op.inputs)
                        assert absent.changes and not p.changes(op, unchanged, unchanged, unchanged, False, False)
                    if k in ORDER:
                        assert absent.order is None and p.gradient_order(op, 0) == 1
                    if k in AFFINE:
                        assert not absent.affine and p.affine(op)
                if k in ZERO:
                    for z in (False, True):
                        r = value_order.read(p, op, [z])
                        assert r.zero == p.forward_zero(op, [z], None), (name, k, r)
                if k in AFFINE:
                    assert value_order.read(p, op).affine == p.affine(op)
                if k in ORDER:
                    for i in [*range(len(op.inputs)), *([None] if op.param else [])]:
                        r = value_order.read(p, op, slot=i)
                        old = p.gradient_order(op, i)
                        unknown = (k in {"depth_read", "keymask"} or
                                   k == "contract" and op.inputs[0] is op.inputs[1] or
                                   k == "scan" and p.defn(op).out.how == "prod")
                        assert old == 1 and r.order == (None if unknown else old), (name, k, i)
                if k in CHANGE:
                    n = len(op.inputs)
                    for flags in product((False, True), repeat=3*n + (2 if op.param else 0)):
                        d, z, end = flags[:n], flags[n:2*n], flags[2*n:3*n]
                        dp, pz = flags[-2:] if op.param else (False, None)
                        old = p.changes(op, d, z, end, dp, pz)
                        r = value_order.read(p, op, z, pz, d, end, dp)
                        assert not r.reason and (old or not r.changes)
                        if old and not r.changes:
                            _second_split(op, p, d, z, end, dp, pz)
    assert seen == ZERO | ORDER | CHANGE


def _second_split(op, p, d, z, end, dp, pz):
    # Exercise every correction on actual kernels: the old split couldn't see
    # zero *on both sides* when the surviving factor switches sides.
    def pair(moved, before, after, shape):
        x = torch.full(shape, 0. if before else 2.)
        y = torch.full(shape, 0. if after else 3.)
        if not moved:
            return (y, y) if after else (x, x)
        return x, y

    shapes = [(1, 2, 2)] if op.param else [(1, 2, 2, 3), (1, 2, 2, 2), (1, 2, 2), (1, 2, 3)]
    inputs = [pair(*args) for args in zip(d, z, end, shapes, strict=True)]
    weights = pair(dp, pz, False, (2, 2)) if op.param else (None, None)
    a, b = [p.run(op, list(xs), w, SimpleNamespace(factor=lambda op: 2.))
            for xs, w in zip(zip(*inputs), weights, strict=True)]
    assert torch.equal(a, b)


@dataclass(frozen=True)
class Definition:
    out: term.Term

    def defn(self, op):
        return term.Defn(self.out)


def _read(out, **kwargs):
    inputs = (SimpleNamespace(producer=None), SimpleNamespace(producer=None))
    op = SimpleNamespace(inputs=inputs, output=SimpleNamespace(name="custom"))
    return value_order.read(Definition(out), op, **kwargs)


def test_fill_selector_and_domain_guards():
    i = term.Label("i", term.POSITION, extent=2)
    j = term.Label("j", term.POSITION, extent=3)
    x = term.Input((i,), 1)
    for fill in (0., 4.):
        pad = term.move((j,), term.Aff(i, j, lo=1, fill=fill), x)
        r = _read(pad, z=[False, True])
        assert r.affine and r.zero == (fill == 0.)
    assert _read(x, slot=1).order == _read(term.Stop(x), slot=1).order == 1
    assert _read(x, slot=0).order == float("inf")
    assert _read(term.co("sub", x, x), slot=1).order is None
    assert _read(term.Sel(x.labels, x, i, 1), slot=1).order is None
    assert _read(term.co("mul", x, term.Buf((), moving=True)), d=[False, False]).changes
    bad = term.Red((), "max", (i,), x, first=term.Const((i,), [0, 0]))
    for fault in (bad, term.Const((), float("nan")), term.co("div", term.Const((), 0), term.Const((), 0)),
                  term.Param((), differential=x)):
        assert _read(term.co("mul", fault, term.Const((), 0))) == value_order.Reply(
            reason="unsupported finite-value program")
    assert _read(term.red("sum", (i,), x), z=[False, True]).zero


def test_product_prefix_must_have_a_zero_factor():
    i = term.Label("source", term.POSITION, extent=3)
    j = term.Label("target", term.POSITION, extent=3)
    x = term.Input((i,), 0)
    for relation, zero in (("<=", True), ("<", False)):
        cond = term.pred((relation, i, j))
        sel = term.Co((i, j), "where", (cond, x, term.Const((), 1.)))
        out = term.red("prod", (i,), sel)
        assert _read(out, z=[True, False]).zero is zero
    assert not _read(term.red("prod", (i,), term.Const((i,), 1.))).zero


def test_missing_before_and_after_a_warm_query():
    def make():
        g = Graph()
        x = g.input("x", g.dim("d", base_size=3), encoding="dense")
        return g.shortconv(x, g.dim("tap", base_size=2), "w").producer

    with memo.scope():
        op = make()
        p = of(op)
        assert value_order.read(p, op, [True]).required(op).zero
        with patch.object(core, "_LIB", None):
            for source in (op, make()):
                with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                    value_order.read(p, source, [True]).required(source)
        with patch.object(core, "request", return_value="ok _"):
            with pytest.raises(DerivationError, match="unsupported"):
                value_order.read(p, op, [False]).required(op)
        with patch.object(core, "request", return_value="error broken"):
            with pytest.raises(core.CoreError, match="broken"):
                value_order.read(p, op, [False], True).required(op)


def test_shared_program_cold_and_warm():
    g = Graph()
    d = g.dim("d", base_size=3)
    m = g.input("m", (d, d), encoding="dense")
    sink = g.sinkhorn(m, d, d, "normal", iters=20).producer
    diamond = term.Input((), 0)
    for _ in range(512):
        diamond = term.co("add", diamond, diamond)
    for out, order in ((diamond, 1), (of(sink).defn(sink).out, None)):
        with memo.scope(), patch.object(value_order, "program", wraps=value_order.program) as calls:
            with patch.object(term, "children", wraps=term.children) as edges:
                for _ in range(2):
                    assert value_order.read(Definition(out), sink, slot=0).order == order
                calls.assert_called_once()
                nodes = term.walk(out, auxiliary=True)
                assert edges.call_count == 2 * len(nodes)
                assert int(value_order.program(out).split()[0]) == len(nodes)


def test_real_first_change_and_damping_rows(monkeypatch):
    from tensor_engine import ADAM, onset
    from tensor_engine.objectives import CROSS_ENTROPY
    from tests.test_damping import _report

    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("input")), d, "W")
    y = g.shortconv(h, g.dim("tap", base_size=2), "conv", zero_init=True)
    p = of(y.producer)
    expected = onset.changed_alone(g, "conv")
    monkeypatch.setattr(type(p), "changes", lambda self, op, d, z, end, dp, pz:
                        value_order.read(self, op, z, pz, d, end, dp).required(op).changes)
    assert onset.changed_alone(g, "conv") == expected == {"conv"}
    assert "conv" not in onset.changed_alone(g, "W")

    g = Graph()
    d = g.dim("d", width=1)
    x = g.linear(g.input("input", g.dim("in")), d, "W")
    x.layout = ("batch", 3, d)
    y = g.scan(x, "prefix", "prod", 1)
    g.loss(g.linear(y, g.dim("out"), "V"), CROSS_ENTROPY)
    p = of(y.producer)
    monkeypatch.setattr(type(p), "gradient_order", lambda self, op, i: value_order.read(self, op, slot=i).order)
    step = _report(g, ADAM, steps=2).steps["W"][1]
    assert step.grad is None and step.status == "undetermined: scan derivative order"


def test_define_permuted_and_aliased_ports_reach_first_change(monkeypatch):
    from tensor_engine.onset import changed_alone

    g = Graph()
    d = g.dim("d", width=1)
    w = g.linear(g.input("in", g.dim("input")), d, "W", zero_init=True)
    other = g.input("other", d, encoding="dense")
    labels = (term.B, term.P, term.feature(d))
    a, b = term.Input(labels, 0), term.Input(labels, 1)
    definition = term.Defn(term.co("mul", b, a))
    y = g.define(definition, (w, other), "renamed")
    with pytest.raises(DerivationError, match="sharing a source"):
        g.define(definition, (w, w), "self_product")
    square = g.mul(w, w, "self_product")
    doubled = g.add(w, w, "twice")
    assert value_order.read(of(doubled.producer), doubled.producer, slot=1).order == 1
    assert _read(definition.out, slot=0).order == 1
    assert value_order.read(of(square.producer), square.producer, slot=0).order is None
    expected = changed_alone(g, "W")
    for node in (y, doubled):
        monkeypatch.setattr(type(of(node.producer)), "changes", lambda self, op, d, z, end, dp, pz:
                            value_order.read(self, op, z, pz, d, end, dp).required(op).changes)
    assert changed_alone(g, "W") == expected == {"W", "renamed", "self_product", "twice"}


def test_no_singleton_shortcut_or_masked_zero():
    from tensor_engine.primitives.base import KeyRestriction, MASKED

    g = Graph()
    for d in (g.dim("fixed", base_size=1), g.dim("growing", base_size=1, width=1)):
        i = term.feature(d)
        x = term.Input((i,), 0)
        total = term.red("sum", (i,), x)
        assert _read(total, slot=0).order == 1
        assert _read(term.co("div", x, total), slot=0).order is None
    masked = KeyRestriction(None, MASKED, "unverified visibility", empty=True)
    with patch("tensor_engine.primitives.base.visible_keys", return_value=masked):
        assert not _read(term.co("mul", x, term.Const((), 0.))).zero
