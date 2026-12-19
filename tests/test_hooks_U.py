"""U differential boundary; the only test dispatch replacement is an isolated native link."""
from itertools import product
from unittest.mock import patch

import pytest
import torch

from tensor_engine import core
from tensor_engine.assumptions import Assumptions, BOUNDED_LOGITS, JOINT_CAPTURE_INDEPENDENCE, JointLaw, Stated
from tensor_engine.capture import CaptureScales, Law, Outcome, input_laws
from tensor_engine.defn import capture_proof as cp, memo, term
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.primitives import of
from tests.defn_corpus import corpus, graph
from tests.plants.hooks_U import native

KINDS = ("concat", "depth_push", "depth_read", "depth_stack", "expand", "grouped", "hyper_residual",
         "keymask", "mix", "pool", "position_reduce", "rope", "shortconv", "sinkhorn")
F, M, D, U = Law.FRAME, Law.MEAN, Law.DIFFUSE, Law.UNKNOWN


def _values(laws, scales=None):
    return tuple(cp.Value(law, stated=(Stated(f"source {i}", "test premise"),),
                          scale=ONE if scales is None else scales[i], attained=True) for i, law in enumerate(laws))


def _read(op, laws, **kw):
    return cp.read(op, _values(laws), ask=native(), **kw)


def _scales(g):
    scales = CaptureScales(dict.fromkeys(g.tensors, ONE))
    scales.factors = dict.fromkeys(g.tensors, ONE)
    scales.params = dict.fromkeys(g.params, ONE)
    scales.assumptions = Assumptions()
    return scales


def test_corpus():
    seen = set()
    for name, (make, _, _) in corpus(KINDS).items():
        g = graph(make)
        scales = _scales(g)
        for op in g.ops:
            if op.kind not in KINDS:
                continue
            seen.add(op.kind)
            primitive = of(op)
            with memo.scope():
                for joint in JointLaw:
                    scales.assumptions = Assumptions(capture_joint_law=joint)
                    for laws in product(Law, repeat=len(op.inputs)):
                        args = _values(laws)
                        old = primitive.capture_law(op, laws, scales)
                        ports = primitive.capture_inputs(op, laws, scales)
                        used = primitive.capture_stated(op, laws, scales)
                        got = cp.read(op, args, joint=joint, factor=ONE, ask=native())
                        where = (name, op.kind, op.output.name, laws, old, got.law)
                        if got.law not in (old, U):
                            # A literal input (zero-angle rotation), checked against its kernel below.
                            assert op.kind == "rope" and isinstance(memo.term_for(primitive, op).out, term.Input), where
                            assert got.law == laws[0]
                        assert set(ports) <= got.uses == frozenset(range(len(laws))), where
                        assert set(used) <= set(got.stated), where
                        assert all(x.stated[0] in got.stated for x in args)
                        with patch.object(core, "_LIB", None):
                            baseline = primitive.capture_law(op, laws, scales)
                            top = cp.read(op, args, joint=joint, factor=ONE, ask=native())
                            assert top.law is U and top.uses == got.uses, (where, baseline)
                            assert set(primitive.capture_inputs(op, laws, scales)) <= top.uses
                            assert core.UNAVAILABLE in top.stated and JOINT_CAPTURE_INDEPENDENCE in top.stated
                            assert all(x.stated[0] in top.stated for x in args)
    assert seen == set(KINDS)


def test_literal_rotation_does_not_change_the_dictionary():
    g = Graph()
    d = g.dim("d", base_size=4)
    op = g.rope(g.input("x", d, encoding="dense"), "still", over=d, position_scale=0).producer
    x = torch.arange(24, dtype=torch.float64).view(2, 3, 4)
    assert torch.equal(of(op).defn(op).executes_as([x], None, None), x)
    assert of(op).capture_law(op, [F], {}) is U
    assert _read(op, [F]).law is F


@pytest.mark.parametrize("transport", [False, True])
def test_dominant_and_tied_streams_and_the_actual_write(transport):
    g = Graph()
    d, copies = g.dim("d", width=1), g.dim("copies")
    x = g.input("x", d, encoding="dense")
    entry = g.input("entry", d, encoding="dense")
    depth = Mono.of(depth=1)
    if transport:
        state = g.stream(g.expand(x, (copies, d), "copies", new=(0,)), "s", depth)
        matrix = g.sinkhorn(g.input("logits", (copies, copies), encoding="dense"), copies, copies, "mix")
        op = g.hyper_residual(state, matrix, g.input("gate", copies, encoding="dense"), entry,
                              "write", scale=ONE).producer
        laws = [D, M, D, M]
    else:
        state = g.depth_stack(x, "s", depth)
        op = g.depth_push(state, entry, "write").producer
        laws = [D, M]
    scales = _scales(g)
    for size, shipped in ((ONE, M), (Mono.of(width=-1), D), (Mono.of(width=1), M)):
        scales[entry.name] = size
        assert of(op).capture_law(op, laws, scales) is shipped
        args = _values(laws, [scales[t.name] for t in op.inputs])
        # A width-only strict inequality disappears along the depth axis.
        got = cp.read(op, args, factor=ONE, ask=native())
        assert got.law is U and got.uses == frozenset(range(len(laws)))
        write = cp.read(op, args, factor=ONE, write=True, scale=size, ask=native())
        assert write.law is (U if transport else M)
        if not transport:
            assert write.scale == size and not write.attained
    if transport:
        assert _read(op, [M, M, M, D], write=True, joint=JointLaw.INDEPENDENT).law is U
        result = _read(op, [M, M, M, D], write=True, joint=JointLaw.INDEPENDENT, factor=ONE)
        assert result.law is D and JOINT_CAPTURE_INDEPENDENCE in result.stated
        assert result.uses == frozenset(range(4)) and result.gates
    else:
        partial = g.depth_read(state, "read", partial=x).producer
        assert _read(partial, [D, D], joint=JointLaw.INDEPENDENT).law is U


def test_value_dependent_weights_and_fresh_gates():
    g = Graph()
    d, block = g.dim("d", width=1), g.dim("block", base_size=2)
    x = g.input("x", d, encoding="dense")
    z = g.input("z", d, encoding="dense")
    repeat = g.pool(x, x, block, "dependent", bias=False).producer
    fresh = g.pool(x, z, block, "fresh", bias=False).producer
    assert _read(repeat, [D, D], joint=JointLaw.INDEPENDENT).law is U
    assert _read(fresh, [D, D]).law is U
    got = _read(fresh, [D, D], joint=JointLaw.INDEPENDENT)
    assert got.law is D and cp.PAIR in got.stated and JOINT_CAPTURE_INDEPENDENCE in got.stated
    assert got.uses == {0, 1}


def test_permuted_alias_ledger_at_the_sweep():
    g = Graph()
    d = g.dim("d", width=1)
    x, y = (g.input(s, d, encoding="dense") for s in ("x", "y"))
    x.layout = y.layout = ("batch", 2, d)
    parts = tuple(term.feature(d, str(i)) for i in range(3))
    joined = term.feature(g.dim("joined", width=1))
    inputs = [term.Input((term.B, term.P, lab), i) for lab, i in zip(parts, (2, 0, 1))]
    expr = term.move((term.B, term.P, joined), term.Cat(joined, parts), *inputs)
    op = g.define(term.Defn(expr), [y, x, x], "joint").producer
    assert op.inputs == (x, y, x)
    got = _read(op, [D, D, D])
    assert got.uses == {0, 1, 2}
    with patch.object(of(op), "capture_law", return_value=got.law), \
         patch.object(of(op), "capture_inputs", return_value=tuple(got.uses)), \
         patch.object(of(op), "capture_stated", return_value=got.stated):
        stated = {}
        assert input_laws(g, _scales(g), stated=stated)["joint"] is D
        assert stated["joint"] == got.stated


@pytest.mark.parametrize("eps", [0., 1e-4])
def test_final_projection_and_muon_ledger(eps):
    from tensor_engine import derive_for
    from tensor_engine.calculus import Chain, Orthogonal
    from tensor_engine.torch_ops import sinkhorn

    g = Graph()
    d = g.dim("streams", width=1)
    x = g.input("x", (d, d), encoding="dense")
    y = g.sinkhorn(x, d, d, "balanced", eps=eps)
    g.loss(g.linear(y, g.dim("out"), "read"))
    op = y.producer
    with memo.scope():
        nodes = term.walk(memo.term_for(of(op), op).out)
        calls = []

        def observe(request):
            calls.append(len(request))
            return native()(request)

        got = cp.read(op, (cp.Value(D),), ask=observe)
        assert cp.read(op, (cp.Value(D),), ask=observe) == got
        assert len(nodes) == 126 and calls[0] == calls[1] < 100 * len(nodes)
    assert got.law is M and got.uses == {0}
    assert {BOUNDED_LOGITS, cp.SPREAD} <= set(got.stated)
    with patch.object(of(op), "capture_law", return_value=got.law), \
         patch.object(of(op), "capture_inputs", return_value=tuple(got.uses)), \
         patch.object(of(op), "capture_stated", return_value=got.stated):
        cap = derive_for(g, Chain(Orthogonal(rank="one"), "rank_one")).capture["read"]
        assert cap.population.outcome is Outcome.CONDITIONAL
        assert "mean-energy bound" in cap.population.reason
        assert {BOUNDED_LOGITS, cp.SPREAD} <= set(cap.stated)

    # Uniformly random cyclic permutation, versus uniform logits. At eps=0
    # every column sum is one in both families but the first share is 1/n.
    n = 16
    logits = 100. * torch.stack([torch.eye(n, dtype=torch.float64).roll(i, 0) for i in range(n)])
    uniform = sinkhorn(logits * 0, eps=eps)
    assert torch.allclose(uniform.mean(0).square().sum(), uniform.square().sum() / n)
    if eps == 0:
        matrices = sinkhorn(logits, eps=eps)
        assert torch.allclose(matrices.sum(-2), torch.ones_like(matrices[:, 0]))
        assert (matrices.mean(0).square().sum() / (matrices.square().sum() / n)).item() == pytest.approx(1 / n)


def test_dag_budget_unknown_and_disabled_before_and_after_read():
    def build():
        g = Graph()
        d = g.dim("d", width=1)
        x = g.input("x", d, encoding="dense")
        return g.add(x, x, "diamond").producer

    with patch.object(core, "_LIB", None):
        cold = _read(build(), [D, D])
    assert core.UNAVAILABLE in cold.stated
    with memo.scope():
        op = build()
        t = term.Input(memo.term_for(of(op), op).out.labels, 1)
        for _ in range(600):
            t = term.co("add", t, t)
        assert len(term.walk(t)) == 601
        with patch.object(cp, "term_for", return_value=term.Defn(t)):
            calls = []

            def observe(request):
                calls.append(len(request))
                return native()(request)

            for _ in range(2):
                assert cp.read(op, _values([D, D]), ask=observe).law is D
            assert calls[0] == calls[1] < 100 * len(term.walk(t))
            with patch.object(core, "_LIB", None):
                assert _read(op, [D, D]) == cold
            with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                cold.require()
            rejected = cp.read(op, _values([D, D]), ask=lambda _: "unknown|0,1|")
            assert rejected.law is U and core.UNAVAILABLE not in rejected.stated
            with pytest.raises(core.CoreError):
                cp.read(op, _values([D, D]), ask=lambda q: native()(q + " extra"))


def test_unmodelled_resources_never_turn_into_held_coefficients():
    g = Graph()
    d = g.dim("d", width=1)
    op = g.add(g.input("x", d, encoding="dense"), g.input("z", d, encoding="dense"), "pair").producer
    labels = of(op).defn(op).out.labels
    x, z = (term.Input(labels, i) for i in range(2))

    def result(gate):
        definition = term.Defn(term.co("mul", x, gate))
        with patch.object(cp, "term_for", return_value=definition):
            return _read(op, [D, U], joint=JointLaw.INDEPENDENT)

    assert result(term.Param(())).law is D
    for gate in (term.Param((), differential=z), term.Buf((), moving=True), term.Draw((), lambda *_: 1),
                 term.Red((), "max", labels, z, first=x)):
        rejected = result(gate)
        assert rejected.law is U and rejected.uses == {0, 1}
        assert JOINT_CAPTURE_INDEPENDENCE in rejected.stated
