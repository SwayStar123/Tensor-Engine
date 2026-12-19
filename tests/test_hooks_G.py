"""The unregistered GainSites query, using the same shim and native code as the eventual dispatch."""
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

import pytest

from tensor_engine import Graph, Mono, core, derive
from tensor_engine.assumptions import GradientScale, Stated, TRAINED_GAIN_READING
from tensor_engine.defn import counts, gain_sites as gains, memo, term
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.primitives import of
from tensor_engine.primitives.base import UndeclaredSums
from tests.defn_corpus import corpus, graph
from tests.plants.hooks_G import UNIT, matrix, native, pair

SUMS = {"delta_rule", "depth_read", "grouped", "hyper_residual", "linear", "norm", "pool", "residual", "route",
        "score_bias", "shortconv", "sink_softmax"}
OWN = {"depth_stack", "feature_softmax", "hyper_residual", "keymask", "mix", "position_reduce", "rope", "scan",
       "shortconv", "spatial_transform"}


def test_missing_contracts_refuse_cold_and_warm():
    ask = native()
    with memo.scope():
        with patch.object(core, "_LIB", None):
            op = matrix()
            add = pair()
            with pytest.raises(UndeclaredSums, match=core.UNAVAILABLE.name):
                gains.sites(op, ask)
            assert gains.own(add, (UNIT, UNIT), UNIT, ask) is None
        assert gains.require_own(add, (UNIT, UNIT), UNIT, ask) == gains.Lead(0, 2)
        assert any(s.kernel == "product" for s in gains.sites(op, ask))
        with patch.object(core, "_LIB", None):
            with pytest.raises(UndeclaredSums, match=core.UNAVAILABLE.name):
                gains.sites(op, ask)
            with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
                gains.require_own(add, (UNIT, UNIT), UNIT, ask)
        with pytest.raises(UndeclaredSums, match="unsupported"):
            gains.sites(op, lambda _: "?")
        with pytest.raises(DerivationError, match="unsupported"):
            gains.require_own(add, (UNIT, UNIT), UNIT, lambda _: "?")
        with pytest.raises(core.CoreError):
            gains.sites(op, lambda text: ask(text + " trailing"))


def test_source_response_permutation_multiplicity_and_cancellation():
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    ls = (term.B, term.P, term.feature(d))
    a, b = (term.Input(ls, i) for i in (1, 0))
    op = g.add(x, x, "aliases").producer
    assert gains.require_own(op, (UNIT, UNIT), UNIT, native()) == gains.Lead(0, 2)
    root = term.co("sub", term.co("mul", term.Fac(), a), b)
    with patch.object(of(op), "defn", return_value=term.Defn(root)):
        result = gains.require_own(op, (gains.Lead(0, 3), UNIT), gains.Lead(0, -2), native())
        assert result == gains.Lead(0, -5)
        assert gains.require_own(op, (UNIT, UNIT), UNIT, native()) == gains.Lead(0, 0)
        big = gains.Lead(Fraction(3, 2), 1)
        assert gains.require_own(op, (big, UNIT), UNIT, native()) == gains.Lead(big.power, -1)


def test_dag_budget():
    op = pair()
    x = of(op).defn(op).out.args[0]
    depth = 500
    for _ in range(depth):
        x = term.co("add", x, x)
    with patch.object(of(op), "defn", return_value=term.Defn(x)), memo.scope():
        for _ in range(2):
            assert gains.require_own(op, (UNIT, UNIT), UNIT, native()) == gains.Lead(0, 2**depth)
            assert [s.node for s in gains.sites(op, native())] == [i for i in range(1, depth+1) for _ in range(2)]
    g = Graph()
    a, b = g.dim("r"), g.dim("c")
    op = g.sinkhorn(g.input("x", (a, b), encoding="dense"), a, b, "sink", iters=20).producer
    assert gains.own(op, (UNIT,), UNIT, native()) is None
    sums = [s for s in gains.sites(op, native()) if s.edge is None]
    assert len(sums) == 40 and all(s.kernel == "sum" and len(s.over) == 1 for s in sums)


def test_query_gradient_before_uses():
    from tensor_engine.primitives.depth_read import attnres_graph
    d = derive(attnres_graph())
    op = next(op for op in d.graph.ops if op.kind == "depth_read")
    nodes = term.walk(of(op).defn(op).out)
    sites = gains.sites(op, native())
    inner, = [s for s in sites if s.edge is not None and isinstance(nodes[s.node], term.Ein)
              and isinstance(nodes[s.target], term.Move) and s.over]
    assert tuple(l.sort for l in inner.over) == (term.ENTRIES,)
    assert {s.over[0].sort for s in sites if s.kernel == "scatter" and s.over} == {term.BATCH, term.POSITION}
    for mode in GradientScale:
        current = replace(d, assumptions=replace(d.assumptions, gradient_scale=mode))
        old = {a.what: a for a in of(op).sum_rule(op, current)}
        assert inner.over[0].count == old["query gradient"].length
        assert "weight gradient" in old
        with pytest.raises(UndeclaredSums):
            gains.sum_rule(op, current, native(), lambda *_: None)


def test_partial_sum_gain_requires_local_coherence():
    from tensor_engine.formats import BF16
    from tensor_engine.precision.accumulation import op_errors
    op = matrix()
    width = Mono.of(width=1)
    stated = Stated("fixture", "Uniform active terms, equal within each copy class and orthogonal across classes.")
    for repeats, power in ((ONE, width / 2), (width, width)):
        def witness(operation, d, site):
            assert operation is op
            return gains.Gram(width if site.edge is None else ONE, repeats if site.edge is None else ONE, (stated,))
        sums = gains.sum_rule(op, None, native(), witness)
        with patch.object(of(op), "accumulations", return_value=sums):
            [forward] = [e for e in op_errors(None, op, BF16, "nearest") if e.sum.forward]
        assert forward.sum.gain == power and forward.sum.length == width
        assert stated in forward.stated and TRAINED_GAIN_READING in forward.stated


def test_permuted_alias_mix_requires_a_held_port():
    from tensor_engine.precision.accumulation import op_errors
    from tensor_engine.formats import BF16
    g = Graph()
    n, d = g.dim("n"), g.dim("d")
    x = g.input("x", (n, d), encoding="dense")
    i, j, k = term.feature(n), term.feature(d, "left"), term.feature(d, "right")
    w = term.Input((term.B, term.P, i, j), 1)
    v = term.Input((term.B, term.P, i, k), 0)
    y = term.ein((term.B, term.P, j, k), w, v)
    op = g.define(term.Defn(y), (x, x), "aliased").producer
    assert op.inputs == (x, x)
    formula = gains.copy_response(op, 0, native())
    assert formula.held == 1 and tuple(l.dim for l in formula.over) == (n,)
    assert gains.own(op, (UNIT, UNIT), UNIT, native()) is None
    with patch.object(of(op), "sum_rule", side_effect=lambda op, d: gains.sum_rule(op, d, native(), lambda *_: None)):
        with pytest.raises(UndeclaredSums, match="per-use"):
            op_errors(None, op, BF16, "nearest")


def test_corpus_at_the_count_boundary():
    """Compare master at each use, not a reconstruction of its kind rules.
    The missing D/claim evidence must not turn a box into an exact accumulation.
    """
    seen = set()
    for name, (make, _, _) in corpus(SUMS | OWN).items():
        model = graph(make)
        if not any(op.kind in SUMS | OWN for op in model.ops):
            continue
        d = derive(model)
        for op in model.ops:
            if op.kind not in SUMS | OWN:
                continue
            seen.add(op.kind)
            primitive = of(op)
            if op.kind in OWN:
                old = primitive.own_gains(op)
                new = gains.own(op, (UNIT,) * len(op.inputs), UNIT, native())
                if new is not None:
                    # Zero-angle rotary is literally Input, even though master flags every rotary as inexact.
                    assert op.kind == "rope" and isinstance(primitive.defn(op).out, term.Input)
                    assert old.inexact and new == UNIT
                elif old is not None:
                    assert old.inexact, (name, op.kind)
                with patch.object(core, "_LIB", None):
                    baseline = primitive.own_gains(op)
                    assert baseline == old or baseline.inexact == old.inexact
                    assert gains.own(op, (UNIT,) * len(op.inputs), UNIT, native()) is None
            if op.kind in SUMS:
                old = primitive.sum_rule(op, d)
                try:
                    trace = gains.sites(op, native())
                except UndeclaredSums as error:
                    assert "unsupported" in str(error)
                    assert op.kind not in {"linear", "grouped"}, name
                else:
                    definition = primitive.defn(op)
                    nodes = term.walk(definition.out)
                    inventory = dict(counts.inventory(op, definition, primitive.count_dims(op)))
                    forward = Counter((item.what, item.length) for s in trace if s.edge is None
                                      if (item := inventory.get(nodes[s.node])) is not None)
                    assert not (Counter((a.what, a.length) for a in old if a.forward) - forward), (name, op.kind)
                    for site in trace:
                        if site.edge is None:
                            arg = nodes[site.node]
                            labels = {u for x in arg.operands for l in x.labels for u in l.packed or (l,)}
                            assert set(site.over) == labels - {u for l in arg.labels for u in l.packed or (l,)}
                        else:
                            assert nodes[site.target] is nodes[site.node].operands[site.edge]
                with pytest.raises(UndeclaredSums, match="unsupported|per-use"):
                    gains.sum_rule(op, d, native(), lambda *_: None)
                with patch.object(core, "_LIB", None):
                    try:
                        baseline = primitive.sum_rule(op, d)
                    except DerivationError:
                        pass   # a baseline refusal also has to be retained
                    else:
                        assert all(a.what for a in baseline)
                    with pytest.raises(UndeclaredSums, match=core.UNAVAILABLE.name):
                        gains.sum_rule(op, d, native(), lambda *_: None)
    assert seen == SUMS | OWN


def test_trained_exposure_uses_the_members_not_the_total():
    from tests.plants.hooks_G import selected
    assert selected(gains.Members(True, ((1, 1), (1, 1)))) == 2
    for use in (gains.Members(False, ((1, 1), (1, 1))), gains.Members(True, ((2, 2), (1, 1))),
                gains.Members(True, ((), ()))):
        with pytest.raises(UndeclaredSums, match="trained exposure"):
            selected(use)


def test_bucket_and_window_exposure_probes():
    import torch

    from tensor_engine.primitives.shortconv import short_conv
    from tensor_engine.torch_ops import indexed_bias
    from tests.plants.hooks_G import selected

    def exposure(y, w):
        counts, = torch.autograd.grad(y.sum(), w, retain_graph=True)
        return selected(gains.Members(True, tuple((1,) * int(n) for n in counts.flatten())))

    x = torch.zeros(1, 2, 2)
    b = torch.zeros(2, requires_grad=True)
    assert exposure(indexed_bias(x, b, [[0, 1], [1, 0]]), b) == 2
    with pytest.raises(UndeclaredSums, match="trained exposure"):
        exposure(indexed_bias(x, b, [[0, 1], [0, 0]]), b)
    taps = torch.zeros(1, 2, requires_grad=True)
    y = short_conv(torch.ones(1, 4, 1), taps)
    assert exposure(y[:, 1:], taps) == 3
    with pytest.raises(UndeclaredSums, match="trained exposure"):
        exposure(y, taps)


def test_rotary_correction_and_unfixed_scale():
    import torch
    from types import SimpleNamespace
    g = Graph()
    d = g.dim("d", base_size=4)
    x = g.input("x", d, encoding="dense")
    data = torch.arange(8, dtype=torch.float64).reshape(1, 2, 4)
    for scale in (0, 1):
        op = g.rope(x, f"rotated_{scale}", d, position_scale=scale).producer
        result = of(op).defn(op).executes_as([data], None, SimpleNamespace())
        assert of(op).own_gains(op).inexact
        assert torch.equal(result, data) == (scale == 0)
        assert gains.own(op, (UNIT,), UNIT, native()) == (UNIT if scale == 0 else None)
    fixed = g.scale(x, ONE, "fixed", base_factor=-2.).producer
    assert gains.require_own(fixed, (UNIT,), gains.Lead(0, -2), native()).coefficient == -2
    moving = g.scale(x, ONE, "moving").producer
    moving.attrs.update(buffer="channel", buffer_axis=2, physical_rank=3)
    dropped = g.dropout(x, per="example", name="path").producer
    for op in (moving, dropped):
        assert gains.own(op, (UNIT,), UNIT, native()) is None


def test_step_accounting_does_not_merge_channel_reductions_or_infer_memory():
    from tests.plants.hooks_G import recurrence
    from tensor_engine.model_zoo.models import deep_transformer

    op = recurrence()
    definition = of(op).defn(op)
    nodes = term.walk(definition.out)
    plan = gains.loop(op, native())
    assert nodes[plan.state] is definition.out.state
    assert nodes[plan.step] is definition.out.next and nodes[plan.output] is definition.out.out
    assert [nodes[s.node].name for s in plan.body if s.edge is None] == ["erasure", "read"]
    assert plan.memory == definition.out.memory and plan.effective == definition.coherence
    assert nodes[plan.carry].fn == "sub"
    fold = next(op for op in deep_transformer().ops if op.kind == "residual")
    body = gains.loop(fold, native())
    assert body.state == body.carry and body.depth == of(fold).defn(fold).out.count
    with patch.object(core, "_LIB", None):
        assert gains.loop(fold, native()) is None


@pytest.mark.parametrize("mode", list(GradientScale))
def test_later_changed_leaf_keeps_trained_reading(mode):
    from dataclasses import dataclass
    from tests.plants.hooks_G import mixed

    @dataclass(frozen=True)
    class Reading:
        gradient_scale: GradientScale
        changes: tuple[Mono | None, ...]

    op = mixed()
    assumption = Stated("conditional Gram", "Active summands at this use have equal RMS and are orthogonal.")
    observation = Reading(mode, (None, ONE))

    def observe(use, d, site):
        assert use is op and d is observation
        return gains.Gram(sum((l.dim.size for l in site.over if l.dim), ONE), ONE, (assumption,))

    sums = gains.sum_rule(op, observation, native(), observe)
    assert any(s.forward for s in sums) and any(not s.forward for s in sums)
    assert all(s.assumes == (assumption, TRAINED_GAIN_READING) for s in sums)
