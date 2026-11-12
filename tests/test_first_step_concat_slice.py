"""First steps through a feature concat and a feature slice (`Concat.first_step`, `Reshape.first_step`), against the
shipped execution (`validate.measure_first_step`, float64, hashed seeds).

A slice's backward pads the gradient with zeros: its mean square is diluted by the kept fraction (claim
`reshape_backward_scatter`) and the zero rows are the same at every use (`Stat.profile`), which a sign step reads (a
linear whose output keeps a quarter has 3/4 zero gradient rows: its Adam gain is half of a flat signal's of the same
mean square). Error budget: the module's MLP budgets (`tests/step_constants_cases.py`), 15% for Adam and 30% for SGD,
plus the sampling margin of the seeds (`sampling_sds`).
"""
import dataclasses
import functools
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph
from tensor_engine import step_constants as sc_module
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.concat import Concat
from tensor_engine.step_constants import PROFILE_CARRIED, Stat, scaled
from tensor_engine.use_kernels import Uses
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict

SEED_BLOCK = 4          # `hashed_seeds` block (0-3: the attention, selection and signal tests')
SEEDS = 30
BASE = {"in": 32, "in2": 32, "hidden": 64, "quarter": 16, "rest": 48, "narrow": 16, "joined": 80, "classes": 10}
TOLERANCE = {"adam": 0.15, "sgd": 0.30}
SHAPES = [(1, 1), (4, 4)]           # one use; 16 correlated uses


def _graph(kind):
    """``sliced``: W_in's output keeps its first quarter; ``joined``: two linears concatenated (16 + 64 features) before a
    tanh; ``split``: W_in's output cut in a quarter and the rest, concatenated swapped, the quarter also read by W_side."""
    g = Graph()
    hidden, classes = g.dim("hidden", width=1), g.dim("classes")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in")
    quarter = {0: (Fraction(0), Fraction(1, 4))}
    if kind == "sliced":
        g.loss(g.linear(g.slice(h, (g.dim("quarter", width=1),), "kept", select=quarter), classes, "W_out"))
        return g
    if kind == "joined":
        a = g.linear(g.input("x2", g.dim("in2"), encoding="dense"), g.dim("narrow", width=1), "W_a")
        g.loss(g.linear(g.act(g.concat([a, h], (g.dim("joined", width=1),), "joined"), "tanh", name="act"), classes,
                        "W_out"))
        return g
    a = g.slice(h, (g.dim("quarter", width=1),), "a", select=quarter)
    b = g.slice(h, (g.dim("rest", width=1),), "b", select={0: (Fraction(1, 4), Fraction(1))})
    joined = g.act(g.concat([b, a], (g.dim("joined", width=1),), "joined"), "tanh", name="act")
    g.loss(g.add(g.linear(joined, classes, "W_out"), g.linear(a, classes, "W_side"), "logits"))
    return g


def _base(kind):
    return {**BASE, "joined": 64} if kind == "split" else BASE


@functools.cache
def _measured(kind, optimizer, batch, seq):
    graph = _graph(kind)
    return [measure_first_step(graph, optimizer, _base(kind), {"width": 1.0}, batch=batch, seq=seq, seed=s)
            for s in hashed_seeds(SEEDS, SEED_BLOCK)]


def _check(kind, optimizer, batch, seq):
    sc = predict(_graph(kind), optimizer, _base(kind), {"width": 1.0}, batch, seq)
    assert_gains_within(sc, _measured(kind, optimizer, batch, seq), lambda key: True,
                        lambda key: TOLERANCE[optimizer.name])
    return sc


@pytest.mark.parametrize("batch,seq", SHAPES)
@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
@pytest.mark.parametrize("kind", ["sliced", "joined", "split"])
def test_gains_through_a_feature_slice_and_concat_match_the_executed_step(kind, optimizer, batch, seq):
    sc = _check(kind, optimizer, batch, seq)
    law = sc.params[("W_in", 0)].law
    if kind == "sliced":            # 48 of 64 rows identically zero, the rest at 4x the diluted mean square
        np.testing.assert_array_equal(law.delta.profile, np.repeat([4.0, 0.0], [16, 48]))
    if kind == "split":             # the quarter's rows also carry W_side's signal: the slices' pads add per row
        assert law.delta.profile[:16].min() > 1.0 > law.delta.profile[16:].max()
    assert PROFILE_CARRIED not in sc.stated


def _flattened(stat, ms):
    """Mutant: the slice's dilution kept, its zero rows forgotten (the profile dropped)."""
    return dataclasses.replace(scaled(stat, math.sqrt(float(np.mean(ms)))), profile=None)


def _undiluted(stat, ms):
    """Mutant: the gradient passed back whole, as through a bijection."""
    return stat


def _split_by_size(original):
    """Mutant: each concat part takes its size's share of the gradient's energy instead of its coordinates' own."""
    def first_step(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)
        sizes = [sc.ctx.numel(t.dims) for t in op.inputs]
        return dataclasses.replace(rule, backward=lambda g: tuple(
            scaled(gi, math.sqrt(n / sum(sizes))) for gi, n in zip(rule.backward(g), sizes)))
    return first_step


@pytest.mark.parametrize("kind,optimizer,target,mutant", [
    ("sliced", ADAM, "with_profile", _flattened),
    ("sliced", SGD, "with_profile", _undiluted),
    ("joined", ADAM, "concat", _split_by_size),
], ids=["zero-rows-forgotten", "undiluted", "concat-by-size"])
def test_backward_mutants_fail_the_executed_comparison(monkeypatch, kind, optimizer, target, mutant):
    if target == "concat":
        monkeypatch.setattr(Concat, "first_step", mutant(Concat.first_step))
    else:
        monkeypatch.setattr(sc_module, target, mutant)
    with pytest.raises(AssertionError, match="'off'"):
        _check(kind, optimizer, 4, 4)


def _context(sizes):
    """The sizes a first-step rule reads (`torch_ops.Context`'s size and numel) at fixed ``sizes`` by dim name."""
    return SimpleNamespace(size=lambda d: sizes[d.name], numel=lambda dims: math.prod(sizes[d.name] for d in dims))


def test_a_feature_slice_pads_its_gradient_and_keeps_a_position_selection():
    """A feature slice composed with a position selection (`run` applies both): the forward is the position selection's,
    the backward pads the features with zeros (mean square times the kept fraction, its profile 1 / fraction on the kept
    coordinates) and scatters the positions."""
    graph = Graph()
    width = graph.dim("width")
    x = graph.input("x", width, encoding="dense")
    op = graph.slice(x, (graph.dim("half"),), "half", select={0: (Fraction(1, 2), Fraction(1))},
                     position_index=(1, [0, 2])).producer
    step = SimpleNamespace(ctx=_context({"width": 4, "half": 2}), uses_of=lambda stat: stat.uses)
    source = Stat(2.0, uses=Uses(np.eye(3), 0.0), positions=3)
    rule = PRIMITIVES["reshape"].first_step(op, [source], None, step)
    assert (rule.positions, rule.rms) == (2, 2.0)
    g = rule.backward(Stat(1.0, uses=Uses(np.eye(2), 0.0), positions=2))[0]
    np.testing.assert_array_equal(g.profile, [0.0, 0.0, 2.0, 2.0])
    np.testing.assert_allclose(g.uses.within, np.diag([1.5, 0.0, 1.5]))
    assert g.rms ** 2 == pytest.approx(0.5 * 2 / 3)


def test_an_unbind_of_a_feature_axis_pads_the_other_entries():
    """A ``physical_index`` on a feature axis of the canonical layout keeps one of its entries per other coordinate."""
    graph = Graph()
    three, width = graph.dim("three"), graph.dim("width")
    x = graph.input("x", (three, width), encoding="dense")
    op = graph.reshape(x, (width,), "second")
    op.producer.attrs["physical_index"] = (2, 1)
    step = SimpleNamespace(ctx=_context({"three": 3, "width": 2}))
    g = PRIMITIVES["reshape"].first_step(op.producer, [Stat(1.0)], None, step).backward(Stat(1.0))[0]
    np.testing.assert_array_equal(g.profile, [0.0, 0.0, 3.0, 3.0, 0.0, 0.0])
    assert g.rms ** 2 == pytest.approx(1 / 3)
    op.producer.attrs["physical_index"] = (1, 0)
    with pytest.raises(UnsupportedFirstStepError, match="executed axis 1, which is not one of its features"):
        PRIMITIVES["reshape"].first_step(op.producer, [Stat(1.0)], None, step)


def test_feature_concat_mixes_its_parts_by_size_and_hands_each_its_coordinates():
    """Parts of one mean square: the output's use correlations are the size-weighted mean (claim `concat_forward` per
    coordinate), and a profiled gradient splits into the parts' coordinates, each renormalised."""
    graph = Graph()
    a, b = graph.dim("a"), graph.dim("b")
    op = graph.concat([graph.input("xa", a, encoding="dense"), graph.input("xb", b, encoding="dense")],
                      (graph.dim("ab"),), "ab").producer
    stated = {}
    step = SimpleNamespace(ctx=_context({"a": 1, "b": 3, "ab": 4}), uses_of=lambda stat: stat.uses,
                           state=lambda s: stated.setdefault(s))
    parts = [Stat(1.0, uses=Uses(np.array([[1.0, c], [c, 1.0]]), 0.0), positions=2) for c in (0.8, 0.0)]
    rule = Concat().first_step(op, parts, None, step)
    assert rule.uses.within[0, 1] == pytest.approx(0.2)
    assert {s.name for s in stated} == {"concat parts as one law"}
    g = Stat(2.0, uses=Uses(np.eye(2), 0.0), positions=2, profile=np.array([2.0, 0.0, 1.0, 1.0]))
    ga, gb = rule.backward(g)
    assert (ga.rms, ga.profile) == (pytest.approx(2.0 * math.sqrt(2.0)), None)
    assert gb.rms == pytest.approx(2.0 * math.sqrt(2 / 3))
    np.testing.assert_allclose(gb.profile, [0.0, 1.5, 1.5])


def test_a_concat_of_parts_of_different_scale_or_several_signal_positions_is_refused():
    """Feature parts of different mean squares differ per feature at every use (no consumer reads a law per column); a
    positions concat of several signal parts needs their cross-part use correlation, which no `Stat` carries."""
    assert PRIMITIVES["concat"].first_step_excluded is None
    graph = Graph()
    a, b = graph.dim("a"), graph.dim("b")
    op = graph.concat([graph.input("xa", a, encoding="dense"), graph.input("xb", b, encoding="dense")],
                      (graph.dim("ab"),), "ab").producer
    with pytest.raises(UnsupportedFirstStepError, match="feature parts of mean squares"):
        Concat().first_step(op, [Stat(1.0), Stat(2.0)], None, None)
    width = graph.dim("width")
    x = graph.input("x", width, encoding="dense")
    positions = graph.concat([x, x], (width,), "both", along="positions").producer
    with pytest.raises(UnsupportedFirstStepError, match="several parts carrying signal: their uses' cross-part"):
        Concat().first_step(positions, [Stat(1.0, positions=2)] * 2, None, SimpleNamespace())


def test_a_profile_through_a_feature_permutation_or_a_mismatched_rule_is_refused():
    """An axis order moves coordinates the profile does not follow; a rule that carries a profile onto an input of other
    dims (a broadcast, a sum) is caught by the sweep."""
    graph = Graph()
    a, b = graph.dim("a"), graph.dim("b")
    x = graph.input("x", (a, b), encoding="dense")
    op = graph.reshape(x, (b, a), "moved", order=(0, 1, 3, 2)).producer
    rule = PRIMITIVES["reshape"].first_step(op, [Stat(1.0)], None, SimpleNamespace())
    with pytest.raises(UnsupportedFirstStepError, match="coordinate profile through"):
        rule.backward(Stat(1.0, profile=np.array([2.0, 0.0, 1.0, 1.0])))
    y = graph.input("y", a, encoding="dense")
    expanded = graph.expand(y, (a, b), "expanded", new=(1,)).producer
    g = Stat(1.0, profile=np.array([2.0, 0.0, 1.0, 1.0]))
    with pytest.raises(UnsupportedFirstStepError, match="not over its features"):
        sc_module._profiled(expanded, y, g, dataclasses.replace(g, rms=2.0),
                            SimpleNamespace(ctx=_context({"a": 2, "b": 2})))
