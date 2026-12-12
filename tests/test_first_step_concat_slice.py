"""First steps through a feature concat and a feature slice (`Concat.first_step`, `Reshape.first_step`), against the
shipped execution (`validate.measure_first_step`, float64, hashed seeds).

A slice's backward pads the gradient with zeros: its mean square is diluted by the kept fraction (claim
`reshape_backward_scatter`) and the zero rows are the same at every use (`Stat.profile`), which a sign step reads (a
linear whose output keeps a quarter has 3/4 zero gradient rows: its Adam gain is half of a flat signal's of the same
mean square, its step a quarter of the entries). Error budget, for the gain and the step's Frobenius norm alike: the
module's MLP budgets (`tests/step_constants_cases.py`), 15% for Adam and 30% for SGD, plus the sampling margin of the
seeds (`sampling_sds`).
"""
from tensor_engine.objectives import CROSS_ENTROPY
import dataclasses
import functools
import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine import step_constants as sc_module
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.concat import Concat
from tensor_engine.primitives.norm import NORM_PROFILE_FLOOR
from tensor_engine.step_constants import Stat, scaled
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.use_kernels import Uses
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

SEED_BLOCK = 4          # `hashed_seeds` block (0-3: the attention, selection and signal tests')
SEEDS = 50
BASE = {"in": 32, "in2": 32, "hidden": 64, "quarter": 16, "rest": 48, "narrow": 16, "joined": 80, "classes": 10,
        "heads": 8, "head_dim": 8, "half": 4, "mid": 8, "merged": 32}
TOLERANCE = {"adam": 0.15, "sgd": 0.30}
SHAPES = [(1, 1), (4, 4)]           # one use; 16 correlated uses
QUARTER = {0: (Fraction(0), Fraction(1, 4))}
KINDS = ["sliced", "joined", "split", "rms", "layer", "rope_heads", "heads"]


def _graph(kind):
    """``sliced``: W_in's output keeps its first quarter; ``joined``: two linears concatenated (16 + 64 features) before a
    tanh; ``split``: W_in's output cut in a quarter and the rest, concatenated swapped, the quarter also read by W_side;
    ``rms`` / ``layer``: a normalisation (no gain) between W_in (of a normalised input) and the quarter; ``rope_heads``:
    rope over the head dim, then half the heads (each rotated pair one scale); ``heads``: a linear over the head dim
    shared by the heads (W_mid, frozen), then half the heads. Refused (their own tests): ``rope_dim``, rope then half the head dim (pairs
    straddle); ``heads_trained``, ``heads`` with W_mid stepped (its summed uses of unequal scale)."""
    g = Graph()
    hidden, classes = g.dim("hidden", width=1), g.dim("classes")
    x = g.input("x", g.dim("in"), encoding="dense")
    if kind.startswith("heads"):
        heads, head_dim, mid = g.dim("heads", width=1), g.dim("head_dim"), g.dim("mid")
        h = g.linear(g.linear(x, (heads, head_dim), "W_in"), mid, "W_mid", over=(head_dim,))
        if kind == "heads":
            g.freeze("W_mid")
        kept = g.slice(h, (g.dim("half", width=1), mid), "kept", select={0: (Fraction(0), Fraction(1, 2))})
        g.loss(g.linear(g.reshape(kept, (g.dim("merged", width=1),), "merged"), classes, "W_out"), CROSS_ENTROPY)
        return g
    if kind.startswith("rope"):
        heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
        h = g.rope(g.linear(x, (heads, head_dim), "W_in"), "roped", over=head_dim)
        half = g.dim("half", width=int(kind == "rope_heads"))
        dims, select = ((half, head_dim), {0: (Fraction(0), Fraction(1, 2))}) if kind == "rope_heads" else \
            ((heads, half), {1: (Fraction(0), Fraction(1, 2))})
        g.loss(g.linear(g.slice(h, dims, "kept", select=select), classes, "W_out"), CROSS_ENTROPY)
        return g
    if kind in ("rms", "layer"):        # a fixed input statistic: W_in's rows carry no per-use energy (`Stat.gated`)
        x = g.norm(x, "in_normed", gain=False)
    h = g.linear(x, hidden, "W_in")
    if kind in ("rms", "layer"):
        h = g.norm(h, "normed", kind=kind, gain=False)
    if kind in ("sliced", "rms", "layer"):
        g.loss(g.linear(g.slice(h, (g.dim("quarter", width=1),), "kept", select=QUARTER), classes, "W_out"),
               CROSS_ENTROPY)
        return g
    if kind == "joined":
        a = g.linear(g.input("x2", g.dim("in2"), encoding="dense"), g.dim("narrow", width=1), "W_a")
        g.loss(g.linear(g.act(g.concat([a, h], (g.dim("joined", width=1),), "joined"), "tanh", name="act"), classes,
                        "W_out"), CROSS_ENTROPY)
        return g
    a = g.slice(h, (g.dim("quarter", width=1),), "a", select=QUARTER)
    b = g.slice(h, (g.dim("rest", width=1),), "b", select={0: (Fraction(1, 4), Fraction(1))})
    joined = g.act(g.concat([b, a], (g.dim("joined", width=1),), "joined"), "tanh", name="act")
    g.loss(g.add(g.linear(joined, classes, "W_out"), g.linear(a, classes, "W_side"), "logits"), CROSS_ENTROPY)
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
    _compare(sc, _measured(kind, optimizer, batch, seq), optimizer)
    return sc


def _compare(sc, ms, optimizer):
    """Every parameter's gain and step size (predicted over measured) within the budget plus the sampling margin."""
    k = sampling_sds(len(ms), 2 * len(sc.params))
    failures = []
    for key, p in sc.params.items():
        for name, predicted in (("gain", p.gain), ("step_fro", p.step_fro)):
            values = np.array([getattr(m, name)[key] for m in ms])
            ratio, se = predicted / values.mean(), values.std() / math.sqrt(len(values)) / values.mean()
            if k * se > TOLERANCE[optimizer.name]:
                failures.append((key, name, "underpowered", se))
            elif abs(ratio - 1) > TOLERANCE[optimizer.name] + k * se:
                failures.append((key, name, "off", ratio, se))
    assert not failures, failures


@pytest.mark.parametrize("batch,seq", SHAPES)
@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
@pytest.mark.parametrize("kind", KINDS)
def test_first_steps_through_feature_slices_and_concats_match_the_executed_step(kind, optimizer, batch, seq):
    sc = _check(kind, optimizer, batch, seq)
    profile = sc.params[("W_in", 0)].law.delta.profile
    if kind == "sliced":            # 48 of 64 rows identically zero, the rest at 4x the diluted mean square
        np.testing.assert_array_equal(profile, np.repeat([4.0, 0.0], [16, 48]))
    if kind == "split":             # the slices' pads add per row: the quarter's gradient, then the rest's
        rows = np.repeat([sc.backward["a"][0], sc.backward["b"][0]], [16, 48])
        np.testing.assert_allclose(profile, rows / rows.mean(), rtol=1e-12)
    if kind == "heads":             # W_mid's map keeps each head's mean: the kept heads' rows at twice the mean
        np.testing.assert_allclose(profile, np.repeat([2.0, 0.0], [32, 32]))
    if kind in ("rms", "layer"):    # the projection's floor fills the padded rows
        assert profile[16:].min() > 0.0
        assert NORM_PROFILE_FLOOR in sc.stated


def test_rope_pairs_straddling_a_slice_are_refused():
    """Rope then half the head dim: each rotated pair (i, i + d/2) has a kept and a zero coordinate, mixed by angles that
    vary with the position (no fixed profile)."""
    with pytest.raises(UnsupportedFirstStepError, match="rotated pairs of different gradient scales"):
        predict(_graph("rope_dim"), ADAM, BASE, {"width": 1.0}, 2, 4)


def test_a_trained_weight_shared_by_heads_of_unequal_scale_is_refused():
    """W_mid's gradient sums the heads' uses, half of them zero: uses of unequal scale, whose law is not derived."""
    with pytest.raises(UnsupportedFirstStepError, match="differs between the uncontracted coordinates"):
        predict(_graph("heads_trained"), ADAM, BASE, {"width": 1.0}, 2, 4)


def test_a_fused_projection_chunked_after_its_bias_matches_the_executed_step():
    """GPT-2's fused c_attn: nn.Linear with a bias, chunked in two, one chunk read out (the bias carries the profile)."""
    import torch
    from torch import nn

    from tensor_engine.frontend import trace
    from tensor_engine.step_constants import step_constants

    class Fused(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.c_attn = nn.Linear(16, 2 * width)
            self.head = nn.Linear(width, 10)

        def forward(self, x):
            return self.head(self.c_attn(x).chunk(2, dim=-1)[0])

    traced = trace(Fused, lambda model: (torch.randn(2, 4, 16),), (16, 32), {"x": "BTF"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(base, traced.ratios({"width": 16}), {}))
    sc = step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    rows = {key[0]: p.law.delta.profile for key, p in sc.params.items()}
    np.testing.assert_array_equal(rows["c_attn.weight"], np.repeat([2.0, 0.0], [16, 16]))
    np.testing.assert_array_equal(rows["c_attn.bias"], np.repeat([2.0, 0.0], [16, 16]))
    _compare(sc, [measure_first_step(traced.graph, ADAM, base, traced.ratios({"width": 16}), batch=2, seq=4, seed=s,
                                     derivation=derivation) for s in hashed_seeds(SEEDS, SEED_BLOCK)], ADAM)


def _flattened(stat, ms):
    """Mutant: the slice's dilution kept, its zero rows forgotten (the profile dropped)."""
    return dataclasses.replace(scaled(stat, math.sqrt(float(np.mean(ms)))), profile=None)


def _undiluted(stat, ms):
    """Mutant: the gradient passed back whole, as through a bijection."""
    return stat


def _every_row_active(stat):
    """Mutant: the zero rows counted as stepping."""
    return 1.0


def _split_by_size(original):
    """Mutant: each concat part takes its size's share of the gradient's energy instead of its coordinates' own."""
    def first_step(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)
        sizes = [sc.ctx.numel(t.dims) for t in op.inputs]
        return dataclasses.replace(rule, backward=lambda g: tuple(
            scaled(gi, math.sqrt(n / sum(sizes))) for gi, n in zip(rule.backward(g), sizes)))
    return first_step


def _linear_flattens(original):
    """Mutant: a linear's backward drops the profile (each head's mean), as a full random map would."""
    def first_step(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)
        return dataclasses.replace(rule, backward=lambda g: tuple(
            dataclasses.replace(gi, profile=None) for gi in rule.backward(g)))
    return first_step


def _no_floor(original):
    """Mutant: the normalisation's projection keeps the zero rows zero."""
    def floor(self, op, g, kind, r, n):
        return g.profile * float(np.mean(original(self, op, g, kind, r, n)))
    return floor


@pytest.mark.parametrize("kind,optimizer,target,mutant", [
    ("sliced", ADAM, "with_profile", _flattened),
    ("sliced", SGD, "with_profile", _undiluted),
    ("sliced", ADAM, "profile_active", _every_row_active),
    ("joined", ADAM, "concat", _split_by_size),
    ("rms", ADAM, "norm", _no_floor),
    ("heads", ADAM, "linear", _linear_flattens),
], ids=["zero-rows-forgotten", "undiluted", "zero-rows-step", "concat-by-size", "norm-without-floor",
        "per-head-map-flattened"])
def test_backward_mutants_fail_the_executed_comparison(monkeypatch, kind, optimizer, target, mutant):
    if target == "concat":
        monkeypatch.setattr(Concat, "first_step", mutant(Concat.first_step))
    elif target == "linear":
        linear = type(PRIMITIVES["linear"])
        monkeypatch.setattr(linear, "first_step", mutant(linear.first_step))
    elif target == "norm":
        norm = type(PRIMITIVES["norm"])
        monkeypatch.setattr(norm, "_profile_floor", mutant(norm._profile_floor))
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


def test_position_concat_keeps_the_live_moments_and_zeros_through_a_map():
    from tensor_engine.constants import MOMENT_TOLERANCE

    graph = Graph()
    width = graph.dim("w", width=1)
    a = graph.input("a", width, encoding="dense")
    padded = graph.concat([a, a], (width,), "padded", along="positions")
    relu = graph.act(padded, "relu")
    ctx = SimpleNamespace(notes={})
    step = sc_module.StepContext(ctx, 1, 1, frozenset())

    def apply(t, *xs):
        return sc_module._rule(t.producer, xs, 1., step, ctx, None, 0)[1]

    z = Stat(1., positions=1, row=sc_module.GAUSSIAN_ROWS)
    empty = Stat(0., positions=1)
    mixed = apply(padded, z, empty)
    assert not Stat(mixed.rms, uses=mixed.uses).gaussian_entry
    assert not mixed.gaussian_entry and mixed.activation is None
    assert (mixed.rms, mixed.abs, mixed.kurt) == pytest.approx((1 / math.sqrt(2), z.abs / 2, 6.))
    out = apply(relu, mixed)
    np.testing.assert_array_equal(np.diag(out.uses.within), [2., 0.])
    assert out.activation is None
    assert (out.abs, out.norm(2)) == pytest.approx((z.abs / 4, z.abs / 2))
    # E|tanh(Z)| by half-line integration; padding adds no energy.
    tanh = apply(graph.act(padded, "tanh"), mixed)
    assert tanh.norm(2) == pytest.approx(0.5559793157820996, rel=MOMENT_TOLERANCE)
    transformed = apply(graph.act(a, "gelu"), z)
    joined = apply(padded, transformed, empty)
    assert (joined.abs, joined.kurt) == pytest.approx((transformed.abs / 2, 2 * transformed.kurt))
    assert joined.norm(2) == pytest.approx(transformed.abs)


@pytest.mark.parametrize("case", ["select", "prefix", "atoms"])
def test_entry_law_through_position_reads_and_repeated_relu(case):
    graph = Graph()
    w = graph.dim("w", width=1)
    a = graph.input("a", w, encoding="dense")
    padded = graph.concat([a, a], (w,), "padded", along="positions")
    relu = graph.act(padded, "relu")
    ctx = SimpleNamespace(notes={}, size=lambda d: 2 if d.name == "kernel" else 1, numel=lambda dims: 1,
                          init_scale=lambda op: 1.,
                          multiplier=lambda op: 1., init_op=None, base_std={}, unit=True)
    step = sc_module.StepContext(ctx, 1, 2, frozenset())

    def apply(t, *xs):
        return sc_module._rule(t.producer, xs, 1., step, ctx, None, 0)[1]

    z = Stat(1., positions=1, row=sc_module.GAUSSIAN_ROWS)
    zero = Stat(0., positions=1)
    positive = apply(relu, apply(padded, z, zero))
    if case == "select":
        selected = graph.slice(relu, (w,), "selected", position_index=(1, [0]))
        live = apply(selected, positive)
        assert live.activation.fn == "relu"
        assert (live.abs, live.kurt, live.norm(2)) == pytest.approx(
            (1 / math.sqrt(2 * math.pi), 6., (2 * z.abs + math.sqrt(math.pi / 2)) / 4))
    elif case == "prefix":
        op = graph.shortconv(relu, graph.dim("kernel"), "taps").producer
        for x, second in [(positive, 0.5), (apply(relu, apply(padded, zero, z)), 0.)]:
            law = PRIMITIVES["shortconv"].first_step(op, [x], None, step).gradient(Stat(1.))
            assert [col.energy for col in law.columns] == pytest.approx([0.5, second])
            assert law.grad_l1() == pytest.approx((1 + 2 * second) / math.pi)
    else:
        folded = apply(relu, apply(graph.act(a, "abs"), z))
        assert folded.atom is None
        assert folded.abs == pytest.approx(z.abs)
        x = z
        for _ in range(3):
            x = apply(relu, x)
            assert x.atom.zero and x.atom.mass == 0.5
            assert (x.rms, x.abs, x.kurt, x.along.mean) == pytest.approx(
                (math.sqrt(0.5), z.abs / 2, 6., 1 / math.sqrt(math.pi)))


def test_a_concat_of_parts_of_different_scale_or_several_signal_positions_is_refused():
    """Feature parts of different mean squares differ per feature at every use (no consumer reads a law per column); a
    positions concat of several signal parts needs their cross-part use correlation, which no `Stat` carries."""
    assert PRIMITIVES["concat"].first_step_excluded is None
    graph = Graph()
    a, b = graph.dim("a"), graph.dim("b")
    op = graph.concat([graph.input("xa", a, encoding="dense"), graph.input("xb", b, encoding="dense")],
                      (graph.dim("ab"),), "ab").producer
    with pytest.raises(UnsupportedFirstStepError, match="feature parts of mean squares .* not equal to rel_tol 1e-9"):
        Concat().first_step(op, [Stat(1.0), Stat(2.0)], None, None)
    width = graph.dim("width")
    x = graph.input("x", width, encoding="dense")
    positions = graph.concat([x, x], (width,), "both", along="positions").producer
    with pytest.raises(UnsupportedFirstStepError, match="several parts carrying signal: their uses' cross-part"):
        Concat().first_step(positions, [Stat(1.0, positions=2)] * 2, None, SimpleNamespace())


def test_a_profiled_gradient_needs_its_primitives_declared_map():
    """A primitive that declares no map of a profile refuses it (an expand: its copies' sum, not composed), a carrying
    one refuses an input of other features, and a regroup through an axis order refuses it."""
    graph = Graph()
    a, b = graph.dim("a"), graph.dim("b")
    y = graph.input("y", a, encoding="dense")
    g = Stat(1.0, profile=np.array([2.0, 0.0, 1.0, 1.0]))
    step = SimpleNamespace(ctx=_context({"a": 2, "b": 2}))
    expanded = graph.expand(y, (a, b), "expanded", new=(1,)).producer
    identity = SimpleNamespace(backward=lambda g: (g,))
    with pytest.raises(UnsupportedFirstStepError, match="declares no map of a gradient's per-coordinate scale"):
        sc_module._profiled(expanded, g, identity, step)
    z = graph.input("z", (a, b), encoding="dense")
    added = SimpleNamespace(kind="add", attrs={}, inputs=(z, y), output=z)      # a broadcast add (`Graph.add` refuses)
    with pytest.raises(UnsupportedFirstStepError, match="y has other features than its output"):
        sc_module._profiled(added, g, SimpleNamespace(backward=lambda g: (g, g)), step)
    x = graph.input("x", (a, b), encoding="dense")
    moved = graph.reshape(x, (b, a), "moved", order=(0, 1, 3, 2)).producer
    rule = PRIMITIVES["reshape"].first_step(moved, [Stat(1.0)], None, step)
    with pytest.raises(UnsupportedFirstStepError, match="coordinate profile through"):
        rule.backward(g)


@pytest.mark.parametrize("index", [[0, 2, 1], [0, 2, 0], [-1, 1, 2]], ids=["distinct", "repeated", "may coincide"])
def test_a_repeated_position_selection_states_that_its_scatter_accumulates(index):
    """`RESHAPE_BACKWARD_SCATTER` is the identity of an injective selection; a table naming a position twice
    accumulates the copies' gradients there (as executed, checked on `GraphModel`), which the derivation states
    (`REPEATED_SELECTION`), read off the table, rather than crediting the injective identity."""
    import torch

    from tensor_engine.assumptions import REPEATED_SELECTION
    graph = Graph()
    width, out = graph.dim("width", width=1), graph.dim("out")
    h = graph.linear(graph.input("x", graph.dim("feats"), encoding="dense"), width, "W_in")
    picked = graph.slice(h, (width,), "picked", position_index=(1, index))
    graph.loss(graph.linear(picked, out, "W_out"))
    d = derive_for(graph, SGD)
    distinct = len({i % 3 for i in index}) == len(index)
    assert (REPEATED_SELECTION in d.stated) == (not distinct)
    rules = parameterize(d, SGD)
    assert (REPEATED_SELECTION in rules["W_in"].assumes) == (not distinct)     # its gradient passes the scatter
    model = GraphModel(graph, d, rules, Shape({"feats": 2, "width": 4, "out": 3}, {"width": 1.0}, {}))
    x = torch.randn(2, 3, 4, requires_grad=True)
    gate = torch.randn(2, 3, 4)
    (PRIMITIVES["reshape"].run(picked.producer, [x], None, model.ctx) * gate).sum().backward()
    expected = torch.zeros_like(x).index_add_(1, torch.tensor(index) % 3, gate)
    torch.testing.assert_close(x.grad, expected)
    picked.producer.attrs["position_index"] = (1, [0, 2, 1])
    assert set(d.stated) - {REPEATED_SELECTION} == set(derive_for(graph, SGD).stated)    # nothing else moves


def test_an_executed_output_scale_scales_a_rules_own_rms():
    """`StepRule.rms` (a feature concatenation's size-weighted output RMS) times an executed output scale of 2."""
    g = Graph()
    feats, heads, size, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    x = g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False)
    a = g.reshape(g.norm(g.linear(x, (heads, size), "W_a"), "head_norm", over=(size,), gain=False), (d,), "merge")
    g.loss(g.linear(g.concat([a, g.linear(x, d, "W_b")], (g.dim("both", width=1),), "joined"), out, "readout"),
           CROSS_ENTROPY)
    base = {"feats": 32, "heads": 4, "head": 8, "d": 32, "both": 64, "out": 16}
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(base, {"width": 1.0}, {}))
    original = sc_module.step_constants(model, ADAM, batch=4, seq_len=8, betas=DEFAULT_BETAS)
    model.op_scale[(g.tensors["joined"].producer, 0)] = 2.0
    scaled_run = sc_module.step_constants(model, ADAM, batch=4, seq_len=8, betas=DEFAULT_BETAS)
    assert scaled_run.forward["joined"][0].rms == pytest.approx(2 * original.forward["joined"][0].rms, rel=1e-12)
