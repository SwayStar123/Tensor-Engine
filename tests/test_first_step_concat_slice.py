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

from tensor_engine import ADAM, SGD, Graph
from tensor_engine import step_constants as sc_module
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.concat import Concat
from tensor_engine.primitives.norm import NORM_PROFILE_FLOOR
from tensor_engine.step_constants import Stat, scaled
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

    from tensor_engine import derive_for, parameterize
    from tensor_engine.frontend import trace
    from tensor_engine.step_constants import step_constants
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.torch_optim import DEFAULT_BETAS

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
def test_a_repeated_position_selection_states_that_its_scatter_accumulates(index, monkeypatch):
    """`RESHAPE_BACKWARD_SCATTER` is the identity of an injective selection; a table naming a position twice
    accumulates the copies' gradients there (as executed, checked on `GraphModel`): the backward reads that bound
    (`RESHAPE_BACKWARD_REPEATED`) and the derivation states its attainment (`REPEATED_SELECTION`), read off the
    table."""
    import torch

    from tensor_engine import derive_for, parameterize
    from tensor_engine.assumptions import REPEATED_SELECTION
    from tensor_engine.claims import attainment, positivity
    from tensor_engine.torch_model import GraphModel, Shape
    graph = Graph()
    width, out = graph.dim("width", width=1), graph.dim("out")
    h = graph.linear(graph.input("x", graph.dim("feats"), encoding="dense"), width, "W_in")
    picked = graph.slice(h, (width,), "picked", position_index=(1, index))
    graph.loss(graph.linear(picked, out, "W_out"))
    d = derive_for(graph, SGD)
    distinct = len({i % 3 for i in index}) == len(index)
    assert (REPEATED_SELECTION in d.stated) == (not distinct)
    # its backward reads the repeated table's bound (claims.RESHAPE_BACKWARD_REPEATED), never the injective identity
    scatters = {"reshape_backward_scatter", "reshape_backward_repeated"} & set(d.claims_read)
    assert scatters == {"reshape_backward_scatter" if distinct else "reshape_backward_repeated"}
    shape = Shape({"feats": 2, "width": 4, "out": 3}, {"width": 1.0}, {}, base_seq=3)
    model = GraphModel(graph, d, parameterize(d, SGD), shape)
    x = torch.randn(2, 3, 4, requires_grad=True)
    gate = torch.randn(2, 3, 4)
    (model.execute(picked.producer, [x], 0) * gate).sum().backward()
    expected = torch.zeros_like(x).index_add_(1, torch.tensor(index) % 3, gate)
    torch.testing.assert_close(x.grad, expected)
    # the claim read, on the executed gradient: n ms(scatter) = m ms(dy) injective, <= r m ms(dy) for r repeats
    r = max(np.bincount(np.asarray(index) % 3))
    energy, bound = (x.grad ** 2).sum().item(), (gate ** 2).sum().item()
    if distinct:
        assert energy == pytest.approx(bound)
    else:
        assert energy <= r * bound
    if not distinct:
        monkeypatch.delitem(attainment.READINGS, positivity.REPEATED_KEY)
        without_reading = derive_for(graph, SGD)
        assert "reshape_backward_repeated" in without_reading.claims_read
        assert REPEATED_SELECTION not in without_reading.stated


@pytest.mark.parametrize("axis, growth", [(1, "width"), (0, "batch")], ids=["position", "batch"])
@pytest.mark.parametrize("index", [[0, 0], [0, 1]], ids=["repeated", "injective"])
def test_scatter_backward_reads_executed_cardinality(axis, growth, index):
    """Aligned gates attain the fixed table's scatter scale, including two copies of a one-entry axis."""
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=Mono.of(width=1) if axis == 1 else ONE)
    d = graph.dim("d", base_size=3)
    x = graph.input("x", d, encoding="dense")
    op = graph.slice(x, (d,), "picked", position_index=(axis, index)).producer
    read, = rules.backward(op, [ONE], ONE, None, None, Assumptions())
    base = 1 if index[0] == index[1] else 2
    ratios = []
    for n in (base, 8, 32):
        model = GraphModel(graph, None, {}, Shape({"d": 3}, {growth: n / base}, {}, base_seq=base, base_batch=base))
        shape = [1, 1, 3]
        shape[axis] = n
        value = torch.zeros(shape, dtype=torch.float64, requires_grad=True)
        selected = model.execute(op, [value], 0)
        gate = torch.ones_like(selected)
        grad, = torch.autograd.grad(selected, value, gate)
        ratio = (grad.square().mean() / gate.square().mean()).sqrt().item()
        assert ratio == pytest.approx((2 if base == 1 else math.sqrt(2)) / math.sqrt(n))
        ratios.append(ratio)
        assert ratio / ratios[0] == pytest.approx(read.value({growth: n / base}))


@pytest.mark.parametrize("n", [4, 16])
def test_injective_scatter_requires_the_build_position_count(n):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    source = graph.input("source", d, encoding="dense")
    op = graph.slice(source, (d,), "picked", position_index=(1, [0])).producer
    model = GraphModel(graph, None, {}, Shape({"d": 1}, {"width": n}, {}))
    read, = rules.backward(op, [ONE], ONE, None, None, Assumptions())
    value = torch.ones(1, n, 1, dtype=torch.float64, requires_grad=True)
    grad, = torch.autograd.grad(model.execute(op, [value], 0).sum(), value)
    assert grad.square().mean().sqrt().item() == pytest.approx(read.value({"width": n}))
    with pytest.raises(ValueError, match=rf"selected axis 1 has extent 1, expected {n}$"):
        model.execute(op, [value[:, :1]], 0)


@pytest.mark.parametrize("axis", [0, 1], ids=["batch", "position"])
@pytest.mark.parametrize("n", [4, 16])
def test_concat_and_scatter_require_fixed_reference_counts(axis, n):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=ONE)
    graph.batch = ONE
    d = graph.dim("width", width=1, base_size=1)
    long, short = [graph.input(name, d, encoding="dense") for name in ("long", "short")]
    layout = list(short.layout)
    layout[axis] = 1
    short.layout = tuple(layout)
    cat = graph.concat([long, short], (d,), "cat", along="positions", physical_axis=axis).producer
    picked = graph.slice(long, (d,), "picked", position_index=(axis, [0])).producer
    joined_dim = graph.dim("features", width=1, base_size=2)
    broadcast = graph.concat([short, long], (joined_dim,), "broadcast").producer
    a = Assumptions()
    assert rules.forward(cat, [ONE, ONE], None, SimpleNamespace(assumptions=a)) == [ONE, ONE]
    assert rules.backward(picked, [ONE], ONE, None, None, a) == [ONE]

    shape = [1, 1, n]
    shape[axis] = n
    value = torch.full(shape, 1 / n, dtype=torch.float64, requires_grad=True)
    singleton = torch.ones((1, 1, n), dtype=value.dtype)
    model = GraphModel(graph, None, {}, Shape({"width": 1, "features": 2}, {"width": n}, {}))
    for op, xs, label in ((cat, [value, singleton], f"concat axis {axis}"),
                          (picked, [value], f"selected axis {axis}"),
                          (broadcast, [singleton, value], "concat broadcast axis")):
        with pytest.raises(ValueError, match=rf"{label} has no declared reference extent"):
            model.execute(op, xs, 0)

    model._guard_shape_counts = False  # The frontend's unscaled path exposes the count mismatch.
    joined = model.execute(cat, [value, singleton], 0)
    selected = model.execute(picked, [value], 0)
    grad, = torch.autograd.grad(selected.sum(), value)
    assert joined.square().mean().sqrt().item() == pytest.approx(n**-0.5)
    assert grad.square().mean().sqrt().item() == pytest.approx(n**-0.5)


def test_shape_rms_requires_positive_reference_and_whole_counts():
    import torch

    from tensor_engine.exponents import ONE
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=ONE)
    d, copies = graph.dim("d", base_size=1), graph.dim("copies", base_size=2)
    x = graph.input("x", d, encoding="dense")
    selected = graph.slice(x, (d,), "selected", position_index=(1, slice(None, 1))).producer
    regrouped = graph.reshape(x, (d,), "regrouped").producer
    expanded = graph.expand(x, (copies, d), "expanded", new=(0,)).producer
    base = {"d": 1, "copies": 2}
    zero_ref = GraphModel(graph, None, {}, Shape(base, {}, {}, base_seq=0))
    with pytest.raises(ValueError, match="nonpositive reference extent 0"):
        zero_ref.execute(selected, [torch.ones(1, 1, 1)], 0)
    model = GraphModel(graph, None, {}, Shape(base, {}, {}, base_seq=1))
    for executor, shape in ((zero_ref, (1, 0, 1)), (model, (0, 1, 1))):
        empty = torch.empty(shape, requires_grad=True)
        for op in (selected, regrouped, expanded):
            with pytest.raises(ValueError, match="RMS requires a nonempty input"):
                executor.execute(op, [empty], 0)
        executor._guard_shape_counts = False
        output = executor.execute(selected, [empty], 0)
        grad, = torch.autograd.grad(output.sum(), empty)
        assert output.square().mean().isnan() and grad.square().mean().isnan()


def test_scatter_backward_refuses_unrecorded_axis_cardinality():
    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    x.layout = None
    op = graph.slice(x, (d,), "picked", position_index=(1, [0, 0])).producer
    with pytest.raises(DerivationError, match="executed scatter cardinality ratio is undetermined"):
        rules.backward(op, [ONE], ONE, None, None, Assumptions())


def test_signed_table_aliases_after_a_feature_crop():
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, REPEATED_SELECTION
    from tensor_engine.claims.attainment import InitStructure
    from tensor_engine.claims.core import claims_used
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    width, six, two = graph.dim("n", width=1, base_size=2), graph.dim("six", base_size=6), graph.dim("two", base_size=2)
    x = graph.input("x", (width, six), encoding="dense")
    op = graph.slice(x, (width, two), "picked", select={1: (0, 0.5)}, position_index=(3, [-1, 2])).producer
    with claims_used() as used:
        read, = rules.backward(op, [ONE], ONE, None, None, Assumptions())
    assert {c.name for c in used} == {"reshape_backward_repeated"}
    assert REPEATED_SELECTION in InitStructure(graph, frozenset(), {}).readings()

    retained = []
    for n in (2, 8, 32):
        model = GraphModel(graph, None, {}, Shape({"n": 2, "six": 6, "two": 2}, {"width": n / 2}, {}))
        value = torch.zeros((1, 1, n, 6), dtype=torch.float64, requires_grad=True)
        selected = model.execute(op, [value], 0)
        gate = torch.tensor([1, -1 + 1 / n], dtype=value.dtype).expand_as(selected)
        grad, = torch.autograd.grad(selected, value, gate)
        expected = torch.zeros_like(value)
        expected[..., 2] = 1 / n
        torch.testing.assert_close(grad, expected)
        retained.append((grad.square().sum() / gate.square().sum()).item())
        assert retained[-1] == pytest.approx((1 / n**2) / (1 + (1 - 1 / n)**2))
        assert read.value({"width": n / 2}) == 1
    assert retained[-1] < retained[0] / 100


@pytest.mark.parametrize("table", [[0, 1], [0, 0]], ids=["injective", "repeated"])
def test_selection_forward_and_delta_read_whole_tensor_energy(table):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, SELECTION_ENERGY
    from tensor_engine.claims.attainment import InitStructure, attains_table
    from tensor_engine.claims.core import claims_used
    from tensor_engine.claims.positivity import READINGS, SELECTION_KEYS
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense")
    op = graph.slice(x, (d,), "picked", position_index=(1, table)).producer
    ctx = SimpleNamespace(assumptions=Assumptions())
    for key, call in zip(SELECTION_KEYS, (lambda: rules.forward(op, [ONE], None, ctx),
                                         lambda: rules.delta(op, [ONE], [ONE], None, ctx))):
        with claims_used() as used:
            read, = call()
        assert {c.name for c in used} == {key[2]}
        assert attains_table()[key][0] == "conditional"
        assert READINGS[key] is SELECTION_ENERGY
        assert SELECTION_ENERGY in InitStructure(graph, frozenset(), {}).readings()
        gains = []
        for n in (4, 16):
            model = GraphModel(graph, None, {}, Shape({"d": 1}, {"width": n}, {}))
            value = torch.zeros((1, n, 1), dtype=torch.float64)
            value[:, 0] = math.sqrt(n)
            selected = model.execute(op, [value], 0)
            if key[1] == "delta":
                selected -= model.execute(op, [torch.zeros_like(value)], 0)
            gain = (selected.square().mean() / value.square().mean()).sqrt().item()
            gains.append(gain)
            assert gain == pytest.approx(math.sqrt(n * table.count(0) / len(table)))
            assert gain / gains[0] == pytest.approx(read.value({"width": n / 4}))
            assert model.execute(op, [value.roll(2, dims=1)], 0).count_nonzero() == 0


def test_a_slice_that_can_become_empty_has_no_rms_rule():
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, SELECTION_ENERGY
    from tensor_engine.claims.attainment import InitStructure
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=3)
    x = graph.input("x", d, encoding="dense")
    op = graph.slice(x, (d,), "picked", position_index=(1, slice(-1, 2))).producer
    model = GraphModel(graph, None, {}, Shape({"d": 3}, {}, {}))
    assert model.execute(op, [torch.ones(1, 2, 3)], 0).shape == (1, 1, 3)
    empty = model.execute(op, [torch.ones(1, 8, 3)], 0)
    assert empty.shape == (1, 0, 3) and empty.square().mean().isnan()
    a = Assumptions()
    ctx = SimpleNamespace(assumptions=a)
    for call in (lambda: rules.forward(op, [ONE], None, ctx),
                 lambda: rules.delta(op, [ONE], [ONE], None, ctx),
                 lambda: rules.backward(op, [ONE], ONE, None, None, a)):
        with pytest.raises(DerivationError, match="executed (selection|scatter) cardinality ratio is undetermined"):
            call()
    assert SELECTION_ENERGY not in InitStructure(graph, frozenset(), {}).readings()


def test_rounded_feature_crop_at_the_reference_build_has_no_rms_rule():
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, SELECTION_ENERGY
    from tensor_engine.claims.attainment import InitStructure
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    source = graph.dim("source", width=1, base_size=1)
    target = graph.dim("target", width=1, base_size=1)
    x = graph.input("x", source, encoding="dense")
    op = graph.slice(x, (target,), "cropped", select={0: (0, 0.5)}).producer
    shape = Shape({"source": 1, "target": 1}, {"width": 1}, {})
    with pytest.raises(ValueError, match="feature crop selects no entries"):
        GraphModel(graph, None, {}, shape)
    model = GraphModel(graph, None, {}, Shape(shape.base, {"width": 2}, {}))
    with pytest.raises(ValueError, match="cropped feature extents differ from the build"):
        model.execute(op, [torch.ones(1, 1, 1)], 0)
    a = Assumptions()
    ctx = SimpleNamespace(assumptions=a)
    for call in (lambda: rules.forward(op, [ONE], None, ctx),
                 lambda: rules.delta(op, [ONE], [ONE], None, ctx),
                 lambda: rules.backward(op, [ONE], ONE, None, None, a)):
        with pytest.raises(DerivationError, match="executed (selection|scatter) cardinality ratio is undetermined"):
            call()
    assert SELECTION_ENERGY not in InitStructure(graph, frozenset(), {}).readings()


@pytest.mark.parametrize("stop", [1, 2])
def test_crop_preserves_the_extent_for_a_second_selection(stop):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.claims.core import claims_used
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=2)
    x = graph.input("x", d, encoding="dense")
    cropped = graph.slice(x, (d,), "crop", position_index=(1, slice(0, stop)))
    index = [-1, 0]
    op = graph.slice(cropped, (d,), "picked", position_index=(1, index)).producer
    extent = 1 if stop == 1 else ("slice", x.physical_layout[1], None, stop, None)
    assert cropped.physical_layout == ("batch", extent, d)
    with claims_used() as used:
        assert rules.backward(op, [ONE], ONE, None, None, Assumptions()) == [ONE]
    assert {c.name for c in used} == {"reshape_backward_repeated"}
    for n in (1, 8):
        model = GraphModel(graph, None, {}, Shape({"d": 2}, {"width": n}, {}))
        value = torch.randn(1, n, 2, requires_grad=True)
        picked = model.execute(op, [model.execute(cropped.producer, [value], 0)], 0)
        torch.testing.assert_close(picked, value[:, :stop][:, index])
        grad, = torch.autograd.grad(picked.sum(), value)
        expected = torch.zeros_like(value).index_add_(1, torch.tensor(index) % min(n, stop), torch.ones_like(picked))
        torch.testing.assert_close(grad, expected)


def test_selection_cannot_copy_coefficient_certificate_moments_or_readout_source():
    import torch

    from tensor_engine.claims import coefficient_certificates as cert
    from tensor_engine.exponents import Mono
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    x = graph.input("x", d, encoding="dense")
    source = graph.bias(x, "bias")
    graph.freeze("bias")
    plain = graph.reshape(source, (d,), "plain")
    op = graph.slice(source, (d,), "picked", position_index=(1, [0, 1])).producer
    for n in (4, 16):
        model = GraphModel(graph, None, {}, Shape({"d": 1}, {"width": n}, {}))
        value = torch.zeros(1, n, 1, dtype=torch.float64)
        value[:, 0] = math.sqrt(n)
        selected = model.execute(op, [value.requires_grad_()], 0)
        assert value.square().mean().item() == pytest.approx(1)
        assert selected.square().sum().item() == pytest.approx(value.square().sum().item())
        assert selected.square().mean().sqrt().item() == pytest.approx(math.sqrt(n / 2))
        gate = torch.ones_like(selected)
        grad, = torch.autograd.grad(selected, value, gate)
        assert gate.square().mean().item() == 1
        assert grad.square().mean().sqrt().item() == pytest.approx(math.sqrt(2 / n))
        assert grad.count_nonzero().item() == 2
    unit = cert.C(1)
    reading = cert.Reading(unit, unit, unit, "deterministic")
    assert cert._readout_source(SimpleNamespace(inputs=(plain,))) == (source.producer, [])
    readout = SimpleNamespace(inputs=(op.output,))
    for result in (cert._forward(op, [reading], None), cert._backward(op, 0, reading, {}, None),
                   cert._readout_source(readout)):
        assert isinstance(result, cert.Unavailable)
        assert "reshape selection" in result.reason


def concat_count_graph(mode):
    from tensor_engine.exponents import ONE, Mono

    width = Mono.of(width=1)
    graph = Graph(seq=width if mode in ("broadcast", "positions") else ONE)
    one = graph.dim("one", base_size=1)
    if mode == "positions":
        long, short = [graph.input(name, one, encoding="dense") for name in ("long", "short")]
        short.layout = ("batch", 1, one)
        graph.loss(graph.concat([long, short], (one,), "cat", along="positions", physical_axis=1))
        return graph
    second = graph.dim("wide", width=1, base_size=1) if mode == "unequal" else one
    joined = graph.dim("joined", base_size=2, width=int(mode == "unequal"))
    first = graph.input("first", one, encoding="dense")
    other = graph.input("other", second, encoding="dense")
    if mode == "broadcast":
        first.layout = ("batch", 1, one)
    graph.loss(graph.concat([first, other], (joined,), "cat"))
    return graph


@pytest.mark.parametrize("mode", ["unequal", "broadcast"])
def test_concat_backward_bounds_the_executed_slice_and_copy_sum(mode):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions, CONCAT_SCATTER_COUNTS
    from tensor_engine.claims.core import claims_used, regimes_read
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_model import GraphModel, Shape

    broadcast = mode == "broadcast"
    graph = concat_count_graph(mode)
    op = graph.loss_inputs[0].producer
    a = Assumptions(gradient_scale="init")
    with claims_used() as used, regimes_read(2) as log:
        first_scale, _ = rules.backward(op, [ONE, ONE], ONE, None, None, a)
    assert {c.name for c in used} == {"concat_backward_scatter"}
    assert set(log) == {(0, CONCAT_SCATTER_COUNTS), (1, CONCAT_SCATTER_COUNTS)}
    if not broadcast:
        model = GraphModel(graph, None, {}, Shape({"one": 1, "wide": 0, "joined": 2}, {"width": 1}, {}))
        with pytest.raises(ValueError, match="wide has nonpositive reference extent 0"):
            model.execute(op, [torch.ones(1, 1, 1)] * 2, 0)
    for n in (2, 9, 32):
        sizes = {"one": 1, "joined": 2} if broadcast else {"one": 1, "wide": n, "joined": n + 1}
        model = GraphModel(graph, None, {}, Shape(sizes, {"width": n if broadcast else 1}, {}))
        x = torch.ones(1, 1, 1, dtype=torch.float64, requires_grad=True)
        y = torch.zeros((1, n, 1) if broadcast else (1, 1, n), dtype=x.dtype)
        output = model.execute(op, [x, y], 0)
        assert output.square().mean().sqrt().item() == pytest.approx(1 / math.sqrt(2 if broadcast else n + 1))
        gate = torch.ones_like(output) if broadcast else torch.zeros_like(output)
        if not broadcast:
            gate[..., 0] = math.sqrt(n + 1)
        grad, = torch.autograd.grad(output, x, gate)
        assert gate.square().mean().item() == pytest.approx(1)
        assert grad.item() == pytest.approx(n if broadcast else math.sqrt(n + 1))
        ratio = grad.item() if broadcast else grad.item() * math.sqrt(n / (n + 1))
        assert ratio == pytest.approx(first_scale.value({"width": n}))
        if broadcast:
            enlarged = y.repeat(1, n, 1)
            with pytest.raises(ValueError, match=rf"concat broadcast axis has extent {n ** 2}, expected {n}$"):
                model.execute(op, [x, enlarged], 0)


def test_position_concat_forward_delta_and_training_read_whole_tensor_shares():
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.claims.core import claims_used
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.torch_model import GraphModel, Shape

    width = Mono.of(width=1)
    graph = concat_count_graph("positions")
    op = graph.loss_inputs[0].producer
    a = Assumptions()
    ctx = SimpleNamespace(assumptions=a)
    scales = [-width, ONE]
    with claims_used() as used:
        forward = rules.forward(op, scales, None, ctx)
        delta = rules.delta(op, scales, scales, None, ctx)
    assert {c.name for c in used} == {"concat_forward"}
    with claims_used() as used:
        grads = rules.backward(op, scales, ONE, None, None, a)
    assert {c.name for c in used} == {"concat_backward_scatter"}
    assert grads == rules.backward(op, scales, ONE, None, None, Assumptions(gradient_scale="init"))
    for n in (4, 16):
        model = GraphModel(graph, None, {}, Shape({"one": 1}, {"width": n}, {}))
        parts = [torch.full((1, n, 1), 1 / n, dtype=torch.float64),
                 torch.ones(1, 1, 1, dtype=torch.float64, requires_grad=True)]
        with pytest.raises(ValueError, match=rf"concat axis 1 has extent {n ** 2}, expected {n}$"):
            model.execute(op, [parts[0].repeat(1, n, 1), parts[1]], 0)
        changed = model.execute(op, parts, 0)
        change = changed - model.execute(op, [torch.zeros_like(part) for part in parts], 0)
        for value, exponents in ((changed, forward), (change, delta)):
            rms = value.square().mean().sqrt().item()
            assert rms == pytest.approx(1 / math.sqrt(n))
            assert rms == pytest.approx(max(e.value({"width": n}) for e in exponents))
        gate = torch.zeros_like(changed)
        gate[:, -1] = math.sqrt(n + 1)
        grad, = torch.autograd.grad(changed, parts[1], gate)
        assert gate.square().mean().item() == pytest.approx(1)
        assert grad.item() == pytest.approx(math.sqrt(n + 1))
        assert grad.item() * math.sqrt(n / (n + 1)) == pytest.approx(grads[1].value({"width": n}))


@pytest.mark.parametrize("reader", ["reshape", "expand"])
@pytest.mark.parametrize("n", [4, 16])
def test_shape_rules_refuse_whole_tensor_rms_after_keymask(reader, n):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.claims.core import claims_used
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=Mono.of(width=1))
    d = graph.dim("d", base_size=1)
    q, k = [graph.input(name, d, encoding="dense") for name in ("q", "k")]
    masked = graph.keymask(graph.contract(q, k, over=d, name="scores"), "masked", "window", count=1)
    copied = graph.reshape(masked, (), "copied")
    base = {"d": 1}
    if reader == "expand":
        copied = graph.expand(copied, (graph.dim("copies", base_size=2),), "expanded", new=(0,))
        base["copies"] = 2
    graph.loss(copied)
    model = GraphModel(graph, None, {}, Shape(base, {"width": n}, {}))
    ones = torch.ones(1, n, 1, dtype=torch.float64)
    (before,), _ = model(None, inputs={"q": ones, "k": torch.zeros_like(ones)})
    (after,), _ = model(None, inputs={"q": ones, "k": ones})
    hidden = torch.isneginf(after)
    assert hidden.sum().item() == n * (n - 1) * (2 if reader == "expand" else 1)
    assert after.square().mean().isinf()
    assert torch.isnan(after - before).equal(hidden)
    ctx = SimpleNamespace(assumptions=Assumptions())
    op = copied.producer
    assert rules.delta(op, [ONE], [None], None, ctx) == []
    for call in (lambda: rules.forward(op, [ONE], None, ctx), lambda: rules.delta(op, [ONE], [ONE], None, ctx)):
        with claims_used() as used, pytest.raises(DerivationError, match="no finite whole-tensor RMS"):
            call()
        assert not used


@pytest.mark.parametrize(("mode", "nan_rows"), [
    ("blocks", 2), ("sink", 0), ("zero_window", 4), ("remasked", 2), ("batch_join", 2), ("key_join", 0),
])
def test_reshape_rms_after_softmax_of_all_masked_rows(mode, nan_rows):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.claims.core import claims_used
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph(seq=ONE)
    d, block = graph.dim("d", base_size=1), graph.dim("block", base_size=2)
    q, k = [graph.input(name, d, encoding="dense") for name in ("q", "k")]
    scores = graph.contract(q, k, over=d, name="scores")
    if mode == "zero_window":
        masked = graph.keymask(scores, "masked", "window", count=0)
    else:
        masked = graph.keymask(scores, "masked", "blocks", block=block)
    if mode == "remasked":
        masked = graph.keymask(masked, "windowed", "window", count=4)
    if mode in ("batch_join", "key_join"):
        axis = 0 if mode == "batch_join" else 2
        masked = graph.concat([masked, scores], (), "joined", along="positions", physical_axis=axis)
    sink = mode == "sink"
    softmax = graph.sink_softmax if sink else graph.softmax
    probs = softmax(masked, "probs", mask="none")
    if sink:
        graph.freeze(probs.producer.param.name)
    copied = graph.reshape(probs, (), "copied")
    graph.loss(copied)
    model = GraphModel(graph, None, {}, Shape({"d": 1, "block": 2}, {}, {}, base_seq=4, base_batch=1))
    ones = torch.ones(1, 4, 1)
    (output,), _ = model(None, inputs={"q": ones, "k": ones})
    expected_nan = torch.zeros_like(output, dtype=torch.bool)
    expected_nan[:1, :nan_rows] = True
    assert output.isnan().equal(expected_nan)
    assert not output.isinf().any()
    ctx = SimpleNamespace(assumptions=Assumptions())
    op = copied.producer
    for read in (lambda: rules.forward(op, [ONE], None, ctx), lambda: rules.delta(op, [ONE], [ONE], None, ctx)):
        with claims_used() as used:
            if nan_rows:
                with pytest.raises(DerivationError, match="no finite whole-tensor RMS"):
                    read()
            else:
                assert read() == [ONE]
        assert {claim.name for claim in used} == (set() if nan_rows else {"reshape_forward"})
    if sink:
        assert output[:, :2].eq(0).all()


@pytest.mark.parametrize("n", [4, 16])
def test_key_concat_refuses_a_whole_tensor_reading_of_masked_logits(n):
    import torch

    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.claims.core import claims_used
    from tensor_engine.errors import DerivationError
    from tensor_engine.exponents import ONE, Mono
    from tensor_engine.rulelang.lean import dispatch
    from tensor_engine.torch_model import GraphModel, Shape

    width = Mono.of(width=1)
    graph = Graph(seq=width)
    d = graph.dim("d", base_size=1)
    q, k, small = [graph.input(name, d, encoding="dense") for name in ("q", "k", "small")]
    scores = graph.contract(q, k, over=d, name="scores")
    masked = graph.keymask(scores, "masked", "window", count=1)
    plain = graph.contract(q, small, over=d, name="plain")
    joined = graph.concat([masked, plain], (), "joined", along="positions")
    graph.loss(joined)
    model = GraphModel(graph, None, {}, Shape({"d": 1}, {"width": n}, {}))
    ones = torch.ones(1, n, 1, dtype=torch.float64)
    (before,), _ = model(None, inputs={"q": ones, "k": 0 * ones, "small": 0 * ones})
    (after,), _ = model(None, inputs={"q": ones, "k": ones, "small": ones / n})
    live = after.isfinite()
    assert torch.isneginf(after).sum().item() == n * (n - 1)
    assert after.square().mean().isinf()
    assert live.sum().item() == n + n**2
    assert (after[live] - before[live]).square().mean().sqrt().item() == pytest.approx(n**-0.5)
    registered = dispatch()
    assert all("concat" in registered[direction] for direction in ("forward", "delta", "backward"))
    scales = [ONE, -width]
    ctx = SimpleNamespace(assumptions=Assumptions())
    for call in (lambda: rules.forward(joined.producer, scales, None, ctx),
                 lambda: rules.delta(joined.producer, scales, scales, None, ctx)):
        with claims_used() as used, pytest.raises(DerivationError, match="no finite whole-tensor RMS"):
            call()
        assert not used
