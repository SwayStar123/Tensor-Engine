"""`step_constants.step_constants`: the first-step coefficients composed through a graph, against the shipped execution.

The prediction is made from the primitives' and transforms' rules alone; the measurement (`validate.measure_first_step`) runs
the shipped path (`GraphModel`, `EngineOptimizer`) in float64 at the same shape and counts <G, -dW> / eta exactly. Tolerances are
explicit approximation-error budgets, not claims of a few-percent guarantee: the MLP gain tests allow 15% for Adam/Muon
and 30% for SGD, plus the sampling margin of their finite seed sample (`sampling_sds`). Other fixtures state their bands
locally.
"""
import collections
import dataclasses
import functools
import inspect
import itertools
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_engine.errors import DerivationError, FirstStepRefused, UnsupportedMeasurementError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAFACTOR, ADAM, ADAM_MINI, ADAMUON, ADEMAMIX, LAMB, LARS, MARS, MUON, NORMUON, SGD, Graph,
                           Mono, derive_for, parameterize)
from tensor_engine.assumptions import DataLaw
from tensor_engine.geometry import HYPERP
from tensor_engine.onset import untrained
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.keymask import Visibility
from tensor_engine.primitives.softmax import ScoreClasses, ScoreRows, build_score_rows
from tensor_engine.relative import started_matrices
from tensor_engine.step_constants import GAUSSIAN_ROWS, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from scipy import integrate, optimize, stats

from tensor_engine.validate import ERROR_RATE, _ratios_of, measure_first_step
from tests import bands, cached
from tests.known_misses import listed
from tensor_engine.model_zoo.models import gpt, mlp


def predict(graph, optimizer, base, ratios, batch, seq, data=None, init_law="gaussian"):
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer)
    model = GraphModel(graph, d, rules, Shape(base, _ratios_of(ratios), {}), init_law=init_law)
    return step_constants(model, optimizer, batch=batch, seq_len=seq, data=data, betas=DEFAULT_BETAS)


SELECTION_SEED_BLOCK, SIGNAL_SEED_BLOCK = 3, 2       # `hashed_seeds` blocks; 0 and 1 are `test_attention_mask_signals`'


def hashed_seeds(count, block):
    """``count`` torch seeds, hashed (`numpy.random.SeedSequence` of ``block``): consecutive integer seeds of torch's
    generator give first-step statistics correlated over thousands of seeds (findings 2026-11-02)."""
    return tuple(int(seed) for seed in np.random.SeedSequence(block).generate_state(count, np.uint64))


def measure(graph, optimizer, base, ratios, batch, seq, seeds, **kw):
    # the seeds share one derivation (what `measure_first_step` derives by default for each); `_backward_pass` only reads it
    if "derivation" not in kw:
        default = inspect.signature(measure_first_step).parameters["init_independent_of"].default
        kw["derivation"] = derive_for(graph, optimizer, init_independent_of=kw.get("init_independent_of", default))
    return [measure_first_step(graph, optimizer, base, ratios, batch=batch, seq=seq, seed=s, **kw) for s in range(seeds)]


def test_measure_first_step_draws_each_input_at_its_traced_position_extent():
    from torch import nn

    from tensor_engine.frontend import trace
    from tensor_engine.validate import draw_inputs

    class Projection(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear = nn.Linear(width, width)

        def forward(self, source):
            return self.linear(source.transpose(1, 2))

    traced = trace(Projection, lambda model: (torch.randn(2, model.linear.in_features, 5),),
                   (4, 8), {"source": "BFT"}, objective=CROSS_ENTROPY)
    assert traced.graph.position_extents == {("source", 2): (5, Mono())}
    derivation = derive_for(traced.graph, ADAM)
    model = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                       Shape(traced.base_sizes, traced.ratios({"width": 4}), {}))
    assert draw_inputs(model, batch=2, T=3)["source"].shape == (2, 5, 4)
    traced.graph.position_extents[("source", 2)] = (5, Mono.of(width=1))        # an extent that scales with the width
    wide = GraphModel(traced.graph, derivation, parameterize(derivation, ADAM),
                      Shape(traced.base_sizes, traced.ratios({"width": 8}), {}))
    assert draw_inputs(wide, batch=2, T=3)["source"].shape[1] == 10
    traced.graph.position_extents[("source", 1)] = (3, Mono())
    with pytest.raises(UnsupportedMeasurementError,
                       match=r"source: drawn inputs have one position axis, not 2 \(\[5, 3\]\)"):
        draw_inputs(model, batch=2, T=3)


def test_source_position_index_uses_its_own_extent_for_correlation_and_lookup_columns():
    from tensor_engine.step_constants import Stat, StepContext, _input_stat
    from tensor_engine.torch_ops import Context
    from tensor_engine.use_kernels import Uses

    graph = Graph()
    vocabulary = graph.dim("vocabulary")
    source = graph.input("source_positions", vocabulary, encoding="position_index")
    context = Context(size=lambda d: 10, base_size=None, factor=lambda op: 1.0, init_scale=None, multiplier=None,
                      base_residuals=None, base_std={}, seq_len=3, position_extents={(source.name, 2): (5, Mono())})
    sc = StepContext(context, batch=2, seq_len=3, tracked=frozenset())
    input_stat = _input_stat(source, sc)
    assert input_stat.rho_across == pytest.approx(1 / 5)
    columns = sc.lookup_columns(source, uses=10, delta=Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5))
    assert columns[0].count == 5
    assert columns[1].count == 5
    with pytest.raises(ValueError, match="source_positions: position-index input has 5 positions but its gradient has 3"):
        sc.lookup_columns(source, uses=6, delta=Stat(1.0, uses=Uses(np.eye(3), 0.0), positions=3))


def _position_selection(index):
    """A position selection of a two-feature input (`Graph.slice`'s ``position_index``)."""
    g = Graph()
    width = g.dim("width")
    return g.slice(g.input("x", width, encoding="dense"), (width,), "selected", position_index=(1, index)).producer


def _selection_context():
    """A first-step context reading each Stat's own uses, at two features."""
    return SimpleNamespace(uses_of=lambda stat: stat.uses,
                           ctx=SimpleNamespace(size=lambda d: 2, numel=lambda dims: 2 ** len(dims)))


@pytest.mark.parametrize(("correlation", "expected_variance"), [(0.0, 2.0), (0.5, 3.0)])
def test_repeated_position_selection_accumulates_independent_and_correlated_gradients(
        correlation, expected_variance):
    from tensor_engine.primitives.reshape import Reshape
    from tensor_engine.step_constants import Stat
    from tensor_engine.use_kernels import Uses

    source = Stat(1.0, uses=Uses(np.eye(3), 0.0), positions=3)
    rule = Reshape().first_step(_position_selection([0, 0]), [source], None, _selection_context())
    output_covariance = np.array([[1.0, correlation], [correlation, 1.0]])
    gradient = rule.backward(Stat(1.0, uses=Uses(output_covariance, 0.0), positions=2))[0]
    transported_covariance = gradient.rms ** 2 * gradient.uses.within
    assert transported_covariance[0, 0] == pytest.approx(expected_variance)
    np.testing.assert_allclose(transported_covariance[1:, 1:], np.zeros((2, 2)))
    assert gradient.rms ** 2 == pytest.approx(expected_variance / 3)


def test_position_selection_scatters_the_signals_and_their_loss_kernel():
    """The selected positions' signals and loss kernel scatter onto the source axis, both renormalised by the signals'
    mean variance there (the kernel keeps its scale relative to the signals)."""
    from tensor_engine.primitives.reshape import Reshape
    from tensor_engine.step_constants import Stat
    from tensor_engine.use_kernels import Uses

    source = Stat(1.0, uses=Uses(np.eye(3), 0.0), positions=3)
    rule = Reshape().first_step(_position_selection([0, 2]), [source], None, _selection_context())
    gradient = rule.backward(Stat(1.0, uses=Uses(np.diag([2.0, 4.0]), 0.0), positions=2,
                                  loss_kernel=Uses(np.diag([1.0, 3.0]), 0.0)))[0]
    np.testing.assert_allclose(gradient.uses.within, np.diag([1.0, 0.0, 2.0]))
    np.testing.assert_allclose(gradient.loss_kernel.within, np.diag([0.5, 0.0, 1.5]))
    assert gradient.rms == pytest.approx(2 ** 0.5)


def _selection_graph(index, between="tanh"):
    """A position selection (``index`` into 4 positions, repeats allowed) after a tanh or a dropout, or before a tanh
    ("selected tanh"), read out by the loss."""
    g = Graph()
    width = g.dim("width")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    if between == "dropout":
        h = g.dropout(h, 0.25, "drop")
    elif between == "tanh":
        h = g.act(h, "tanh", name="act")
    h = g.slice(h, (width,), "selected", position_index=(1, index))
    if between == "selected tanh":
        h = g.act(h, "tanh", name="act")
    g.loss(g.linear(h, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("between", ["tanh", "dropout", "selected tanh"])
@pytest.mark.parametrize("index", [[0, 2], [0, 0, 2]], ids=["distinct", "repeated"])
@pytest.mark.parametrize("data", [None, "skewed"])
def test_selected_signals_keep_their_scatter_through_an_entrywise_map(index, data, between):
    """The selection scatters the loss signals onto the source positions (unselected ones dead, a repeated one doubled),
    and a tanh's or a dropout's backward keeps those position variances (a tanh after the selection sees repeated
    positions fully correlated): W_in's signal covariance against the executed one (exact up to sampling and, after
    the tanh, its Gaussian input law, so 5% plus the sampling margin of `norm_sds`)."""
    from tensor_engine.validate import measure_signals

    law = SKEWED_TARGETS if data else None
    graph, base = _selection_graph(index, between), {"in": 8, "width": 8, "classes": 4}
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    predicted = predict(graph, ADAM, base, {}, 4, 4, data=law).params[("W_in", 0)].law.delta.uses
    signals = np.stack([measure_signals(graph, ADAM, base, {}, batch=4, seq=4, seed=s, data=law,
                                        derivation=derivation)["W_in"][0]
                        for s in hashed_seeds(600, SELECTION_SEED_BLOCK)])
    gram = np.einsum("sbth,scuh->sbctu", signals, signals) / signals.shape[-1]
    same = np.eye(4, dtype=bool)
    within, across = gram[:, same].mean(axis=1), gram[:, ~same].mean(axis=1)       # per seed (seed, 4, 4)
    scale = np.diag(within.mean(axis=0)).mean()
    for engine, measured in ((predicted.within, within), (np.asarray(predicted.across_matrix), across)):
        mean, se = measured.mean(axis=0) / scale, measured.std(axis=0) / scale / np.sqrt(len(measured))
        assert np.linalg.norm(engine - mean) <= 0.05 * np.linalg.norm(mean) + norm_sds(2) * np.linalg.norm(se), (engine, mean)


def sampling_sds(runs: int, comparisons: int) -> float:
    """The standard errors a mean over ``runs`` may sit from its prediction by sampling alone: the two-sided Student-t
    quantile with runs - 1 degrees of freedom at `validate.ERROR_RATE` split over the test's ``comparisons``."""
    return float(stats.t.ppf(1 - ERROR_RATE / (2 * comparisons), runs - 1))


def norm_sds(comparisons: int) -> float:
    """The same for the norm of a noise vector, in units of the norm of its entries' standard errors: its square is a
    weighted mean of chi-square(1) variables, whose tail is at most the Chernoff bound c e^{(1 - c^2) / 2} at c (Jensen on
    the moment generating function), set to the per-comparison level. The standard errors are estimated, from hundreds
    of runs where this is used, so their own error (a t quantile's excess over the normal one) is negligible."""
    level = ERROR_RATE / comparisons
    return float(optimize.brentq(lambda c: math.log(c) + (1 - c * c) / 2 - math.log(level), 1.0, 20.0))


def ratios_of_gain(sc, ms):
    out = {}
    for key, p in sc.params.items():
        values = np.array([m.gain[key] for m in ms])
        out[key] = (p.gain / values.mean(), values.std() / math.sqrt(len(values)) / values.mean())
    return out


def assert_gains_within(sc, ms, keep, tol, gaps=()):
    """Every kept parameter's predicted / measured gain within ``tol(key)`` plus the sampling margin (`sampling_sds`, the
    kept parameters the comparisons), which ``tol`` must exceed (else the seeds are too few to resolve it). A parameter in
    ``gaps`` (a listed miss, `tests/known_misses.py`) must instead lie beyond it: it fails when the gap closes. All
    failures are reported."""
    gains = {key: v for key, v in ratios_of_gain(sc, ms).items() if keep(key)}
    gaps = set(gaps)
    assert gaps <= gains.keys(), ("listed gaps not measured", gaps - gains.keys())
    k = sampling_sds(len(ms), len(gains))
    failures = []
    for key, (ratio, se) in gains.items():
        allowance = tol(key)
        beyond = abs(ratio - 1) > allowance + k * se
        if k * se > allowance:
            failures.append((key, "underpowered: raise the seeds", k * se, allowance))
        elif beyond != (key in gaps):
            failures.append((key, "gap closed: remove it from tests/known_misses.py" if key in gaps else "off", ratio,
                             se))
    assert not failures, failures


def check(sc, ms, names, tol, gaps=()):
    assert_gains_within(sc, ms, lambda key: key[0] in names, lambda key: tol, gaps)


def test_the_gain_gate_fires_beyond_its_margin_and_refuses_an_unresolved_one():
    def gains(predicted, spread, runs):
        values = 1 + spread * np.random.default_rng(0).standard_normal(runs)
        return (SimpleNamespace(params={"W": SimpleNamespace(gain=predicted)}),
                [SimpleNamespace(gain={"W": v}) for v in values])

    tol = lambda key: 0.1  # noqa: E731
    sc, ms = gains(1.0, 0.05, 40)
    assert_gains_within(sc, ms, lambda key: True, tol)
    for predicted in (1.3, 0.7):
        with pytest.raises(AssertionError, match="'W', 'off'"):
            assert_gains_within(*gains(predicted, 0.05, 40), lambda key: True, tol)
    assert_gains_within(*gains(1.3, 0.05, 40), lambda key: True, tol, gaps={"W"})
    with pytest.raises(AssertionError, match="gap closed"):
        assert_gains_within(*gains(1.0, 0.05, 40), lambda key: True, tol, gaps={"W"})
    with pytest.raises(AssertionError, match="underpowered"):
        assert_gains_within(*gains(1.0, 0.5, 40), lambda key: True, tol)


def test_a_feature_concat_of_parts_of_different_scale_is_refused():
    """A linear's output joined with its tanh (a smaller mean square) differs per feature at every use: a law per column
    that no consumer's first-step rule reads (`Concat.first_step`)."""
    g = Graph()
    width = g.dim("width")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    joined = g.concat([h, g.act(h, "tanh", name="act")], (g.dim("both"),), "both")
    g.loss(g.linear(joined, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    with pytest.raises(FirstStepRefused, match="concat.*feature parts of mean squares"):
        predict(g, ADAM, {"in": 8, "width": 8, "both": 16, "classes": 3}, {}, 2, 3)


def test_pairwise_key_concat_fails_before_using_query_positions_as_key_positions():
    """Score blocks also need a joint law; they must not silently double the common query-use count."""
    g = Graph()
    source, head, classes = g.dim("source"), g.dim("head"), g.dim("classes")
    x = g.input("x", source, encoding="dense")
    q = g.linear(x, head, "W_q")
    k1, k2 = g.linear(x, head, "W_k1"), g.linear(x, head, "W_k2")
    v1, v2 = g.linear(x, head, "W_v1"), g.linear(x, head, "W_v2")
    s1 = g.contract(q, k1, over=head, name="scores1")
    s2 = g.contract(q, k2, over=head, name="scores2")
    scores = g.concat([s1, s2], (), "scores", along="positions")
    values = g.concat([v1, v2], (head,), "values", along="positions")
    attended = g.attend(g.softmax(scores, "probs", mask="none"), values, "attended")
    g.loss(g.linear(attended, classes, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, d, parameterize(d, ADAM), Shape({"source": 4, "head": 4, "classes": 3}, {}, {}))
    logits, _ = model(None, inputs={"x": torch.randn(2, 3, 4)})
    assert logits[0].shape == (2, 3, 3)
    with pytest.raises(DerivationError, match="concat.*several parts carrying signal: their uses' cross-part"):
        predict(g, ADAM, {"source": 4, "head": 4, "classes": 3}, {}, 2, 3)


def _keymasked_attention(mode, **keymask):
    """Attention whose scores a keymask restricts (``mode`` and its ``keymask`` keywords) before a plain softmax."""
    g = Graph()
    width = g.dim("width", width=1)
    head_dim = g.dim("head_dim")
    classes = g.dim("classes")
    # top-k: a dense input over a growing dim, so score and selector share no fixed-size input norm (refused first)
    features = g.dim("feats", width=1) if mode == "topk" else g.dim("positions")
    h = g.linear(g.input("x", features, encoding="dense"), width, "W_in")
    query = g.linear(h, head_dim, "W_q")
    key = g.linear(h, head_dim, "W_k")
    score = g.contract(query, key, over=head_dim, name="score")
    if mode == "topk":
        keymask["selector"] = g.contract(h, g.linear(h, width, "W_s"), over=width, name="selector")  # a CLT sum, not h . h
        g.freeze("W_s")                                             # the top-k selection passes it no gradient
    if mode == "blocks":
        keymask["block"] = g.dim("block")
    masked = g.keymask(score, "masked", mode, **keymask)
    probs = g.softmax(masked, "probs", mask="none")
    attended = g.attend(probs, g.linear(h, head_dim, "W_v"), "attended")
    g.loss(g.linear(attended, classes, "W_out"), CROSS_ENTROPY)
    return g


KEYMASK_BASE = {"positions": 4, "feats": 8, "width": 8, "head_dim": 4, "classes": 3}


def test_topk_rejects_and_a_fixed_window_has_first_step_constants():
    """A random top-k selection needs the selector-covariance law; a fixed window is one visibility matrix of the score-row
    law: its W_k gradient's covariance is the rows' (key 0, seen by the first two rows only, differs from the others)."""
    with pytest.raises(DerivationError, match=r"top-k needs the selector-covariance law"):
        predict(_keymasked_attention("topk", count=2), ADAM, KEYMASK_BASE, {"width": 1}, 2, 4)
    from tensor_engine.primitives.softmax import SCORE_ROWS
    window = predict(_keymasked_attention("window", count=2), ADAM, KEYMASK_BASE, {"width": 1}, 2, 4)
    assert SCORE_ROWS in window.stated
    # independent query rows and unit values: Sum_t Pi_t over the rows' centring projectors, scaled to mean diagonal 1
    rows, cols = np.arange(4)[:, None], np.arange(4)[None, :]
    visible = ((cols <= rows) & (rows - cols < 2)).astype(float)
    projectors = [np.diag(v) - np.outer(v, v) / v.sum() for v in visible]
    expected = sum(projectors) / np.mean(np.diag(sum(projectors)))
    within = window.params[("W_k", 0)].law.delta.uses.within
    np.testing.assert_allclose(within, expected, rtol=1e-12, atol=1e-12)


def test_a_query_row_without_a_visible_key_is_rejected():
    """Block causality leaves the first block's queries without a key: their softmax row is undefined, so no first step."""
    g = _keymasked_attention("blocks")
    with pytest.raises(DerivationError, match=r"query row 0 sees no key"):
        predict(g, ADAM, {**KEYMASK_BASE, "block": 2}, {"width": 1}, 2, 4)


def test_a_query_row_seeing_only_zero_values_is_rejected():
    """A supplied input whose first position is exactly zero: under the causal mask query row 0 sees only that position's
    zero value, so its attention output is exactly zero and has no correlation (rejected, not a NaN)."""
    import warnings

    from tensor_engine.step_constants import Stat
    from tensor_engine.use_kernels import Uses

    g = _attention_graph()
    d = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(ATTENTION_BASE, {}, {}))
    zero_first = Stat(1.0, uses=Uses(np.diag([0.0, 4 / 3, 4 / 3, 4 / 3]), 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(DerivationError, match=r"'attend'.*query row 0 sees only zero-value positions"):
            step_constants(model, ADAM, batch=4, seq_len=4, input_stats={"x": zero_first}, betas=DEFAULT_BETAS)


def test_scores_joined_along_keys_are_rejected():
    """Two windowed score parts concatenated along the keys (the second part's keys and values zero at init, so the concat
    itself passes): one softmax over parts of different score laws is not the score-row law."""
    g = Graph()
    positions, width, head, classes = g.dim("positions"), g.dim("width", width=1), g.dim("head"), g.dim("classes")
    h = g.linear(g.input("x", positions, encoding="dense"), width, "W_in")
    q = g.linear(h, head, "W_q")
    parts = [g.keymask(g.contract(q, g.linear(h, head, f"W_k{i}", zero_init=i == 1), over=head, name=f"s{i}"),
                       f"near{i}", "window", count=2) for i in range(2)]
    probs = g.softmax(g.concat(parts, (), "scores", along="positions"), "probs", mask="none")
    values = g.concat([g.linear(h, head, f"W_v{i}", zero_init=i == 1) for i in range(2)], (head,), "values",
                      along="positions")
    g.loss(g.linear(g.attend(probs, values, "attended"), classes, "W_out"), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match=r"scores joined along keys from several parts"):
        predict(g, ADAM, {"positions": 4, "width": 8, "head": 4, "classes": 3}, {"width": 1}, 2, 4)


def _rectangular_attention(cap=False, query_extent=None, keys=6):
    """Unmasked attention of ``query`` positions (extent ``query_extent`` if given) over ``keys`` memory positions; ``cap``: a
    tanh soft cap on the scores before the softmax."""
    g = Graph()
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x = g.input("query", width, encoding="dense")
    if query_extent is not None:
        g.position_extents[("query", 1)] = (query_extent, Mono())
    memory = g.input("memory", width, encoding="dense")
    g.position_extents[("memory", 1)] = (keys, Mono())
    count = ("input", "memory", 1)
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(memory, head, "W_k"), over=head, name="scores", key_count=count)
    if cap:
        scores = g.act(scores, "tanh", "capped")
    probs = g.softmax(scores, "probs", mask="none", key_count=count)
    g.loss(g.linear(g.attend(probs, g.linear(memory, head, "W_v"), "attended", key_count=count), classes, "W_out"),
           CROSS_ENTROPY)
    return g


def test_a_capped_score_needs_equal_query_and_key_extents():
    """Without softmax row moments the key gradient's per-key profile is derived only for equal extents: a soft cap over
    unequal ones is rejected; over equal ones the query and key projections (inputs of one law, same init) get equal
    gradients."""
    base = {"width": 8, "head": 8, "classes": 4}
    with pytest.raises(DerivationError, match=r"4 queries and 12 keys.*per-key profile is not derived"):
        predict(_rectangular_attention(cap=True, keys=12), ADAM, base, {}, 4, 4)
    backward = predict(_rectangular_attention(cap=True, keys=4), ADAM, base, {}, 4, 4).backward
    assert backward["W_k"][-1] > 0 and backward["W_k"][-1] == pytest.approx(backward["W_q"][-1], rel=1e-12)


def test_attention_queries_at_another_extent_than_the_loss_length_are_rejected():
    """The forward moments are taken at the loss length: queries of another extent have no first step."""
    base = {"width": 8, "head": 8, "classes": 4}
    with pytest.raises(DerivationError, match=r"query count from the loss length \(4\), so 6 queries have no forward moments"):
        predict(_rectangular_attention(query_extent=6, keys=4), ADAM, base, {}, 4, 4)


def test_sink_attention_has_first_step_constants():
    """Measured in tests/test_first_step_softmaxes.py; here: every parameter, the sink included, gets a gain."""
    from tensor_engine.primitives.sink_softmax import SINK_ROWS, conformance_graph
    sc = predict(conformance_graph(), ADAM, {"feats": 8, "d": 8, "heads": 2, "head_dim": 4, "classes": 3}, {"width": 1},
                 2, 4)
    assert {name for name, _ in sc.params} == {"W_in", "W_q", "W_k", "W_v", "W_out", "sink"}
    assert all(math.isfinite(p.gain) and p.gain > 0 for p in sc.params.values())
    assert SINK_ROWS in sc.rules_stated


def _block_local(queries, keys, size):
    """Block-local visibility: query t sees the keys of its own block of ``size`` (blocks aligned at the start)."""
    return np.arange(queries)[:, None] // size == np.arange(keys)[None, :] // size


# name -> (queries, keys) visible-key matrix: square and rectangular causal (both orientations; with more keys than queries
# the last keys are seen by no row), unequal unmasked, a sliding window, and block-local
VISIBILITIES = {
    "causal": Visibility("causal").mask(4, 4),
    "none": Visibility("none").mask(4, 4),
    "causal_3x5": Visibility("causal").mask(3, 5),
    "causal_5x3": Visibility("causal").mask(5, 3),
    "none_3x5": Visibility("none").mask(3, 5),
    "window": Visibility("window", count=2).mask(5, 5),
    "blocks": _block_local(4, 4, 2),
}


def _covariance(rng, n):
    a = rng.standard_normal((n, n))
    return a @ a.T / n + np.eye(n)


@pytest.mark.parametrize("name", VISIBILITIES)
def test_attention_transports_a_query_covariance_as_p_t_lambda_p(name):
    """Dense reference: with uniform weights P (score RMS 0) the source-key covariance of dV = P^T g is P^T Lambda P, within a
    sequence and between two; the transported kernel is it over the mean source variance. A key no row sees gets none."""
    from tensor_engine.primitives.attend import ATTEND_DEGREE, _transport_uses
    from tensor_engine.primitives.softmax import row_law
    from tensor_engine.use_kernels import Uses

    visible = VISIBILITIES[name]
    t = len(visible)
    p = visible / visible.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(0)
    within, across = _covariance(rng, t), 0.3 * _covariance(rng, t)
    scale = np.diag(p.T @ within @ p).mean()
    kernel = _transport_uses(Uses(within, across), row_law(visible, 0.0, ATTEND_DEGREE), scale)
    np.testing.assert_allclose(kernel.within, p.T @ within @ p / scale, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(kernel.across_matrix, p.T @ across @ p / scale, rtol=0.0, atol=1e-12)
    unseen = ~visible.any(axis=0)
    assert (kernel.within[unseen] == 0).all() and (kernel.within[:, unseen] == 0).all()


@pytest.mark.parametrize("mask", ["causal", "none"])
def test_attention_output_correlation_is_a_correlation_in_floating_point(mask):
    """A ratio bounded by Cauchy-Schwarz stays in [-1, 1] after rounding (act's Mehler map rejects 1 + 1 ulp)."""
    from tensor_engine.primitives.attend import ATTEND_DEGREE, attend_output_correlation
    from tensor_engine.primitives.softmax import row_law

    visible = np.tril(np.ones((2, 2), dtype=bool)) if mask == "causal" else np.ones((2, 2), dtype=bool)
    for rho in (0.0, 0.18518131602307322, 0.5, 0.9, 1.0):
        value = np.full((2, 2), rho) + (1.0 - rho) * np.eye(2)
        for score_rms in (0.0, 0.5, 1.0):
            correlation, _ = attend_output_correlation(row_law(visible, score_rms, ATTEND_DEGREE), value)
            assert correlation.max() <= 1.0 and correlation.min() >= -1.0, (rho, score_rms, correlation)


def test_attention_output_correlation_of_a_non_correlation_raises():
    """Only rounding is absorbed: a value "correlation" of 1.5 is not one, and is refused rather than clipped."""
    from tensor_engine.primitives.attend import ATTEND_DEGREE, attend_output_correlation
    from tensor_engine.primitives.softmax import row_law

    law = row_law(np.tril(np.ones((2, 2), dtype=bool)), 0.0, ATTEND_DEGREE)
    with pytest.raises(ValueError, match="value_cov is not a covariance"):
        attend_output_correlation(law, np.array([[1.0, 1.5], [1.5, 1.0]]))


def test_first_step_runs_through_attention_layer_norm_and_an_activation():
    """The (sequence 4) correlation attention hands to the next activation's quadrature rounded to 1 + 1 ulp."""
    graph = Graph()
    vocab, d = graph.dim("vocab"), graph.dim("d_model", width=1)
    heads, head_dim, d_ff = graph.dim("heads", width=1), graph.dim("head_dim"), graph.dim("d_ff", width=1)
    h = graph.stream(graph.linear(graph.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    a = graph.norm(h, "ln_attn", kind="layer")
    q, k, v = (graph.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = graph.contract(q, k, over=head_dim, name="scores", scale=Mono.of(width=-1))
    o = graph.attend(graph.softmax(scores, "probs"), v, "attn")
    h = graph.residual(h, graph.linear(graph.reshape(o, (d,), "merge"), d, "W_o"), "res_attn")
    u = graph.act(graph.linear(graph.norm(h, "ln_mlp", kind="layer"), d_ff, "W_up"), "relu", name="act")
    h = graph.residual(h, graph.linear(u, d, "W_down"), "res_mlp")
    graph.loss(graph.linear(graph.norm(h, "ln_f", kind="layer"), vocab, "unembed"), CROSS_ENTROPY)
    base = {"vocab": 64, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    derivation = derive_for(graph, ADAM)
    torch.manual_seed(0)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM), Shape(base, {"width": 1.0, "depth": 1.0}, {"stream": 2}))
    constants = step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    assert all(math.isfinite(p.gain) and p.gain > 0 for p in constants.params.values())


def _centring(visible):
    """The centring projector Pi_t on each row's visible keys: (rows, keys, keys)."""
    m = visible.astype(float)
    return np.stack([np.diag(r) - np.outer(r, r) / r.sum() for r in m])


def _row_tensors(visible, score_rms, constant):
    """Per row, E p, E[p p], E[p p p] and E[p p p p] over the keys written out index tuple by index tuple from
    `softmax.row_moments` (a tuple's moment: its Gaussian keys' multiplicities and its count of constant keys)."""
    from tensor_engine.primitives.softmax import DEGREE, row_moments

    rows, keys = visible.shape
    out = [np.zeros((rows,) + (keys,) * r) for r in range(1, 5)]
    for t in range(rows):
        table = row_moments(int((visible[t] & ~constant).sum()), int((visible[t] & constant).sum()), score_rms,
                             DEGREE)
        for r, tensor in enumerate(out, 1):
            for index in itertools.product(np.flatnonzero(visible[t]), repeat=r):
                gaussian = collections.Counter(i for i in index if not constant[i])
                tensor[(t, *index)] = table[tuple(sorted(gaussian.values(), reverse=True)), int(constant[list(index)].sum())]
    return out


def _dense_pairs(visible, score_rms, values, constant):
    """D_tu (rows, rows, keys, keys) from `_row_tensors`: E[A_t V A_t] on the diagonal, E[A_t] V E[A_u] off it, for
    A = diag(p) - p p^T."""
    m1, m2, m3, m4 = _row_tensors(visible, score_rms, constant)
    rows, keys = visible.shape
    mean = np.einsum("ti,ij->tij", m1, np.eye(keys)) - m2
    pair = np.einsum("tab,bc,ucd->tuad", mean, values, mean)
    same = m2 * values - np.einsum("tijk,ik->tij", m3, values) - np.einsum("tijk,kj->tij", m3, values)
    pair[np.arange(rows), np.arange(rows)] = same + np.einsum("tijkl,kl->tij", m4, values)
    return pair


@pytest.mark.parametrize("name", VISIBILITIES)
def test_score_rows_are_the_centring_projectors_of_the_visible_keys(name):
    """The algebra of `ScoreRows.query` / `source` (`RowLaw.expect`: Moebius-weighted sums over index patterns) against a
    dense reference written out tuple by tuple from the same moment tables (`_dense_pairs`), with and without a constant
    key, for a random row correlation, values' covariance V, queries' covariance and per-position key / value variances
    (equicorrelated keys: the query side reads them at 1 - rho); at uniform weights (every visible key, Gaussian or
    constant, at 1 / n) a row of n keys gives the sum-zero block (n - 1) / n^3 (I - (11^T - I) / (n - 1)) (claim
    SOFTMAX_BACKWARD_SECOND_MOMENT at P = 1/n) and E[A_t] = Pi_t / n."""
    from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT

    visible = VISIBILITIES[name]
    queries, keys = visible.shape
    rng = np.random.default_rng(0)
    weights, values, query_cov = _covariance(rng, queries), _covariance(rng, keys), _covariance(rng, queries)
    key_variance, value_variance = rng.uniform(0.5, 1.5, keys), rng.uniform(0.5, 1.5, keys)
    formula = SOFTMAX_BACKWARD_SECOND_MOMENT.formula
    for constant in (np.zeros(keys, dtype=bool), np.arange(keys) == keys - 1):
        rows = dataclasses.replace(build_score_rows(visible, 1.5, formula, constant), values=values)
        traces = np.einsum("tuaa,a->tu", _dense_pairs(visible, 1.5, np.diag(value_variance), constant), key_variance)
        independent = ScoreClasses(np.ones(queries), constant, np.diag(key_variance))
        np.testing.assert_allclose(dataclasses.replace(rows, classes=independent, values=np.diag(value_variance)).query(
            weights), weights * traces, atol=1e-12)
        if not constant.any():              # a one-key row has no score gradient: every row at 1 - rho
            shared = ScoreClasses(np.ones(queries), constant, 0.6 * np.eye(keys) + 0.4)
            unit = np.einsum("tuaa->tu", _dense_pairs(visible, 1.5, np.diag(value_variance), constant))
            np.testing.assert_allclose(dataclasses.replace(rows, classes=shared, values=np.diag(value_variance)).query(
                weights), 0.6 * weights * unit, atol=1e-12)
        pairs = _dense_pairs(visible, 1.5, values, constant)
        np.testing.assert_allclose(rows.source(weights * query_cov), np.einsum("tu,tuac->ac", weights * query_cov, pairs),
                                   atol=1e-12)
        uniform = build_score_rows(visible, 0.0, formula, constant)
        n = visible.sum(axis=1)
        pi = _centring(visible) / n[:, None, None]
        expected = sum((k - 1) / k ** 3 * (np.diag(r) - (np.outer(r, r) - np.diag(r)) / (k - 1))
                       for r, k in zip(visible.astype(float), n) if k > 1)
        off = weights - np.diag(np.diag(weights))           # rows t != u only: E[A_t] V E[A_u] with V = I
        np.testing.assert_allclose(uniform.source(off), np.einsum("tab,tu,ubc->ac", pi, off, pi), atol=1e-12)
        np.testing.assert_allclose(uniform.source(np.eye(queries)), expected, atol=1e-12)
        np.testing.assert_allclose(np.diag(uniform.query(np.eye(queries))), (n - 1) / n ** 2, atol=1e-12)
    assert build_score_rows(np.ones((1, 1), dtype=bool), 0.0, formula) is None     # one key per row: nothing flows back


def _correlated_rows(a):
    """A non-equicorrelated covariance with strong correlations: (I + a a^T) / 2."""
    return (np.eye(len(a)) + np.outer(a, a)) / 2


@pytest.mark.parametrize("name", VISIBILITIES)
def test_score_rows_match_the_softmax_backward_under_their_law(name):
    """Monte Carlo of the shipped softmax's backward (autograd through `softmax.softmax` of the scores with the invisible
    keys at -inf, as a keymask leaves them) under the stated law: Gaussian scores independent across query rows, weight
    gradients dP_ts = dO_t . v_s with dO's rows correlated by a non-equicorrelated Lambda. The query gradient
    Sum_s dS_ts k_s (independent keys and values, score RMS 2) has `ScoreRows.query`'s covariance; the key gradient
    Sum_t dS_ts q_t (correlated queries) has `ScoreRows.source`'s for values with a common part (exchangeable V) at score
    RMS 2 and a non-exchangeable V at uniform weights and at score RMS 3. Diagonal and off-diagonal parts within 3% of
    their own norms; a key no row sees gets exactly zero. This checks the algebra under the stated law, not executed
    attention, and guards the cross-row term."""
    from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    from tensor_engine.primitives.softmax import softmax
    from tensor_engine.use_kernels import equicorrelated

    visible = VISIBILITIES[name]
    queries, keys = visible.shape
    n, d, c = 200000, 8, 4
    gen = torch.Generator().manual_seed(0)
    weights = _correlated_rows(np.linspace(1.1, 0.7, queries))
    skewed_values = _correlated_rows(np.linspace(1.4, 0.4, keys))
    query_cov = 0.7 * np.eye(queries) + 0.3

    def correlated(cov, *shape):
        z = torch.randn(n, len(cov), *shape, generator=gen, dtype=torch.float64)
        return torch.einsum("tu,nu...->nt...", torch.tensor(np.linalg.cholesky(cov)), z)

    def score_gradient(score_rms, value_cov):
        scores = (score_rms * torch.randn(n, queries, keys, generator=gen, dtype=torch.float64)).requires_grad_()
        masked = scores.masked_fill(~torch.tensor(visible), float("-inf"))
        d_probs = torch.einsum("ntd,nsd->nts", correlated(weights, d), correlated(value_cov, d)) / d ** 0.5
        (softmax(masked.unsqueeze(-1), "none").squeeze(-1) * d_probs).sum().backward()
        return scores.grad

    def rows(score_rms, values=None):
        return dataclasses.replace(build_score_rows(visible, score_rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula),
                                   values=values)
    checks = [(torch.einsum("nts,nsc->ntc", score_gradient(2.0, np.eye(keys)),
                            torch.randn(n, keys, c, generator=gen, dtype=torch.float64)), rows(2.0).query(weights))]
    for score_rms, values in ((2.0, equicorrelated(keys, 0.36)), (0.0, skewed_values), (3.0, skewed_values)):
        dk = torch.einsum("nts,ntc->nsc", score_gradient(score_rms, values), correlated(query_cov, c))
        assert (dk[:, ~visible.any(axis=0)] == 0).all()
        checks.append((dk, rows(score_rms, values).source(weights * query_cov)))
    for executed, predicted in checks:
        measured = (torch.einsum("ntc,nuc->tu", executed, executed) / (n * c)).numpy()
        off = ~np.eye(len(measured), dtype=bool)
        for part in (~off, off):
            assert np.linalg.norm(predicted[part] - measured[part]) <= 0.03 * np.linalg.norm(measured[part]), (
                predicted, measured)


ATTENTION_BASE = {"width": 8, "head": 8, "classes": 4}
SKEWED_TARGETS = DataLaw(targets=(0.7, 0.1, 0.1, 0.1))     # a shared loss gradient: the loss kernel is not the identity
# UNVERIFIED: the signal-covariance model's error relative to each measured matrix (`softmax.SCORE_ROWS`). The measured
# deficit grows with T (1800 seeds, findings 2026-10-24). With three jackknife standard errors added (3-9% of the
# within-sequence matrix's norm for W_q and W_k), the effective within budget is 20-35% for them, 13-17% for W_v.
UNVERIFIED_SIGNAL_BUDGET = 0.10  # budget: the signal-covariance model's error, unverified (findings 2026-11-06)
SIGNAL_SEEDS = 1800
SIGNAL_SEED_POOL = hashed_seeds(SIGNAL_SEEDS, SIGNAL_SEED_BLOCK)


def _with_zero_slot(g, projected, label, suffix):
    """``projected`` with one zero position appended: a slice of its first position, zeroed, concatenated along the
    positions (the frontend's trace of nn.MultiheadAttention's add_zero_attn)."""
    token = g.slice(projected, projected.dims, f"{label}_slot_source{suffix}", position_index=(1, slice(0, 1)))
    return g.concat([projected, g.zero(token, f"{label}_slot{suffix}")], projected.dims, f"{label}_appended{suffix}",
                    along="positions")


def _attention_graph(mask="causal", lookup=False, layers=1, keys=None, window=None, zero_slot=False, key_bias=False,
                     zero_query=False, readout_scale=1.0):
    """Square attention on a dense input (or a lookup of a 4-token vocabulary), ``layers`` attention layers (the last one's
    projections are W_q, W_k, W_v; earlier ones are suffixed with their index and mixed back to the width by W_o).
    ``keys``: the keys and values come from a second dense input ``memory`` of that many positions (one layer);
    ``window``: a sliding window of that many keys, on top of an unmasked softmax;
    ``zero_slot``: one zero key and value position appended to each layer's keys and values, as the frontend traces
    nn.MultiheadAttention(add_zero_attn=True) (a slice of the projection's first position, zeroed, concatenated);
    ``key_bias``: a randomly initialised bias shared across keys. ``zero_query`` starts every query map at zero;
    ``readout_scale`` scales the final logits."""
    g = Graph()
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x = g.linear(g.input("x", g.dim("vocab"), encoding="one_hot"), width, "emb") if lookup else g.input(
        "x", width, encoding="dense")
    memory, count = None, None
    if keys is not None:
        memory, count = g.input("memory", width, encoding="dense"), ("input", "memory", 1)
        g.position_extents[("memory", 1)] = (keys, Mono())
    if zero_slot:
        if window is not None:
            raise ValueError("a zero slot is appended to unwindowed keys only")
        count = ("add", count, 1)           # the keys' count: the sequence length (None) or the memory's, plus the slot
    for layer in range(layers):
        suffix = "" if layer == layers - 1 else str(layer)
        q = g.linear(x, head, "W_q" + suffix, zero_init=zero_query)
        k, v = (g.linear(x if memory is None else memory, head, name + suffix) for name in ("W_k", "W_v"))
        if key_bias:
            k = g.bias(k, "b_k" + suffix, zero_init=False)
        if zero_slot:
            k, v = (_with_zero_slot(g, t, label, suffix) for t, label in ((k, "k"), (v, "v")))
        scores = g.contract(q, k, over=head, name="scores" + suffix, key_count=count)
        if window is not None:
            scores, mask = g.keymask(scores, "window" + suffix, "window", count=window), "none"
        probs = g.softmax(scores, "probs" + suffix, mask=mask, key_count=count)
        x = g.attend(probs, v, "attended" + suffix, key_count=count)
        if layer < layers - 1:
            x = g.linear(x, width, "W_o" + suffix)
    logits = g.linear(x, classes, "W_out")
    if readout_scale != 1.0:
        logits = g.scale(logits, Mono(), "logits", base_factor=readout_scale)
    g.loss(logits, CROSS_ENTROPY)
    return g


# name -> (graph keywords, base sizes, positions)
SIGNAL_CASES = {
    "T4": ({}, ATTENTION_BASE, 4),
    "T8": ({}, ATTENTION_BASE, 8),
    "T16": ({}, ATTENTION_BASE, 16),
    "unmasked": ({"mask": "none"}, ATTENTION_BASE, 4),
    "head32": ({}, {**ATTENTION_BASE, "head": 32}, 4),
    "lookup": ({"lookup": True}, {**ATTENTION_BASE, "vocab": 4}, 4),
    "two_layer": ({"layers": 2}, ATTENTION_BASE, 4),
    "T4_w32": ({}, {**ATTENTION_BASE, "width": 32, "head": 32}, 4),
    "causal_4q_6k": ({"keys": 6}, ATTENTION_BASE, 4),         # torch's top-left tril: the last two keys are never visible
    "causal_6q_4k": ({"keys": 4}, ATTENTION_BASE, 6),
    "cross_4q_6k": ({"mask": "none", "keys": 6}, ATTENTION_BASE, 4),
    "window3_T8": ({"mask": "none", "window": 3}, ATTENTION_BASE, 8),
    "window3_4q_6k": ({"mask": "none", "window": 3, "keys": 6}, ATTENTION_BASE, 4),
    "window3_6q_4k": ({"mask": "none", "window": 3, "keys": 4}, ATTENTION_BASE, 6),
    "zero_slot_T4": ({"mask": "none", "zero_slot": True}, ATTENTION_BASE, 4),
    "zero_slot_cross_4q_6k": ({"mask": "none", "keys": 6, "zero_slot": True}, ATTENTION_BASE, 4),
    "key_bias": ({"mask": "none", "key_bias": True}, ATTENTION_BASE, 4),
}
# UNVERIFIED: the per-entry gradient mean square's budget for the `softmax.SCORE_ROWS` error, set after measuring, not
# derived (todo "Bound SCORE_ROWS's error"). Inside it (1800 seeds): W_q 0.96 lookup; W_k 0.98-1.01 and W_v 0.84-0.99
# below T = 16 (`test_attention_mask_signals`, 10,000 seeds: W_q 0.82 for a window over 8 keys, the slots 0.82-1.00).
# In this file a cell outside it, or within its sampling margin (`sampling_sds`) of its edge (where a budget check would
# pass a regression of that size), is pinned two-sided (`OPEN_RMS`, `_check_rms`), T = 8 at every projection; the mask
# file pins by its own calibrated rule (all listed in `tests/known_misses.py`).
UNVERIFIED_RMS_BUDGET = 0.20


def _predict_fresh(case, data, batch, keywords):
    base_keywords, base, seq = SIGNAL_CASES[case]
    return predict(_attention_graph(**{**base_keywords, **dict(keywords)}), ADAM, base, {}, batch, seq, data=data)


_predicted = cached.copied(_predict_fresh)
_predictions_patched = False


def _fresh_predictions(monkeypatch):
    """Makes `_predict_case` skip the cache until the test ends: for a test that patches what the prediction reads."""
    monkeypatch.setattr(sys.modules[__name__], "_predictions_patched", True)


def _predict_case(case, data=None, batch=4, keywords=None):
    """The engine's prediction for ``case`` (cached unless `_fresh_predictions`); ``keywords``: graph keywords overriding
    the case's."""
    compute = _predict_fresh if _predictions_patched else _predicted
    return compute(case, data, batch, tuple(sorted((keywords or {}).items())))


SIGNAL_BATCH = 4
SEEDS_PER_PASS = 128


def _position_covariance_sums(signal, same):
    gram = np.einsum("sbth,scuh->sbctu", signal, signal) / signal.shape[-1]
    return np.stack([gram[:, same].sum(axis=1), gram[:, ~same].sum(axis=1)])


@cached.cache
def _executed_covariance_sums(data, case, seeds):
    """Per-seed position covariance sums within and across sequences at the three attention projections."""
    from tensor_engine.validate import measure_signals_batched

    keywords, base, seq = SIGNAL_CASES[case]
    graph = _attention_graph(**keywords)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    parts = {name: [] for name in ("W_q", "W_k", "W_v")}
    same = np.eye(SIGNAL_BATCH, dtype=bool)
    for start in range(0, len(seeds), SEEDS_PER_PASS):
        signals = measure_signals_batched(graph, ADAM, base, {}, batch=SIGNAL_BATCH, seq=seq,
                                          seeds=seeds[start:start + SEEDS_PER_PASS], data=data, derivation=derivation)
        for name, chunks in parts.items():
            chunks.append(_position_covariance_sums(signals[name][0], same))
        del signals
    return {name: np.concatenate(chunks, axis=1) for name, chunks in parts.items()}


@cached.cache
def _executed_covariances(name, data, case, seeds):
    """The executed backward signal's within- and between-sequence position covariances per entry at ``name``'s output,
    per seed: arrays (seed, seq, seq)."""
    within, across = _executed_covariance_sums(data, case, seeds)[name]
    return within / SIGNAL_BATCH, across / (SIGNAL_BATCH * (SIGNAL_BATCH - 1))


@cached.cache
def _pooled_leave_groups_out(name, laws, case, seeds):
    """The executed covariances at ``name``'s output pooled (unit mean variance, a pair per law in ``laws``) over all
    seeds and with each of 50 consecutive seed groups left out: ``(all, [leave-out ...])``."""
    covariances = [_executed_covariances(name, data, case, seeds) for data in laws]
    count = len(covariances[0][0])

    def pooled(keep):
        out = []
        for within, across in covariances:
            w, a = within[keep].mean(axis=0), across[keep].mean(axis=0)
            scale = np.diag(w).mean()
            out += [w / scale, a / scale]
        return out
    groups = np.array_split(np.arange(count), 50)
    return pooled(np.arange(count)), [pooled(np.setdiff1d(np.arange(count), g)) for g in groups]


def _executed_signal_kernels(name, *laws, case="T4"):
    """``jackknife(stat)``: ``stat(within, across, ...)`` on the executed covariances at ``name``'s output (unit mean
    variance), one pair per law in ``laws`` (default skewed; None: i.i.d.), and its leave-50-groups-out standard error over
    the same seeds for every law."""
    everything, leave_outs = _pooled_leave_groups_out(name, laws or (SKEWED_TARGETS,), case, SIGNAL_SEED_POOL)

    def jackknife(stat):
        leave_out = np.array([stat(*pooled) for pooled in leave_outs])
        return stat(*everything), leave_out.std(axis=0) * np.sqrt(len(leave_outs) - 1)
    return jackknife


def _assert_matches_executed(engine, jackknife, parts=("within", "across")):
    """The engine's normalised within- and between-sequence covariances against the executed ones, each separately: its
    Frobenius distance is within the model-error budget of that matrix plus its sampling margin (`norm_sds`, the parts
    checked the comparisons)."""
    measured, error = jackknife(lambda within, across: np.stack([within, across]))
    k = norm_sds(len(parts))
    for part, predicted in enumerate((engine.within, engine.across_matrix)):
        if ("within", "across")[part] not in parts:
            continue
        budget = UNVERIFIED_SIGNAL_BUDGET * np.linalg.norm(measured[part]) + k * np.linalg.norm(error[part])
        distance = np.linalg.norm(predicted - measured[part])
        assert distance <= budget, (("within", "across")[part], distance, budget, predicted, measured[part])


OPEN_PARTS = listed("square signal kernel open parts")     # (name, law, part), not compared


def _kernel_parts(name, data):
    """The kernel parts of ``name``'s gradient checked at ``data``: all but the listed open ones (pinned by
    `test_the_query_gradients_between_sequence_part_is_an_open_finite_width_term`)."""
    law = "skewed" if data is SKEWED_TARGETS else "iid"
    return tuple(part for part in ("within", "across") if (name, law, part) not in OPEN_PARTS)


@pytest.mark.slow
@pytest.mark.parametrize("name,field,data", [("W_v", "uses", SKEWED_TARGETS), ("W_v", "loss_kernel", SKEWED_TARGETS),
                                             ("W_v", "uses", None), ("W_k", "uses", SKEWED_TARGETS),
                                             ("W_k", "loss_kernel", SKEWED_TARGETS), ("W_k", "uses", None),
                                             ("W_q", "uses", SKEWED_TARGETS), ("W_q", "loss_kernel", SKEWED_TARGETS),
                                             ("W_q", "uses", None)])
def test_square_attention_signal_kernels_match_the_executed_backward_signals(name, field, data):
    """The value gradient is Sum_t p_ts g_t (the query signals transported by P), the key and query gradients Sum_t dS_ts q_t
    and Sum_s dS_ts k_s (the softmax rows' second moments, `softmax.ScoreRows`): the engine's kernels against the executed
    covariance, at a skewed target law (a shared loss gradient) where the attention output's kernel is far from any of them,
    and at the i.i.d. law (where uses and loss kernel coincide)."""
    delta = _predict_case("T4", data).params[(name, 0)].law.delta
    _assert_matches_executed(getattr(delta, field), _executed_signal_kernels(name, data), _kernel_parts(name, data))


@pytest.mark.slow
@pytest.mark.parametrize("case,data", [("T8", None), ("T8", SKEWED_TARGETS), ("unmasked", None), ("head32", None)],
                         ids=["T8-iid", "T8-skewed", "unmasked", "head32"])
@pytest.mark.parametrize("name", ["W_q", "W_k", "W_v"])
def test_signal_kernels_hold_across_lengths_masks_and_head_widths(case, data, name):
    """Independent operands (a dense input): eight positions, no mask, a wider head. Correlated operands (a lookup of a
    4-token vocabulary, a second attention layer) are open: W_v's kernel is 11-18% off there (todo P0.10.3)."""
    delta = _predict_case(case, data).params[(name, 0)].law.delta
    _assert_matches_executed(delta.uses, _executed_signal_kernels(name, data, case=case), _kernel_parts(name, data))


@pytest.mark.slow
def test_the_query_gradients_between_sequence_part_is_an_open_finite_width_term():
    """Pins the listed open part (`OPEN_PARTS`): at the skewed law W_q's executed between-sequence covariance is not the
    engine's zero at width 8 (the keys and values share each position's input, so for fixed weights dq has a mean
    W_k C W_v^T m along the shared loss gradient m), and it shrinks like 1 / width (width 32: under a quarter)."""
    norms, errors = {}, {}
    for case in ("T4", "T4_w32"):
        measured, error = _executed_signal_kernels("W_q", SKEWED_TARGETS, case=case)(lambda w, a: a)
        norms[case], errors[case] = np.linalg.norm(measured), np.linalg.norm(error)
        assert np.allclose(_predict_case(case, SKEWED_TARGETS).params[("W_q", 0)].law.delta.uses.across_matrix, 0.0)
    assert norms["T4"] > 3 * errors["T4"] and norms["T4_w32"] < norms["T4"] / 3, (norms, errors)


# (case, name) -> the engine-over-executed per-entry mean square, outside `UNVERIFIED_RMS_BUDGET` or within its sampling
# margin of its edge
OPEN_RMS = listed("square signal rms pins")


def _check_rms(case, name):
    """The cell's check: a pinned ratio (`OPEN_RMS`) within its sampling margin (`sampling_sds`) both ways, else at
    least that margin inside `UNVERIFIED_RMS_BUDGET` around one."""
    ratio, error = _rms_ratio(case, name)
    margin = sampling_sds(SIGNAL_SEEDS, 1) * error
    if (case, name) in OPEN_RMS:
        assert abs(ratio - OPEN_RMS[case, name]) <= margin, (ratio, error)
    else:
        assert abs(ratio - 1) + margin <= UNVERIFIED_RMS_BUDGET, (
            f"outside the budget or within its sampling margin of its edge: a regression, or an open cell to pin with "
            f"its reason: {ratio, error}")


@pytest.mark.slow
@pytest.mark.parametrize("case,name", [(c, n) for c in ("T4", "lookup", "two_layer", "key_bias")
                                       for n in ("W_q", "W_k", "W_v") if (c, n) not in OPEN_RMS])
def test_signal_rms_matches_the_executed_backward_signals(case, name):
    """The per-entry mean square of the gradient at each projection's output (optimizer-independent) against the
    executed one, at least the sampling margin (`sampling_sds`) inside `UNVERIFIED_RMS_BUDGET`: independent operands,
    repeated tokens, a second attention layer's correlated operands, and keys sharing a random bias (equicorrelated:
    read through their centred part, `softmax.centred_share`)."""
    _check_rms(case, name)


@pytest.mark.slow
@pytest.mark.parametrize("case,name", OPEN_RMS)
def test_pins_the_open_rms_deficits(case, name):
    """Pins the open RMS errors (`OPEN_RMS`), both ways."""
    _check_rms(case, name)


def _rms_ratio(case, name):
    """The engine's per-entry gradient mean square at ``name``'s output over the executed one, and its standard error."""
    executed = np.array([np.diag(w).mean() for w in _executed_covariances(name, None, case, SIGNAL_SEED_POOL)[0]])
    ratio = _predict_case(case).backward[name][-1] / executed.mean()
    return ratio, ratio * executed.std() / np.sqrt(len(executed)) / executed.mean()


@pytest.mark.slow
@pytest.mark.parametrize("name,recorded", sorted({**listed("square t8 rms pins"), "W_k": 0.980}.items()))
def test_pins_the_open_t8_rms_deficit(name, recorded):
    """Pins the open T = 8 RMS deficit: the engine-over-executed per-entry mean square stays at its listed value within
    its sampling margin (`sampling_sds`), both ways, so a fix or a further degradation shows. Its own rule: every
    projection is pinned at its executed ratio at the pool, inside the budget or not (W_k always was)."""
    ratio, error = _rms_ratio("T8", name)
    assert abs(ratio - recorded) <= sampling_sds(SIGNAL_SEEDS, 1) * error, (ratio, error)


SCORE_ROWS_SOURCE = ScoreRows.source        # the shipped laws, for mutants built on them
SCORE_ROWS_ACROSS = ScoreRows._across


def _query_through_correlated_operands(rows, weights):
    """The rejected query law: the rows' covariance through the values' position covariance V and the keys' (taken equal to
    V, both projections of one input), tr(D_tu K) at K = V."""
    return weights * rows._traces(rows.values, rows.values)


@pytest.mark.slow
@pytest.mark.parametrize("name,target,mutant", [
    ("W_q", "query", _query_through_correlated_operands),
    ("W_k", "source", lambda rows, weights: SCORE_ROWS_SOURCE(dataclasses.replace(rows, values=None), weights)),
], ids=["query-through-correlated-operands", "key-without-value-covariance"])
def test_signal_rms_mutants_fail_on_correlated_operands(monkeypatch, name, target, mutant):
    """The query side through the operands' mean correlations (3x low executed: the keys and the score gradient share each
    position's input) and the key side without the values' covariance (1.6x high) fail the two-layer RMS check (their
    pins)."""
    monkeypatch.setattr(ScoreRows, target, mutant)
    _fresh_predictions(monkeypatch)
    with pytest.raises(AssertionError):
        _check_rms("two_layer", name)


def _assert_shared_matches_executed(shared, name, data, iid_mixing, case="T4"):
    """`Coherence.shared` against the same formula (`use_kernels.coherence`) on the executed covariances at ``data``: this
    tests the covariances the engine feeds it, not the formula (the weight's inputs: independent positions, as many as the
    executed signal has). The Jacobian's Gram matrix is the i.i.d. law's when
    ``iid_mixing`` (W_v, W_q: their Jacobians read the attention output's), else the loss kernel (W_k)."""
    from tensor_engine.use_kernels import Uses, coherence

    within, _ = _executed_covariances(name, data, case, SIGNAL_SEED_POOL)
    positions = within.shape[-1]

    def formula(within, across, *iid):
        kernel = Uses(within, across)
        mixing = Uses(*iid) if iid else None
        return coherence(Uses(np.eye(positions), 0.0), kernel, 4, mixing=mixing, inputs=ATTENTION_BASE["width"], gamma=kernel).shared
    laws = (data, None) if iid_mixing else (data,)
    measured, error = _executed_signal_kernels(name, *laws, case=case)(formula)
    assert abs(shared - measured) <= UNVERIFIED_SIGNAL_BUDGET * measured + bands.z() * error, (shared, measured, error)


@pytest.mark.slow
def test_square_attention_key_step_coherence_matches_the_executed_signals():
    result = predict(_attention_graph(), ADAM, ATTENTION_BASE, {}, 4, 4, data=SKEWED_TARGETS)
    _assert_shared_matches_executed(result.params[("W_k", 0)].law.coherence.shared, "W_k", SKEWED_TARGETS, False)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["W_v", "W_q"])
@pytest.mark.parametrize("data", [SKEWED_TARGETS, None], ids=["skewed", "iid"])
def test_square_attention_value_and_query_step_coherence_match_the_executed_signals(name, data):
    result = predict(_attention_graph(), ADAM, ATTENTION_BASE, {}, 4, 4, data=data)
    _assert_shared_matches_executed(result.params[(name, 0)].law.coherence.shared, name, data, True)


def test_position_wise_ops_pass_the_score_classes_on(monkeypatch):
    """The score classes ride on the forward `Stat` (`Stat.score_classes`): a unit scale between the contraction and the
    softmax (a traced 1/sqrt(d) at d = 1) and an eval-mode dropout between the softmax and the attend leave every first-step
    statistic of a zero-slot graph unchanged, and those differ from the graph's without classes (the zero slot read as a
    Gaussian key)."""
    def graph(scale, drop):
        g = Graph()
        width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
        x = g.input("x", width, encoding="dense")
        count = ("add", None, 1)
        k, v = (_with_zero_slot(g, g.linear(x, head, f"W_{label}"), label, "") for label in "kv")
        scores = g.contract(g.linear(x, head, "W_q"), k, over=head, name="scores", key_count=count)
        if scale:
            scores = g.scale(scores, Mono(), "scaled")
        probs = g.softmax(scores, "probs", mask="none", key_count=count)
        if drop:
            probs = g.dropout(probs, 0.1, name="dropped")
        g.loss(g.linear(g.attend(probs, v, "attended", key_count=count), classes, "W_out"), CROSS_ENTROPY)
        return g

    def first_step(scale, drop):
        g = graph(scale, drop)
        d = derive_for(g, ADAM, init_independent_of=("depth",))
        model = GraphModel(g, d, parameterize(d, ADAM), Shape(ATTENTION_BASE, {}, {})).eval()
        return step_constants(model, ADAM, batch=4, seq_len=4, betas=DEFAULT_BETAS)

    plain = first_step(False, False)
    for scale, drop in ((True, False), (False, True), (True, True)):
        passed = first_step(scale, drop)
        assert passed.forward["probs"][0].score_classes is not None
        assert plain.params.keys() == passed.params.keys()
        for key, step in plain.params.items():
            assert passed.params[key].law.delta.rms == pytest.approx(step.law.delta.rms, rel=1e-12), key
            np.testing.assert_allclose(passed.params[key].law.delta.uses.within, step.law.delta.uses.within, rtol=1e-12)
    from tensor_engine.primitives import contract
    monkeypatch.setattr(contract, "_score_classes", lambda *args: None)
    classless = first_step(True, True).params[("W_v", 0)].law.delta.rms
    assert abs(classless / plain.params[("W_v", 0)].law.delta.rms - 1) > 0.05


def test_each_depth_instance_carries_its_own_score_classes():
    """An attention block repeated over two layers of a residual stream: each (op, layer) instance's scores carry the
    classes of that layer's operands (layer 0: independent positions, none; layer 1: keys correlated through the first
    attention's write) and its softmax weights the same object, so no layer reads another's."""
    g = Graph()
    width, head, classes = g.dim("width", width=1), g.dim("head"), g.dim("classes")
    x = g.stream(g.input("x", width, encoding="dense"), "stream", depth=Mono.of(depth=1))
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(x, head, "W_k"), over=head, name="scores")
    attended = g.attend(g.softmax(scores, "probs", mask="none"), g.linear(x, head, "W_v"), "attended")
    g.loss(g.linear(g.residual(x, g.linear(attended, width, "W_o"), "write", scale=Mono()), classes, "W_out"),
           CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    model = GraphModel(g, d, parameterize(d, ADAM), Shape(ATTENTION_BASE, {"depth": 1, "width": 1}, {"stream": 2}))
    result = step_constants(model, ADAM, batch=4, seq_len=4, betas=DEFAULT_BETAS)
    first, second = (stat.score_classes for stat in result.forward["scores"])
    assert first is None and second is not None and not np.allclose(second.keys, np.diag(np.diag(second.keys)))
    assert all(p.score_classes is s.score_classes for p, s in zip(result.forward["probs"], result.forward["scores"]))
    assert {("W_q", 0), ("W_q", 1)} <= result.params.keys()


def test_scores_read_by_two_softmaxes_merge_without_row_moments():
    """Two softmaxes reading one score tensor: their merged gradient carries no row moments, so dense operands take the
    stated independent rows and a zero slot's classes reject, naming the merge. (Growing widths and a projection per
    read: the two reads share their scores and values, so summed directly they are correlated operands.)"""
    from tensor_engine.primitives.contract import INDEPENDENT_ROWS

    def graph(slot):
        g = Graph()
        width, head, classes = g.dim("width", width=1), g.dim("head", width=1), g.dim("classes")
        x = g.input("x", width, encoding="dense")
        count = ("add", None, 1) if slot else None
        k, v = (g.linear(x, head, f"W_{label}") for label in "kv")
        if slot:
            k, v = (_with_zero_slot(g, t, label, "") for t, label in ((k, "k"), (v, "v")))
        scores = g.contract(g.linear(x, head, "W_q"), k, over=head, name="scores", key_count=count)
        read = [g.linear(g.attend(g.softmax(scores, f"p{i}", mask="none", key_count=count), v, f"a{i}",
                                  key_count=count), classes, f"W_out{i}") for i in range(2)]
        g.loss(g.add(*read, "summed"), CROSS_ENTROPY)
        return g
    assert INDEPENDENT_ROWS in predict(graph(False), ADAM, ATTENTION_BASE, {"width": 1}, 4, 4).stated
    with pytest.raises(DerivationError, match=r"no softmax row moments \(.*several readers' gradients merged\)"):
        predict(graph(True), ADAM, ATTENTION_BASE, {"width": 1}, 4, 4)


def test_attention_first_step_states_its_score_row_law():
    from tensor_engine.primitives.softmax import SCORE_ROWS
    from tensor_engine.primitives.contract import INDEPENDENT_ROWS
    stated = predict(_attention_graph(), ADAM, ATTENTION_BASE, {}, 2, 4).stated
    assert SCORE_ROWS in stated and INDEPENDENT_ROWS not in stated
    assert SCORE_ROWS not in predict(_attention_graph(), ADAM, ATTENTION_BASE, {}, 2, 1).stated   # no score rows
    assert SCORE_ROWS not in predict(mlp(), ADAM, {"in": 8, "hidden": 8, "out": 4}, {"width": 1.0}, 2, 1).stated


@pytest.mark.parametrize("case,expected", [
    ("zero_slot_T4", {"constant", "query"}), ("T4", {"masked"}), ("cross_4q_6k", {"query"}),
    ("causal_4q_6k", {"masked"}), ("window3_T8", {"masked"}), ("unmasked", {"query"})])
def test_the_rows_state_what_execution_leaves_unconfirmed_by_their_structure(case, expected):
    """`ScoreRows.unconfirmed`: the constant-key statement only with a zero slot; the query-correlation statement on
    rows seeing every key, the masked-row one otherwise, never both; none without score rows (one position, an MLP)."""
    from tensor_engine.primitives.softmax import (CONSTANT_KEY_UNCONFIRMED, MASKED_ROWS_UNCONFIRMED,
                                                  QUERY_CORRELATION_UNCONFIRMED)
    statements = {"constant": CONSTANT_KEY_UNCONFIRMED, "masked": MASKED_ROWS_UNCONFIRMED,
                  "query": QUERY_CORRELATION_UNCONFIRMED}
    stated = set(_predict_case(case).stated)
    assert {label for label, statement in statements.items() if statement in stated} == expected
    for silent in (predict(_attention_graph(), ADAM, ATTENTION_BASE, {}, 2, 1),
                   predict(mlp(), ADAM, {"in": 8, "hidden": 8, "out": 4}, {"width": 1.0}, 2, 1)):
        assert not set(statements.values()) & set(silent.stated)


@pytest.mark.slow
@pytest.mark.parametrize("data", [SKEWED_TARGETS, None], ids=["skewed", "iid"])
def test_the_query_gradient_must_not_have_independent_rows(monkeypatch, data):
    """Mutation: W_q's gradient with independent, equal query rows and the attention output's loss kernel (the rule before
    `ScoreRows.query`) fails the executed comparison of its covariance (the first row, one visible key, has none)."""
    from dataclasses import replace

    from tensor_engine.primitives.contract import Contract
    from tensor_engine.use_kernels import Uses

    original = Contract.first_step

    def independent_query_rows(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)

        def backward(g):
            query, key = rule.backward(g)
            return replace(query, uses=Uses(np.eye(query.uses.seq), 0.0), loss_kernel=g.loss_kernel), key
        return replace(rule, backward=backward)
    monkeypatch.setattr(Contract, "first_step", independent_query_rows)
    law = predict(_attention_graph(), ADAM, ATTENTION_BASE, {}, 4, 4, data=data).params[("W_q", 0)].law
    for field in ("uses", "loss_kernel"):
        with pytest.raises(AssertionError):
            _assert_matches_executed(getattr(law.delta, field), _executed_signal_kernels("W_q", data),
                                     _kernel_parts("W_q", data))


@pytest.mark.slow
def test_the_key_gradient_must_not_carry_the_query_axis_loss_kernel(monkeypatch):
    """Mutation: W_k keeping W_q's query-axis kernel, as before the source-axis transport, fails the executed comparison of
    its kernel and of its step's coherence."""
    from dataclasses import replace

    from tensor_engine.primitives.contract import Contract

    original = Contract.first_step

    def key_keeps_the_query_kernel(self, op, xs, y, sc):
        rule = original(self, op, xs, y, sc)

        def backward(g):
            query, key = rule.backward(g)
            return query, replace(key, loss_kernel=g.loss_kernel)
        return replace(rule, backward=backward)
    monkeypatch.setattr(Contract, "first_step", key_keeps_the_query_kernel)
    law = predict(_attention_graph(), ADAM, ATTENTION_BASE, {}, 4, 4, data=SKEWED_TARGETS).params[("W_k", 0)].law
    with pytest.raises(AssertionError):
        _assert_matches_executed(law.delta.loss_kernel, _executed_signal_kernels("W_k"))
    with pytest.raises(AssertionError):
        _assert_shared_matches_executed(law.coherence.shared, "W_k", SKEWED_TARGETS, False)


def _without_cross_rows(rows, *args):
    return 0 * SCORE_ROWS_ACROSS(rows, *args)


@pytest.mark.slow
@pytest.mark.parametrize("name,module,function,mutant,data,case", [
    ("W_v", "attend", "attend_value_covariance", lambda law, corr: np.array(corr), SKEWED_TARGETS, "T4"),
    ("W_v", "attend", "attend_value_covariance", lambda law, corr: np.array(corr), None, "T4"),
    ("W_v", "attend", "attend_between_sequence_covariance", lambda law, corr: np.zeros(law.visible.shape[1:] * 2),
     SKEWED_TARGETS, "T4"),
    ("W_k", "softmax", "ScoreRows.source", lambda rows, weights: _plain_sum_zero(len(weights)), SKEWED_TARGETS, "T4"),
    ("W_k", "softmax", "ScoreRows.source", lambda rows, weights: _plain_sum_zero(len(weights)), None, "T4"),
], ids=["value-identity-transport-skewed", "value-identity-transport-iid", "value-no-between-sequence",
        "key-plain-sum-zero-skewed", "key-plain-sum-zero-iid"])
def test_signal_kernel_mutants_fail_the_executed_comparison(monkeypatch, name, module, function, mutant, data, case):
    """Mutants of the rules: the value transport with identity weights (no P^T . P) or without its between-sequence part,
    and the key covariance as one sum-zero block over all keys (-1 / (T - 1) off the diagonal, ignoring the visible-key
    counts)."""
    import importlib
    target = importlib.import_module(f"tensor_engine.primitives.{module}")
    *owners, attribute = function.split(".")
    for owner in owners:
        target = getattr(target, owner)
    monkeypatch.setattr(target, attribute, mutant)
    _fresh_predictions(monkeypatch)
    delta = _predict_case(case, data).params[(name, 0)].law.delta
    with pytest.raises(AssertionError):
        _assert_matches_executed(delta.uses, _executed_signal_kernels(name, data, case=case), _kernel_parts(name, data))


@pytest.mark.slow
@pytest.mark.parametrize("case", ["T8", "T16"])
def test_the_query_sides_cross_row_term_is_resolved_executed(monkeypatch, case):
    """Paired: at the skewed law the query side without its cross-row term (D_tu = 0, t != u) is further from the executed
    within-sequence covariance than the shipped rule by more than three jackknife standard errors (T = 8: 29% against
    11%; T = 16: 40% against 20%)."""
    shipped = _predict_case(case, SKEWED_TARGETS).params[("W_q", 0)].law.delta.uses.within
    monkeypatch.setattr(ScoreRows, "_across", _without_cross_rows)
    _fresh_predictions(monkeypatch)
    mutant = _predict_case(case, SKEWED_TARGETS).params[("W_q", 0)].law.delta.uses.within
    excess, error = _executed_signal_kernels("W_q", SKEWED_TARGETS, case=case)(
        lambda within, across: np.linalg.norm(mutant - within) - np.linalg.norm(shipped - within))
    assert excess > 3 * error, (excess, error)


def _plain_sum_zero(t):
    from tensor_engine.use_kernels import equicorrelated
    return equicorrelated(t, -1.0 / (t - 1))


def test_weights_read_by_two_attends_merge_the_values_key_covariances(monkeypatch):
    """Softmax weights read by two attends, one over a 4-token lookup's values (key covariance 0.25 off the diagonal) and
    one over a dense input's (independent): the merged weight gradient's key covariance lies strictly between the two (the
    key side's rows read it, not either path's alone); `_total` weights each path's by its energy, like ``uses``, and refuses
    a merge where only some paths carry one."""
    from tensor_engine.step_constants import Stat, _total
    from tensor_engine.use_kernels import equicorrelated

    def graph(second):
        g = Graph()
        width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
        x = g.linear(g.input("x", g.dim("vocab"), encoding="one_hot"), width, "emb")
        q, k, v = (g.linear(x, head, name) for name in ("W_q", "W_k", "W_v"))
        probs = g.softmax(g.contract(q, k, over=head, name="scores"), "probs", mask="causal")
        out = g.attend(probs, v, "attended")
        logits = g.linear(out, classes, "W_out")
        if second:            # read out apart (a sum of the two attends, sharing their weights, has no first-step rule),
            # by a readout over a growing side, whose output reads none of its input's sources (`Linear.lineage`)
            values = g.dim("values", width=1)
            dense = g.linear(g.input("y", width, encoding="dense"), values, "W_v2")
            logits = g.add(logits, g.linear(g.attend(probs, dense, "attended2"), classes, "W_out2"), "sum")
        g.loss(logits, CROSS_ENTROPY)
        return g
    seen = []

    def spy(rows, weights):
        seen.append(rows.values)
        return SCORE_ROWS_SOURCE(rows, weights)
    monkeypatch.setattr(ScoreRows, "source", spy)
    for second in (False, True):
        predict(graph(second), ADAM, {**ATTENTION_BASE, "vocab": 4, "values": 8}, {}, 4, 4)
    alone, merged = seen[0][0, 1], seen[-1][0, 1]
    assert alone == pytest.approx(0.25) and 0 < merged < alone, (alone, merged)

    lookup, dense = equicorrelated(3, 0.25), np.eye(3)
    combined = _total([Stat(1.0, key_uses=lookup), Stat(2.0, key_uses=dense)]).key_uses
    np.testing.assert_allclose(combined, (1 * lookup + 4 * dense) / 5, atol=1e-12)
    with pytest.raises(ValueError, match="some carry a key_uses"):
        _total([Stat(1.0, key_uses=dense), Stat(1.0)])


def test_an_elementwise_map_of_the_scores_drops_the_softmax_row_structure():
    """A soft-cap (tanh) between the score contraction and the softmax: the gradient reaching the contraction is
    tanh'(s) dS, whose rows no longer sum to zero, so neither operand's gradient may take the softmax's row moments
    (`ScoreRows`); they fall back to independent rows."""
    g = Graph()
    width, head, classes = g.dim("width"), g.dim("head"), g.dim("classes")
    x = g.input("x", width, encoding="dense")
    q, k, v = (g.linear(x, head, name) for name in ("W_q", "W_k", "W_v"))
    capped = g.act(g.contract(q, k, over=head, name="scores"), "tanh", "capped")
    g.loss(g.linear(g.attend(g.softmax(capped, "probs", mask="causal"), v, "attended"), classes, "W_out"),
           CROSS_ENTROPY)
    from tensor_engine.primitives.contract import INDEPENDENT_ROWS
    from tensor_engine.primitives.softmax import SCORE_ROWS
    result = predict(g, ADAM, ATTENTION_BASE, {}, 4, 4)
    for name in ("W_q", "W_k"):
        np.testing.assert_allclose(result.params[(name, 0)].law.delta.uses.within, np.eye(4), atol=1e-12)
    assert INDEPENDENT_ROWS in result.stated and SCORE_ROWS not in result.stated


def test_pair_correlation_uses_the_tensor_position_extent():
    from types import SimpleNamespace

    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.use_kernels import Uses, equicorrelated

    sc = StepContext(SimpleNamespace(), batch=2, seq_len=3, tracked=frozenset())
    x = Stat(1.0, uses=Uses(equicorrelated(5, 0.4), 0.1), positions=5)
    assert sc.pair_correlation(x) == pytest.approx((4 * 0.4 + 5 * 0.1) / 9)


def test_a_sum_zero_gradient_on_a_constant_input_has_exactly_zero_variance():
    """tr(Gamma S) is a variance: sum-zero signals on a constant input (a key bias) give exactly 0, not a rounding below it;
    a genuinely negative value (not covariances) is refused."""
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated

    t = 7
    signals = Uses(equicorrelated(t, -1.0 / (t - 1)), 0.0)
    zero = coherence(Uses(np.ones((t, t)), 1.0), signals, 3, gamma=signals)
    assert zero.effective_uses == 0.0 and zero.mixed_uses == 1.0 and zero.shared == 1.0     # every trace snapped alike
    with pytest.raises(ValueError, match="negative variance"):
        coherence(Uses(np.ones((t, t)), 1.0), Uses(-np.eye(t), 0.0), 3)


def test_coherence_refuses_a_gradient_without_a_loss_kernel():
    """No substitute (such as the loss's own query-axis kernel) for a gradient that carries no kernel to its axis."""
    from dataclasses import replace
    from types import SimpleNamespace

    from tensor_engine.primitives.base import UnsupportedFirstStepError
    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.use_kernels import Uses

    sc = StepContext(SimpleNamespace(), batch=2, seq_len=3, tracked=frozenset())
    op = SimpleNamespace(kind="linear", attrs={})
    x = Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5)
    with pytest.raises(UnsupportedFirstStepError, match="linear.*carries no loss kernel"):
        sc.coherence(op, x, x, inputs=8)
    sc.coherence(op, x, replace(x, loss_kernel=Uses(np.eye(5), 0.0)), inputs=8)         # its own kernel is used


def test_add_mixes_source_axis_spreads_at_the_source_extent():
    from types import SimpleNamespace

    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.use_kernels import Uses

    sc = StepContext(SimpleNamespace(), batch=2, seq_len=3, tracked=frozenset())
    source_spread = np.diag([1.0, 2.0, 3.0, 4.0, 5.0])
    a = Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5)
    b = Stat(1.0, uses=Uses(np.eye(5), 0.0, source_spread), positions=5)
    rule = PRIMITIVES["add"].first_step(None, [a, b], None, sc)
    np.testing.assert_allclose(rule.uses.spread_within, source_spread / 4, rtol=0.0, atol=0.0)
    other_extent = Stat(1.0, uses=Uses(np.eye(4), 0.0), positions=4)
    with pytest.raises(ValueError, match=r"different position extents \[4, 5\]"):
        PRIMITIVES["add"].first_step(None, [a, other_extent], None, sc)


def test_auxiliary_stats_keep_the_source_position_extent():
    """Offset, lerp, and norm must derive their synthetic inputs on the source axis, not the query/loss axis."""
    from types import SimpleNamespace

    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.use_kernels import Uses, equicorrelated

    graph = Graph()
    width = graph.dim("width", width=1)         # a growing group: the norm reads its statistic at its mean
    a = graph.input("a", width, encoding="dense")
    b = graph.input("b", width, encoding="dense")
    offset = graph.offset(a, "offset", value=1.0).producer
    lerp = graph.lerp(a, b, "interpolated", "weight").producer
    norm = graph.norm(a, "gain").producer
    ctx = SimpleNamespace(
        size=lambda dim: 4,
        numel=lambda dims: 4 ** len(dims),
        init_scale=lambda op: 1.0,
        multiplier=lambda op: 1.0,
        init_op=None,
        base_std={},
        unit=True,
    )
    # a lerp reads the population gradient: its law and seed
    sc = StepContext(ctx, batch=2, seq_len=3, tracked=frozenset(), law="cross_entropy", loss_seed=1.0)
    within = equicorrelated(5, 0.25)
    across = np.full((5, 5), 0.1)
    source_uses = Uses(within, across)
    source = Stat(1.0, rho=0.25, rho_across=0.1, uses=source_uses, positions=5)
    gradient = Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5, loss_kernel=Uses(np.eye(5), 0.0))

    offset_rule = PRIMITIVES["offset"].first_step(offset, [source], None, sc)
    np.testing.assert_allclose(offset_rule.uses.within, (within + np.ones((5, 5))) / 2)
    np.testing.assert_allclose(offset_rule.uses.across_matrix, (across + np.ones((5, 5))) / 2)

    lerp_law = PRIMITIVES["lerp"].first_step(lerp, [source, source], None, sc).gradient(gradient)
    assert lerp_law.x.positions == 5
    assert lerp_law.uses == 40
    assert lerp_law.corr == pytest.approx((4 * 0.25 + 5 * 0.1) / 9)

    norm_law = PRIMITIVES["norm"].first_step(norm, [source], None, sc).gradient(gradient)
    assert norm_law.x.positions == 5
    assert norm_law.uses == 10
    assert norm_law.corr == pytest.approx((4 * 0.25 + 5 * 0.1) / 9)
    np.testing.assert_allclose(norm_law.coherence.inputs.within, within)


def test_zero_backward_stats_keep_the_source_position_extent():
    """Exact-zero backward rules retain the tensor axis so a later gradient merge cannot substitute query length."""
    from types import SimpleNamespace

    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.use_kernels import Uses

    sc = StepContext(SimpleNamespace(), batch=2, seq_len=3, tracked=frozenset())
    gradient = Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5)
    for kind in ("zero", "stop_gradient"):
        rule = PRIMITIVES[kind].first_step(None, [gradient], None, sc)
        zero = rule.backward(gradient)[0]
        assert zero.rms == 0.0
        assert zero.positions == 5
        assert zero.uses is gradient.uses


@pytest.mark.parametrize(("rms", "direction"), [((0.92, 2.29, 1.89), -1), ((1.3, 0.5, 1.2), 1)],
                         ids=["below", "above"])
def test_merged_gradients_keep_their_radial_share_in_range(rms, direction):
    """Energy weights need not sum to 1.0 in floats (here just below or above): unprojected paths (`Stat.projected`)
    lose no share, so they merge unprojected at exactly 1.0; orthogonal paths merge at exactly 0, never below (a
    square root reads it); one unprojected and one half-kept path of equal energy merge at exactly 3/4, projected;
    a projected path keeps the merge projected even where its lost share rounds away."""
    from tensor_engine.step_constants import Stat, _total

    parts = [Stat(r) for r in rms]
    total = sum(p.rms ** 2 for p in parts)
    weights = sum(p.rms ** 2 / total for p in parts)
    assert (weights > 1.0) - (weights < 1.0) == direction
    merged = _total(parts)
    assert merged.radial == 1.0 and not merged.projected
    orthogonal = _total([dataclasses.replace(p, radial=0.0, projected=True) for p in parts])
    assert orthogonal.radial == 0.0 and orthogonal.projected and math.sqrt(orthogonal.radial) == 0.0
    half = _total([Stat(1.0), Stat(1.0, radial=0.5, projected=True)])
    assert half.radial == 0.75 and half.projected
    assert _total([parts[0], dataclasses.replace(parts[1], radial=math.nextafter(1.0, 0.0), projected=True)]).projected


def _copies_backward(copies: int, covariance: bool):
    """`Expand.first_step`'s backward of ``copies`` copies: a fixed axis of them over growing features, or
    (``covariance``) a growing axis of them over three fixed entries, whose gradient's covariance the copies carry."""
    from tensor_engine.along import Along
    from tensor_engine.primitives.expand import Expand
    from tensor_engine.step_constants import Stat, StepContext

    g = Graph()
    if covariance:
        fixed, grown = g.dim("k"), g.dim("d", width=1)
        op = g.expand(g.input("x", fixed, encoding="dense"), (fixed, grown), "copies", new=(1,)).producer
        sizes = {"k": 3, "d": copies}
    else:
        grown, fixed = g.dim("d", width=1), g.dim("n")
        op = g.expand(g.input("x", grown, encoding="dense"), (fixed, grown), "copies", new=(0,)).producer
        sizes = {"d": 8, "n": copies}
    ctx = SimpleNamespace(size=lambda dim: sizes[dim.name], numel=lambda dims: math.prod(sizes[x.name] for x in dims))
    return Expand().first_step(op, [Stat(1.0, along=Along(0.0))], None,
                               StepContext(ctx, batch=1, seq_len=1, tracked=frozenset())).backward


@pytest.mark.parametrize("covariance", [False, True], ids=["independent", "covariance"])
@pytest.mark.parametrize("copies", [2, 3], ids=["below", "above"])
def test_independent_copies_hand_on_their_gradient_s_radial_share_exactly(copies, covariance):
    """Copies whose gradients add in mean square keep g's radial share exactly (`Expand.first_step`), where
    copies g.rms^2 / out.rms^2 rounds to 1 - 2^-52 (2 copies) or 1 + 2^-52 (3), with or without a covariance over the
    copied entries: a later summand split then reads no share lost along an oblique direction, and a projected share
    passes unchanged."""
    from tensor_engine.along import Along
    from tensor_engine.step_constants import Stat, summand_gradient

    root = np.random.default_rng(1).normal(size=(3, 3))
    along = Along(0.0, root @ root.T / np.mean(np.diag(root @ root.T)) if covariance else None)
    backward = _copies_backward(copies, covariance)
    (unprojected,) = backward(Stat(1.0, along=along))
    split = summand_gradient(unprojected, (0.5, True))
    assert not split.oblique and split.radial == 1.0 and not split.projected
    if not covariance:      # copies of growing features: no projection of a projected share onto the copies
        (projected,) = backward(Stat(1.0, along=along, radial=0.25, projected=True))
        assert projected.radial == 0.25 and projected.projected


def test_merged_gradients_preserve_and_validate_the_position_extent():
    from tensor_engine.step_constants import Stat, _total
    from tensor_engine.use_kernels import Uses

    source = Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5)
    merged = _total([source, source])
    assert merged.positions == 5
    assert np.array_equal(merged.uses.within, np.eye(5))
    with pytest.raises(ValueError, match=r"different position extents \[3, 5\]"):
        _total([source, Stat(1.0, uses=Uses(np.eye(3), 0.0), positions=3)])
    zero = Stat(0.0, uses=Uses(np.eye(3), 0.0), positions=3)
    assert _total([source, zero]) == source
    assert _total([Stat(0.0, positions=5), Stat(0.0, positions=5)]).positions == 5
    kernel = Uses(np.eye(5), 0.0)
    with_kernel = Stat(1.0, uses=kernel, positions=5, loss_kernel=kernel)
    np.testing.assert_array_equal(_total([with_kernel, with_kernel]).loss_kernel.within, np.eye(5))
    with pytest.raises(ValueError, match="some carry a loss_kernel"):
        _total([with_kernel, source])


def test_softmax_exclusions_name_only_what_is_not_derived():
    """A sink softmax has a rule (its refusals are per graph: tests/test_first_step_softmaxes.py); a feature softmax
    refuses only its grouped (position-axis) variant."""
    assert PRIMITIVES["sink_softmax"].first_step_excluded is None
    assert "groups of a position axis" in PRIMITIVES["feature_softmax"].first_step_excluded


def test_an_excluded_primitive_raises_with_its_reason():
    from tensor_engine.primitives.base import UnsupportedFirstStepError
    excluded = [p for p in PRIMITIVES.values() if p.first_step_excluded is not None]
    assert excluded
    for p in excluded:
        op = type("Op", (), {"kind": p.kind, "attrs": {}})()
        with pytest.raises(UnsupportedFirstStepError) as error:
            p.first_step(op, [], None, None)
        assert p.kind in str(error.value)
        assert p.first_step_excluded in str(error.value)


def _law(uses=8, rows=16, cols=16, row=None):
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    x = Stat(1.0, row=row)
    return GradientLaw(rows, dense_columns(cols, uses, x), 1.0, Stat(0.1, row=row), float(uses), True, x)


def _flat_ensemble(law):
    """`use_limit`'s arguments for `_law`'s flat uses, built here from its fields: K uses of identity covariances, unit
    row and column variances, and the gradient's scale |k| rms(delta) rms(x)."""
    one = np.eye(1)
    scale = abs(law.multiplier) * law.delta.rms * law.x.rms
    return [(law.uses, one, one)], np.ones(law.rows), np.ones(int(law.cols)), scale


INVERSE_DRAWS = 10000
INVERSE_BAND = stats.norm.ppf(1 - 1e-4 / 2)        # two-sided 1e-4 per check


def _inverse_case(signals, inputs, batch, rows, cols):
    """A law with multiplier 0.7 and signal / input RMS 1.3 / 0.4 over the given use structures (None: independent
    uses), the population C_d C_x's eigenvalues, and the Monte Carlo mean and standard error of Sum_j s_j^-2 over draws of
    G = k rms_d rms_x Z1 Z2^T (Z1, Z2 coloured by the structures, `test_use_limit.draw`)."""
    from tensor_engine.step_constants import Stat, dense_columns
    from tensor_engine.use_kernels import coherence
    from tests.test_use_limit import SINGLE, draw, use_matrix
    k, rms_d, rms_x = 0.7, 1.3, 0.4
    signals, inputs = signals or SINGLE, inputs or SINGLE
    x = Stat(rms_x)
    law = dataclasses.replace(_law(batch * signals.seq, rows, cols), multiplier=k, delta=Stat(rms_d), x=x,
                              columns=dense_columns(cols, batch * signals.seq, x),
                              coherence=coherence(inputs, signals, batch) if signals.seq > 1 else None)
    population = np.linalg.eigvals(use_matrix(signals, batch) @ use_matrix(inputs, batch)).real
    rng = np.random.default_rng(0)
    sums = np.empty(INVERSE_DRAWS)
    for i in range(INVERSE_DRAWS):
        g = k * rms_d * rms_x * draw(signals, batch, rows, rng, np.ones(rows)) @ draw(inputs, batch, cols, rng,
                                                                                      np.ones(cols)).T
        sums[i] = np.sum(np.linalg.svd(g, compute_uv=False)[:population.size] ** -2.0)     # the rank's K values
    return law, population, sums.mean(), sums.std() / math.sqrt(INVERSE_DRAWS), (k * rms_d * rms_x) ** 2


INVERSE_CASES = {"flat 4 uses on 16 x 24": (4, None, None, 4, 16, 24), "flat 6 uses on 12 x 12": (6, None, None, 6, 12, 12),
                 "correlated 3 x 2 uses on 14 x 16": (6, "signals", "inputs", 3, 14, 16)}


@pytest.mark.parametrize("name", INVERSE_CASES)
def test_the_inverse_step_has_the_exact_wishart_size_and_the_rank_as_gain(name):
    """Power -1 (U (Sigma^-1) V^T): its gain is the rank and size^2 = E Sum s^-2 = tr((C_d C_x)^-1) / (k rms_d rms_x)^2
    (m - K - 1)(n - K - 1), the Wishart inverse mean; against a Monte Carlo mean within `INVERSE_BAND` standard errors
    (each factor size is at least K + 4: the draws' variance is finite). Planted: d - K in place of d - K - 1 is
    outside the band."""
    from tensor_engine.step_constants import spectral_response
    from tensor_engine.use_kernels import Uses, equicorrelated
    uses, signals, inputs, batch, rows, cols = INVERSE_CASES[name]
    structures = {"signals": Uses(equicorrelated(2, 0.3), 0.1), "inputs": Uses(equicorrelated(2, 0.4), 0.2)}
    law, population, mean, error, scale = _inverse_case(
        structures.get(signals), structures.get(inputs), batch, rows, cols)
    response = spectral_response(law, -1.0)
    assert response.gain == pytest.approx(uses, rel=1e-6)
    assert abs(response.fro ** 2 - mean) < INVERSE_BAND * error
    assert response.fro ** 2 == pytest.approx(
        np.sum(1 / population) / scale / ((rows - uses - 1) * (cols - uses - 1)), rel=1e-9)
    planted = np.sum(1 / population) / scale / ((rows - uses) * (cols - uses))
    assert abs(planted - mean) > INVERSE_BAND * error
    # chi = 1: the mean response is C_d^-1 on the signals' own Gram, R = 1; uncorrelated uses carry none
    assert response.shared is None if signals is None else response.shared == pytest.approx(1.0, rel=1e-6)


def test_a_power_statistic_outside_its_certified_bounds_is_held_at_them():
    """4 uses on 16 x 16: the equivalent's nuclear norm lies above the Gauss rule of the six exact moments (a
    certified upper bound of E ||G||_*), so the polar step's gain is that bound; a power-1/2 step's gain and squared
    size are held likewise, each inside `gain_bounds`."""
    from tensor_engine.step_constants import gain_bounds, gradient_spectrum, spectral_response
    law = _law(uses=4)
    spectrum, frob = gradient_spectrum(law)
    lower, upper = gain_bounds(law, 0.5)
    raw_size = frob * spectrum.sum(np.sqrt, 0.5)
    assert raw_size > upper == spectral_response(law, 0.0).gain
    root = spectral_response(law, 0.5)
    root_lower, root_upper = gain_bounds(law, 0.75)
    assert root_lower <= root.gain <= root_upper
    assert root.fro ** 2 == pytest.approx(min(max(raw_size, lower), upper), rel=1e-12) != pytest.approx(raw_size, rel=1e-6)


def test_transform_first_steps_are_spectral_functions_of_the_law():
    """Shampoo (power 1 - 2 (e_l + e_r)), SOAP (U V^T: the nuclear norm and sqrt(rank)), UnitRMS (a rescaling), Grafted (the
    norm's size with the direction's gain per step), checked against the law of the singular values they all read
    (`gradient_spectrum`), each power gain inside its certified bounds."""
    from tensor_engine.calculus import Elementwise, Grafted, Kronecker, Orthogonal, Rotated
    from tensor_engine.step_constants import gain_bounds, gradient_spectrum
    from tensor_engine.update_norms import UnitRMS
    law = _law()
    spectrum, frob = gradient_spectrum(law)
    assert frob == pytest.approx(math.sqrt(law.grad_f2()))
    assert spectrum.rank == pytest.approx(8)            # 8 uses: the null directions of G stay zero (no 0^0 = 1)

    def power_gain(power):
        lower, upper = gain_bounds(law, (1 + power) / 2)
        return min(max(frob ** (1 + power) * spectrum.sum(lambda tau: tau ** ((1 + power) / 2)), lower), upper)
    for step in (Kronecker("1/4", "1/4").first_step(law, DEFAULT_BETAS), Rotated().first_step(law, DEFAULT_BETAS)):
        assert step.gain == pytest.approx(power_gain(0.0)) and step.fro == pytest.approx(math.sqrt(8))
    shampoo = Kronecker("1/8", "1/4").first_step(law, DEFAULT_BETAS)             # power 1/4
    assert shampoo.gain == pytest.approx(power_gain(0.25))
    assert shampoo.fro == pytest.approx(math.sqrt(frob ** 0.5 * spectrum.sum(lambda tau: tau ** 0.25)))
    muon = Orthogonal().first_step(law, DEFAULT_BETAS)
    rms = UnitRMS(Orthogonal(), 0.2).first_step(law, DEFAULT_BETAS)
    assert rms.gain == pytest.approx(muon.gain * 0.2 / Orthogonal().full_rank_rms(16, 16))
    actual = UnitRMS(Orthogonal(), 0.2, "actual").first_step(law, DEFAULT_BETAS)
    assert actual.fro == pytest.approx(0.2 * math.sqrt(256))               # the step's RMS is pinned to gamma
    assert actual.gain == pytest.approx(muon.gain * actual.fro / muon.fro)
    grafted = Grafted(Elementwise(), Kronecker()).first_step(law, DEFAULT_BETAS)
    adam, kron = Elementwise().first_step(law, DEFAULT_BETAS), Kronecker().first_step(law, DEFAULT_BETAS)
    assert grafted.fro == pytest.approx(adam.fro)
    assert grafted.gain == pytest.approx(adam.fro * kron.gain / kron.fro)


def test_transforms_without_a_first_step_say_why():
    from tensor_engine import use_limit
    from tensor_engine.calculus import Elementwise, Kronecker, Rotated
    from tensor_engine.update_norms import Balanced
    law = _law()
    for transform in (Kronecker(block=(Mono.of(width=1), Mono.of(width=1))), Rotated(left=False, rank="one")):
        with pytest.raises(DerivationError):
            transform.first_step(law, DEFAULT_BETAS)
    one = _law(uses=1)                                                      # one use: rank one, a sign outer product
    assert Balanced().first_step(one, DEFAULT_BETAS) == Elementwise().first_step(one, DEFAULT_BETAS)
    *ensemble, scale = _flat_ensemble(law)                                  # several uses: the Sinkhorn's width limit
    gain, size = use_limit.balanced_step(*ensemble, 11, Balanced().tau)
    assert (Balanced().first_step(law, DEFAULT_BETAS).gain, Balanced().first_step(law, DEFAULT_BETAS).fro) == (
        pytest.approx(scale * gain, rel=1e-12), pytest.approx(size, rel=1e-12))


def test_the_gradient_ensemble_is_stated_where_a_transform_reads_it():
    """`GRADIENT_ENSEMBLE` is stated in the law's step context (`GradientLaw.context`) by every step read on the
    deterministic equivalent of the gradient's ensemble (Muon's spectrum and mean response; the transforms on a
    Gaussian law: `_ensemble_cases`), not by those with a closed form over the law (Adam's sign step, SGD); Balanced's
    Sinkhorn over this model's several uses of non-Gaussian signals is refused by name."""
    from tensor_engine.calculus import Chain
    from tensor_engine.step_constants import GRADIENT_ENSEMBLE
    from tensor_engine.update_norms import Balanced
    base = {"in": 16, "hidden": 16, "out": 16}      # Muon's law fits under ||G||_F from these sizes (`_own_norm`)
    assert GRADIENT_ENSEMBLE in predict(mlp(), MUON, base, {"width": 1.0}, 16, 1).stated
    with pytest.raises(FirstStepRefused, match=PREMISE):
        predict(mlp(), Chain(Balanced()), base, {"width": 1.0}, 16, 1)
    for optimizer in (ADAM, SGD):
        assert GRADIENT_ENSEMBLE not in predict(mlp(), optimizer, base, {"width": 1.0}, 16, 1).stated


def _ensemble_cases():
    from tensor_engine.calculus import Elementwise, Identity, Kronecker, Orthogonal, Rotated
    from tensor_engine.update_norms import Balanced, PostSecondMoment, SignOrthogonal
    return [
        # (transform, method, uses, reads the gradient's ensemble)
        (Kronecker("1/4", "1/4"), "first_step", 8, True),
        (Rotated(), "first_step", 8, True),
        (Orthogonal(), "first_step", 8, True),
        (Balanced(), "first_step", 8, True),
        (Balanced(iterations=1), "first_step", 1, True),            # too few normalisations for the sign outer product
        (Elementwise(power=2, moment="factored"), "first_step", 8, True),
        (Elementwise(power=2, moment="factored"), "action_ratio", 8, True),
        (Elementwise(moment="rows"), "first_step", 8, True),
        (Elementwise(moment="rows"), "action_ratio", 8, True),
        (Elementwise(moment="rows"), "action_ratio", 1, True),     # one use's rows action: `use_limit`'s exact form
        (PostSecondMoment(Orthogonal(), "entry"), "first_step", 8, True),
        (PostSecondMoment(Orthogonal(), "rows"), "first_step", 8, True),
        (PostSecondMoment(Orthogonal(), "rows"), "action_ratio", 8, True),
        (Elementwise(), "first_step", 8, False),                    # Adam's sign step: closed form
        (Elementwise(), "action_ratio", 8, False),
        (Identity(), "first_step", 8, False),                       # SGD
        (Identity(), "action_ratio", 8, False),
        (Balanced(), "first_step", 1, False),                       # rank one: the sign outer product
        (SignOrthogonal(), "first_step", 1, False),                 # Sign(G) of one use: closed form
        (SignOrthogonal(), "action_ratio", 1, False),               # a multiple of Sign(G): the sign step's ratio
        (PostSecondMoment(Orthogonal(), "rows"), "first_step", 1, False),     # one use: the row block's closed form
    ]


@pytest.mark.parametrize("transform, method, uses, reads", _ensemble_cases(),
                         ids=lambda case: case if isinstance(case, (str, int)) else type(case).__name__)
def test_the_gradient_ensemble_is_stated_exactly_where_a_transform_reads_it(transform, method, uses, reads):
    """`GRADIENT_ENSEMBLE` is stated in the law's step context (`GradientLaw.context`) by every transform step read on
    the deterministic equivalent of the gradient's ensemble (`spectral_law`, `use_limit`), and not by those with a
    closed form over the law."""
    from tensor_engine.step_constants import GRADIENT_ENSEMBLE, StepContext
    sc = StepContext(None, 1, 1, tracked=frozenset())
    getattr(transform, method)(dataclasses.replace(_law(uses), context=sc), DEFAULT_BETAS)
    assert (GRADIENT_ENSEMBLE in sc.stated) == reads


@pytest.mark.parametrize("uses", [1, 8])
def test_a_spectral_read_states_the_gradient_ensemble_at_any_uses(uses):
    """Muon's first step reads the ensemble on one use too: its tau is 1 exactly, its size E ||G||_F the norms' of
    sides declared Gaussian rows (`test_fully_coherent_uses_keep_the_gradient_rank_one`)."""
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.step_constants import GRADIENT_ENSEMBLE, StepContext
    sc = StepContext(None, 1, 1, tracked=frozenset())
    Orthogonal().first_step(dataclasses.replace(_law(uses, row=GAUSSIAN_ROWS), context=sc), DEFAULT_BETAS)
    assert GRADIENT_ENSEMBLE in sc.stated


def test_the_ensembles_scale_reproduces_the_laws_closed_forms():
    """`use_limit` reads the gradient per unit scale; the law's scale (|k| rms(delta) rms(x), a lookup's |k|
    rms(delta)) makes its sum of squares E ||G||_F^2 (`GradientLaw.grad_f2`, any uses, a signal profile, a lookup's
    selected and unselected columns) and its sign step's gain E ||G||_1 (`grad_l1`, Gaussian statistics on flat uses or
    a lookup's fixed counts) the law's own."""
    from tensor_engine import use_limit
    from tensor_engine.step_constants import GradientLaw, Stat, _use_ensemble, dense_columns, lookup_columns
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated
    x, profiled = Stat(1.3), Stat(0.1, profile=np.linspace(0.0, 2.0, 16))
    correlated = coherence(Uses(equicorrelated(4, 0.4), 0.2), Uses(equicorrelated(4, 0.3), 0.1), 2, inputs=24)
    laws = {"one use": (GradientLaw(16, dense_columns(24, 1, x), -0.7, Stat(0.1), 1.0, True, x), True),
            "flat": (GradientLaw(16, dense_columns(24, 8, x), 1.5, Stat(0.1), 8.0, True, x), True),
            "profiled": (GradientLaw(16, dense_columns(24, 8, x), 1.5, profiled, 8.0, True, x), False),
            "correlated": (GradientLaw(16, dense_columns(24, 8, x), 1.5, Stat(0.1), 8.0, True, x,
                                       coherence=correlated), False),
            "lookup": (GradientLaw(4, lookup_columns([3, 1, 0, 2, 0], Stat(0.1)), 2.0, Stat(0.1), 6.0, True, None),
                       True)}
    for name, (law, gaussian_root) in laws.items():
        spaces, rows, cols, scale = _use_ensemble(law)
        sigma2, counts = (np.ones(1), np.ones(1)) if spaces is None else use_limit.coordinates(spaces)[:2]
        f2 = scale ** 2 * rows.sum() * cols.sum() * float(counts @ sigma2)
        assert f2 == pytest.approx(law.grad_f2(), rel=1e-12), name
        if gaussian_root:
            gain, _ = use_limit.normalised_step(spaces, rows, cols, "entry")
            assert scale * gain == pytest.approx(law.grad_l1(), rel=1e-9), name
    assert _use_ensemble(dataclasses.replace(laws["lookup"][0], columns=lookup_columns([0, 0], Stat(0.1)))) is None


def test_ensemble_readings_are_use_limits_at_the_laws_scale():
    """Each transform's reading on several uses is `use_limit`'s at the law's scale: Adam-mini's row and column blocks
    (exact), Adafactor (a limit) and their action ratios, a post-step moment over Muon's quintic per block (the entry
    block as the sign step's gain times the quintic's sign agreement over G's own), the Sinkhorn on either side (a
    zero row of the signal's profile drops out of the rows it balances last)."""
    from tensor_engine import use_limit
    from tensor_engine.calculus import Elementwise, Orthogonal
    from tensor_engine.step_constants import Stat
    from tensor_engine.update_norms import Balanced, PostSecondMoment
    law = _law(8, rows=16, cols=24)
    spaces, rows, cols, scale = _flat_ensemble(law)
    for moment in ("rows", "columns"):
        step = Elementwise(moment=moment).first_step(law, DEFAULT_BETAS)
        gain, size = use_limit.normalised_step(spaces, rows, cols, moment)
        assert (step.gain, step.fro) == (pytest.approx(scale * gain, rel=1e-12), pytest.approx(size, rel=1e-12))
        assert Elementwise(moment=moment).action_ratio(law, DEFAULT_BETAS) == pytest.approx(
            use_limit.normalised_action(spaces, rows, cols, moment), rel=1e-12)
    factored = Elementwise(power=2, moment="factored")
    gain, size = use_limit.factored_step(spaces, rows, cols)
    assert (factored.first_step(law, DEFAULT_BETAS).gain, factored.first_step(law, DEFAULT_BETAS).fro) == (
        pytest.approx(scale * gain, rel=1e-12), pytest.approx(size, rel=1e-12))
    assert factored.action_ratio(law, DEFAULT_BETAS) == pytest.approx(use_limit.factored_action(spaces, rows, cols))
    quintic = Orthogonal().singular_map()
    post = 1 / math.sqrt(0.05)
    for block in ("rows", "columns"):
        moment = PostSecondMoment(Orthogonal(), block, beta=0.95)
        gain, size = use_limit.normalised_step(spaces, rows, cols, block, quintic)
        step = moment.first_step(law, DEFAULT_BETAS)
        assert (step.gain, step.fro) == (pytest.approx(post * scale * gain, rel=1e-12),
                                         pytest.approx(post * size, rel=1e-12))
        assert moment.action_ratio(law, DEFAULT_BETAS) == pytest.approx(
            use_limit.normalised_action(spaces, rows, cols, block, quintic), rel=1e-12)
    agreement = (use_limit.normalised_step(spaces, rows, cols, "entry", quintic)[0]
                 / use_limit.normalised_step(spaces, rows, cols, "entry")[0])
    entry = PostSecondMoment(Orthogonal(), "entry", beta=0.95).first_step(law, DEFAULT_BETAS)
    assert (entry.gain, entry.fro) == (pytest.approx(post * agreement * law.grad_l1(), rel=1e-12),
                                       pytest.approx(post * math.sqrt(law.nonzero()), rel=1e-12))
    profile = np.linspace(0.0, 2.0, 16)                 # side "out" balances G^T: rows and columns exchanged
    wide = dataclasses.replace(law, delta=Stat(0.1, profile=profile))
    gain, size = use_limit.balanced_step(spaces, cols, profile, 11, Balanced().tau)
    out = Balanced(side="out").first_step(wide, DEFAULT_BETAS)
    assert (out.gain, out.fro) == (pytest.approx(scale * gain, rel=1e-12), pytest.approx(size, rel=1e-12))
    assert out.fro == pytest.approx(math.sqrt(16 * 24)) != Balanced().first_step(wide, DEFAULT_BETAS).fro


def test_a_row_block_first_step_on_several_uses_is_the_executed_mean():
    """End to end at the law's scale: Adam-mini's row blocks on 8 flat uses (`use_limit.normalised_step`, exact at
    every size) against the mean gain and size of the executed step over draws of the law's Gaussian ensemble
    (G = k Delta X^T, Delta 16 x 8 of entries N(0, rms(delta)^2), X 24 x 8 of N(0, rms(x)^2)), within the t-quantile
    band of their standard errors."""
    from tensor_engine.calculus import Elementwise
    law, draws = _law(8, rows=16, cols=24), 400
    rows = Elementwise(moment="rows")
    rng = np.random.default_rng(12)
    gains, sizes = [], []
    for _ in range(draws):
        g = law.multiplier * (law.delta.rms * rng.standard_normal((16, 8))) @ (law.x.rms * rng.standard_normal((24, 8))).T
        u = rows.execute(torch.from_numpy(g), {}, 1, DEFAULT_BETAS, 0.0).numpy()
        gains.append(float(np.sum(g * u)))
        sizes.append(float(np.sum(u * u)))
    step = rows.first_step(law, DEFAULT_BETAS)
    assert abs(step.gain - np.mean(gains)) <= bands.mean(gains, tests=2)
    assert step.fro ** 2 == pytest.approx(np.mean(sizes), rel=1e-12)          # every row of norm sqrt(24)


def test_a_lookups_unselected_columns_do_not_step():
    """A lookup's column blocks on several uses read its independent columns (`use_limit`, ``spaces`` None): the
    unselected columns (no use, 0 / 0 at eps = 0) step by zero, so the step's size is sqrt(rows x selected columns)."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import Column, GradientLaw, Stat
    lookup = GradientLaw(4, (Column(3, 1.0, 1.0), Column(5, 0.0, 0.0, 0.0)), 1.0, Stat(0.1), 3.0, True, None)
    assert Elementwise(moment="columns").first_step(lookup, DEFAULT_BETAS).fro == pytest.approx(math.sqrt(12))
    assert Elementwise(moment="rows").first_step(lookup, DEFAULT_BETAS).fro == pytest.approx(math.sqrt(32))


def test_block_and_factored_first_steps_on_one_use_are_closed_forms():
    """On one use (rank one) Adam-mini's rows / columns steps and Adafactor's (the sign step there) are closed-form
    expectations; on several they are `use_limit`'s readings (`test_ensemble_readings_are_use_limits_at_the_laws_scale`)."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import block_rank_one_step
    law = _law(1, rows=16, cols=24)
    assert Elementwise(moment="factored").first_step(law, DEFAULT_BETAS) == Elementwise().first_step(law, DEFAULT_BETAS)
    for moment in ("rows", "columns"):                  # `test_a_block_step_on_one_use_is_the_closed_form_...`
        assert (Elementwise(moment=moment).first_step(law, DEFAULT_BETAS)
                == block_rank_one_step(law, rows=moment == "rows"))


def test_sign_orthogonal_takes_the_sign_outer_product_on_one_use():
    """Newton-Schulz of Sign(G) for a rank-one G is p^K(1) Sign(G) / sqrt(nonzero) (`SIGN_RANK_ONE_STEP`): checked on the
    executed step, and its first step is that gain and size in expectation."""
    from tensor_engine.newton_schulz import NEWTON_SCHULZ_STEPS
    from tensor_engine.step_constants import ns_iterate
    from tensor_engine.update_norms import SignOrthogonal
    gen = torch.Generator().manual_seed(4)
    g = torch.randn(12, 1, generator=gen, dtype=torch.float64) @ torch.randn(1, 20, generator=gen, dtype=torch.float64)
    p = ns_iterate(NEWTON_SCHULZ_STEPS, 1.0)
    u = SignOrthogonal(rank="one", momentum=0.0).execute(g, {}, 1, DEFAULT_BETAS, 0.0)
    assert float((g * u).sum()) == pytest.approx(p * float(g.abs().sum()) / math.sqrt(240), rel=1e-9)
    assert float(u.norm()) == pytest.approx(p, rel=1e-9)
    one = _law(uses=1)
    step = SignOrthogonal().first_step(one, DEFAULT_BETAS)
    assert (step.gain, step.fro) == (pytest.approx(p * one.grad_l1() / math.sqrt(one.nonzero())), pytest.approx(p))


@pytest.mark.parametrize("block", ["entry", "rows", "columns"])
def test_post_second_moment_first_step_is_each_block_at_unit_rms(block):
    """V_1 = (1 - beta) mean_block(Q^2), uncorrected: the step is each block of Muon's first step Q at unit RMS over
    sqrt(1 - beta), so its size is sqrt(numel / (1 - beta)) whatever the gradient."""
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.update_norms import PostSecondMoment
    for uses in (1, 8):
        law = _law(uses, rows=16, cols=24)
        step = PostSecondMoment(Orthogonal(), block, beta=0.95).first_step(law, DEFAULT_BETAS)
        assert step.fro == pytest.approx(math.sqrt(law.numel / 0.05), rel=1e-9)
        assert 0 < step.gain < step.fro * math.sqrt(law.grad_f2())


def _one_use_cases():
    """Every executed variant, and the compositions a post-step moment wraps or is. Balanced's default tau zeroes no row
    of this draw, so the tau it declares nothing at is taken large enough to zero some, next to tau = 0."""
    from tensor_engine.calculus import Elementwise, Grafted, Identity, Kronecker, Orthogonal, executed_transforms
    from tensor_engine.update_norms import Balanced, PostSecondMoment, SignOrthogonal
    sign = SignOrthogonal(rank="one", momentum=0.0)
    grafts = (Grafted(Identity(memory_class="fixed"), Orthogonal()), Grafted(Orthogonal(), Elementwise(damped=False)))
    return (*(t for t in executed_transforms() if not isinstance(t, Balanced)), Balanced(tau=0.0), Balanced(tau=0.9),
            sign, Kronecker("1/2", "1/2"), *grafts,
            *(PostSecondMoment(inner, block) for inner in (Orthogonal(), sign) for block in ("entry", "rows", "columns")))


def _unexecuted_cases():
    """Variants no torch execution exists for (`Transform.executable`: one-sided or blocked SOAP and Shampoo, Adam-mini's
    block before it resolves to rows or columns): their declaration cannot be checked against a step, so it is None."""
    from tensor_engine.calculus import Elementwise, Kronecker, Rotated
    block = (Mono.of(width=1), Mono.of(width=1))
    return (Rotated(True, False, rank="one"), Rotated(False, True, rank="one"),
            Rotated(block=block), Kronecker("1/2", "1/2", block=block),
            Elementwise(moment="block"))


def _one_use_direction(transform):
    """What the executed first step on a rank-one G is a positive multiple of, or None. G's entries are bounded away from
    zero (|G_ij| >= 1/400, ||G||_F ~ 0.15), so a damping of 1e-10, far below every damped quantity (G_ij^2 too, where
    eps is added to g^2) and far above the roundoff SOAP's rotated zeros and Shampoo's null directions amplify
    (`DAMPING_ABOVE_ROUNDOFF`), reads the eps -> 0 limit to 1e-4."""
    from tensor_engine.calculus import OneUseDirection
    rng = np.random.default_rng(7)
    delta, x = (rng.choice((-0.1, 0.1), n) * rng.uniform(0.5, 1.5, n) for n in (12, 20))
    g = torch.from_numpy(np.outer(delta, x))
    q = transform.execute(g, {}, 1, DEFAULT_BETAS, 1e-10, weight=torch.from_numpy(rng.standard_normal((12, 20))))
    for direction, target in ((OneUseDirection.GRADIENT, g), (OneUseDirection.SIGN, g.sign())):
        scale = float((q * target).sum() / (target * target).sum())
        if scale > 0 and torch.allclose(q, scale * target, rtol=0.0, atol=1e-4 * float(q.abs().max())):
            return direction
    return None


def _check_one_use_directions():
    for transform in _one_use_cases():
        assert transform.one_use_direction == _one_use_direction(transform), transform
    for transform in _unexecuted_cases():
        assert not transform.executable and transform.one_use_direction is None, transform


def test_one_use_direction_is_what_the_executed_step_does():
    """`Transform.one_use_direction` declares the executed first step on a rank-one G: SGD, Newton-Schulz, Shampoo and
    two-sided SOAP step along G, the sign step, Lion, Adafactor, Sinkhorn at tau = 0, Newton-Schulz of Sign(G) and an
    entry post-moment along Sign(G), row and column blocks and Sinkhorn at a tau that zeroes rows along neither; scalar
    wrappers, AdEMAMix and grafts carry theirs over; what has no execution declares none."""
    _check_one_use_directions()
    assert {t.one_use_direction for t in _one_use_cases()} == {"gradient", "sign", None}


def _one_use_mutations():
    """Every class declaring `one_use_direction`, each with a mutation that changes some case's declaration."""
    from tensor_engine.calculus import (Elementwise, Grafted, Identity, Kronecker, OneUseDirection, Orthogonal, Rotated,
                                        Wrapper)
    from tensor_engine.filter_transforms import AdEMAMix
    from tensor_engine.update_norms import Balanced, PostSecondMoment, SignOrthogonal
    gradient, sign = OneUseDirection.GRADIENT, OneUseDirection.SIGN
    mutations = [(Identity, sign), (Identity, None), (Elementwise, None), (Elementwise, gradient),
                 (Orthogonal, sign), (Orthogonal, None), (SignOrthogonal, gradient), (SignOrthogonal, None),
                 (Kronecker, None), (Kronecker, sign), (Kronecker, gradient), (Rotated, None), (Rotated, sign),
                 (Rotated, gradient), (PostSecondMoment, None), (PostSecondMoment, sign), (PostSecondMoment, gradient),
                 (Grafted, None), (Grafted, sign), (Wrapper, None), (Wrapper, gradient), (AdEMAMix, None),
                 (AdEMAMix, gradient), (Balanced, None), (Balanced, sign)]
    return [pytest.param(owner, value, id=f"{owner.__name__}-{value}") for owner, value in mutations]


@pytest.mark.parametrize("owner, value", _one_use_mutations())
def test_one_use_mis_declarations_fail_the_check(monkeypatch, owner, value):
    """Each declaration mutated alone (to None, or to a direction it does not make everywhere) makes the check fail."""
    monkeypatch.setattr(owner, "one_use_direction", value)
    with pytest.raises(AssertionError):
        _check_one_use_directions()


def _sign_cases():
    """The one-use cases, the positive diagonal or block rescalings of G or Sign(G) that declare no one-use direction
    (row-block Adam under AdEMAMix, each executed steepest-descent kind, Sinkhorn with too few normalisations for the
    sign outer product), and a graft, a scalar wrapper and a post-step moment over Sinkhorn at a tau that zeroes rows."""
    from tensor_engine.calculus import Elementwise, Grafted, Identity
    from tensor_engine.dual import Dual
    from tensor_engine.filter_transforms import AdEMAMix
    from tensor_engine.update_norms import Balanced, PostSecondMoment, UnitRMS
    zeroing = Balanced(tau=0.9)
    return (*_one_use_cases(), AdEMAMix(Elementwise(moment="rows")),
            *(Dual(kind=kind) for kind in ("spectral", "columns", "rows", "sign")), Balanced(tau=0.0, iterations=1),
            Grafted(Identity(memory_class="fixed"), zeroing), UnitRMS(zeroing, by="actual"),
            PostSecondMoment(zeroing, "rows"))


def _keeps_sign(transform):
    """Whether the executed first step on a rank-one G with a zero row and a zero column has G's sign at every nonzero
    entry (above 1e-4 of its largest, the eps -> 0 reading of `_one_use_direction`) and is zero where G is."""
    rng = np.random.default_rng(7)
    delta, x = (rng.choice((-0.1, 0.1), n) * rng.uniform(0.5, 1.5, n) for n in (12, 20))
    delta[3] = x[5] = 0.0
    g = torch.from_numpy(np.outer(delta, x))
    q = transform.execute(g, {}, 1, DEFAULT_BETAS, 1e-10, weight=torch.from_numpy(rng.standard_normal((12, 20))))
    tol = 1e-4 * float(q.abs().max())
    zero = g == 0
    return bool((q[zero].abs() <= tol).all() and (q[~zero] * g[~zero].sign() > tol).all())


def _check_keeps_sign():
    from tensor_engine.calculus import Elementwise, Kronecker, Rotated
    for transform in _sign_cases():
        assert transform.keeps_sign == _keeps_sign(transform), transform
    # unexecuted: one-sided and blocked SOAP declare none (conservative); blocked Shampoo rescales each block of G by
    # its own (lambda + eps)^-(e_left + e_right), Adam-mini's unresolved block is a rows or columns block
    unexecuted = {t: not isinstance(t, Rotated) for t in _unexecuted_cases()}
    assert all(isinstance(t, (Rotated, Kronecker, Elementwise)) for t in unexecuted)
    assert {t: t.keeps_sign for t in unexecuted} == unexecuted


def test_keeps_sign_is_what_the_executed_step_does():
    """`Transform.keeps_sign` declares the executed first step on a rank-one G: every positive multiple of G or Sign(G)
    keeps its sign, and so do the row and column blocks (Adam-mini, a post-step moment, the steepest-descent kinds);
    Sinkhorn at a tau that zeroes rows does not."""
    _check_keeps_sign()
    assert {t.keeps_sign for t in _sign_cases()} == {True, False}


def _keeps_sign_mutations():
    """Every class declaring `keeps_sign`, each replaced by a constant it does not always take."""
    from tensor_engine.calculus import Elementwise, Grafted, Kronecker, Transform, Wrapper
    from tensor_engine.dual import Dual
    from tensor_engine.filter_transforms import AdEMAMix
    from tensor_engine.update_norms import Balanced, PostSecondMoment
    mutations = [(Transform, True), (Transform, False), (Elementwise, False), (Kronecker, False), (Dual, False),
                 (AdEMAMix, False),
                 *((owner, value) for owner in (Grafted, Wrapper, PostSecondMoment, Balanced) for value in (True, False))]
    return [pytest.param(owner, value, id=f"{owner.__name__}-{value}") for owner, value in mutations]


@pytest.mark.parametrize("owner, value", _keeps_sign_mutations())
def test_keeps_sign_mis_declarations_fail_the_check(monkeypatch, owner, value):
    """Each declaration mutated alone makes the check fail."""
    monkeypatch.setattr(owner, "keeps_sign", value)
    with pytest.raises(AssertionError):
        _check_keeps_sign()


def _mixture(rng, n, p=0.2, wide=0.2071, narrow=0.04224):
    """Draws of a heavy-tailed signal: N(0, wide^2) with probability p, else N(0, narrow^2) (RMS 0.1, E|.| 0.06)."""
    return rng.standard_normal(n) * np.where(rng.random(n) < p, wide, narrow)


@pytest.mark.parametrize("block", ["entry", "rows", "columns"])
def test_a_post_moment_first_step_on_one_use_is_its_closed_form(block):
    """On one use `first_step` is the mean of the executed step's gain over draws of the law (G = delta x^T, delta
    heavy-tailed): within its sampling margin (`sampling_sds`) where exact (per entry; Sign(x) and Sign(delta) blocks), and where a norm is
    read as its root mean square (||x|| per row, ||delta|| per column over Newton-Schulz of G) an upper bound at most
    sqrt(1 + (kurt - 1) / n) above (Hoelder: E||v|| >= sqrt(E||v||^2) / sqrt(E||v||^4 / (E||v||^2)^2))."""
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    from tensor_engine.update_norms import PostSecondMoment, SignOrthogonal
    p, wide, narrow = 0.2, 0.2071, 0.04224
    ms = p * wide ** 2 + (1 - p) * narrow ** 2
    kurt = 3 * (p * wide ** 4 + (1 - p) * narrow ** 4) / ms ** 2
    abs_mean = math.sqrt(2 / math.pi) * (p * wide + (1 - p) * narrow)
    xs, heavy = Stat(1.0), Stat(math.sqrt(ms), abs_mean=abs_mean, kurt=kurt)
    law = GradientLaw(16, dense_columns(24, 1, xs), 1.0, heavy, 1.0, True, xs)
    rng = np.random.default_rng(6)
    draws = [(_mixture(rng, 16), rng.standard_normal(24)) for _ in range(400)]
    jensen = {("gradient", "rows"): math.sqrt(1 + 2 / 24), ("gradient", "columns"): math.sqrt(1 + (kurt - 1) / 16)}
    for shape, inner in (("gradient", Orthogonal()), ("sign", SignOrthogonal(rank="one", momentum=0.0))):
        moment = PostSecondMoment(inner, block, beta=0.95)
        gains = []
        for delta, x in draws:
            g = torch.from_numpy(np.outer(delta, x))
            u = moment.execute(g, {}, 1, DEFAULT_BETAS, 0.0)
            assert float(u.norm()) == pytest.approx(math.sqrt(16 * 24 / 0.05), rel=1e-9)
            gains.append(float((g * u).sum()))
        mean, se = float(np.mean(gains)), float(np.std(gains)) / math.sqrt(len(gains))
        margin = sampling_sds(len(gains), 2) * se          # the two shapes the comparisons
        step = moment.first_step(law, DEFAULT_BETAS)
        assert step.fro == pytest.approx(math.sqrt(16 * 24 / 0.05), rel=1e-12)
        assert mean - margin <= step.gain <= (mean + margin) * jensen.get((shape, block), 1.0), (shape, block)


@pytest.mark.parametrize("block", ["entry", "rows", "columns"])
def test_a_population_mean_is_refused_beyond_the_one_use_closed_forms(block):
    """A population mean makes the one-use gradient G = k delta x^T + mean part of rank above one, so no one-use closed
    form applies, and its rows' norms are noncentral, whose means are no Gaussian quadratic form's (`use_limit`):
    refused, for a post-step moment's every block and for Adam-mini's blocks alike; without the mean it steps."""
    from tensor_engine.calculus import Elementwise, Orthogonal
    from tensor_engine.update_norms import PostSecondMoment
    law = dataclasses.replace(_law(1, rows=16, cols=24), mean=0.05, mean_sd=0.02)
    transforms = [PostSecondMoment(Orthogonal(), block, beta=0.95)]
    if block != "entry":
        transforms.append(Elementwise(moment=block))
    for transform in transforms:
        with pytest.raises(FirstStepRefused, match="population mean"):
            transform.first_step(law, DEFAULT_BETAS)
        assert transform.first_step(dataclasses.replace(law, mean=0.0, mean_sd=0.0), DEFAULT_BETAS).gain > 0


def test_ensemble_readings_refuse_what_they_cannot_read():
    """Over the gradient's ensemble: a zero gradient steps by zero but has no action ratio; a post-step moment over an
    inner that is no spectral map (Newton-Schulz of Sign(G), AdaMuon's) and that inner itself refuse on several uses
    with the reason; a spectral map refuses more uses than min(rows, cols) (no width limit)."""
    from tensor_engine.calculus import Elementwise, Orthogonal
    from tensor_engine.step_constants import Column, GradientLaw, Stat, StepResponse
    from tensor_engine.update_norms import PostSecondMoment, SignOrthogonal
    zero = GradientLaw(4, (Column(8, 0.0, 0.0, 0.0),), 1.0, Stat(0.1), 3.0, True, Stat(1.0))
    rows = Elementwise(moment="rows")
    assert rows.first_step(zero, DEFAULT_BETAS) == StepResponse(0.0, 0.0)
    with pytest.raises(FirstStepRefused, match="zero first step"):
        rows.action_ratio(zero, DEFAULT_BETAS)
    law = _law(8, rows=16, cols=24)
    for method in ("first_step", "action_ratio"):
        with pytest.raises(FirstStepRefused, match="kernel matrix sign"):
            getattr(SignOrthogonal(), method)(law, DEFAULT_BETAS)
        with pytest.raises(FirstStepRefused, match="no spectral map"):
            getattr(PostSecondMoment(SignOrthogonal(), "entry", beta=0.95), method)(law, DEFAULT_BETAS)
    with pytest.raises(FirstStepRefused, match="exceeds min"):
        PostSecondMoment(Orthogonal(), "rows").first_step(_law(32, rows=16, cols=24), DEFAULT_BETAS)


def test_an_entry_moment_first_step_is_the_sign_step_with_the_inners_agreement():
    """Per entry the step is sign(Q) / sqrt(1 - beta): on one use a Newton-Schulz inner (of G or of Sign(G)) keeps G's
    signs, so the first step is exactly the sign step's expectation over sqrt(1 - beta), which reads the signals' tails
    (a heavy-tailed law: kurtosis 8); on several uses the gain is the law's E ||G||_1 times the quintic's sign agreement
    in the uses' width limit (`use_limit`). Flat uses have equal singular values there, which any map keeps a multiple
    of G: agreement 1, which the executed step's mean agreement over draws of the law's Gaussian ensemble approaches as
    the sizes grow at fixed uses (its gap at four times the sizes below half its first, beyond their bands)."""
    from tensor_engine.calculus import Elementwise, Orthogonal, SecondMoment
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    from tensor_engine.update_norms import PostSecondMoment, SignOrthogonal
    x, heavy = Stat(1.0), Stat(0.1, abs_mean=0.06, kurt=8.0)
    one = GradientLaw(16, dense_columns(24, 1, x), 1.0, heavy, 1.0, True, x)
    sign = Elementwise().first_step(one, DEFAULT_BETAS)
    for inner in (Orthogonal(), SignOrthogonal(rank="one", momentum=0.0)):
        step = PostSecondMoment(inner, "entry", beta=0.95).first_step(one, DEFAULT_BETAS)
        assert (step.gain, step.fro) == (pytest.approx(sign.gain / math.sqrt(0.05), rel=1e-12),
                                         pytest.approx(sign.fro / math.sqrt(0.05), rel=1e-12))
    assert sign.gain == pytest.approx(16 * 0.06 * 24 * Stat(1.0).abs, rel=1e-12)       # E|delta| E|x| per entry
    rng, gaps = np.random.default_rng(13), []
    for rows, cols in ((16, 24), (64, 96)):
        law = _law(8, rows=rows, cols=cols)
        step = PostSecondMoment(Orthogonal(), SecondMoment.ENTRY, beta=0.95).first_step(law, DEFAULT_BETAS)
        assert step.gain == pytest.approx(law.grad_l1() / math.sqrt(0.05), rel=1e-9)
        assert step.fro == pytest.approx(math.sqrt(law.nonzero() / 0.05), rel=1e-12)
        executed = []
        for _ in range(300):
            g = rng.standard_normal((rows, 8)) @ rng.standard_normal((cols, 8)).T
            q = Orthogonal().execute(torch.from_numpy(g), {}, 1, DEFAULT_BETAS, 0.0).numpy()
            executed.append(float(np.sum(g * np.sign(q)) / np.abs(g).sum()))
        gaps.append((1 - np.mean(executed), bands.mean(executed, tests=2)))
    (first, band_first), (last, band_last) = gaps
    assert last + band_last < (first - band_first) / 2, gaps


def test_a_block_step_on_one_use_is_the_closed_form_of_its_signals_law():
    """Adam-mini's row blocks on G = k delta x^T step sign(delta_i) x sqrt(n) / ||x||: the executed gain is |k|
    ||delta||_1 sqrt(n) ||x||_2 (columns: |k| ||x||_1 sqrt(m) ||delta||_2) on a softmax residual delta (one entry near -1,
    kurtosis 8), and the law's first step is its expectation, not the Gaussian draw's ||delta||_1 / ||delta||_2 over m =
    10 entries (26% high on an MLP readout before)."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine import use_limit
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns, gamma_root, use_step
    gen = torch.Generator().manual_seed(3)
    delta = torch.full((10,), 0.1, dtype=torch.float64)
    delta[4] = -0.9
    x = F.gelu(torch.randn(128, generator=gen, dtype=torch.float64))
    g = -2.0 * torch.outer(delta, x)
    for moment, gain in (("rows", 2 * delta.abs().sum() * math.sqrt(128) * x.norm()),
                         ("columns", 2 * x.abs().sum() * math.sqrt(10) * delta.norm())):
        u = Elementwise(moment=moment).execute(g, {}, 1, DEFAULT_BETAS, 0.0)
        assert float((g * u).sum()) == pytest.approx(float(gain), rel=1e-12)
    xs, residual = Stat(0.4, abs_mean=0.26, kurt=7.5), Stat(0.3, abs_mean=0.18, kurt=8.1)
    law = GradientLaw(10, dense_columns(128, 1, xs), -2.0, residual, 1.0, True, xs)
    rows = Elementwise(moment="rows")
    step = rows.first_step(law, DEFAULT_BETAS)
    assert (step.gain, step.fro) == (pytest.approx(2 * 10 * 0.18 * math.sqrt(128) * gamma_root(128, 0.4, 7.5)),
                                     pytest.approx(math.sqrt(1280)))
    with pytest.raises(FirstStepRefused, match=PREMISE):        # the Gaussian ensemble's reading, 26% high: refused
        use_step(law, functools.partial(use_limit.normalised_step, block="rows"))
    columns = Elementwise(moment="columns").first_step(law, DEFAULT_BETAS)
    assert columns.gain == pytest.approx(2 * 128 * 0.26 * math.sqrt(10) * gamma_root(10, 0.3, 8.1))


@pytest.mark.parametrize("block", ["rows", "columns"])
@pytest.mark.parametrize("heavy", [False, True], ids=["gaussian", "heavy"])
def test_a_block_step_on_one_use_is_the_mean_of_executed_gains(block, heavy):
    """`block_rank_one_step` against the mean executed gain over draws of G = delta x^T, delta and x independent (x
    Gaussian, delta Gaussian or heavy-tailed, `_mixture`): within the sampling margin where the law is exact (E|delta|,
    and the chi mean of a Gaussian's norm); where a heavy-tailed delta's E||delta||_2 is read by its Gamma-matched root
    (`gamma_root`, columns), that root and the true mean both lie in Hoelder's interval [sqrt(m ms) / h, sqrt(m ms)],
    h = sqrt(1 + (kurt - 1) / m), so the law is within a factor h of the mean."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import GradientLaw, Stat, block_rank_one_step, dense_columns
    m, n, draws = 16, 24, 400
    p, wide, narrow = 0.2, 0.2071, 0.04224
    ms = p * wide ** 2 + (1 - p) * narrow ** 2
    kurt = 3 * (p * wide ** 4 + (1 - p) * narrow ** 4) / ms ** 2
    abs_mean = math.sqrt(2 / math.pi) * (p * wide + (1 - p) * narrow)
    delta = Stat(math.sqrt(ms), abs_mean=abs_mean, kurt=kurt) if heavy else Stat(math.sqrt(ms))
    xs = Stat(1.0)
    law = GradientLaw(m, dense_columns(n, 1, xs), 1.0, delta, 1.0, True, xs)
    rng = np.random.default_rng(11)
    gains = []
    for _ in range(draws):
        d = _mixture(rng, m) if heavy else rng.standard_normal(m) * math.sqrt(ms)
        g = torch.from_numpy(np.outer(d, rng.standard_normal(n)))
        gains.append(float((g * Elementwise(moment=block).execute(g, {}, 1, DEFAULT_BETAS, 0.0)).sum()))
    mean, margin = float(np.mean(gains)), sampling_sds(draws, 1) * float(np.std(gains)) / math.sqrt(draws)
    step = block_rank_one_step(law, rows=block == "rows")
    assert step.fro == pytest.approx(math.sqrt(m * n))
    h = math.sqrt(1 + (kurt - 1) / m) if heavy and block == "columns" else 1.0
    assert (mean - margin) / h <= step.gain <= (mean + margin) * h, (step.gain, mean, margin)


@pytest.mark.parametrize("block", ["rows", "columns"])
def test_a_block_step_on_a_one_hot_or_constant_input_reads_its_l1_norm(block):
    """With no dense input law (a one-hot lookup or a constant input, entries in {0, 1}) ||x||_2 = sqrt(||x||_1): exact
    for one use, whose ||x||_1 is fixed (1 or n). The executed gain of one draw is |k| ||delta||_1 sqrt(n) ||x||_2
    (columns: |k| ||x||_1 sqrt(m) ||delta||_2, the unselected columns not stepping), and the law's is its expectation."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import Column, GradientLaw, Stat, block_rank_one_step, gamma_root, lookup_columns
    m, n = 16, 24
    delta = Stat(0.1)
    rng = np.random.default_rng(5)
    d = rng.standard_normal(m) * 0.1
    for columns, x in ((lookup_columns([1] + [0] * (n - 1), delta), np.eye(n)[0]), ((Column(n, 1.0, 1.0),), np.ones(n))):
        law = GradientLaw(m, columns, 1.0, delta, 1.0, True, None)
        g = torch.from_numpy(np.outer(d, x))
        u = Elementwise(moment=block).execute(g, {}, 1, DEFAULT_BETAS, 1e-300)       # eps: an unselected column is 0 / 0
        one = np.abs(d).sum() * math.sqrt(n) * np.linalg.norm(x) if block == "rows" else (
            np.abs(x).sum() * math.sqrt(m) * np.linalg.norm(d))
        assert float((g * u).sum()) == pytest.approx(one, rel=1e-9)
        step = block_rank_one_step(law, rows=block == "rows")
        expected = (m * delta.abs * math.sqrt(n) * np.linalg.norm(x) if block == "rows"
                    else np.abs(x).sum() * math.sqrt(m) * gamma_root(m, 0.1, 3.0))
        assert step.gain == pytest.approx(expected, rel=1e-12)
        assert step.fro == pytest.approx(float(u.norm()), rel=1e-9)


def test_a_trust_ratio_first_step_is_the_inner_at_the_init_rms():
    """LAMB's first step is s Q(G) / RMS(Q(G)), s the init's RMS (the law's stored std): on the executed step with the
    sign inner (RMS 1) the gain is s ||G||_1; a law without an init scale (a vector, a zero init) is refused."""
    from tensor_engine.relative import LAMB
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    gen = torch.Generator().manual_seed(5)
    g = torch.randn(12, 20, generator=gen, dtype=torch.float64)
    weight = 0.3 * torch.randn(12, 20, generator=gen, dtype=torch.float64)
    u = LAMB.transform.execute(g, {}, 1, DEFAULT_BETAS, 0.0, weight=weight)
    rms = float(weight.pow(2).mean().sqrt())
    assert float((g * u).sum()) == pytest.approx(rms * float(g.abs().sum()), rel=1e-9)
    x = Stat(1.0)
    law = GradientLaw(16, dense_columns(24, 1, x), 1.0, Stat(0.1), 1.0, True, x, stored_std=0.3)
    step, sign = LAMB.transform.first_step(law, DEFAULT_BETAS), LAMB.transform.inner.first_step(law, DEFAULT_BETAS)
    assert (step.gain, step.fro) == (pytest.approx(0.3 * sign.gain), pytest.approx(0.3 * math.sqrt(law.numel)))
    for unscaled in (dataclasses.replace(law, stored_std=0.0), dataclasses.replace(law, matrix=False, stored_std=0.0)):
        with pytest.raises(DerivationError, match="no init scale"):
            LAMB.transform.first_step(unscaled, DEFAULT_BETAS)


# ----- MLP: K = 1 (Gaussian backward signal) and K = 8 (sums of eight uses) ----------------------------------------------

@pytest.mark.parametrize("optimizer,tol", [(ADAM, 0.15), (SGD, 0.30), (MUON, 0.15)])
@pytest.mark.parametrize("batch", [1, 8])
@pytest.mark.parametrize("init_law", ["gaussian", "orthogonal", "uniform"])
def test_mlp_gains_match_the_measured_first_step(optimizer, tol, batch, init_law):
    """Also under orthogonal and uniform init, where the constants state it (the gains read no Jacobian anisotropy;
    that is `tests/test_init_law.py`'s). Muon on one use reads each side's norm, which a traced signal's law does not
    give: refused, by the reason."""
    graph = mlp(depth=2, act="gelu", biases=True)
    base = {"in": 32, "hidden": 128, "out": 10}
    if optimizer is MUON and batch == 1:
        with pytest.raises(FirstStepRefused, match=NOT_DERIVED):
            predict(graph, optimizer, base, {"width": 1.0}, batch, 1, init_law=init_law)
        return
    sc = predict(graph, optimizer, base, {"width": 1.0}, batch, 1, init_law=init_law)
    ms = measure(graph, optimizer, base, {"width": 1.0}, batch, 1, seeds=25, init_law=init_law)
    check(sc, ms, {"W_in", "W_h1", "W_out", "b_h1", "b_out"}, tol)
    assert (f"{init_law} init law" in {s.name for s in sc.stated}) == (init_law != "gaussian")


# the gelu MLP's 8 uses under a step read on each row's and column's use vector (`use_limit`): its signals (gelu', the
# cross-entropy's) and inputs (gelu) are not Gaussian, and the Gaussian ensemble's reading sat 1.20x Adafactor's
# executed gain (findings 2026-11-04, 2026-12-02)
PREMISE = "Gaussian premise contradicted"
UNREAD_MAGNITUDE = "i.i.d. with a known E"
NOT_WHITE = "not derived white"
PREMISE_REFUSED = {"adafactor", "adam_mini", "normuon"}       # on several uses of this file's nonlinear models


@pytest.mark.parametrize("optimizer, batch", [
    pytest.param(optimizer, batch, id=f"{batch}-{optimizer.name}")
    for optimizer in (ADAFACTOR, ADAM_MINI, started_matrices(LAMB), started_matrices(LARS), NORMUON, ADAMUON, ADEMAMIX,
                      MARS)
    for batch in (1, 8) if (optimizer, batch) != (ADAMUON, 8)])         # `test_adamuon_refuses_several_uses`
def test_mlp_gains_of_the_factored_block_relative_and_post_moment_steps(optimizer, batch):
    """The one-use closed forms (Adam-mini's blocks, Adafactor, NorMuon, AdaMuon) and the closed forms at any uses
    (LAMB, LARS, AdEMAMix, MARS) against the executed step, in one band; the steps read on the Gaussian ensemble of 8
    uses (`use_limit`) are refused on this model's non-Gaussian signals (`PREMISE_REFUSED`), by the reason."""
    graph = mlp(depth=2, act="gelu", biases=True)
    base = {"in": 32, "hidden": 128, "out": 10}
    if batch > 1 and optimizer.name in PREMISE_REFUSED:
        with pytest.raises(FirstStepRefused, match=PREMISE):
            predict(graph, optimizer, base, {"width": 1.0}, batch, 1)
        return
    sc = predict(graph, optimizer, base, {"width": 1.0}, batch, 1)
    check(sc, measure(graph, optimizer, base, {"width": 1.0}, batch, 1, seeds=70),
          {"W_in", "W_h1", "W_out", "b_h1", "b_out"}, 0.15)


@pytest.mark.parametrize("name", ["W_h1", "W_out"])
def test_adafactor_on_eight_uses_refuses_each_formerly_listed_weight(name):
    """The two weights whose Adafactor gain sat 1.20x the executed one at batch 8 (formerly listed misses), each on
    its own law: the whole-model reading stops at its first refusal. The law is the one Adam's composition of the
    same model gives the weight (the transform reads it after the composition)."""
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    law = predict(graph, ADAM, base, {"width": 1.0}, 8, 1).params[(name, 0)].law
    assert law.uses == 8 and not math.isclose(law.delta.kurt, 3.0)
    with pytest.raises(FirstStepRefused, match=f"signals have kurtosis.*{PREMISE}"):
        ADAFACTOR.transform.first_step(law, DEFAULT_BETAS)


def _use_law(signals: float = 3.0, inputs: float = 3.0, atom=None, context=None, uses: int = 8):
    """`_law`'s flat uses (8) on 16 x 16 with the signals' and inputs' kurtoses, and an entry atom on the inputs, whose
    coordinates are declared i.i.d. (Gaussian rows at a Gaussian's kurtosis without an atom)."""
    from tensor_engine.step_constants import IID_ROWS, GradientLaw, Stat, dense_columns
    gaussian = math.isclose(inputs, 3.0) and atom is None
    x = Stat(1.0, kurt=inputs, atom=atom, row=GAUSSIAN_ROWS if gaussian else IID_ROWS)
    return GradientLaw(16, dense_columns(16, uses, x), 1.0, Stat(0.1, kurt=signals), float(uses), True, x,
                       context=context)


def test_the_gaussian_use_premise_is_stated_where_assumed_and_refused_where_contradicted():
    """`GAUSSIAN_USES`, for gains and action ratios alike: stated by a reading that takes a side Gaussian, not where
    both sides have constant magnitude (nothing assumed) nor where the formula reads no law (a row step's action on one
    use); a kurtosis that is neither 3 nor 1 or a declared entry atom contradicts it and refuses each reading of that
    side, while a column step's action, which does not read the signals, reads on; the kurtosis-3 atom law of
    `tests/test_use_limit.py::test_an_input_with_a_gaussians_kurtosis_can_break_the_premise`, undeclared, passes
    with the premise stated: it is an assumption, which its kurtosis cannot establish."""
    from tensor_engine.calculus import Elementwise, Orthogonal, SecondMoment
    from tensor_engine.step_constants import GAUSSIAN_USES, PointMass, StepContext
    from tensor_engine.update_norms import PostSecondMoment
    rows, columns, factored = (Elementwise(moment="rows"), Elementwise(moment="columns"),
                               Elementwise(power=2, moment="factored"))
    for transform, method, law, stated in ((rows, "first_step", {}, True),
                                           (rows, "first_step", {"signals": 1.0}, True),
                                           (factored, "first_step", {"signals": 1.0, "inputs": 1.0}, False),
                                           (rows, "action_ratio", {}, True),
                                           (rows, "action_ratio", {"signals": 1.0}, True),
                                           (factored, "action_ratio", {"signals": 1.0, "inputs": 1.0}, False),
                                           (columns, "action_ratio", {"signals": 6.0}, True),
                                           (rows, "action_ratio", {"signals": 6.0, "inputs": 6.0, "uses": 1}, False)):
        sc = StepContext(None, 1, 1, tracked=frozenset())
        getattr(transform, method)(_use_law(**law, context=sc), DEFAULT_BETAS)
        assert (GAUSSIAN_USES in sc.stated) == stated, (method, law)
    post = PostSecondMoment(Orthogonal(orthogonaliser="exact_polar"), SecondMoment("rows"), beta=0.95)
    for law in (_use_law(signals=6.0), _use_law(inputs=1.8), _use_law(atom=PointMass(2 / 3, zero=True))):
        for read in (rows.first_step, rows.action_ratio, factored.action_ratio, post.action_ratio):
            with pytest.raises(FirstStepRefused, match=PREMISE):
                read(law, DEFAULT_BETAS)
    with pytest.raises(FirstStepRefused, match=f"inputs have kurtosis.*{PREMISE}"):
        columns.action_ratio(_use_law(inputs=1.8), DEFAULT_BETAS)


def test_the_sign_steps_action_is_gated_on_its_inputs_law():
    """The sign step's own action ratio (claim `positions_sign_action`: Gaussian inputs) is gated as the readers of
    `use_limit`: `GAUSSIAN_USES` stated where it reads them Gaussian, whatever the signals; refused on inputs whose
    statistics contradict it or have one magnitude; one column pairs with none and reads no law (the ratio is 1)."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import GAUSSIAN_USES, GradientLaw, PointMass, Stat, StepContext, dense_columns
    sign = Elementwise()
    for law in ({}, {"signals": 6.0}):
        sc = StepContext(None, 1, 1, tracked=frozenset())
        assert sign.action_ratio(_use_law(**law, context=sc), DEFAULT_BETAS) == pytest.approx(
            1 + 15 * (2 / math.pi) / 8)
        assert GAUSSIAN_USES in sc.stated
    for law in ({"inputs": 1.8}, {"atom": PointMass(2 / 3, zero=True)}):
        with pytest.raises(FirstStepRefused, match=PREMISE):
            sign.action_ratio(_use_law(**law), DEFAULT_BETAS)
    with pytest.raises(FirstStepRefused, match="Gaussian inputs only"):
        sign.action_ratio(_use_law(inputs=1.0), DEFAULT_BETAS)
    sc, x = StepContext(None, 1, 1, tracked=frozenset()), Stat(1.0, kurt=1.8)
    one_column = GradientLaw(16, dense_columns(1, 8, x), 1.0, Stat(0.1), 8.0, True, x, context=sc)
    assert sign.action_ratio(one_column, DEFAULT_BETAS) == 1 and GAUSSIAN_USES not in sc.stated


def test_the_sign_steps_action_on_one_use_reads_the_inputs_declared_magnitude():
    """One use: the sign step is sign(delta) sign(x)^T, each output's action Sum_j |x_j|, so the ratio is
    1 + (n - 1) (E|x|)^2 / E x^2 for i.i.d. inputs of a known E|x| (`own_magnitude`), nothing stated: a ReLU's
    outputs (kurtosis 6, an atom at 0) at their declared E|x|, equal to the executed sign step's on draws, one
    magnitude at n, Gaussian rows at 1 + (n - 1) 2/pi. A declared law without an E|x| and inputs without a row law
    of i.i.d. coordinates (`UNCERTIFIED`, at a Gaussian's moments too) are refused; several uses read the Gaussian
    premise."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import (GAUSSIAN_USES, IID_ROWS, GradientLaw, PointMass, Stat, StepContext,
                                              dense_columns, sign_mean)
    sign = Elementwise()

    def ratio(x, uses=1):
        sc = StepContext(None, 1, 1, tracked=frozenset())
        law = GradientLaw(16, dense_columns(16, uses, x), 1.0, Stat(0.1), float(uses), True, x, context=sc)
        return sign.action_ratio(law, DEFAULT_BETAS), set(sc.stated)
    relu = {"abs_mean": sign_mean() / 2, "kurt": 6.0, "atom": PointMass(0.5, zero=True)}
    for x, expected in ((Stat(math.sqrt(0.5), **relu, row=IID_ROWS), 1 + 15 / math.pi), (_declared(1.0), 16.0),
                        (_declared(3.0), 1 + 15 * 2 / math.pi)):
        found, said = ratio(x)
        assert found == pytest.approx(expected) and GAUSSIAN_USES not in said
    rng = np.random.default_rng(0)
    signals, inputs = rng.normal(size=(20_000, 16)), np.maximum(rng.normal(size=(20_000, 16)), 0.0)
    acted = np.einsum("dij,dj->di", np.sign(signals[:, :, None] * inputs[:, None, :]), inputs)
    energy = (acted ** 2).sum(axis=1) / (16 * 16 * 0.5)         # over the isotropic value: every entry, E x^2 = 1/2
    assert abs(energy.mean() - (1 + 15 / math.pi)) < bands.z() * energy.std(ddof=1) / math.sqrt(energy.size)
    for x in (_declared(6.0), *(Stat(math.sqrt(0.5), **relu, **mark) for mark in UNCERTIFIED),
              *(Stat(1.0, **mark) for mark in UNCERTIFIED)):
        with pytest.raises(FirstStepRefused, match=UNREAD_MAGNITUDE):
            ratio(x)
    with pytest.raises(FirstStepRefused, match=PREMISE):
        ratio(Stat(math.sqrt(0.5), **relu, row=IID_ROWS), 8)


def test_sgds_action_ratio_reads_the_inputs_fourth_moment():
    """dW = -G on one use is -k delta x^T, its action ||x||^2 delta: the ratio is E ||x||^4 / (n (E x^2)^2), read on
    the inputs' row law alone (`own_fourth`): n for a fixed norm, n - 1 + kurt for i.i.d. coordinates (n + 2 for
    Gaussian rows; equal to Laplace draws'), nothing stated. Over K white uses the closed form is the coherence's,
    1 + (n + 1) / K, under `GAUSSIAN_USES`; off the Gaussian law several uses are refused, and inputs without a row
    law (`UNCERTIFIED`) at one."""
    from tensor_engine.calculus import Identity
    from tensor_engine.step_constants import FIXED_ROWS, GAUSSIAN_USES, GradientLaw, Stat, StepContext, dense_columns
    from tensor_engine.use_kernels import Uses, coherence

    def ratio(x, uses=1, **law):
        sc = StepContext(None, 1, 1, tracked=frozenset())
        read = GradientLaw(16, dense_columns(16, uses, x), 1.0, Stat(0.1), float(uses), True, x, context=sc, **law)
        return Identity().action_ratio(read, DEFAULT_BETAS), GAUSSIAN_USES in sc.stated
    assert ratio(_declared(3.0)) == (pytest.approx(18.0), False)
    assert ratio(_declared(6.0)) == (pytest.approx(21.0), False) and ratio(_declared(1.0)) == (16.0, False)
    assert ratio(Stat(1.0, kurt=6.0, row=FIXED_ROWS)) == (16.0, False)
    fourth = np.sum(np.random.default_rng(0).laplace(scale=math.sqrt(0.5), size=(200_000, 16)) ** 2, axis=1) ** 2 / 16
    assert abs(fourth.mean() - 21.0) < bands.z() * fourth.std(ddof=1) / math.sqrt(fourth.size)
    white = Uses(np.eye(1), 0.0)
    for law in ({}, {"coherence": coherence(white, white, 8, inputs=16)}):
        assert ratio(_declared(3.0), 8, **law) == (pytest.approx(1 + 17 / 8), True)
    with pytest.raises(FirstStepRefused, match=PREMISE):
        ratio(_declared(6.0), 8)
    # e.g. Gaussian rows zero together half the time have 2 (n + 2), not n - 1 + 6
    for kurt in (3.0, 6.0):
        for mark in UNCERTIFIED:
            with pytest.raises(FirstStepRefused, match=NOT_DERIVED):
                ratio(Stat(1.0, kurt=kurt, **mark))


@pytest.mark.parametrize("n,uses", [(16, 8), (8, 64)])
def test_the_action_ratios_over_several_uses_are_exact_at_the_inputs_width(n, uses):
    """E ||dW x_u||^2 over its isotropic value on K white uses of n Gaussian inputs, sampled: SGD's 1 + (n + 1) / K
    and the sign step's 1 + (n - 1) (2/pi) / K (`positions_sign_action` (1): exact at every n), also where K >> n
    and under the coherence a dense weight carries, built at its inputs' width (`use_kernels.finite_width`'s realised
    correlations are the coherent energy's, not the ratios')."""
    from tensor_engine.calculus import Elementwise, Identity
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    from tensor_engine.use_kernels import Uses, coherence
    rng, rows, draws = np.random.default_rng(0), 16, 4000
    x = rng.standard_normal((draws, uses, n))
    g = np.einsum("tum,tun->tmn", rng.standard_normal((draws, uses, rows)), x)
    white = Uses(np.eye(1), 0.0)
    for transform, step, isotropic in ((Identity(), g, uses * rows * n), (Elementwise(), np.sign(g), rows * n)):
        sampled = (np.einsum("tmn,tun->tum", step, x) ** 2).sum(axis=2).mean(axis=1) / isotropic
        for law in ({}, {"coherence": coherence(white, white, uses, inputs=n)}):
            read = GradientLaw(rows, dense_columns(n, uses, _declared(3.0)), 1.0, Stat(1.0), float(uses), True,
                               _declared(3.0), **law)
            ratio = transform.action_ratio(read, DEFAULT_BETAS)
            assert abs(sampled.mean() - ratio) < bands.z(4) * sampled.std(ddof=1) / math.sqrt(draws), (transform, law)


def test_white_uses_are_stated_where_a_parameter_reads_inputs_not_derived_white():
    """`WHITE_USES`: a parameter whose inputs are i.i.d. draws (a lookup's rows, a dense input) or the constant 1
    (`Stat.white`) reads its action ratio with nothing assumed of their realised Gram; behind a frozen map of a
    lookup's rows, or under a flat probe spectrum, the premise is stated, for a vector as for a matrix; a refused
    ratio reads nothing and states nothing, as SGD's, the sign step's and (on fewer rows than inputs) Muon's on
    inputs not certified white (`white_inputs`): a map of dense inputs (rows of a shared scale), an activation's
    outputs, a probe spectrum that is not flat."""
    from tensor_engine.assumptions import SpectralProbe
    from tensor_engine.step_constants import WHITE_USES
    sizes = {"in": 32, "hidden": 16, "out": 10}

    def head(graph, h, act=None):
        return graph.linear(h if act is None else graph.act(h, act), graph.dim("out"), "W_out")

    def constants(optimizer, encoding="one_hot", logits=head, probed=None, batch=8):
        graph = Graph()
        h = graph.linear(graph.input("x", graph.dim("in"), encoding), graph.dim("hidden", width=1), "W_in")
        graph.loss(logits(graph, h), CROSS_ENTROPY)
        derivation = derive_for(graph, optimizer)
        shape = Shape({d.name: sizes[d.name] for d in graph.dims.values()}, _ratios_of({"width": 1.0}), {})
        probe = None if probed is None else SpectralProbe(forward={(h.name, 0): probed})
        sc = step_constants(GraphModel(graph, derivation, parameterize(derivation, optimizer), shape), optimizer,
                            batch=batch, probe=probe, betas=DEFAULT_BETAS)
        white = {name: step.law.x is not None and step.law.x.white for (name, _), step in sc.params.items()}
        return WHITE_USES in sc.stated, white
    for optimizer in (ADAM, SGD, MUON):
        assert constants(optimizer) == (False, {"W_in": False, "W_out": True})         # a lookup's rows; W_in reads none
        assert constants(optimizer, "dense") == (False, {"W_in": True, "W_out": False})     # rows of a shared scale
        assert constants(optimizer, probed=np.ones(16)) == (True, {"W_in": False, "W_out": False})
        assert constants(optimizer, probed=np.linspace(1.75, 0.25, 16)) == (False, {"W_in": False, "W_out": False})
    scale = functools.partial(constants, ADAM, logits=lambda graph, h: graph.gain(h, "scale", dims=tuple(h.dims)))
    assert scale() == (False, {"W_in": False, "scale": True}) and scale("dense") == (True, {"W_in": True, "scale": False})
    assert constants(ADAM, logits=lambda graph, h: graph.bias(h, "b")) == (False, {"W_in": False, "b": True})
    gelu = functools.partial(constants, logits=functools.partial(head, act="gelu"))
    for optimizer, batch in ((MUON, 8), (ADAM, 8), (ADAM, 1)):       # gelu outputs hold no row law: each refused
        assert gelu(optimizer, batch=batch) == (False, {"W_in": False, "W_out": False})


def test_the_other_action_ratios_say_what_they_read():
    """SGD's ratio reads the Gaussian inputs' fourth moments: gated and stated as the sign step's. A transform without
    a rule reads its step isotropic and states it; a balance of one iteration is the row normalisation (side "out":
    the columns') and has its ratio, not the default's 1."""
    from tensor_engine.calculus import Elementwise, Identity
    from tensor_engine.step_constants import GAUSSIAN_USES, ISOTROPIC_ACTION, StepContext
    from tensor_engine.update_norms import Balanced

    def stated(transform, **law):
        sc = StepContext(None, 1, 1, tracked=frozenset())
        return transform.action_ratio(_use_law(**law, context=sc), DEFAULT_BETAS), set(sc.stated)
    ratio, said = stated(Identity())
    assert ratio == pytest.approx(1 + 17 / 8) and GAUSSIAN_USES in said
    with pytest.raises(FirstStepRefused, match=f"inputs have kurtosis.*{PREMISE}"):
        Identity().action_ratio(_use_law(inputs=1.8), DEFAULT_BETAS)
    assert stated(Balanced()) == (1.0, {ISOTROPIC_ACTION})
    ratios = {}
    for side, block in (("in", "rows"), ("out", "columns")):
        ratio, said = stated(Balanced(iterations=1, tau=0.0, side=side))
        assert ratio == Elementwise(moment=block).action_ratio(_use_law(), DEFAULT_BETAS)
        assert ISOTROPIC_ACTION not in said and GAUSSIAN_USES in said
        ratios[side] = ratio
    # a row step spans its K uses' inputs: 1 + (n - 1) / K on flat uses; the columns' is another number
    assert ratios["in"] == pytest.approx(1 + 15 / 8) and ratios["out"] != pytest.approx(ratios["in"])


def test_a_refused_action_ratio_refuses_the_readings_of_it_and_keeps_the_gain():
    """Adam on a gelu MLP: the hidden weights read gelu outputs, whose kurtosis contradicts the sign action's Gaussian
    inputs. The gain and the aligned step do not read the ratio and stand; rms, curvature and the greedy lr refuse
    when read, for any selection holding such a weight, and read for the input weight alone (Gaussian inputs)."""
    from tensor_engine.calculus import Elementwise
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    graph.tensors["x"].encoding = "dense"
    sc = predict(graph, ADAM, base, {"width": 1.0}, 8, 1)
    hidden = sc.params["W_h1", 0]
    assert isinstance(hidden.action_ratio, FirstStepRefused) and hidden.gain > 0
    with pytest.raises(FirstStepRefused, match=f"inputs have kurtosis.*{PREMISE}"):
        Elementwise().action_ratio(hidden.law, DEFAULT_BETAS)
    for names in (None, {"W_h1"}, {"W_in", "W_out"}):
        readings = sc.function_space(names)
        assert readings["gain"] == pytest.approx(sc.gain(names)) and readings["aligned"] > 0
        for name in ("rms", "curvature", "greedy"):
            with pytest.raises(FirstStepRefused, match=PREMISE):
                readings[name]
        assert set(readings) == {"gain", "aligned", "rms", "curvature", "greedy"} and "rms" in readings
        with pytest.raises(FirstStepRefused, match=PREMISE):      # a mapping: no access drops the refusal
            dict(readings)
    first = sc.function_space({"W_in", "b_in"})
    assert min(first.values()) > 0 and dict(first) == {name: first[name] for name in first}


def _through(op: str):
    """x (dense) -> ``op`` (a pass-through of x) -> W_in -> relu -> W_out, at 8 x 16 x 4."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    passed = {"scale": lambda: g.scale(x, Mono(), "passed", base_factor=2.0), "bias": lambda: g.bias(x, "b_x"),
              "dropout": lambda: g.dropout(x, 0.0, "passed"),
              "example dropout": lambda: g.dropout(x, 0.0, "passed", per="example")}[op]()
    g.loss(g.linear(g.act(g.linear(passed, n, "W_in"), "relu"), d_out, "W_out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    return GraphModel(g, derivation, parameterize(derivation, ADAM), Shape({"in": 8, "hidden": 16, "out": 4},
                                                                           {"width": 1.0}, {}))


@pytest.mark.parametrize("op", ["scale", "bias", "dropout", "example dropout"])
def test_a_pass_through_keeps_an_undeclared_abs_mean_undeclared(op):
    """A constant-magnitude input that declares no E|x| (kurtosis 1) through a scale, a zero bias or a dropout of rate
    0 (it executes as x, whatever its mask's kind): the weight's inputs still declare none and are read at one
    magnitude, not refused on a Gaussian E|x| the rule filled in."""
    from tensor_engine import use_limit
    from tensor_engine.step_constants import Stat, use_law
    sc = step_constants(_through(op), ADAM, input_stats={"x": Stat(1.0, kurt=1.0)}, betas=DEFAULT_BETAS)
    law = sc.params["W_in", 0].law
    assert (law.x.abs_mean, law.x.kurt) == (None, 1.0) and law.x.abs == law.x.rms
    assert use_law(law, 1) == use_limit.CONSTANT


def test_a_products_abs_mean_is_its_factors_and_undeclared_for_a_pass_through():
    """E|a b| = E|a| E|b|, each factor's own (a constant magnitude's is its RMS, declared or not); with at most one
    factor varying in magnitude and undeclared the product is that factor's law rescaled and declares none."""
    from tensor_engine.step_constants import Stat, product_abs, sign_mean
    gaussian, signs, declared = Stat(2.0), Stat(3.0, kurt=1.0), Stat(2.0, abs_mean=1.2, kurt=5.0)
    assert product_abs(gaussian, signs) is None and product_abs(signs, signs) is None
    assert product_abs(gaussian, gaussian) == pytest.approx(sign_mean() ** 2 * 4.0)
    assert product_abs(declared, signs, scale=-2.0) == pytest.approx(2.0 * 1.2 * 3.0)
    assert product_abs(declared, gaussian) == pytest.approx(1.2 * sign_mean() * 2.0)


def test_the_action_ratios_admit_white_inputs_on_a_certificate_alone():
    """SGD's and the sign step's ratios over several uses read white coordinates, admitted on i.i.d. coordinates of
    zero mean in their own basis (`white_inputs`) and on nothing else. Two counterexamples, sampled on one use of
    two inputs against the white 4 and 1 + 2/pi: x = (Z, Z), one Gaussian twice (ratios 6 and 2), and x_j = Z e_j,
    two signs times one shared Gaussian (6 and 2 again, with white second moments and a Gaussian's on each
    coordinate). Refused on one use and several: a probe spectrum of any length or a profile that is not flat, and
    inputs without a row law, whatever else they declare (`UNCERTIFIED`: a covariance, a shared scale); on several
    uses also a mean, whose raw second moments are not white where its centred ones are."""
    from tensor_engine.along import Along
    from tensor_engine.calculus import Elementwise, Identity
    from tensor_engine.step_constants import IID_ROWS, GradientLaw, Stat, dense_columns
    rng = np.random.default_rng(0)
    z = rng.standard_normal(400_000)
    offset = Along(0.5, 0.75 * np.eye(2))
    assert offset.second(2)[0, 1] == pytest.approx(0.25) and offset.cov[0, 1] == 0
    copies = ({"spectrum": np.array([2.0, 0.0])}, {"spectrum": np.array([3.0, 0.0, 0.0])},
              {"profile": np.array([2.0, 0.0])})
    for transform, energy, white in ((Identity(), (2 * z * z) ** 2 / 2, 4.0),
                                     (Elementwise(), (2 * np.abs(z)) ** 2 / 2, 1 + 2 / math.pi)):
        def ratio(x, uses=1):
            return transform.action_ratio(GradientLaw(4, dense_columns(2, uses, x), 1.0, Stat(0.1), float(uses), True,
                                                      x), DEFAULT_BETAS)
        error = bands.z() * energy.std(ddof=1) / math.sqrt(len(energy))
        assert abs(energy.mean() - white) > error       # E ||dW x||^2 / (E ||dW||_F^2 E x^2): the same for both laws
        for flat in ({}, {"spectrum": np.ones(2)}, {"profile": np.ones(2)}):
            assert ratio(_declared(3.0, **flat)) == pytest.approx(white)
            assert ratio(_declared(3.0, **flat), 8) < white
        refused = [_declared(3.0, **declared) for declared in copies] + [Stat(1.0, **mark) for mark in UNCERTIFIED]
        reasons = f"{NOT_DERIVED}|{UNREAD_MAGNITUDE}|{NOT_WHITE}|probe spectrum|{PREMISE}"
        for x in refused:
            for uses in (1, 8):
                with pytest.raises(FirstStepRefused, match=reasons):
                    ratio(x, uses)
        for x in (Stat(1.0, along=offset), Stat(1.0, row=IID_ROWS, along=Along(0.5)), Stat(1.0, row=IID_ROWS)):
            with pytest.raises(FirstStepRefused, match=NOT_WHITE):
                ratio(x, 8)
        assert ratio(Stat(1.0, row=IID_ROWS, along=Along(0.0)), 8) == ratio(_declared(3.0), 8)


def test_a_sign_step_rescaled_by_its_realised_support_reads_sides_that_are_nowhere_zero():
    """Newton-Schulz of Sign(G), a balanced step and a row or column block moment over it are, on one use, the sign
    step over the root of a side's realised nonzero count. Two inputs, each zero half the time and 1 otherwise: the
    exact polar's action energy is 1 where there is a signal, 8/3 of the isotropic value (sampled), not the sign
    step's 1.5. Two such signals on inputs of one magnitude: the executed step's action energy over the size the
    engine reads is 3/4 of the sign step's 2, the step vanishing one draw in four. The ratio is the sign step's
    only where a rescaled side's entries are nowhere zero by its row law (`nowhere_zero`): refused under an atom
    and on a side without a row law, whatever its marginal law; one magnitude is never zero under any declared
    atom."""
    from dataclasses import replace

    from tensor_engine.calculus import Elementwise, Orthogonal
    from tensor_engine.step_constants import IID_ROWS, GradientLaw, PointMass, Stat, dense_columns
    from tensor_engine.update_norms import Balanced, PostSecondMoment, SignOrthogonal
    rng = np.random.default_rng(0)
    x = (rng.random((400_000, 2)) < 0.5).astype(float)
    count = x.sum(axis=1)
    energy = np.divide(np.abs(x).sum(axis=1) ** 2, count, out=np.zeros(len(x)), where=count > 0)    # ||u v^T x||^2
    size, ms = (count > 0).mean(), (x * x).mean()
    error = bands.z() * energy.std(ddof=1) / math.sqrt(len(energy)) / (size * ms)
    assert energy.mean() / (size * ms) == pytest.approx(8 / 3, abs=error)
    sparse = Stat(math.sqrt(0.5), 0.0, 0.5, 2.0, atom=PointMass(0.5, zero=True), row=IID_ROWS)
    signs = _declared(1.0)

    def law(signals, inputs):
        return GradientLaw(2, dense_columns(2, 1, inputs), 1.0, signals, 1.0, True, inputs)
    assert Elementwise().action_ratio(law(signs, sparse), DEFAULT_BETAS) == 1.5         # the sign step's own
    over_sign = SignOrthogonal()
    size = over_sign.first_step(law(sparse, signs), DEFAULT_BETAS).fro
    acted = np.array([(over_sign.execute(torch.tensor(np.outer(d, np.ones(2))), {}, 1, DEFAULT_BETAS, 0.0)
                       .sum(dim=1) ** 2).sum().item() if d.any() else 0.0
                      for d in (rng.random((4000, 2)) < 0.5).astype(float)]) / size ** 2
    error = bands.z() * acted.std(ddof=1) / math.sqrt(len(acted))
    assert acted.mean() == pytest.approx(1.5, abs=error) and 2.0 - acted.mean() > error
    rescaled = ((over_sign, (0, 1)), (Balanced(), (1,)), (Balanced(side="out"), (0,)),
                (PostSecondMoment(over_sign, "rows"), (1,)), (PostSecondMoment(over_sign, "columns"), (0,)))
    unlawed = Stat(1.0, kurt=1.0)                   # one magnitude with no row law: nothing certifies its support
    for transform, sides in rescaled:
        for side in (0, 1):
            for zeroed in (sparse, unlawed):
                read = law(*((zeroed, signs) if side == 0 else (signs, zeroed)))
                if side in sides:
                    with pytest.raises(FirstStepRefused, match="realised nonzero count"):
                        transform.action_ratio(read, DEFAULT_BETAS)
                elif zeroed is unlawed and side == 1:    # the sign step's own reads the inputs' row law
                    with pytest.raises(FirstStepRefused, match=UNREAD_MAGNITUDE):
                        transform.action_ratio(read, DEFAULT_BETAS)
                else:
                    own = Elementwise().action_ratio(read, DEFAULT_BETAS)
                    assert transform.action_ratio(read, DEFAULT_BETAS) == own
        for atom in (None, PointMass(0.5), PointMass(0.5, zero=True)):
            assert transform.action_ratio(law(signs, replace(signs, atom=atom)), DEFAULT_BETAS) == 2.0
    for exact in (PostSecondMoment(over_sign, "entry"), PostSecondMoment(Orthogonal(), "entry")):   # Sign(G) itself
        assert exact.action_ratio(law(signs, sparse), DEFAULT_BETAS) == 1.5


def test_a_scalar_reading_the_steps_rms_keeps_the_ratio_only_where_the_law_fixes_it():
    """A wrapper dividing by the step's realised RMS (`Wrapper.scalar_reads_step`) has the inner's action ratio only
    where that RMS is the same at every draw (`Transform.step_rms`). Executed on one use of 8 inputs: the unit-RMS
    sign step on inputs zero half the time has 8 / (1 - 2^-8), not the sign step's 4.5, and unit-RMS SGD on
    Gaussian inputs has 8, not SGD's 10. Both refuse, as LAMB, AdaMuon and LARS do under an atom on either side,
    on a side without a row law, and on several uses (two signals each zero half the time leave no step one draw
    in four). Sides that are nowhere zero fix a sign step's RMS, sides of one magnitude SGD's: the inner's ratio,
    as under a shape's constant."""
    from tensor_engine.calculus import Elementwise, Identity, MemoryClass
    from tensor_engine.step_constants import IID_ROWS, GradientLaw, PointMass, Stat, dense_columns
    from tensor_engine.update_norms import ADAMUON_STEP, UnitRMS
    sign, sgd = (cls(memory_class=MemoryClass.FIXED) for cls in (Elementwise, Identity))
    sparse = Stat(math.sqrt(0.5), 0.0, 0.5, 2.0, atom=PointMass(0.5, zero=True), row=IID_ROWS)
    signs, gaussian = _declared(1.0), _declared(3.0)
    rng = np.random.default_rng(0)

    def ratio(transform, x, uses=1, signals=signs, rows=16):
        law = GradientLaw(rows, dense_columns(8, uses, x), 1.0, signals, float(uses), True, x)
        return transform.action_ratio(law, DEFAULT_BETAS)

    def executed(inner, inputs):
        """E ||U x||^2 over E ||U||_F^2 E x^2 of the executed unit-RMS step on rank-one draws, and its band."""
        step = UnitRMS(inner, by="actual")
        acted, sizes = [], []
        for x in inputs:
            g = torch.tensor(np.outer(rng.standard_normal(16), x))
            update = step.execute(g, {}, 1, DEFAULT_BETAS, 1e-30).numpy() if x.any() else np.zeros((16, 8))
            acted.append(((update @ x) ** 2).sum())
            sizes.append((update ** 2).sum())
        scale = np.mean(sizes) * (inputs ** 2).mean()
        return np.mean(acted) / scale, bands.z() * np.std(acted, ddof=1) / math.sqrt(len(acted)) / scale
    found, error = executed(sign, (rng.random((4000, 8)) < 0.5).astype(float))
    assert found == pytest.approx(8 / (1 - 2.0 ** -8), abs=error) and abs(found - ratio(sign, sparse)) > error
    assert ratio(sign, sparse) == pytest.approx(4.5)
    found, error = executed(sgd, rng.standard_normal((4000, 8)))
    assert found == pytest.approx(8.0, abs=error) and abs(found - ratio(sgd, gaussian)) > error
    unlawed = Stat(1.0, kurt=1.0)
    for transform in (UnitRMS(sign, by="actual"), LAMB.transform, ADAMUON_STEP):
        for sides in ({"x": sparse}, {"x": signs, "signals": sparse}, {"x": signs, "signals": unlawed},
                      {"x": signs, "signals": sparse, "uses": 2, "rows": 1}, {"x": gaussian, "uses": 8}):
            with pytest.raises(FirstStepRefused, match="realised RMS.*at every draw|realised nonzero count"):
                ratio(transform, **sides)
        assert ratio(transform, signs) == 8.0
        assert ratio(transform, gaussian, signals=gaussian) == ratio(sign, gaussian)
    for transform in (UnitRMS(sgd, by="actual"), LARS.transform):
        for sides in ({"x": gaussian}, {"x": gaussian, "uses": 8}, {"x": signs, "signals": unlawed}):
            with pytest.raises(FirstStepRefused, match="realised RMS.*at every draw"):
                ratio(transform, **sides)
        assert ratio(transform, signs) == ratio(sgd, signs) == 8.0      # every entry of G has one size
    assert executed(sgd, rng.choice([-1.0, 1.0], size=(16, 8)))[0] == pytest.approx(8.0)
    assert ratio(UnitRMS(sign), sparse) == pytest.approx(4.5)


def test_a_clip_is_inactive_only_under_a_per_draw_bound_of_the_step():
    """A clip leaves the inner's action ratio only where its factor is the same at every draw. One unit signal on
    two inputs, each 1 or 3 equally often, under SGD clipped at RMS 2.5: the gradient's RMS is 1, sqrt(5) or 3, the
    law's sqrt(5) < 2.5, and the clip binds on the (3, 3) draw: the executed ratio is 2.487 (enumerated), not SGD's
    2.64, so the reading is refused, as wherever no per-draw bound of the step's RMS is under the threshold
    (`Transform.step_rms`). A sign step's RMS is at most 1 at every draw (Adafactor's clip at 1 never binds on one
    use, whatever the support); sides of one magnitude fix SGD's, so the clip's factor."""
    from tensor_engine.calculus import Elementwise, Identity, MemoryClass
    from tensor_engine.step_constants import IID_ROWS, GradientLaw, PointMass, Stat, dense_columns
    from tensor_engine.update_norms import Clipped
    sign, sgd = (cls(memory_class=MemoryClass.FIXED) for cls in (Elementwise, Identity))
    signs, gaussian = _declared(1.0), _declared(3.0)
    one_or_three = Stat(math.sqrt(5.0), abs_mean=2.0, kurt=41 / 25, row=IID_ROWS)

    def ratio(transform, x, uses=1, signals=signs, rows=16, cols=8):
        law = GradientLaw(rows, dense_columns(cols, uses, x), 1.0, signals, float(uses), True, x)
        return transform.action_ratio(law, DEFAULT_BETAS)
    clipped = Clipped(sgd, 2.5)
    draws = [np.array([[a, b]]) for a in (1.0, 3.0) for b in (1.0, 3.0)]      # G = delta x^T, delta = 1
    steps = [clipped.execute(torch.tensor(g), {}, 1, DEFAULT_BETAS, 0.0).numpy() for g in draws]
    assert [bool(np.allclose(u, g)) for u, g in zip(steps, draws)] == [True, True, True, False]
    acted = np.mean([((u @ g.T) ** 2).sum() for u, g in zip(steps, draws)])
    size = np.mean([(u ** 2).sum() for u in steps])
    assert acted / (size * 5.0) == pytest.approx(2.487, abs=1e-3)
    assert ratio(sgd, one_or_three, rows=1, cols=2) == pytest.approx(2.64)
    sparse = Stat(math.sqrt(0.5), 0.0, 0.5, 2.0, atom=PointMass(0.5, zero=True), row=IID_ROWS)
    refused = ((clipped, {"x": one_or_three, "rows": 1, "cols": 2}), (Clipped(sgd, 100.0), {"x": gaussian}),
               (Clipped(sign, 0.25), {"x": sparse}), (Clipped(sign, 0.25), {"x": gaussian, "uses": 8}),
               (ADAFACTOR.transform, {"x": gaussian, "uses": 8}))
    for transform, sides in refused:
        with pytest.raises(FirstStepRefused, match="per-draw upper bound"):
            ratio(transform, **sides)
    assert ratio(ADAFACTOR.transform, sparse) == ratio(sign, sparse) == pytest.approx(4.5)
    assert ratio(Clipped(sign, 1.0), gaussian, uses=8) == ratio(sign, gaussian, uses=8)
    for d in (0.25, 4.0):       # binding or not: one factor at every draw
        assert ratio(Clipped(sgd, d), signs) == ratio(sgd, signs) == 8.0
        assert ratio(Clipped(sign, d), gaussian, signals=gaussian) == ratio(sign, gaussian)


def test_muons_one_use_step_holds_the_input_whole():
    """One use's Muon step is p(1) d x^T / (||d|| ||x||): its action on x has energy p(1)^2 ||x||^2 at every draw, n
    times the isotropic value whatever the inputs' law, where neither side can be zero (`never_zero`). Executed
    with the exact polar on one row and x = (Z, Z), one Gaussian twice: 2, though the inputs are not white.
    Refused on a side without a row law, and where an atom can zero one."""
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.step_constants import FIXED_ROWS, IID_ROWS, GradientLaw, PointMass, Stat, dense_columns
    polar = Orthogonal(orthogonaliser="exact_polar")
    rng = np.random.default_rng(0)
    for z, d in zip(rng.standard_normal(8), rng.standard_normal(8)):
        x = np.array([z, z])
        step = polar.execute(torch.tensor(d * x[None, :]), {}, 1, DEFAULT_BETAS, 0.0).numpy()
        assert ((step @ x) ** 2).sum() == pytest.approx((step ** 2).sum() * (x ** 2).sum())    # ||U||_F^2 ||x||^2

    def ratio(signals, x, rows=1, cols=2, transform=polar):
        return transform.action_ratio(GradientLaw(rows, dense_columns(cols, 1, x), 1.0, signals, 1.0, True, x),
                                      DEFAULT_BETAS)
    copies = _declared(3.0, spectrum=np.array([2.0, 0.0]))
    assert ratio(_declared(3.0), copies) == 2
    assert ratio(Stat(1.0, row=FIXED_ROWS), Stat(1.0, kurt=7.0, row=FIXED_ROWS)) == 2
    assert ratio(_declared(3.0), _declared(6.0), 16, 16, Orthogonal()) == 16
    sparse = Stat(math.sqrt(0.5), 0.0, 0.5, 2.0, atom=PointMass(0.5, zero=True), row=IID_ROWS)
    for signals, x in ((Stat(1.0), _declared(3.0)), (_declared(3.0), Stat(1.0)), (sparse, _declared(3.0)),
                       (_declared(3.0), sparse)):
        with pytest.raises(FirstStepRefused, match="nonzero at every draw"):
            ratio(signals, x)


def _mixed_inputs(op: str):
    """a, b (dense) -> ``op`` (a new law of them) -> W_in -> relu -> W_out, at 8 x 16 x 4."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    a, b = (g.input(name, d_in, encoding="dense") for name in "ab")
    mixed = {"mul": lambda: g.mul(a, b, "mixed"), "dropout": lambda: g.dropout(a, 0.25, "mixed")}[op]()
    g.loss(g.linear(g.act(g.linear(mixed, n, "W_in"), "relu"), d_out, "W_out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    return GraphModel(g, derivation, parameterize(derivation, ADAM), Shape({"in": 8, "hidden": 16, "out": 4},
                                                                           {"width": 1.0}, {}))


def test_an_undeclared_magnitude_of_another_law_is_never_declared():
    """`Stat.known_abs` is a declared E|x|, the RMS at one magnitude, a Gaussian's at kurtosis 3, and none for any
    other undeclared law: a product, a mixture or a dropout of such a law declares none (`product_abs`,
    `mixture_abs`), where the Gaussian's filled in would be read as declared. Two unit Laplace factors' product has
    E|x| = 1/2, so the one-use sign ratio at 16 inputs is 4.75 (sampled), not the 7.08 of (2/pi)^2: it reads none
    and refuses, and reads the declared one."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import (IID_ROWS, GradientLaw, PointMass, Stat, dense_columns, mixture_abs,
                                              product_abs, sign_mean)
    laplace, gaussian, signs, declared = Stat(1.0, kurt=6.0), Stat(2.0), Stat(3.0, kurt=1.0), Stat(1.0, 0.0, 0.7, 6.0)
    assert [x.known_abs for x in (laplace, gaussian, signs, declared)] == [None, 2.0 * sign_mean(), 3.0, 0.7]
    # 0 two times in three, else +-sqrt(3): kurtosis 3 and E|x| = 1 / sqrt(3), no Gaussian's
    assert Stat(1.0, kurt=3.0, atom=PointMass(2 / 3, zero=True)).known_abs is None
    assert laplace.abs == sign_mean()               # the gain's fallback, never declared from
    for factor in (laplace, gaussian, signs, declared):
        assert product_abs(laplace, factor) is None and mixture_abs([laplace, factor]) is None
    assert mixture_abs([gaussian, signs, declared]) == pytest.approx((2.0 * sign_mean() + 3.0 + 0.7) / 3)

    def ratio(abs_mean):
        x = Stat(1.0, kurt=36.0, abs_mean=abs_mean, row=IID_ROWS)
        return Elementwise().action_ratio(GradientLaw(16, dense_columns(16, 1, x), 1.0, Stat(0.1), 1.0, True, x),
                                          DEFAULT_BETAS)
    with pytest.raises(FirstStepRefused, match=UNREAD_MAGNITUDE):
        ratio(product_abs(laplace, laplace))
    draws = np.random.default_rng(0).laplace(scale=math.sqrt(0.5), size=(2, 400_000, 16)).prod(axis=0)
    energy = np.abs(draws).sum(axis=1) ** 2 / 16
    assert energy.mean() == pytest.approx(ratio(0.5), abs=bands.z() * energy.std(ddof=1) / math.sqrt(len(energy)))
    assert ratio(0.5) == 1 + 15 * 0.25
    for op in ("mul", "dropout"):                   # the shipped rules: inputs of kurtosis 6 declaring no E|x|
        stats = {name: Stat(1.0, kurt=6.0) for name in "ab"}
        x = step_constants(_mixed_inputs(op), ADAM, input_stats=stats, betas=DEFAULT_BETAS).params["W_in", 0].law.x
        assert x.abs_mean is None and x.kurt == pytest.approx({"mul": 36.0, "dropout": 8.0}[op])
        known = {name: Stat(1.0, 0.0, 0.7, 6.0) for name in "ab"}
        x = step_constants(_mixed_inputs(op), ADAM, input_stats=known, betas=DEFAULT_BETAS).params["W_in", 0].law.x
        assert x.abs_mean == pytest.approx({"mul": 0.49, "dropout": 0.7}[op])
    atom = {"a": Stat(1.0, kurt=3.0, atom=PointMass(2 / 3, zero=True))}
    assert step_constants(_mixed_inputs("dropout"), ADAM, input_stats=atom,
                          betas=DEFAULT_BETAS).params["W_in", 0].law.x.abs_mean is None


def _short_conv(kernel: int):
    """x (dense) -> a short convolution of ``kernel`` taps -> W_out, at 16 channels."""
    g = Graph()
    d_in, d_out, taps = g.dim("in"), g.dim("out"), g.dim("kernel")
    g.loss(g.linear(g.shortconv(g.input("x", d_in, encoding="dense"), taps, "conv"), d_out, "W_out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    return GraphModel(g, derivation, parameterize(derivation, ADAM), Shape({"in": 16, "out": 4, "kernel": kernel},
                                                                           {"width": 1.0}, {}))


def test_a_short_convolution_declares_the_magnitude_its_inputs_law_gives():
    """Under Gaussian taps y_t is Gaussian given a Gaussian x's taps (E|y_t| = sqrt(2/pi) s E chi_{c_t} rms, c_t
    the taps in position t's zero-padded window) or given an x of one magnitude (sqrt(2/pi) s sqrt(c_t) rms); any
    other x's E|y| needs its window's norm and is not declared. One tap of a Laplace x has E|y| = E|w| E|x| =
    sqrt(2/pi) / sqrt(2) of its RMS (sampled), no Gaussian's sqrt(2/pi): it declares none, and its kurtosis is
    3 (1 + (kurt_x - 1) / taps) = 18. Two positions under two taps hold windows of 1 and 2 taps: E|y| and E y^4
    are the positions' means (sampled), not those of a window of 1.5 taps."""
    from tensor_engine.step_constants import Stat, chi_mean, sign_mean

    def y(kernel=4, seq_len=1, **law):
        constants = step_constants(_short_conv(kernel), ADAM, input_stats={"x": Stat(1.0, **law)}, batch=1,
                                   seq_len=seq_len, betas=DEFAULT_BETAS)
        return constants.params["W_out", 0].law.x
    rng = np.random.default_rng(0)
    draws = np.abs(rng.standard_normal(400_000) * rng.laplace(scale=math.sqrt(0.5), size=400_000))
    error = bands.z() * draws.std(ddof=1) / math.sqrt(len(draws))
    assert draws.mean() == pytest.approx(sign_mean() / math.sqrt(2), abs=error) and sign_mean() - draws.mean() > error
    laplace, gaussian, signs = y(kurt=6.0), y(), y(kurt=1.0)
    assert laplace.abs_mean is None and laplace.kurt == pytest.approx(18.0)
    assert gaussian.abs_mean == pytest.approx(sign_mean() ** 2 * gaussian.rms) and gaussian.kurt == pytest.approx(9.0)
    assert signs.abs_mean == pytest.approx(sign_mean() * signs.rms) and signs.kurt == pytest.approx(3.0)
    assert y(kurt=6.0, abs_mean=math.sqrt(0.5)).abs_mean is None
    w, x = rng.standard_normal((2, 400_000, 2))
    windows = np.stack([w[:, 0] * x[:, 0], w[:, 0] * x[:, 1] + w[:, 1] * x[:, 0]])     # positions 0 and 1, unit s
    padded = y(2, 2)
    scale = padded.rms / math.sqrt((windows ** 2).mean())
    one_window = {1: sign_mean() * chi_mean(1.5) / math.sqrt(1.5) * padded.rms, 4: 3 * (1 + 2 / 1.5) * padded.rms ** 4}
    for power, declared in ((1, padded.abs_mean), (4, padded.kurt * padded.rms ** 4)):
        sampled = (np.abs(windows) * scale) ** power
        error = bands.z() * sampled.std(ddof=1) / math.sqrt(sampled.size)
        assert sampled.mean() == pytest.approx(declared, abs=error) and abs(sampled.mean() - one_window[power]) > error
    assert padded.abs_mean == pytest.approx(sign_mean() * (chi_mean(1) + chi_mean(2)) / 2 / math.sqrt(1.5) * padded.rms)
    ones = y(2, 2, kurt=1.0)
    assert ones.abs_mean == pytest.approx(sign_mean() * (1 + math.sqrt(2)) / 2 / math.sqrt(1.5) * ones.rms)


def _behind(optimizer, op: str):
    """x (dense) -> W_in -> h -> ``op`` of h -> W_out, at 8 x 16 x 4, and h's name: a dropout of rate 0 or 1/2, or
    h times a ReLU gate of another input."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding="dense"), n, "W_in")
    gate = functools.partial(g.input, "c", d_in, encoding="dense")
    passed = {"identity": lambda: g.dropout(h, 0.0, "passed"), "dropout": lambda: g.dropout(h, 0.5, "passed"),
              "gate": lambda: g.mul(h, g.act(g.linear(gate(), n, "W_gate"), "relu"), "passed")}[op]()
    g.loss(g.linear(passed, d_out, "W_out"), CROSS_ENTROPY)
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, optimizer), Shape({"in": 8, "hidden": 16, "out": 4},
                                                                                 {"width": 1.0}, {}))
    return model, h.name


@pytest.mark.parametrize("op", ["dropout", "gate"])
def test_a_signal_through_a_mask_or_a_gate_certifies_no_support(op):
    """A dropout of rate 1/2, or a product with a ReLU gate, zeroes the signals behind it draw by draw, and its
    backward declares no atom of them: a traced signal has no row law, so a step over its realised support or RMS
    (LAMB; Newton-Schulz of Sign(G)) is refused on one use, where the atom's absence admitted it."""
    from tensor_engine.update_norms import SignOrthogonal
    model, _ = _behind(LAMB, op)
    step = step_constants(model, LAMB, batch=1, betas=DEFAULT_BETAS).params["W_in", 0]
    assert step.law.delta.row is None and step.law.delta.atom is None and step.gain > 0
    assert isinstance(step.action_ratio, FirstStepRefused) and "at every draw" in str(step.action_ratio)
    with pytest.raises(FirstStepRefused, match="realised nonzero count"):
        SignOrthogonal().action_ratio(step.law, DEFAULT_BETAS)


def test_a_pooled_kurtosis_of_three_declares_no_gaussian_magnitude():
    """Two unit Laplace coordinates joined with three signs: the pooled kurtosis is 3 and E|x| no Gaussian's. The
    one-use sign ratio on the five, 1 + ((Sum_j E|x_j|)^2 - Sum_j (E|x_j|)^2) / n = 4.097 (sampled), is refused: the
    joined coordinates are no i.i.d. draws of one law, and a Gaussian's 3.546 is not read off their kurtosis."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import IID_ROWS, Stat, sign_mean
    g = Graph()
    a, b = (g.input(name, g.dim(name), encoding="dense") for name in "ab")
    g.loss(g.linear(g.concat([a, b], (g.dim("both"),), "both"), g.dim("classes"), "W"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape({"a": 2, "b": 3, "both": 5, "classes": 4}, {}, {}))
    stats = {"a": Stat(1.0, kurt=6.0, row=IID_ROWS), "b": Stat(1.0, kurt=1.0, row=IID_ROWS)}
    step = step_constants(model, ADAM, input_stats=stats, batch=1, betas=DEFAULT_BETAS).params["W", 0]
    x = step.law.x
    assert x.kurt == pytest.approx(3.0) and x.abs_mean is None and x.row is None
    rng = np.random.default_rng(0)
    draws = np.concatenate([rng.laplace(scale=math.sqrt(0.5), size=(400_000, 2)),
                            rng.choice([-1.0, 1.0], size=(400_000, 3))], axis=1)
    energy = np.abs(draws).sum(axis=1) ** 2 / 5
    error = bands.z() * energy.std(ddof=1) / math.sqrt(len(energy))
    means = np.array([math.sqrt(0.5)] * 2 + [1.0] * 3)
    assert energy.mean() == pytest.approx(1 + (means.sum() ** 2 - (means ** 2).sum()) / 5, abs=error)
    assert abs(energy.mean() - (1 + 4 * sign_mean() ** 2)) > error
    assert isinstance(step.action_ratio, FirstStepRefused)
    with pytest.raises(FirstStepRefused, match=UNREAD_MAGNITUDE):
        Elementwise().action_ratio(step.law, DEFAULT_BETAS)


def _normed(dropped: bool):
    """x (dense, i.i.d. Gaussian) -> a dropout of rate 0 where ``dropped`` -> RMSNorm over the fixed-size features ->
    W_out, at 8 x 4."""
    g = Graph()
    d_in, d_out = g.dim("in"), g.dim("out")
    x = g.input("x", d_in, encoding="dense")
    h = g.norm(g.dropout(x, 0.0, "passed") if dropped else x, "rms", kind="rms")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    return GraphModel(g, derivation, parameterize(derivation, ADAM), Shape({"in": 8, "out": 4}, {"width": 1.0}, {}))


def test_a_dropout_of_rate_zero_keeps_every_law_of_its_input():
    """A dropout that executes as x (`identity_rule`) passes x's row law, whiteness and probe spectrum: an RMSNorm
    over a fixed-size group after it reads the Gaussian rows' statistic as it does without the dropout (it refused:
    no row law), and a weight reading the dropped inputs states no `WHITE_USES`. A probe that measured x's
    covariance (x = (Z, Z, ...): a spectrum that is not flat) and not the dropout's output still refuses SGD's and
    the sign step's ratios on the weight behind it, as on x itself."""
    from tensor_engine.assumptions import SpectralProbe
    from tensor_engine.step_constants import WHITE_USES
    plain, dropped = (step_constants(_normed(flag), ADAM, betas=DEFAULT_BETAS) for flag in (False, True))
    assert dropped.gain() == plain.gain() > 0
    assert dropped.function_space()["aligned"] == plain.function_space()["aligned"]
    passed = step_constants(_through("dropout"), ADAM, betas=DEFAULT_BETAS)
    x = passed.params["W_in", 0].law.x
    assert x.row == GAUSSIAN_ROWS and x.white
    passed.function_space({"W_in"})["rms"]
    assert WHITE_USES not in passed.stated
    for optimizer in (ADAM, SGD):
        for batch in (1, 8):
            for source in (False, True):
                model, h = _behind(optimizer, "identity")
                keys = [(h, 0)] if source else [(h, 0), ("passed", 0)]
                probe = SpectralProbe(forward={key: np.linspace(1.75, 0.25, 16) for key in keys})
                read = step_constants(model, optimizer, batch=batch, probe=probe, betas=DEFAULT_BETAS)
                step = read.params["W_out", 0]
                assert np.array_equal(step.law.x.spectrum, np.linspace(1.75, 0.25, 16))
                assert isinstance(step.action_ratio, FirstStepRefused), (optimizer, batch, source)


def test_a_transposed_post_moment_step_reads_the_block_it_executes():
    """A row normaliser of a matrix stored (in, out) executes column blocks (`PostSecondMoment.stored_block`): its
    first step and action ratio are the column normaliser's. On inputs shared by all uses the row action reads no law
    (the ratio is the columns' count), the transposed one reads the inputs' and refuses a kurtosis of 6."""
    from tensor_engine.calculus import Orthogonal, SecondMoment
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    from tensor_engine.update_norms import PostSecondMoment
    from tensor_engine.use_kernels import Uses, coherence
    rows, columns = (PostSecondMoment(Orthogonal(orthogonaliser="exact_polar"), SecondMoment(block), beta=0.95)
                     for block in ("rows", "columns"))
    stored, flat = rows.transposed(), Stat(1.0)
    law = GradientLaw(12, dense_columns(24, 8, flat), 1.0, Stat(0.1), 8.0, True, flat)
    for read in ("first_step", "action_ratio"):
        assert getattr(stored, read)(law, DEFAULT_BETAS) == getattr(columns, read)(law, DEFAULT_BETAS)
        assert getattr(stored, read)(law, DEFAULT_BETAS) != getattr(rows, read)(law, DEFAULT_BETAS)
    shared, signals = Uses(np.ones((1, 1)), 1.0), Uses(np.ones((1, 1)), 0.0)
    x = Stat(1.0, kurt=6.0, rho_across=1.0, uses=shared)
    one_input = GradientLaw(16, dense_columns(16, 8, x), 1.0, Stat(0.1), 8.0, True, x,
                            coherence=coherence(shared, signals, 8))
    assert rows.action_ratio(one_input, DEFAULT_BETAS) == 16
    with pytest.raises(FirstStepRefused, match=f"inputs have kurtosis.*{PREMISE}"):
        stored.action_ratio(one_input, DEFAULT_BETAS)


def test_the_inverse_steps_size_is_gated_on_both_sides_laws():
    """E Sum s^-2 by the Wishart inverse mean is the Gaussian ensemble's: an inverse moment reads the smallest
    singular values, so inputs or signals whose statistics contradict a Gaussian's (or have one magnitude) refuse it,
    and a Gaussian law states `GAUSSIAN_USES`."""
    from tensor_engine.step_constants import (GAUSSIAN_USES, GradientLaw, PointMass, Stat, StepContext,
                                              gaussian_sides, lookup_columns, spectral_response)
    sc = StepContext(None, 1, 1, tracked=frozenset())
    assert spectral_response(_use_law(context=sc), -1.0).fro > 0 and GAUSSIAN_USES in sc.stated
    for law in (_use_law(signals=6.0), _use_law(inputs=1.8), _use_law(atom=PointMass(0.5, zero=True))):
        with pytest.raises(FirstStepRefused, match=PREMISE):
            spectral_response(law, -1.0)
    with pytest.raises(FirstStepRefused, match="Gaussian inputs only"):
        spectral_response(_use_law(inputs=1.0), -1.0)
    for kurt in (3.0, 6.0):         # a lookup has no inputs' law: its signals alone are judged
        signals = Stat(0.1, kurt=kurt)
        lookup = GradientLaw(16, lookup_columns([2.0] * 8, signals), 1.0, signals, 16.0, True, None)
        if kurt == 3:
            gaussian_sides(lookup, "a reading")
        else:
            with pytest.raises(FirstStepRefused, match=f"signals have kurtosis.*{PREMISE}"):
                gaussian_sides(lookup, "a reading")


def _declared(kurt: float, **given):
    """A hand-declared side of unit RMS and i.i.d. coordinates: Gaussian at kurtosis 3, draws of another law else."""
    from tensor_engine.step_constants import IID_ROWS, Stat
    return Stat(1.0, kurt=kurt, row=GAUSSIAN_ROWS if kurt == 3.0 else IID_ROWS, **given)


def _one_use(signals, inputs, rows: int = 16, cols: int = 16):
    """One dense use's law on ``rows`` x ``cols`` with the given sides."""
    from tensor_engine.step_constants import GradientLaw, StepContext, dense_columns
    return GradientLaw(rows, dense_columns(cols, 1, inputs), 1.0, signals, 1.0, True, inputs,
                       context=StepContext(None, 1, 1, tracked=frozenset()))


def _uncertified() -> tuple[dict, ...]:
    """Declarations that leave a side's squared norm without a derived law (`step_constants.norm_shape`)."""
    from tensor_engine.along import Along
    from tensor_engine.step_constants import SCALED_ROWS, PointMass
    return ({}, {"gated": True}, {"row": SCALED_ROWS}, {"row": frozenset({"d"})},
            {"row_atom": PointMass(0.5, zero=True)}, {"along": None}, {"along": Along(cov=np.ones((16, 16)))})


UNCERTIFIED = _uncertified()
NOT_DERIVED = "whose squared norm's law is not derived"


def test_a_rank_one_norm_admits_a_side_on_its_row_law_alone():
    """One use's norm is read on a side's row law (`norm_shape`), never on its marginal moments. x_j = Z e_j, 16
    signs times one shared standard Gaussian, has a Gaussian's kurtosis and E|x| on every coordinate and the norm
    4 |Z|, whose mean is sqrt(2/pi) of the RMS one: under the lower end i.i.d. Gaussian coordinates give. Without a
    row law a side is refused at any kurtosis and whatever else is declared (`UNCERTIFIED`), on either side and on a
    lookup's one live column."""
    from tensor_engine.step_constants import GradientLaw, Stat, gain_bounds, gradient_spectrum, lookup_columns
    fixed = _declared(1.0)
    lower, upper = (end / 16 for end in gain_bounds(_one_use(fixed, _declared(3.0)), 0.5))
    rng = np.random.default_rng(0)
    shared = np.abs(rng.standard_normal(200_000))               # ||x|| / 4 of the shared scale's draws
    assert shared.mean() + bands.z() * shared.std(ddof=1) / math.sqrt(shared.size) < lower < upper == 1.0
    for marks in UNCERTIFIED:
        for kurt in (3.0, 2.0):
            side = Stat(1.0, kurt=kurt, **marks)
            for read in (_one_use(fixed, side), _one_use(side, fixed),
                         GradientLaw(16, lookup_columns([1] + [0] * 15, side), 1.0, side, 1.0, True)):
                with pytest.raises(FirstStepRefused, match=NOT_DERIVED):
                    gradient_spectrum(read)
            with pytest.raises(FirstStepRefused, match=f"inputs {NOT_DERIVED}"):
                gain_bounds(_one_use(fixed, side), 0.5)


def test_a_fixed_norm_side_is_one_value_at_every_order():
    """A row uniform on the sphere of 16 unit-RMS coordinates has squared norm 16 at every draw and coordinate
    kurtosis 8/3: E ||x||^4 is 256, where i.i.d. coordinates of that kurtosis have 256 (1 + (8/3 - 1) / 16).
    `FIXED_ROWS` reads the one value at orders 1 and 4; the i.i.d. law its own exact second moment. A value given
    entry by entry ((1, 2): squared norm 5) is fixed the same way, its covariance along its axes notwithstanding."""
    from dataclasses import replace
    from tensor_engine.along import structured
    from tensor_engine.latent import valued
    from tensor_engine.step_constants import FIXED_ROWS, IID_ROWS, Stat, StepContext, gain_bounds
    rng = np.random.default_rng(0)
    sphere = rng.standard_normal((200_000, 16))
    sphere *= 4 / np.linalg.norm(sphere, axis=1, keepdims=True)
    fourth = sphere[:, 0] ** 4
    assert abs(fourth.mean() - 8 / 3) < bands.z() * fourth.std(ddof=1) / math.sqrt(fourth.size)
    assert (sphere ** 2).sum(axis=1) == pytest.approx(16.0)
    fixed = _declared(1.0)
    on_sphere = Stat(1.0, kurt=8 / 3, row=FIXED_ROWS)
    assert gain_bounds(_one_use(fixed, on_sphere), 0.5) == pytest.approx((16.0, 16.0))
    assert gain_bounds(_one_use(fixed, on_sphere), 2.0) == pytest.approx((256.0 ** 2, 256.0 ** 2))
    independent = 256.0 ** 2 * (1 + (8 / 3 - 1) / 16)
    assert gain_bounds(_one_use(fixed, replace(on_sphere, row=IID_ROWS)), 2.0) == pytest.approx((independent,) * 2)
    value = valued(np.array([1.0, 2.0]), Stat(1.0), StepContext(None, 1, 1, tracked=frozenset()), ("d",))
    assert value.row == frozenset({"d"}) and structured(value.along)
    read = _one_use(fixed, replace(value, row=FIXED_ROWS), cols=2)      # as `Linear` places a row inside its side
    assert gain_bounds(read, 0.5) == pytest.approx((4 * math.sqrt(5),) * 2)


def _at_one_use(graph, optimizer, sizes, **given):
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    model = GraphModel(graph, derivation, parameterize(derivation, optimizer),
                       Shape(sizes, _ratios_of({"width": 1.0}), {}))
    return step_constants(model, optimizer, batch=1, seq_len=1, betas=DEFAULT_BETAS, **given)


def _factor_of_scaled_rows():
    """y = W_y x times u = W_u a, a one dense scalar on a growing axis (u = a w: rows of a shared scale), into a
    squared error."""
    from tensor_engine.objectives import MSE
    g = Graph()
    d, o, s = g.dim("d", width=1), g.dim("o", width=1), g.dim("s", width=1)
    y = g.linear(g.input("x", d, encoding="dense"), o, "W_y")
    g.loss(g.mul(g.linear(g.input("a", s, encoding="dense"), o, "W_u"), y, "z"), MSE)
    return g


def _normalised_output():
    """x -> W_h -> RMSNorm -> a squared error."""
    from tensor_engine.objectives import MSE
    g = Graph()
    d, o = g.dim("d", width=1), g.dim("o", width=1)
    g.loss(g.norm(g.linear(g.input("x", d, encoding="dense"), o, "W_h"), "rms", kind="rms", gain=False), MSE)
    return g


def test_a_traced_signal_holds_no_row_law():
    """No backward rule derives a signal's row law, so one use's rank-one norm is refused on every traced weight,
    under Muon on the composed model too. Two signals whose marginal moments would pass for independent
    coordinates', sampled. Times u = a w (the scalar a shared): the norm's mean over its RMS is under the lower end
    its kurtosis gives. Through an RMSNorm (the row's 1 / rms(h) shared): E ||delta||^4 / (E ||delta||^2)^2 is over
    the 1 + 2 / 16 of 16 Gaussian coordinates."""
    from tensor_engine.spectral_law import moment_bounds
    from tensor_engine.step_constants import gain_bounds
    given = {"data": DataLaw(gaussian_target_rms=100.0)}
    rng = np.random.default_rng(0)
    draws, n = 400_000, 16

    def band(sample):
        return bands.z() * sample.std(ddof=1) / math.sqrt(sample.size)
    for graph, name, sizes in ((_factor_of_scaled_rows(), "W_y", {"d": n, "o": n, "s": 1}),
                               (_normalised_output(), "W_h", {"d": n, "o": n})):
        sc = _at_one_use(graph, SGD, sizes, **given)
        assert sc.params[name, 0].law.delta.row is None
        with pytest.raises(FirstStepRefused, match=f"signals {NOT_DERIVED}"):
            gain_bounds(sc.params[name, 0].law, 0.5)
        with pytest.raises(FirstStepRefused, match=f"signals {NOT_DERIVED}"):
            _at_one_use(graph, MUON, sizes, **given)
    sc = _at_one_use(_factor_of_scaled_rows(), SGD, {"d": n, "o": n, "s": 1}, **given)
    u = rng.standard_normal((draws, 1)) * sc.forward["W_u"][0].rms * rng.standard_normal((draws, n))
    y, targets = sc.forward["W_y"][0].rms * rng.standard_normal((draws, n)), 100.0 * rng.standard_normal((draws, n))
    norms = np.linalg.norm(u * (u * y - targets), axis=1)
    norms /= math.sqrt((norms ** 2).mean())
    kurt = sc.params["W_y", 0].law.delta.kurt
    assert norms.mean() + band(norms) < moment_bounds(n / (kurt - 1), 0.5)[0]
    h = np.linalg.norm(rng.standard_normal((draws, n)), axis=1, keepdims=True) * rng.standard_normal((draws, n))
    scale = np.sqrt((h ** 2).mean(axis=1, keepdims=True))
    unit, targets = h / scale, 100.0 * rng.standard_normal((draws, n))
    delta = (unit - targets) / scale
    delta -= unit * (unit * delta).mean(axis=1, keepdims=True)      # RMSNorm's backward: the radial part removed
    squares = (delta ** 2).sum(axis=1)
    squares /= squares.mean()
    assert (squares ** 2).mean() - band(squares ** 2) > moment_bounds(n / 2, 2.0)[1]


def _normalised_row(half: bool):
    """tokens -> embed -> LayerNorm -> (its first half, where ``half``) -> W -> a squared error."""
    from fractions import Fraction as F
    from tensor_engine.objectives import MSE
    g = Graph()
    vocab, d, f = g.dim("vocab"), g.dim("d", width=1), g.dim("f", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    if half:
        h = g.slice(h, (g.dim("half", width=1),), "block", select={0: (F(0), F(1, 2))})
    g.loss(g.linear(h, f, "W"), MSE)
    return g


def test_a_fixed_norm_is_a_sides_only_where_its_groups_lie_inside_it():
    """A weight reading a whole normalised row has inputs of a fixed norm (`FIXED_ROWS`); one reading half of it
    has not, and is refused: a fixed total says nothing of a block's. Two blocks of n coordinates at squared
    magnitudes 1 +- a under one random sign keep the whole norm fixed, while a block's norm sqrt(n (1 +- a)) has its
    mean under the lower end the coordinates' kurtosis 1 + a^2 gives for independent ones."""
    from dataclasses import replace
    from tensor_engine.spectral_law import moment_bounds
    from tensor_engine.step_constants import FIXED_ROWS, gain_bounds
    n, a = 8, 0.5
    block = (math.sqrt(1 + a) + math.sqrt(1 - a)) / 2
    assert block < moment_bounds(n / a ** 2, 0.5)[0]
    sizes = {"d": 16, "half": 8, "f": 16, "vocab": 16}
    signals = _declared(1.0)
    given = {"data": DataLaw(gaussian_target_rms=1.0)}
    whole = _at_one_use(_normalised_row(False), SGD, sizes, **given).params["W", 0].law
    assert whole.x.row == FIXED_ROWS
    lower, upper = gain_bounds(replace(whole, delta=signals), 0.5)
    assert lower == pytest.approx(upper) and lower > 0
    part = _at_one_use(_normalised_row(True), SGD, sizes, **given).params["W", 0].law
    assert part.x.row is None
    with pytest.raises(FirstStepRefused, match=f"inputs {NOT_DERIVED}"):
        gain_bounds(replace(part, delta=signals), 0.5)


def test_a_side_pooled_over_a_latents_draws_keeps_a_row_law_all_draws_share():
    """`latent.mixed_law`: a norm fixed at each draw varies with the latent where the draws' RMS differ (the pooled
    side has no row law, and no value), and stays fixed where they agree."""
    from tensor_engine.latent import GROUP, mixed_law
    from tensor_engine.step_constants import FIXED_ROWS, Stat, gradient_spectrum
    signals = _declared(1.0)

    def pooled(sizes):
        return mixed_law([_one_use(signals, Stat(size, kurt=1.0, row=FIXED_ROWS, value=np.full(16, size)))
                          for size in sizes])
    same, varying = pooled([1.0] * GROUP), pooled([0.5, 1.5] * (GROUP // 2))
    assert same.x.row == FIXED_ROWS and varying.x.row is None and same.x.value is None and varying.x.value is None
    assert gradient_spectrum(same)[0].norms == (math.inf, math.inf)
    with pytest.raises(FirstStepRefused, match=f"inputs {NOT_DERIVED}"):
        gradient_spectrum(varying)


def test_a_rank_one_spectral_step_reads_each_sides_own_norm():
    """One use: ||G||_F = |k| ||delta|| ||x||, each norm its own side's (`norm_shape`). I.i.d. Gaussian coordinates
    read chi means, one magnitude a fixed norm, i.i.d. coordinates of another law a Gamma at their squared norm's
    exact mean and variance (`gamma_root`; `KURTOSIS_NORM`). The power step reads the same norm inside
    `gain_bounds`, whose two-moment ends hold the draws of two laws of kurtosis 6 (Laplace; a sparse one of two
    magnitudes) where the Gaussian reading is off them; a match under one coordinate's size is refused. A lookup's
    one live column is its signals' norm alone. A value above a bulk keeps its Gaussian forms on any sides, under
    `ISOLATED_VALUE`. A row profile keeps the signals' own coordinates (their form's shape at the kurtosis); a probe
    spectrum's eigenbasis mixes them (refused on one use), as do several uses (one row, or one use direction: fully
    correlated inputs), read for Gaussian sides only under `GAUSSIAN_USES`."""
    from tensor_engine.spectral_law import CHECKED
    from tensor_engine.step_constants import (GAUSSIAN_USES, GRADIENT_ENSEMBLE, ISOLATED_VALUE, KURTOSIS_NORM,
                                              GradientLaw, Stat, StepContext, dense_columns, gain_bounds,
                                              gamma_root, gradient_spectrum, lookup_columns, muon_spectrum_response,
                                              ns_iterate, spectral_response)
    from tensor_engine.use_kernels import Coherence, Uses

    def law(signals, inputs, rows=16, uses=1, coherence=None):
        signals, x = (side if isinstance(side, Stat) else _declared(side) for side in (signals, inputs))
        return GradientLaw(rows, dense_columns(16, uses, x), 1.0, signals, float(uses), True, x, coherence=coherence,
                           context=StepContext(None, 1, 1, tracked=frozenset()))

    def norm(*sides, **shape):
        read = law(*sides, **shape)
        return muon_spectrum_response(read).gain / ns_iterate(5, 1.0), set(read.context.stated)
    shaped = _declared(1.0, abs_mean=1.0, spectrum=np.ones(16))
    for signals, inputs, stated in ((3.0, 3.0, set()), (6.0, 6.0, {KURTOSIS_NORM}), (1.0, 1.0, set()),
                                    (1.0, 6.0, {KURTOSIS_NORM}), (3.0, 6.0, {KURTOSIS_NORM}),
                                    (shaped, 6.0, {KURTOSIS_NORM})):
        found, said = norm(signals, inputs)
        kurt = signals.kurt if isinstance(signals, Stat) else signals
        assert found == pytest.approx(gamma_root(16, 1.0, kurt) * gamma_root(16, 1.0, inputs), rel=CHECKED)
        assert said & {GAUSSIAN_USES, KURTOSIS_NORM, ISOLATED_VALUE} == stated
        lower, upper = gain_bounds(law(signals, inputs), 0.5)
        power_step = spectral_response(law(signals, inputs), 0.0).gain
        assert lower <= power_step <= upper and power_step == pytest.approx(found, rel=CHECKED)
    assert gain_bounds(law(1.0, 1.0), 0.5) == (16.0, 16.0)
    rng = np.random.default_rng(0)
    laplace = rng.laplace(scale=math.sqrt(0.5), size=(2, 200_000, 16))
    sparse = math.sqrt(6) * (rng.random(size=(2, 200_000, 16)) < 1 / 6)
    matched, gaussian, (lower, upper) = norm(6.0, 6.0)[0], norm(3.0, 3.0)[0], gain_bounds(law(6.0, 6.0), 0.5)
    for sample in (laplace, sparse):
        draws = np.prod(np.linalg.norm(sample, axis=2), axis=0)
        error = bands.z() * draws.std(ddof=1) / math.sqrt(draws.size)
        assert lower < draws.mean() - error and draws.mean() + error < upper
        assert abs(matched - draws.mean()) < abs(gaussian - draws.mean()) and abs(gaussian - draws.mean()) > error
    with pytest.raises(FirstStepRefused, match="effective size 0.4 < 1"):
        norm(6.0, 3.0, rows=1)

    def column(kurt, uses=1):
        signals = _declared(kurt)
        read = GradientLaw(16, lookup_columns([uses] + [0] * 15, signals), 1.0, signals, float(uses), True,
                           context=StepContext(None, 1, 1, tracked=frozenset()))
        return muon_spectrum_response(read).gain / ns_iterate(5, 1.0), set(read.context.stated)
    for kurt, stated in ((3.0, set()), (6.0, {KURTOSIS_NORM})):     # a lookup's one live column: the signals alone
        assert column(kurt) == (pytest.approx(gamma_root(16, 1.0, kurt), rel=CHECKED), stated | {GRADIENT_ENSEMBLE})
    assert column(3.0, uses=8)[0] == pytest.approx(math.sqrt(8) * column(3.0)[0], rel=CHECKED)
    with pytest.raises(FirstStepRefused, match="of 8 uses.*Gaussian premise contradicted"):
        column(6.0, uses=8)
    one_direction = Coherence(8.0, 1.0, 1.0, inputs=Uses(np.ones((8, 8)), 0.0), signals=Uses(np.eye(8), 0.0), batch=1)
    for mixed in ({"rows": 1, "uses": 8}, {"uses": 8, "coherence": one_direction}):
        found, said = norm(3.0, 3.0, **mixed)
        assert found > 0 and GAUSSIAN_USES in said and not said & {KURTOSIS_NORM, ISOLATED_VALUE}
        with pytest.raises(FirstStepRefused, match="Gaussian premise contradicted"):
            norm(6.0, 3.0, **mixed)
        with pytest.raises(FirstStepRefused, match="not ones of constant magnitude"):
            norm(1.0, 3.0, **mixed)
    shared = Uses(0.9 * np.ones((8, 8)) + 0.1 * np.eye(8), 0.0)
    spiked = {"uses": 8, "coherence": Coherence(8.0, 1.0, 1.0, inputs=shared, signals=Uses(np.eye(8), 0.0), batch=1)}
    spectrum, _ = gradient_spectrum(law(3.0, 3.0, **spiked))    # a value above a bulk moves with the same norms
    assert spectrum.rank == 8 and spectrum.single.sum() == 1
    for kurt in (3.0, 6.0):         # on any sides: stated, not judged
        read = law(kurt, 3.0, **spiked)
        assert gradient_spectrum(read)[0].norms == spectrum.norms
        assert ISOLATED_VALUE in read.context.stated and GAUSSIAN_USES not in read.context.stated
    sloped = {"spectrum": np.linspace(0.5, 1.5, 16)}
    for kurt in (3.0, 6.0):
        with pytest.raises(FirstStepRefused, match="under a probe spectrum: its eigenbasis mixes them"):
            norm(3.0, _declared(kurt, **sloped))
    profile = np.linspace(0.5, 1.5, 16)
    found, said = norm(_declared(6.0, profile=profile), 1.0)
    shape = profile.sum() ** 2 / (5 * (profile ** 2).sum())
    root = math.exp(math.lgamma(shape + 0.5) - math.lgamma(shape)) / math.sqrt(shape)
    assert found == pytest.approx(4 * root * 4, rel=CHECKED) and KURTOSIS_NORM in said
    draws = np.linalg.norm(np.sqrt(profile) * rng.laplace(scale=math.sqrt(0.5), size=(200_000, 16)), axis=1)
    form, said = norm(_declared(3.0, profile=profile), 1.0)     # the same profile's Gaussian form, the inputs fixed
    assert ISOLATED_VALUE in said
    error = bands.z() * draws.std(ddof=1) / math.sqrt(draws.size)
    assert abs(4 * root - draws.mean()) < abs(form / 4 - draws.mean()) and abs(form / 4 - draws.mean()) > error


def test_a_scaled_constant_magnitude_signal_stays_one():
    """`scaled` leaves an undeclared E|x| undeclared: a Rademacher signal times a constant (kurtosis 1, no E|x|
    declared) is still read at its fixed form by Adam-mini's row step, not refused on a Gaussian E|x| filled in."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import Stat, scaled
    signal = scaled(Stat(0.05, kurt=1.0), 2.0)
    assert (signal.rms, signal.abs_mean, signal.kurt) == (0.1, None, 1.0)
    assert scaled(Stat(0.05, abs_mean=0.05, kurt=1.0), 2.0).abs_mean == 0.1
    law = _use_law(signals=1.0)
    rows = Elementwise(moment="rows")
    step = rows.first_step(dataclasses.replace(law, delta=signal), DEFAULT_BETAS)
    assert (step.gain, step.fro) == pytest.approx(dataclasses.astuple(rows.first_step(law, DEFAULT_BETAS))[:2], rel=1e-12)


def test_constant_magnitude_signals_read_their_fixed_form_through_the_transforms():
    """Signals of kurtosis 1 (one magnitude) on independent uses with Gaussian inputs: Adam-mini's row step reads
    `use_limit`'s exact form at the signals' constant d^T C_x d (E chi_8 / sqrt(8) above the Gaussian reading), and
    its column step, whose columns are Gaussian given the inputs only for Gaussian signals, is refused."""
    from tensor_engine import use_limit
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import chi_mean
    law, gaussian = _use_law(signals=1.0), _use_law()
    *ensemble, scale = _flat_ensemble(law)
    gain, size = use_limit.normalised_step(*ensemble, "rows", laws=(use_limit.CONSTANT, use_limit.GAUSSIAN))
    step = Elementwise(moment="rows").first_step(law, DEFAULT_BETAS)
    assert (step.gain, step.fro) == (pytest.approx(scale * gain, rel=1e-12), pytest.approx(size, rel=1e-12))
    assert Elementwise(moment="rows").first_step(gaussian, DEFAULT_BETAS).gain / step.gain == pytest.approx(
        chi_mean(8) / math.sqrt(8), rel=1e-9)
    with pytest.raises(FirstStepRefused, match="only for Gaussian signals"):
        Elementwise(moment="columns").first_step(law, DEFAULT_BETAS)


def test_constant_magnitude_signals_on_inputs_sharing_a_part_are_refused():
    """The law of `tests/test_use_limit.py::test_a_constant_side_on_uses_sharing_a_part_is_not_its_constant_form`
    through the transform: 8 sequences of one position whose inputs correlate 0.5 across sequences, signals of
    kurtosis 1. The uses' invariant subspaces are all 1 x 1, and the row step is still refused."""
    from tensor_engine.calculus import Elementwise
    from tensor_engine.step_constants import GradientLaw, Stat, dense_columns
    from tensor_engine.use_kernels import Uses, coherence
    inputs, signals = Uses(np.ones((1, 1)), 0.5), Uses(np.ones((1, 1)), 0.0)
    x = Stat(1.0, rho_across=0.5, uses=inputs)
    law = GradientLaw(64, dense_columns(64, 8, x), 1.0, Stat(0.1, kurt=1.0), 8.0, True, x,
                      coherence=coherence(inputs, signals, 8))
    with pytest.raises(FirstStepRefused, match="on correlated uses"):
        Elementwise(moment="rows").first_step(law, DEFAULT_BETAS)
    Elementwise(moment="rows").first_step(dataclasses.replace(law, delta=Stat(0.1)), DEFAULT_BETAS)


def test_adamuon_refuses_several_uses():
    """AdaMuon's entry moment over Newton-Schulz of Sign(G): on several uses Sign(G) has no fixed-uses width limit, so its
    first step is refused with the reason (one use is a closed form,
    `test_mlp_gains_of_the_factored_block_relative_and_post_moment_steps`)."""
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    with pytest.raises(FirstStepRefused, match="sign_muon is no spectral map"):
        predict(graph, ADAMUON, base, {"width": 1.0}, 8, 1)


def test_shipped_optimizers_take_a_first_step_on_a_multi_position_model():
    """Every parameter of a GPT block (8 uses per sequence) the derivation steps gets a finite, nonzero first step under
    LAMB, LARS, AdEMAMix and MARS; the key bias, whose gradient is exactly zero (a softmax ignores a shift shared by a
    query's logits, `onset.untrained`), is not stepped. LAMB and LARS rescale the zero-initialised biases too, which
    have no scale to step from: their matrices-only assignment runs. Adafactor, Adam-mini and NorMuon derive but
    refuse their first step on the block's non-Gaussian signals (`PREMISE_REFUSED`), AdaMuon on several uses
    (`test_adamuon_refuses_several_uses`)."""
    graph, base = gpt(1), {"vocab": 64, "ctx": 16, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64}
    stepped = {name for name, p in graph.params.items() if p.trainable} - untrained(graph)
    assert "b_k0" in graph.params and "b_k0" not in stepped
    for optimizer in (ADAFACTOR, ADAM_MINI, started_matrices(LAMB), started_matrices(LARS), NORMUON, ADAMUON, ADEMAMIX,
                      MARS):
        unstepped = derive_for(graph, optimizer, init_independent_of=("depth",)).unstepped
        assert set(unstepped) == {"b_k0"}, optimizer.name
        refusal = "sign_muon is no spectral map" if optimizer is ADAMUON else PREMISE
        if optimizer is ADAMUON or optimizer.name in PREMISE_REFUSED:
            with pytest.raises(FirstStepRefused, match=refusal):
                predict(graph, optimizer, base, {"width": 1.0}, 2, 8)
            continue
        sc = predict(graph, optimizer, base, {"width": 1.0}, 2, 8)
        assert set(sc.params) == {(name, 0) for name in stepped}, optimizer.name
        assert all(math.isfinite(p.gain) and math.isfinite(p.response.fro) for p in sc.params.values()), optimizer.name
        assert all(p.gain > 0 for p in sc.params.values()), optimizer.name
    for optimizer in (LAMB, LARS):
        with pytest.raises(DerivationError, match="weight-relative step from a zero init"):
            predict(graph, optimizer, base, {"width": 1.0}, 2, 8)


def test_a_random_bias_adds_its_shared_part_to_the_first_step_statistics():
    """y = relu(h) + b, b an independent Gaussian vector shared by every position: E y^4 adds E b^4 and 6 E x^2 E b^2, and the
    uses of y share b, so its correlation across positions is the stat's."""
    graph = Graph()
    feats, d, out = graph.dim("feats"), graph.dim("d", width=1), graph.dim("out")
    h = graph.act(graph.linear(graph.input("f", feats, encoding="dense"), d, "W"), "relu", name="a")
    graph.loss(graph.linear(graph.bias(h, "b", zero_init=False), out, "head"), CROSS_ENTROPY)
    d_ = derive_for(graph, ADAM)
    torch.manual_seed(0)
    feats, width = 256, 1 << 15
    shape = Shape({"feats": feats, "d": width, "out": 8}, {"width": 1.0}, {})
    model = GraphModel(graph, d_, parameterize(d_, ADAM), shape)
    stat = step_constants(model, ADAM, batch=64, seq_len=4, betas=DEFAULT_BETAS).forward["b"][0]
    with torch.no_grad():
        _, rec = model(torch.zeros(64, 4, dtype=torch.long), record=True, inputs={"f": torch.randn(64, 4, feats)})
    y = rec["b"][0].double()
    # the columns are the independent units (each has its own W row and b entry, shared by the positions); the kurtosis
    # of their pooled moments has the delta method's relative spread, plus the finite-feats mixture of the relu part:
    # E relu(h)^4 = 3/2 (1 + 2 / feats) over E y^4 = 7.5
    fourth, second = y.pow(4).mean((0, 1)).numpy(), y.pow(2).mean((0, 1)).numpy()
    band = bands.mean(fourth / fourth.mean() - 2 * second / second.mean()) + 2 / feats / 5     # 1.5 / 7.5 = 1 / 5
    assert stat.kurt == pytest.approx(fourth.mean() / second.mean() ** 2, rel=band)
    assert stat.kurt == pytest.approx(7.5 / 2.25)
    offdiagonal = ~np.eye(4, dtype=bool)
    assert stat.uses.within[offdiagonal] == pytest.approx(stat.rho)


def test_gains_are_positive_and_finite_at_two_widths():
    graph = mlp(depth=2, act="gelu")
    base = {"in": 32, "hidden": 64, "out": 10}
    a = predict(graph, ADAM, base, {"width": 1.0}, 2, 1)
    b = predict(graph, ADAM, base, {"width": 2.0}, 2, 1)
    assert set(a.params) == set(b.params)
    assert all(math.isfinite(p.gain) and p.gain > 0 for p in a.params.values())


def test_group_constants_equalise_the_group_gains():
    graph = mlp(depth=2, act="gelu")
    base = {"in": 32, "hidden": 64, "out": 10}
    sc = predict(graph, ADAM, base, {"width": 1.0}, 4, 1)
    groups = {"hidden": ["W_h1"], "head": ["W_out"], "first": ["W_in"]}
    m = sc.group_constants(groups, "hidden")
    assert m["hidden"] == 1.0
    gains = {g: sc.function_space(set(names))["gain"] for g, names in groups.items()}
    for g in groups:
        assert m[g] * gains[g] == pytest.approx(gains["hidden"], rel=1e-12)


def test_step_constants_requires_betas_and_states_them():
    graph = mlp(depth=2, act="gelu")
    d = derive_for(graph, ADEMAMIX, init_independent_of=("depth",))
    shape = Shape({"in": 32, "hidden": 64, "out": 10}, _ratios_of({"width": 1.0}), {})
    model = GraphModel(graph, d, parameterize(d, ADEMAMIX), shape)
    with pytest.raises(TypeError):
        step_constants(model, ADEMAMIX, batch=4)
    low, high = (0.5, 0.99), (0.95, 0.99)
    results = {betas: step_constants(model, ADEMAMIX, batch=4, betas=betas) for betas in (low, high)}
    for betas, result in results.items():
        assert [st for st in result.stated if st.name == "first-step betas" and str(betas) in st.statement]
    # AdEMAMix's first step reads beta1 (`AdEMAMix.first_step`): the same graph and law, a different step
    assert results[low].gain() != results[high].gain()


# ----- GPT-like graph ----------------------------------------------------------------------------------------------------

def test_gpt_residual_merge_retains_the_loss_kernel_for_value_projection():
    from tests.test_use_limit import use_matrix

    graph, base = gpt(1), {"vocab": 8, "ctx": 2, "d_model": 4, "heads": 1, "head_dim": 4, "d_ff": 8}
    result = predict(graph, ADAM, base, {"width": 1.0}, 1, 2)
    law = result.params[("W_v0", 0)].law
    assert law.delta.loss_kernel is not None
    inputs = use_matrix(law.coherence.inputs, 1)
    signals = use_matrix(law.coherence.signals, 1)
    gram = use_matrix(law.delta.gram, 1)
    kernel = use_matrix(law.delta.loss_kernel, 1)
    uses = inputs.shape[0]
    expected_effective_uses = float(np.trace(signals @ inputs))
    spread = law.coherence.inputs.spread_within
    spread_term = float((spread * (1.0 + law.delta.gram.within * law.delta.loss_kernel.within)).sum())
    expected_shared = uses * (float(np.trace(gram @ inputs @ kernel @ inputs)) + spread_term)
    expected_shared /= float(np.trace(inputs @ kernel)) ** 2
    assert law.coherence.effective_uses == pytest.approx(expected_effective_uses, rel=1e-12)
    assert law.coherence.shared == pytest.approx(expected_shared, rel=1e-12)

GPT_MATRICES = {f"{name}{layer}" for name in ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down") for layer in (0, 1)} | {
    "wte", "wpe", "head"}


@pytest.mark.slow
def test_gpt_matrix_gains_match_the_measured_first_step_for_adam():
    graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    sc = predict(graph, ADAM, base, {"width": 1.0}, 8, 16)
    ms = measure(graph, ADAM, base, {"width": 1.0}, 8, 16, seeds=8)
    check(sc, ms, GPT_MATRICES, 0.20)


@pytest.mark.slow
def test_gpt_matrix_gains_match_the_measured_first_step_for_sgd():
    """SGD's gain is E ||G||_F^2 itself (no normalisation): the 30% budget of the MLP SGD test. The key biases' gradient is
    exactly zero (softmax shift invariance, `onset.untrained`), so they take no step and have no gain."""
    graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    sc = predict(graph, SGD, base, {"width": 1.0}, 8, 16)
    assert {"b_k0", "b_k1"} <= untrained(graph) and not {"b_k0", "b_k1"} & {name for name, _ in sc.params}
    check(sc, measure(graph, SGD, base, {"width": 1.0}, 8, 16, seeds=8), GPT_MATRICES, 0.30)


@pytest.mark.slow
def test_hyperp_head_and_embedding_gains_on_the_sphere():
    """The normalised sphere step scales the gain by ||W||_F / ||T(G)||_F (`ParamStep.step_fro`): checked on the Adam-type
    head and the embedding lookup of HyperP, and on Muon hidden matrices."""
    graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    sc = predict(graph, HYPERP, base, {"width": 1.0}, 8, 16)
    ms = measure(graph, HYPERP, base, {"width": 1.0}, 8, 16, seeds=6)
    check(sc, ms, {"head", "wte"}, 0.15)
    check(sc, ms, {"W_q0", "W_o1", "W_down0"}, 0.15)


@pytest.mark.slow
def test_function_space_groups_aligned_part_matches_measurement():
    """Each geometry class's aligned part and RMS step against measurement. Adam's action ratio is refused on every
    matrix behind another layer (its inputs are not derived white; gelu's outputs are not Gaussian), so those
    classes' RMS step refuses when read."""
    from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in, fixed_fan_out, is_vector, param_geometry
    graph, base = gpt(2), {"vocab": 64, "ctx": 16, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 256}
    classes = (("vector", is_vector), ("lookup", fixed_fan_in), ("readout", fixed_fan_out), ("hidden", both_fans_grow))
    sc = predict(graph, ADAM, base, {"width": 1.0}, 8, 16)
    groups = {}
    for name, geometry in param_geometry(graph).items():
        cls = next(cls for cls, predicate in classes if predicate(graph.params[name], geometry))
        groups.setdefault(cls, []).append(name)
    unread = {key[0] for key, step in sc.params.items() if isinstance(step.action_ratio, FirstStepRefused)}
    assert unread == set(groups["readout"] + groups["hidden"])
    ms = measure(graph, ADAM, base, {"width": 1.0}, 8, 16, seeds=3, groups=groups)
    for cls, names in groups.items():
        f = sc.function_space(set(names))
        measured = np.mean([m.aligned[cls] for m in ms])
        assert 0.7 < f["aligned"] / measured < 1.15, (cls, f["aligned"], measured)
        if unread & set(names):
            with pytest.raises(FirstStepRefused, match=f"{PREMISE}|{NOT_WHITE}"):
                f["rms"]
            continue
        # the RMS step is a lower bound (independent uses): never above the measurement by more than the noise
        assert f["rms"] <= 1.2 * np.mean([m.rms[cls] for m in ms]), cls


# ----- the primitives written for the coverage pass: a graph with the op between two learned layers ---------------------------

def _head(g):
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    return vocab, d, g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)


def _offset_graph():
    g = Graph()
    vocab, d, h = _head(g)
    g.loss(g.linear(g.offset(h, "off", value=0.7), vocab, "out"), CROSS_ENTROPY)
    return g


def test_layer_norm_first_step_uses_centring_and_recorded_epsilon():
    g = Graph()
    vocab, d, h = _head(g)
    centred = g.norm(h, "layer", kind="layer", eps=0.25)
    g.loss(g.linear(centred, vocab, "out"), CROSS_ENTROPY)
    result = predict(g, ADAM, {"vocab": 16, "d": 8}, {"width": 1.0}, 2, 4)
    rms_graph = Graph()
    vocab, d, h = _head(rms_graph)
    rms = rms_graph.norm(h, "layer", kind="rms", eps=0.25)
    rms_graph.loss(rms_graph.linear(rms, vocab, "out"), CROSS_ENTROPY)
    rms_result = predict(rms_graph, ADAM, {"vocab": 16, "d": 8}, {"width": 1.0}, 2, 4)
    no_eps_graph = Graph()
    vocab, d, h = _head(no_eps_graph)
    no_eps = no_eps_graph.norm(h, "layer", kind="layer", eps=0.0)
    no_eps_graph.loss(no_eps_graph.linear(no_eps, vocab, "out"), CROSS_ENTROPY)
    no_eps_result = predict(no_eps_graph, ADAM, {"vocab": 16, "d": 8}, {"width": 1.0}, 2, 4)
    gain = result.params[("layer", 0)].gain
    assert gain != pytest.approx(rms_result.params[("layer", 0)].gain)
    assert gain != pytest.approx(no_eps_result.params[("layer", 0)].gain)
    from types import SimpleNamespace
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.step_constants import Stat
    context = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: 8, multiplier=lambda op: 1.0,
                                                  init_scale=lambda op: 1.0), state=lambda assumption: None)
    x = Stat(2.0, row=GAUSSIAN_ROWS)

    def expected(dof, removed):     # E (1 - removed(t)) / (m + eps) over m = 4 chi^2_dof / 8 (Gaussian entries)
        return math.sqrt(stats.chi2(dof).expect(lambda c: (1 - removed((m := 4 * c / 8) / (m + 0.25))) / (m + 0.25)))
    layer_rule = Norm().first_step(centred.producer, [x], (1.0, 0.0), context)
    expected_layer = expected(7, lambda t: (1 + t * (2 - t)) / 8)
    assert layer_rule.backward(Stat(1.0))[0].rms == pytest.approx(expected_layer)
    rms_rule = Norm().first_step(rms.producer, [x], (1.0, 0.0), context)
    assert rms_rule.backward(Stat(1.0))[0].rms == pytest.approx(expected(8, lambda t: t * (2 - t) / 8))


def test_constant_rms_norm_gain_scales_prediction_and_backward():
    from types import SimpleNamespace
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.step_constants import Stat

    graph = Graph()
    d = graph.dim("d", width=1)
    output = graph.norm(graph.input("x", d), "norm", gain=False, eps=0.0, constant_gain=3.0)
    op = output.producer
    context = SimpleNamespace(init_scale=lambda operation: None, numel=lambda dims: 8)
    assert Norm().predict(op, [(2.0, 0.0)], context)[0] == 3.0
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: 8), state=lambda assumption: None)
    rule = Norm().first_step(op, [Stat(2.0, row=GAUSSIAN_ROWS)], (3.0, 0.0), sc)
    # E 1/m = 8 / 6 / 4 over 8 Gaussian entries of RMS 2, of which 7/8 passes
    assert rule.backward(Stat(1.0))[0].rms == pytest.approx(3 / 2 * math.sqrt(7 / 6))


def test_constant_and_learned_norm_gains_multiply_in_prediction():
    from types import SimpleNamespace
    from tensor_engine.primitives.norm import Norm

    graph = Graph()
    d = graph.dim("d", width=1)
    output = graph.norm(graph.input("x", d), "norm", gain=True, eps=0.0, constant_gain=3.0)
    context = SimpleNamespace(init_scale=lambda operation: 2.0, multiplier=lambda operation: 1.0,
                              numel=lambda dims: 8)
    assert Norm().predict(output.producer, [(1.0, 0.0)], context)[0] == 6.0


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_norm_prediction_includes_epsilon_and_layer_centring(kind):
    graph = Graph()
    d = graph.dim("d", width=1)
    output = graph.norm(graph.input("x", d), "norm", gain=False, kind=kind, eps=4.0)
    graph.loss(output, CROSS_ENTROPY)
    model = GraphModel(graph, None, {}, Shape({"d": 8}, {"width": 1.0}, {}))
    x = torch.randn(2000, 1, 8, generator=torch.Generator().manual_seed(42))
    if kind != "layer":
        x = x / x.square().mean(dim=-1, keepdim=True).sqrt()
    rows = model(None, inputs={"x": x})[0][0].square().mean(-1).flatten().double().numpy()   # a mean square per row
    predicted = model.predicted_rms(1, unit_inputs=True)["norm"][0]
    if kind != "layer":                     # unit rows give every row the same output, up to round-off
        assert rows.mean() ** 0.5 == pytest.approx(predicted, rel=1e-6)
        return
    # the prediction is the mean field c / (c + eps) at the centred mean square's mean c = (d - 1) / d; executed rows
    # follow the exact law (c ~ chi2_(d-1) / d), whose expectation sits below it by Jensen (2% here)
    c = (8 - 1) / 8
    assert predicted == pytest.approx((c / (c + 4.0)) ** 0.5, rel=1e-12)
    exact = integrate.quad(lambda u: u / 8 / (u / 8 + 4.0) * stats.chi2.pdf(u, 8 - 1), 0, np.inf)[0]
    assert rows.mean() == pytest.approx(exact, rel=bands.mean_rel(rows, exact))


def test_parameterless_default_epsilon_uses_model_dtype_for_prediction_and_execution():
    graph = Graph()
    d = graph.dim("d", width=1)
    output = graph.norm(graph.input("x", d), "norm", gain=False, default_eps=True)
    graph.loss(output, CROSS_ENTROPY)
    model = GraphModel(graph, None, {}, Shape({"d": 4}, {"width": 1.0}, {})).double()
    x = torch.full((1, 1, 4), 1e-5, dtype=torch.float64)
    executed = model(None, inputs={"x": x})[0][0].square().mean().sqrt()
    predicted = PRIMITIVES["norm"].predict(output.producer, [(1e-5, 0.0)], model.ctx)[0]
    reference = F.rms_norm(x, (4,), eps=torch.finfo(torch.float64).eps).square().mean().sqrt()
    assert model.ctx.dtype == torch.float64
    assert predicted == pytest.approx(reference.item())
    assert executed == pytest.approx(reference)


@pytest.mark.parametrize(("dimensions", "eps"), [((4,), 0.0), ((2, 4), 1e-3), ((3, 5), 20.0)])
def test_l2_prediction_matches_torch_across_dimensions_and_epsilon(dimensions, eps):
    graph = Graph()
    dims = tuple(graph.dim(f"d{i}", width=1) for i in range(len(dimensions)))
    output = graph.norm(graph.input("x", dims), "norm", gain=False, kind="l2", eps=eps)
    graph.loss(output, CROSS_ENTROPY)
    shape = Shape({d.name: size for d, size in zip(dims, dimensions)}, {"width": 1.0}, {})
    model = GraphModel(graph, None, {}, shape).double()
    x = torch.ones((1, 1, *dimensions), dtype=torch.float64)
    executed = model(None, inputs={"x": x})[0][0].square().mean().sqrt()
    predicted = model.predicted_rms(1, unit_inputs=True)["norm"][0]
    norm = x.square().sum(dim=tuple(range(2, x.ndim)), keepdim=True)
    reference = (x / (norm + eps).sqrt()).square().mean().sqrt()
    assert predicted == pytest.approx(reference.item())
    assert executed == pytest.approx(reference)


@pytest.mark.parametrize("source", ["shift", "relu", "layer"])
def test_layer_norm_states_its_centring_assumption(source):
    graph = Graph()
    d = graph.dim("d", width=1)
    x = graph.input("x", d)
    if source == "shift":
        x = graph.offset(x, "shift", value=10.0)
    elif source == "relu":
        x = graph.act(x, "relu", "relu")
    else:
        x = graph.norm(x, "first", gain=False, kind="layer", eps=0.0)
    output = graph.norm(x, "norm", gain=False, kind="layer", eps=4.0)
    graph.loss(output, CROSS_ENTROPY)
    stated = PRIMITIVES["norm"].stated(output.producer)
    assumption = next(item for item in stated if item.name == "LayerNorm uncorrelated coordinates")
    assert "sum_{i != j} E[x_i x_j] = 0" in assumption.statement      # what `centred_mean_square` needs
    assert "a common mean" in assumption.statement and "earlier LayerNorm" in assumption.statement
    assert assumption.consequence == ("centred_mean_square",)


def test_constant_norm_gain_scales_learned_gain_gradient_law():
    from types import SimpleNamespace
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.step_constants import Stat

    graph = Graph()
    d = graph.dim("d", width=1)
    output = graph.norm(graph.input("x", d), "norm", gain=True, eps=0.0, constant_gain=3.0)
    op = output.producer
    ctx = SimpleNamespace(numel=lambda dims: 8, multiplier=lambda operation: 1.0,
                          init_scale=lambda operation: 1.0)
    sc = SimpleNamespace(ctx=ctx, uses=lambda operation, x=None: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda op, x, g: None)
    x = torch.randn(8, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    x = x / x.square().mean().sqrt()
    gain = torch.ones(8, dtype=torch.float64, requires_grad=True)
    (3 * x * gain).sum().backward()
    rule = Norm().first_step(op, [Stat(1.0)], (3.0, 0.0), sc)
    law = rule.gradient(Stat(1.0))
    assert gain.grad.square().sum().item() == pytest.approx(law.grad_f2(), rel=1e-12)


@pytest.mark.parametrize("width", [32, 128, 512])
def test_layer_norm_backward_centring_constant_matches_torch(width):
    torch.manual_seed(7)
    x = torch.randn(12000, width, requires_grad=True)
    upstream = torch.randn_like(x)
    eps = 4.0
    torch.nn.functional.layer_norm(x, (width,), eps=eps).backward(upstream)
    gradients = x.grad.double().square().mean(-1).numpy()           # per row
    signals = upstream.double().square().mean(-1).numpy()
    measured = gradients.mean() / signals.mean()
    from types import SimpleNamespace
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.step_constants import Stat

    graph = Graph()
    d = graph.dim("d", width=1)
    output = graph.norm(graph.input("x", d), "ln", kind="layer", gain=False, eps=eps)
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: width), state=lambda assumption: None)
    rule = Norm().first_step(output.producer, [Stat(x.detach().square().mean().sqrt().item(), row=GAUSSIAN_ROWS)],
                             (1.0,), sc)
    predicted = rule.backward(Stat(1.0))[0].rms ** 2
    assert measured == pytest.approx(predicted, rel=bands.ratio_rel(gradients, signals, predicted))     # the rows are independent


def _dropout_graph():
    g = Graph()
    vocab, d, h = _head(g)
    g.loss(g.linear(g.dropout(h, 0.3, name="drop"), vocab, "out"), CROSS_ENTROPY)
    return g


def _expand_graph():
    g = Graph()
    vocab, d, n, c = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("c", width=1)
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    g.loss(g.linear(g.expand(g.linear(h, (c,), "W_a"), (n, c), "ex", new=(0,)), vocab, "out"), CROSS_ENTROPY)
    return g


def _lerp_graph():
    g = Graph()
    vocab, d, h = _head(g)
    g.loss(g.linear(g.lerp(h, g.linear(h, d, "W_b"), "lp", "w_lerp", dims=(d,)), vocab, "out"), CROSS_ENTROPY)
    return g


def _mix_graph():
    """Sigmoid weights mixing values over a growing n, normalised (over a fixed n the weights are per-use factors of the
    norm's statistic, refused: `Stat.gated`)."""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n", width=1), g.dim("m", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    y = g.mix(g.act(g.linear(x, n, "W_w"), "sigmoid", name="weights"), g.linear(x, (n, m), "W_v"), n, "mix")
    g.loss(g.linear(g.norm(y, "ln_y", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def _shortconv_graph():
    g = Graph()
    vocab, d, h = _head(g)
    g.loss(g.linear(g.shortconv(h, g.dim("kernel"), "sc"), vocab, "out"), CROSS_ENTROPY)
    return g


NEW_PRIMITIVES = {
    "offset": (_offset_graph, {"vocab": 64, "d": 64}),
    "dropout": (_dropout_graph, {"vocab": 64, "d": 64}),
    "expand": (_expand_graph, {"vocab": 64, "d": 64, "n": 4, "c": 64}),
    "lerp": (_lerp_graph, {"vocab": 64, "d": 64}),
    "mix": (_mix_graph, {"vocab": 64, "d": 32, "n": 4, "m": 32}),
    "shortconv": (_shortconv_graph, {"vocab": 64, "d": 64, "kernel": 4}),
}


@pytest.mark.slow
@pytest.mark.parametrize("kind", sorted(NEW_PRIMITIVES))
@pytest.mark.parametrize("optimizer", [ADAM, SGD])
@pytest.mark.parametrize("batch, seq", [(1, 1), (8, 4)])
def test_first_step_rules_of_the_covered_primitives_match_the_measured_step(kind, optimizer, batch, seq):
    """Every parameter's gain around the op (the layers before and after it, and its own parameter): predicted / measured within
    the documented accuracy. Lerp's weight carries the
    population gradient (the gradient of the expected loss at init, `step_constants.population_gradient`), which
    dominates its gradient at K > 1."""
    build, base = NEW_PRIMITIVES[kind]
    sc = predict(build(), optimizer, base, {"width": 1.0}, batch, seq)
    ms = measure(build(), optimizer, base, {"width": 1.0}, batch, seq, seeds=130)
    assert_gains_within(sc, ms, lambda key: True, lambda key: 0.25)


@pytest.mark.slow
@pytest.mark.parametrize("name, transform", [
    ("shampoo", "SHAMPOO"), ("soap", "SOAP"), ("muon_rms", "UNIT_RMS"), ("muon_rms_actual", "UNIT_RMS_ACTUAL")])
def test_spectral_transforms_first_steps_match_the_measured_step(name, transform):
    from tensor_engine.calculus import SHAMPOO, SOAP, Chain, Orthogonal
    from tensor_engine.update_norms import UnitRMS
    optimizer = {"SHAMPOO": SHAMPOO, "SOAP": SOAP, "UNIT_RMS": Chain(UnitRMS(Orthogonal(), 0.2), "muon_rms"),
                 "UNIT_RMS_ACTUAL": Chain(UnitRMS(Orthogonal(), 0.2, "actual"), "muon_rms_actual")}[transform]
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    sc = predict(graph, optimizer, base, {"width": 1.0}, 8, 1)
    ms = measure(graph, optimizer, base, {"width": 1.0}, 8, 1, seeds=8)
    assert_gains_within(sc, ms, lambda key: key[0].startswith("W"), lambda key: 0.2)


@pytest.mark.parametrize("batch", [1, 8])
def test_muons_step_size_is_inside_the_proved_rank_cap_bracket(batch):
    """Claim `muon_rank_cap` brackets ||NS(G)||_F for any gradient: the engine's modelled step size and the measured one both lie
    inside it (the bracket is a theorem about the executed op, the model a guess about the gradient's spectrum). On
    one use both read each side's norm, which a traced signal's law does not give: refused, by the reason."""
    from tensor_engine.step_constants import muon_rank_cap_range
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    if batch == 1:
        with pytest.raises(FirstStepRefused, match=NOT_DERIVED):
            predict(graph, MUON, base, {"width": 1.0}, batch, 1)
        return
    sc = predict(graph, MUON, base, {"width": 1.0}, batch, 1)
    ms = measure(graph, MUON, base, {"width": 1.0}, batch, 1, seeds=3)
    for key, p in sc.params.items():
        if not p.law.matrix:
            continue
        lower, upper = muon_rank_cap_range(p.law)
        assert 0 < lower <= upper
        assert lower - 1e-9 <= p.response.fro <= upper + 1e-9, (key, lower, p.response.fro, upper)
        for m in ms:
            assert lower * 0.999 <= m.step_fro[key] <= upper * 1.001, (key, lower, m.step_fro[key], upper)


def test_the_rank_cap_range_counts_the_executed_normalisation_and_steps(monkeypatch):
    """The lower bound counts d_j = (s_j / (||G||_F + eps))^2 >= delta^2 and needs steps >= 5: with delta between the
    top normalised singular value for eps = 0 and for eps = ||G||_F (half of it) the executed eps counts none, and
    fewer steps keep only the upper bound."""
    from fractions import Fraction

    from tensor_engine import step_constants as sc
    from tensor_engine.claims import MUON_RANK_CAP
    from tests.patching import patch_claim, with_constants
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    law = next(p.law for p in predict(graph, MUON, base, {"width": 1.0}, 8, 1).params.values() if p.law.matrix)
    spectrum, frob = sc.gradient_spectrum(law)
    rank = spectrum.rank
    top = math.sqrt(spectrum.tau[spectrum.weights.sum(axis=1) > 0].max())     # the top normalised singular value
    patch_claim(monkeypatch, sc, "MUON_RANK_CAP", with_constants(MUON_RANK_CAP, delta=Fraction(3 * top / 4)))
    kept = spectrum.sum(lambda tau: np.sqrt(tau) >= 3 * top / 4)
    assert 0 < kept < rank
    upper = 121 / 100 * math.sqrt(rank)
    assert sc.muon_rank_cap_range(law, eps=0.0) == pytest.approx((17 / 25 * math.sqrt(kept), upper), rel=1e-12)
    assert sc.muon_rank_cap_range(law, eps=float(frob)) == pytest.approx((0.0, upper), rel=1e-12)
    assert sc.muon_rank_cap_range(law, steps=4, eps=0.0) == pytest.approx((0.0, upper), rel=1e-12)


def test_the_rank_cap_range_reads_the_claims_constants(monkeypatch):
    """`muon_rank_cap_range` takes delta, lo, hi and the lower bound's steps from claim `muon_rank_cap`: patched
    constants give the bracket's closed form with the patched values (a delta between two normalised singular values
    drops the smaller ones; more steps than executed keep only the upper bound)."""
    from fractions import Fraction

    from tensor_engine import step_constants as sc
    from tensor_engine.claims import MUON_RANK_CAP
    from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS
    from tests.patching import patch_claim, with_constants
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    law = next(p.law for p in predict(graph, MUON, base, {"width": 1.0}, 8, 1).params.values() if p.law.matrix)
    spectrum, frob = sc.gradient_spectrum(law)
    rank = spectrum.rank
    damped = (frob / (frob + NEWTON_SCHULZ_EPS)) ** 2
    assert rank > 1 and spectrum.sum(lambda tau: tau * damped < (1 / 500) ** 2) < 1e-9     # none below delta
    mass = spectrum.sum(np.ones_like)                   # the law's singular values: its rank, to its quadrature
    assert sc.muon_rank_cap_range(law) == pytest.approx((17 / 25 * math.sqrt(mass), 121 / 100 * math.sqrt(rank)),
                                                        rel=1e-9)
    cumulative = np.cumsum(spectrum.weights.sum(axis=1)) / mass
    median = np.searchsorted(cumulative, 0.5)            # delta between the median's grid point and the next
    delta = Fraction(math.sqrt(spectrum.tau[median:median + 2].mean() * damped))
    keep = spectrum.sum(lambda tau: tau * damped >= float(delta) ** 2)
    assert 0 < keep < rank
    patch_claim(monkeypatch, sc, "MUON_RANK_CAP", with_constants(MUON_RANK_CAP, delta=delta, lo=Fraction(1, 2),
                                                                     hi=Fraction(2)))
    assert sc.muon_rank_cap_range(law) == pytest.approx((math.sqrt(keep) / 2, 2 * math.sqrt(rank)), rel=1e-12)
    patch_claim(monkeypatch, sc, "MUON_RANK_CAP", with_constants(sc.MUON_RANK_CAP, steps=6))
    assert sc.muon_rank_cap_range(law) == pytest.approx((0.0, 2 * math.sqrt(rank)), rel=1e-12)


@pytest.mark.slow
def test_a_spectral_probe_corrects_muons_gain_for_many_uses():
    """Muon's gain reads the singular values of the summed gradient, which depend on the covariance spectra of the inputs and
    backward signals (`assumptions.SpectralProbe`), not only their traces: with the default flat spectra the hidden matrix of an
    MLP fed K = 256 uses is predicted 1.7x too high; with the spectra measured by a probe (on another seed) it is within 10%."""
    from tensor_engine.validate import measure_spectra
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    d = derive_for(graph, MUON, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, MUON), Shape(base, _ratios_of({"width": 1.0}), {}))
    ms = measure(graph, MUON, base, {"width": 1.0}, 256, 1, seeds=3)
    measured = np.mean([m.gain[("W_h1", 0)] for m in ms])
    flat = step_constants(model, MUON, batch=256, seq_len=1, betas=DEFAULT_BETAS).params[("W_h1", 0)].gain / measured
    probe = measure_spectra(graph, MUON, base, {"width": 1.0}, batch=256, seq=1, seed=9)
    probed = step_constants(model, MUON, batch=256, seq_len=1, probe=probe, betas=DEFAULT_BETAS).params[("W_h1", 0)].gain / measured
    assert flat > 1.5
    assert abs(probed - 1.0) < 0.1


def test_a_probe_leaves_the_flat_default_where_the_spectrum_is_not_identified():
    """A batch with fewer uses than a tensor has features gives a sample covariance with zero eigenvalues the population need not
    have: the probe records nothing for it."""
    from tensor_engine.validate import measure_spectra
    graph, base = mlp(depth=2, act="gelu", biases=True), {"in": 32, "hidden": 128, "out": 10}
    probe = measure_spectra(graph, MUON, base, {"width": 1.0}, batch=8, seq=1, seed=0)
    assert not probe.forward and not probe.backward
    probe = measure_spectra(graph, MUON, base, {"width": 1.0}, batch=200, seq=1, seed=0)
    assert all(len(v) <= 200 for v in probe.forward.values()) and probe.forward

def _small_model(optimizer=ADAM):
    graph = mlp(depth=1, biases=False)
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    return GraphModel(graph, derivation, parameterize(derivation, optimizer),
                      Shape({"in": 8, "hidden": 16, "out": 4}, {"width": 1.0}, {}))


def test_fully_coherent_uses_keep_the_gradient_rank_one():
    """5000 uses all equal (a constant input, one shared signal): the summed gradient is rank one whatever the count of
    uses, so its law holds one singular value (tau = 1) and Muon's gain is E ||G||_F p(1) exactly: ||G||_F is the
    product of the two Gaussian factors' norms, chi_rows chi_cols over their root mean squares."""
    from dataclasses import replace
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.step_constants import chi_mean, gradient_spectrum
    from tensor_engine.use_kernels import Uses, coherence
    u = Uses(np.ones((1, 1)), 1.0)
    law = replace(_law(uses=5000, rows=4, cols=4), coherence=coherence(u, u, 5000, inputs=4))
    spectrum, frobenius = gradient_spectrum(law)
    assert spectrum.rank == pytest.approx(1.0) and spectrum.sum(lambda tau: tau) == pytest.approx(1.0, rel=1e-6)
    p = float(Orthogonal().singular_map()(1.0))
    norm = chi_mean(4) ** 2 / 4
    assert Orthogonal().first_step(law, DEFAULT_BETAS).gain / frobenius == pytest.approx(p * norm, rel=1e-6)
    assert Orthogonal(orthogonaliser="exact_polar").first_step(law, DEFAULT_BETAS).gain / frobenius == pytest.approx(
        norm, rel=1e-6)


def test_op_scales_are_composed_in_forward_and_backward_constants():
    model = _small_model()
    original = step_constants(model, ADAM, betas=DEFAULT_BETAS)
    op = model.graph.ops[-1]
    model.op_scale[(op, 0)] = 2.0
    scaled_result = step_constants(model, ADAM, betas=DEFAULT_BETAS)
    assert scaled_result.forward[op.output.name][0].rms == pytest.approx(2 * original.forward[op.output.name][0].rms)
    # The effective multiplier of the final weight includes its output scale.
    assert scaled_result.params[(op.param.name, 0)].law.delta.rms > original.params[(op.param.name, 0)].law.delta.rms
    # Holding the incoming logit gradient law fixed, the output Jacobian must contribute the square of the execution
    # multiplier to unaligned energy: read on the weight below (this one's action ratio is refused behind the relu).
    for name in (op.param.name, model.graph.ops[0].param.name):
        before, after = original.params[(name, 0)], scaled_result.params[(name, 0)]
        assert after.jacobian_ms == pytest.approx(4 * before.jacobian_ms)
    assert after.incoherent(original.classes) == pytest.approx(4 * before.incoherent(original.classes))


def test_dense_input_default_is_gaussian_and_can_be_stated_explicitly():
    from tensor_engine.step_constants import Stat
    model = _small_model()
    model.graph.tensors["x"].encoding = "dense"
    default = step_constants(model, ADAM, betas=DEFAULT_BETAS)
    assert default.input_laws["x"].kurt == 3
    assert default.input_laws["x"].abs == pytest.approx(math.sqrt(2 / math.pi))
    specified = step_constants(model, ADAM, input_stats={"x": Stat(1, abs_mean=1, kurt=1)}, betas=DEFAULT_BETAS)
    assert specified.input_laws["x"].kurt == 1
    assert any(s.name == "input law override" for s in specified.stated)


def _chain(cut=False, detached=False):
    """x -> W_in (``detached``: a detached parameter use) -> tanh -> (``cut``: stop_gradient) -> W_out."""
    g = Graph()
    pre = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in")
    if detached:
        pre.producer.attrs["parameter_detached"] = True
    h = g.act(pre, "tanh", "h")
    g.loss(g.linear(g.stop_gradient(h, "cut") if cut else h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _expanded():
    """tok -> E -> copies along width -> tanh -> W_out."""
    g = Graph()
    n = g.dim("n", width=1)
    x = g.expand(g.linear(g.input("tok", g.dim("vocab")), n, "E"), (g.dim("copies", width=1), n), "x_c", new=(0,))
    g.loss(g.linear(g.act(x, "tanh", "t"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _rotated():
    g = Graph()
    hd = g.dim("hd", width=1)
    g.loss(g.linear(g.rope(g.linear(g.input("x", g.dim("in")), hd, "W_q"), "q_rope", over=hd), g.dim("out"), "W_out"),
           CROSS_ENTROPY)
    return g


def _convolved():
    g = Graph(seq=Mono.of(width=0))
    d = g.dim("d", width=1)
    g.loss(g.linear(g.shortconv(g.linear(g.input("x", g.dim("in")), d, "W_in"), g.dim("kernel", base_size=3), "conv"),
                    g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def _mixed():
    g = Graph()
    n, d = g.dim("n"), g.dim("d", width=1)
    x = g.input("x", d)
    g.loss(g.linear(g.mix(g.linear(x, n, "W_w"), g.linear(x, (n, d), "W_v"), n, "mixed"), g.dim("out"), "W_out"),
           CROSS_ENTROPY)
    return g


ATTENTION_READS = ("attended", "probs", "W_v", "scores", "W_q", "W_k")
# name -> (graph, frozen, base sizes, positions, {the tensor whose formed gradient a rule reads as Gaussian: read})
GAUSSIAN_READS = {
    "linear": (_chain, (), {"in": 8, "hidden": 16, "out": 4}, 1, {"h": True}),
    "linear_cut": (lambda: _chain(cut=True), (), {"in": 8, "hidden": 16, "out": 4}, 1, {"cut": False}),
    "linear_parameter_detached": (lambda: _chain(detached=True), (), {"in": 8, "hidden": 16, "out": 4}, 1,
                                  {"h": False}),
    "attention": (_attention_graph, (), ATTENTION_BASE, 4, {**dict.fromkeys(ATTENTION_READS, True), "x": False}),
    "attention_frozen": (_attention_graph, ("W_q", "W_k", "W_v"), ATTENTION_BASE, 4,
                         dict.fromkeys((*ATTENTION_READS, "x"), False)),
    "expand": (_expanded, (), {"vocab": 8, "n": 16, "copies": 2, "out": 4}, 1, {"E": True, "t": True}),
    "expand_frozen": (_expanded, ("E",), {"vocab": 8, "n": 16, "copies": 2, "out": 4}, 1, {"E": False, "t": False}),
    "rope": (_rotated, (), {"in": 8, "hd": 16, "out": 4}, 4, {"W_q": True, "q_rope": True}),
    "shortconv": (_convolved, (), {"in": 8, "d": 16, "kernel": 3, "out": 4}, 4, {"W_in": True, "conv": True}),
    "mix": (_mixed, (), {"n": 3, "d": 16, "out": 4}, 1, {"mixed": True, "W_w": True}),
}


@pytest.mark.parametrize("case", GAUSSIAN_READS)
def test_a_gradient_read_as_a_gaussian_law_is_stated_where_a_trained_parameter_reads_it(monkeypatch, case):
    """The listed chains' Gaussian-read sites and gates match ``GAUSSIAN_READS``; their Gaussian-law statement and
    expand's copy-sum statement follow those gates."""
    from tensor_engine import step_constants as module
    from tensor_engine.assumptions import GAUSSIAN_BACKWARD_LAW, UNCORRELATED_COPY_GRADIENTS
    build, frozen, base, seq, expected = GAUSSIAN_READS[case]
    read, reads = module.gaussian_read, {}

    def spy(sc, to, g):
        reads[to.name] = reads.get(to.name, False) or sc.reads(to, g)
        return read(sc, to, g)
    monkeypatch.setattr(module, "gaussian_read", spy)
    graph = build()
    if frozen:
        graph.freeze(*frozen)
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD), Shape(base, {"width": 1.0}, {}))
    stated = step_constants(model, SGD, betas=DEFAULT_BETAS, seq_len=seq).stated
    assert reads == expected
    assert (GAUSSIAN_BACKWARD_LAW in stated) is any(expected.values())
    assert (UNCORRELATED_COPY_GRADIENTS in stated) is expected.get("E", False)


@pytest.mark.parametrize("cut, detached", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("gradient_scale", ["init", "training"])
def test_first_step_random_map_states_its_exact_clt_constant(cut, detached, gradient_scale):
    """The head's transposed read states its exact CLT mean square only when W_in's gradient reads it."""
    from tensor_engine.assumptions import BACKWARD_CLT_CONSTANT, Assumptions

    graph = _chain(cut=cut, detached=detached)
    d = derive_for(graph, ADAM, Assumptions(gradient_scale=gradient_scale))
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"in": 8, "hidden": 16, "out": 4}, {"width": 1.0}, {}))
    stated = step_constants(model, ADAM, betas=DEFAULT_BETAS).stated
    assert (BACKWARD_CLT_CONSTANT in stated) is (not cut and not detached)


@pytest.mark.parametrize("tracked, ms", [(True, 4.0), (False, 4.0), (True, 0.0)])
def test_a_gaussian_sum_states_only_its_gaussian_law_where_it_is_read(tracked, ms):
    """`mixed_gaussian` is a general Gaussian sum: it states the Gaussian law at its read gate and no random-map
    constant (that is the linear map's own statement)."""
    from types import SimpleNamespace

    from tensor_engine.assumptions import GAUSSIAN_BACKWARD_LAW
    from tensor_engine.step_constants import Stat, StepContext, mixed_gaussian

    sc = StepContext(None, 1, 1, tracked=frozenset({"x"}) if tracked else frozenset())
    formed = mixed_gaussian(sc, SimpleNamespace(name="x"), Stat(1.0), ms)
    assert formed.rms ** 2 == pytest.approx(ms)
    assert set(sc.stated) == ({GAUSSIAN_BACKWARD_LAW} if tracked and ms > 0 else set())


def _self_attention_on_input():
    """Dense x -> W_q, W_k -> scores -> causal softmax -> attend(probs, x): the only trained reads of a formed gradient
    are attend's and softmax's backward, neither a random linear map's."""
    g = Graph()
    width, head = g.dim("width", width=1), g.dim("head", width=1)
    x = g.input("x", width, encoding="dense")
    scores = g.contract(g.linear(x, head, "W_q"), g.linear(x, head, "W_k"), over=head, name="scores")
    g.loss(g.attend(g.softmax(scores, "probs", mask="causal"), x, "attended"), CROSS_ENTROPY)
    return g


def _tanh_stack(layers):
    """Dense x -> W_1 -> tanh (-> W_2 -> tanh): only the second layer's W_2^T g is a random map's read by W_1."""
    g = Graph()
    width = g.dim("width", width=1)
    h = g.input("x", g.dim("in"), encoding="dense")
    for i in range(1, layers + 1):
        h = g.act(g.linear(h, width, f"W_{i}"), "tanh", f"h{i}")
    g.loss(h, CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("build, clt, gaussian", [(_self_attention_on_input, False, True),
                                                  (lambda: _tanh_stack(1), False, False),
                                                  (lambda: _tanh_stack(2), True, True)],
                         ids=["attention", "tanh", "tanh_tanh"])
def test_the_clt_constant_is_stated_by_a_random_linear_maps_read_only(build, clt, gaussian):
    """Attend's and softmax's backward sums state the Gaussian law, not the random map's exact CLT constant."""
    from tensor_engine.assumptions import BACKWARD_CLT_CONSTANT, GAUSSIAN_BACKWARD_LAW

    graph = build()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"in": 8, "width": 16, "head": 16}, {"width": 1.0}, {}))
    stated = step_constants(model, ADAM, betas=DEFAULT_BETAS, seq_len=4).stated
    assert (BACKWARD_CLT_CONSTANT in stated) is clt
    assert (GAUSSIAN_BACKWARD_LAW in stated) is gaussian


def _contract_head(readout=False):
    """Dense x -> W_a, W_b -> contract over head -> tanh: a pairwise (query, key) loss input; ``readout``: a readout of
    x to ``out`` instead."""
    g = Graph()
    head = g.dim("head", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    if readout:
        g.loss(g.linear(x, g.dim("out"), "W_out"), CROSS_ENTROPY)
        return g
    g.loss(g.act(g.contract(g.linear(x, head, "W_a"), g.linear(x, head, "W_b"), over=head, name="s"), "tanh", "t"),
           CROSS_ENTROPY)
    return g


def test_a_loss_without_a_first_step_law_is_refused():
    """A pairwise loss input's cross-entropy runs over the keys (not derived); one class has an identically zero
    gradient."""
    for graph, base, error, match in [(_contract_head(), {"in": 8, "head": 16}, DerivationError,
                                       r"pairwise \(query, key\) loss input t: its cross-entropy over the keys"),
                                      (_contract_head(readout=True), {"in": 8, "head": 16, "out": 1}, DerivationError,
                                       r"loss input .*: cross-entropy over one class has an identically zero gradient")]:
        d = derive_for(graph, ADAM, init_independent_of=("depth",))
        model = GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}))
        with pytest.raises(error, match=match):
            step_constants(model, ADAM, betas=DEFAULT_BETAS, seq_len=4)


def test_probe_group_constants_use_unprobed_theory():
    """A sloped probe: one direction alone is a rank-one gradient over the batch, read for Gaussian signals only."""
    from tensor_engine.assumptions import SpectralProbe
    model = _small_model(MUON)
    probe = SpectralProbe(forward={(model.graph.ops[-1].inputs[0].name, 0): np.linspace(1.75, 0.25, 16)})
    pure = step_constants(model, MUON, batch=32, betas=DEFAULT_BETAS)
    measured = step_constants(model, MUON, batch=32, probe=probe, betas=DEFAULT_BETAS)
    groups = {"first": ["W_in"], "head": ["W_out"]}
    assert measured.group_constants(groups, "head") == pure.group_constants(groups, "head")
    assert measured.gain({"W_out"}) != pytest.approx(pure.gain({"W_out"}))
    assert measured.validation_probe


def test_depth_tied_constants_raise_before_any_uses_are_dropped():
    from tensor_engine.model_zoo.models import prenorm_mlp_stack
    graph = prenorm_mlp_stack(gain=True)
    graph.tie_depth("W_a", "W_b", "ln")
    derivation = derive_for(graph, ADAM)
    model = GraphModel(graph, derivation, parameterize(derivation, ADAM),
                       Shape({"in": 4, "d_model": 4, "d_ff": 8, "out": 3},
                             {"width": 1, "depth": 1}, {"stream": 3}))
    with pytest.raises(DerivationError, match="aggregation"):
        step_constants(model, ADAM, betas=DEFAULT_BETAS)


def test_scaled_attention_metadata_is_explicitly_unsupported():
    import torch
    graph = gpt(n_layers=1)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"vocab": 16, "ctx": 4, "d_model": 16, "heads": 2,
                              "head_dim": 8, "d_ff": 32}, {"width": 1}, {}))
    tokens = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    _, before = model(tokens, record=True)
    baseline = step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)
    assert baseline.forward["attn0"][0].rms > 0
    op = graph.tensors["probs0"].producer
    model.op_scale[(op, 0)] = 2
    _, after = model(tokens, record=True)
    torch.testing.assert_close(after["attn0"][0], 2 * before["attn0"][0])
    with pytest.raises(DerivationError, match="probs0.*metadata"):
        step_constants(model, ADAM, batch=2, seq_len=4, betas=DEFAULT_BETAS)


def test_input_override_names_must_be_graph_inputs():
    from tensor_engine.step_constants import Stat
    model = _small_model()
    for name in ("typo", model.graph.ops[0].output.name):
        with pytest.raises(ValueError, match="unknown graph input"):
            step_constants(model, ADAM, input_stats={name: Stat(1)}, betas=DEFAULT_BETAS)


@pytest.mark.parametrize("name", ["tokens", "positions"])
def test_selecting_input_overrides_are_reported(name):
    from dataclasses import replace

    from tensor_engine.step_constants import Stat
    graph = gpt(n_layers=1)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"vocab": 16, "ctx": 4, "d_model": 16, "heads": 2,
                              "head_dim": 8, "d_ff": 32}, {"width": 1}, {}))
    law = Stat(1, rho=0.5, kurt=1)
    result = step_constants(model, ADAM, seq_len=4, input_stats={name: law}, betas=DEFAULT_BETAS)
    assert result.input_laws[name] == replace(law, positions=4)
    assert any(name + ":" in s.statement and "overridden" in s.statement for s in result.stated)


def test_input_report_identifies_default_gaussian_law():
    model = _small_model()
    model.graph.tensors["x"].encoding = "dense"
    default = step_constants(model, ADAM, betas=DEFAULT_BETAS)
    assert any("independent zero-mean Gaussian" in s.statement for s in default.stated)


def test_input_reports_identify_supplied_correlations():
    from tensor_engine.step_constants import Stat
    from tensor_engine.use_kernels import Uses
    model = _small_model()
    model.graph.tensors["x"].encoding = "dense"
    a = step_constants(model, ADAM, batch=4, input_stats={"x": Stat(1, rho=0)}, betas=DEFAULT_BETAS)
    b = step_constants(model, ADAM, batch=4, input_stats={"x": Stat(1, rho=1, rho_across=0.25)}, betas=DEFAULT_BETAS)
    assert a.stated != b.stated
    assert any("rho=1" in s.statement and "rho_across=0.25" in s.statement for s in b.stated)
    u = Uses(np.array([[1., 0.5], [0.5, 1.]]), 0.1)
    c = step_constants(model, ADAM, batch=2, seq_len=2, input_stats={"x": Stat(1, uses=u)}, betas=DEFAULT_BETAS)
    assert c.stated != a.stated
    from dataclasses import replace
    for size in (40, 256):
        within = np.eye(size)
        spread = np.zeros((size, size))
        baseline = replace(c, input_laws={"x": Stat(1, uses=Uses(within, 0.1, spread))})
        correlation = within + 0.25 * (1 - within)
        changed_spread = spread.copy()
        changed_spread[size // 2, size // 2] = 1
        reports = [replace(baseline, input_laws={"x": Stat(1, uses=Uses(w, 0.1, v))}).stated
                   for w, v in ((within, spread), (correlation, spread), (within, changed_spread))]
        assert len(set(reports)) == 3
        assert all(len(statement.statement) < 500 for report in reports for statement in report)


def test_mixed_use_correlations_absorb_rounding_only():
    """`mix_uses` clips the rounding of its convex combination, which grows with the parts (a wide add or residual:
    500 unit-correlation terms); a correlation outside [-1, 1] or a NaN is refused."""
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.step_constants import StepContext, Stat, mix_uses
    from tensor_engine.use_kernels import Uses
    sc = StepContext(None, batch=1, seq_len=2, tracked=frozenset())
    unit = Stat(1.0, uses=Uses(np.ones((2, 2)), 1.0), positions=2)
    energies = [1000.0] + [0.3] * 499         # small weights added to a large partial sum: each rounds the same way
    total = sum(energies)
    assert sum(e / total * np.ones(1) for e in energies)[0] - 1.0 > 100 * np.finfo(float).eps
    mixed = mix_uses(sc, [(unit, e) for e in energies])
    assert np.array_equal(mixed.within, np.ones((2, 2))) and np.array_equal(mixed.across, np.ones((2, 2)))
    bad = Stat(1.0, uses=Uses(np.array([[1.0, 1.5], [1.5, 1.0]]), 0.0), positions=2)
    nan = Stat(1.0, uses=Uses(np.array([[1.0, np.nan], [np.nan, 1.0]]), 0.0), positions=2)
    for wrong in (bad, nan):
        with pytest.raises(FirstStepRefused, match="exceeds 1"):
            mix_uses(sc, [(unit, 1.0), (wrong, 1.0)])
