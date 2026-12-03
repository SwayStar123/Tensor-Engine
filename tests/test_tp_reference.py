"""`limit_reference`: the caller's derivation against the Tensor Programs limit, its rows those of `tp.compare`, what is
out of its reach, and a planted fault it must catch."""
from tensor_engine.objectives import CROSS_ENTROPY
import copy
import math
from dataclasses import replace
from fractions import Fraction

import pytest

from experiments.fuzz.graphs import Recipe, build as build_recipe, measure_kwargs
from experiments.fuzz.run import timed_record
from experiments.onset_attainment import RECIPES
from experiments.tp_engine_check import GRAPHS, TRANSFORMER_BASE, base_lr
from experiments.tp_reference import _entry
from tensor_engine import (ADAM, LION, MUON, SGD, Assumptions, Graph, Mono, derive, derive_for, derive_in_limit_regime,
                           limit_reference, parameterize)
from tensor_engine import onset
from tensor_engine.assumptions import EPS_DAMPED_ONSET, EXACT_CANCELLATION
from tensor_engine.errors import ScaleTooComplex
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.graph import Count, Reduction
from tensor_engine.model_zoo.models import (attention_block, copy_sum, dropout_mlp, mlp, parallel_block,
                                           readout_into_stack, transformer)
from tensor_engine.onset import (REFUSED_RECURRENCE, TRAINED_ALIGNMENT, NoLimit, Orders, common_parts, init_forward,
                                 orders)
from tensor_engine.primitives import PRIMITIVES, Primitive, conformance_cases
from tensor_engine.tp import BASE_EPS
from tensor_engine.solve import BROADCAST_MEAN_PREFIX, COPY_COMMON_PREFIX, Estimate, InvalidState, Violation, evaluate
from tensor_engine.tp.compare import (STEP_QUANTITIES, ParticleNoise, Row, _first_steps, _nondegeneracy,
                                      _past_crossovers, compare, rank_regime_mismatches, scalar_exp, verdicts)
from tensor_engine.errors import CertificateValidationError, DerivationError, LimitRefusal
from tensor_engine.tp.reference import DERIVABLE, UNSUPPORTED, has_limit_rule, limit_data
from tests.cached import copied
from tests.tp_checks import assert_decided
from tests.tp_models import diluted_tied_head, mlp_zero_readout

CHEAP = {"steps": 1, "robust": 0, "virtual": 32, "sample": 128}


def reference_rows(d, base, base_depth=None, rules=None, **kwargs):
    """`compare` called directly on the reference's inputs."""
    optimizer = d.row_steps[0]
    tokens, targets, inputs = limit_data(d.graph, base)
    rules = parameterize(d, optimizer) if rules is None else rules
    return compare(d.graph, d, rules, optimizer, base, tokens, targets, base_depth=base_depth, inputs=inputs,
                   base_lr=base_lr(d.graph, optimizer), base_eps=BASE_EPS, **kwargs)


def run(d, base, **kwargs):
    return limit_reference(d, base, lr=base_lr(d.graph, d.row_steps[0]), **kwargs)


def assert_rows_are_compares(result, expected_rows):
    """The reference ran, saw the rows (not none) `compare` gives on the same inputs, and reads their kinds."""
    assert result.applicable, result.out_of_reach
    assert expected_rows
    assert [(str(r), r.kind) for r in result.rows] == [(str(r), r.kind) for r in expected_rows]
    assert result.kinds == {(r.quantity, r.name): {s.step: s.kind for s in expected_rows
                                                      if (s.quantity, s.name) == (r.quantity, r.name)}
                                for r in expected_rows}
    assert [str(r) for r in result.real] == [str(r) for r in expected_rows if r.kind == "real"]


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_are_compares_at_a_small_limit(optimizer):
    """Plumbing at one step and 32 virtual particles; no claim about the rows."""
    build, base, base_depth = GRAPHS["mlp"]
    d = derive_for(build(), optimizer)
    assert_rows_are_compares(run(d, base, base_depth=base_depth, **CHEAP), reference_rows(d, base, base_depth, **CHEAP))


@pytest.mark.parametrize("kind", ["unfold", "spatial_transform", "spatial_pool"])
def test_fixed_spatial_maps_reference_rows_are_compares(kind):
    from importlib import import_module

    graph = import_module(f"tensor_engine.primitives.{kind}").conformance_graph()
    base = {"in": 16, "width": 16, "out": 8}
    if kind == "unfold":
        base["taps"] = 4
    d = derive_in_limit_regime(graph, SGD, base)
    result = run(d, base, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, **CHEAP))
    names = {op.output.name for op in graph.ops if op.kind == kind}
    assert names <= {row.name for row in result.rows if row.quantity == "forward"}


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=lambda o: o.name)
@pytest.mark.parametrize("kind", ["max", "adaptive_max"])
def test_tied_spatial_maxima_reference_runs_through_training(kind, optimizer):
    graph = Graph()
    width = graph.dim("width", width=1)
    hidden = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), width, "W_in")
    hidden = graph.scale(hidden, Mono.of(width=Fraction(-1, 2)), "small")
    hidden = graph.offset(hidden, "tied", value=1.)
    spatial = graph.reshape(hidden, hidden.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    config = {"kind": kind, "output_size": 1} if kind == "adaptive_max" else {"kind": kind, "kernel_size": 2}
    pooled = graph.spatial_pool(spatial, "pool", config)
    tokens = graph.reshape(pooled, pooled.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 1, width), source_batch_axis=0)
    graph.loss(graph.linear(tokens, graph.dim("out"), "W_out"), CROSS_ENTROPY)
    base = {"in": 16, "width": 16, "out": 8}
    d = derive_in_limit_regime(graph, optimizer, base)
    result = run(d, base, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, **CHEAP))
    assert any(row.name == "pool" and row.quantity == "forward" for row in result.rows)


@pytest.mark.parametrize("variant", ["batch_positions", "grouped", "clamped", "zero_clamped", "zero_batch_positions",
                                     "zero_grouped"])
def test_executed_and_clamped_norm_reference_rows_are_compares(variant):
    graph = Graph()
    width = graph.dim("width", width=1)
    h = graph.linear(graph.input("x", graph.dim("in")), width, "W_in", zero_init=variant.startswith("zero"))
    if variant.endswith("batch_positions"):
        over = Reduction.of(graph, (Count(Mono.of(batch=1), "batch"), Count(graph.seq)), "norm", ((0, 1), 3))
    else:
        over = Reduction.of(graph, (width, Count(graph.seq)), "norm", ((2, 1), 3),
                            groups=2 if variant.endswith("grouped") else 1)
    clamped = "clamped" in variant
    h = graph.norm(h, "norm", over=over, kind="l2" if clamped else "layer", clamp=clamped,
                   eps=100.0 if clamped else 1e-5)
    graph.loss(graph.linear(h, graph.dim("out"), "W_out"), CROSS_ENTROPY)
    base = {"in": 4, "width": 4, "out": 3}
    d = derive_for(graph, SGD)
    result = run(d, base, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, **CHEAP))
    observed = {(row.quantity, row.name) for row in result.rows}
    moved = "delta" if variant.startswith("zero") else "forward"      # a zero-initialised input's norm is zero at init
    assert {(moved, "norm"), ("grad", "W_in")} <= observed


def test_sweep_entry_preserves_reference_rows_through_the_disposable_worker():
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    expected = run(derive_for(graph, SGD), base, base_depth=base_depth, **CHEAP)
    record = timed_record(_entry, (graph, base, base_depth, SGD, CHEAP, False), 120)
    assert record["status"] == "ran", record
    assert record["out_of_reach"] == []
    assert [(r["quantity"], r["name"], r["step"], r["engine"], r["tp"], r["kind"], r["verdict"], r["note"])
            for r in record["rows"]] == [
        (r.quantity, r.name, r.step, None if r.engine is None else str(r.engine),
         None if r.tp is None else str(r.tp), r.kind, r.verdict, r.note) for r in expected.rows]


def fixed_scan_graph():
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, g.dim("width", width=1), "W_in")
    g.loss(g.linear(g.add(g.scan(h, "cumsum_positions", "sum", 1), g.scan(g.act(h, "sigmoid", "gate"),
                                                                       "cumprod_positions", "prod", 1), "both"),
                    g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_fixed_scan_rows_are_compares(optimizer):
    base = {"in": 4, "width": 4, "out": 3}
    d = derive_in_limit_regime(fixed_scan_graph(), optimizer, base)
    result = run(d, base, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, **CHEAP))
    for name in ("cumsum_positions", "cumprod_positions"):
        assert {r.quantity for r in result.rows if r.name == name} >= {"forward", "grad", "delta"}


def test_muon_reads_the_limits_rank_regime_of_a_growing_by_fixed_grid_linear():
    """At the limit's counts the grid linear W_grid (fan-in growing, fan-out a fixed state) reads the limit's fixed
    rank, which the limit's fixed batch realises: no rank regime mismatch (the reading at the base sizes grew)."""
    from tensor_engine.primitives.scan import conformance_graph

    base = {"in": 4, "width": 4, "state": 3, "out": 3}
    d = derive_in_limit_regime(conformance_graph(), MUON, base)
    assert "W_grid" in d.params and rank_regime_mismatches(d) == {}
    assert any(row.name == "W_grid" for row in reference_rows(d, base, **CHEAP))


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_are_compares(optimizer):
    build, base, base_depth = GRAPHS["mlp"]
    d = derive_for(build(), optimizer, init_independent_of=("depth",))
    result = run(d, base, base_depth=base_depth)
    assert_rows_are_compares(result, reference_rows(d, base, base_depth, steps=3, robust=2, virtual=128, sample=512))
    assert result.real == []
    assert_decided(result.rows)


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_transformer_rows_are_compares(optimizer):
    """One step on one layer (more steps cost minutes in the limit)."""
    d = derive_for(transformer(n_layers=1), optimizer)
    assert_rows_are_compares(run(d, TRANSFORMER_BASE, **CHEAP), reference_rows(d, TRANSFORMER_BASE, **CHEAP))


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_the_callers_derivation_is_the_one_compared(optimizer):
    """A given init for W_h1 moves the engine's order of its output, and the limit, run under that derivation's rules,
    agrees with the moved order."""
    build, base, base_depth = GRAPHS["mlp"]
    graph, key = build(), ("forward", "W_h1")
    default = derive_for(graph, optimizer)
    given = derive_for(graph, optimizer, init={"W_h1": Mono.of(width=Fraction(-1))})
    assert default.forward["W_h1"] != given.forward["W_h1"]
    rows = []
    for d in (default, given):
        result = run(d, base, base_depth=base_depth, **CHEAP)
        assert_rows_are_compares(result, reference_rows(d, base, base_depth, **CHEAP))
        (row,) = [r for r in result.rows if (r.quantity, r.name) == key]
        assert row.engine == d.forward["W_h1"].get("width") and result.kinds[key] == {0: "agree"}
        rows.append(row)
    assert rows[0].tp != rows[1].tp


def test_a_derivation_without_an_optimizer_is_refused():
    build, base, _ = GRAPHS["mlp"]
    with pytest.raises(ValueError, match="without an optimizer"):
        limit_reference(derive(build()), base, lr=0.02)


def test_a_full_rank_derivation_is_out_of_reach_and_the_limit_regime_one_runs():
    """Muon derived at rank "full" reads a counted rank growing with width the fixed-batch limit does not realise: every
    such parameter (`rank_regime_mismatches`) is out of reach, naming the helper; the limit-regime derivation runs."""
    build, base, base_depth = GRAPHS["mlp"]
    full = derive_for(build(), MUON)
    mismatched = rank_regime_mismatches(full)
    assert mismatched
    result = run(full, base, base_depth=base_depth, **CHEAP)
    assert [(g.name, g.category, g.triage) for g in result.out_of_reach] == [
        (name, "rank regime", DERIVABLE) for name in mismatched]
    assert all("derive_in_limit_regime" in g.reason for g in result.out_of_reach) and result.rows == []
    d = derive_in_limit_regime(build(), MUON, base, base_depth)
    assert rank_regime_mismatches(d) == {}
    result = run(d, base, base_depth=base_depth, **CHEAP)
    assert result.applicable and result.rows


def test_optimizer_without_a_limit_rule_lists_every_parameter():
    graph = mlp(depth=1)
    result = run(derive_for(graph, LION), GRAPHS["mlp"][1])
    assert not result.applicable and result.rows == []
    assert [(g.name, g.category) for g in result.out_of_reach] == [
        (n, "transform") for n, p in graph.params.items() if p.trainable]
    assert all(g.reason and g.triage == UNSUPPORTED for g in result.out_of_reach)


def test_live_unstepped_parameter_needs_no_transform_limit():
    import torch
    from tensor_engine.calculus import Assignment
    from tensor_engine.tp.finite import finite_trace
    from tensor_engine.tp.program import LimitModel
    from tensor_engine.tp.series import Series
    from tests.tp_checks import series_at

    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    h = g.linear(x, g.dim("hidden"), "W_in")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    optimizer = Assignment([(lambda p, _: p.name == "W_in", LION, None),
                            (lambda p, _: True, SGD, None)], "unstepped-lion")
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer)
    assert rules["W_in"].lr is not None
    rules["W_in"] = replace(rules["W_in"], lr=None)
    assert d.graph.params["W_in"].trainable and rules["W_out"].lr is not None
    base = {"in": 4, "hidden": 3, "out": 2}
    result = limit_reference(d, base, lr=0.05, rules=rules, **{**CHEAP, "steps": 2})
    assert result.applicable and result.rows, result.out_of_reach

    tokens, targets, inputs = limit_data(d.graph, base)
    frozen = copy.deepcopy(d.graph)
    frozen.params["W_in"].trainable = False
    finite = finite_trace(d.graph, d, rules, optimizer, base, {}, tokens, targets, 2, inputs=inputs, base_lr=0.05)
    expected = finite_trace(frozen, d, rules, optimizer, base, {}, tokens, targets, 2, inputs=inputs, base_lr=0.05)
    assert finite["grads"][0][("W_in", 0)].abs().max() > 0
    for step in range(3):
        for key, value in finite["params"][step].items():
            torch.testing.assert_close(value, expected["params"][step][key], rtol=0, atol=0)
        torch.testing.assert_close(finite["params"][step]["W_in__0"], finite["params"][0]["W_in__0"],
                                   rtol=0, atol=0)
    assert not torch.equal(finite["params"][0]["W_out__0"], finite["params"][-1]["W_out__0"])

    model = LimitModel(d.graph, d, rules, optimizer, base, base_lr=0.05, virtual=2, sample=8)
    for key, node in model.params.items():
        node.value = Series.of(finite["params"][0][key].double() * finite["mult"][key])
        model.param_init[key] = node.value
    trace = model.train(tokens, targets, 2, inputs)
    sources = {t.name for t in d.graph.tensors.values() if t.producer is None}
    for step, recorded in enumerate(trace.values):
        computed = {key: value for key, value in recorded.items() if key[0] not in sources}
        assert set(computed) == set(expected["values"][step])
        for key, value in computed.items():
            for ratio in (4, 16):
                torch.testing.assert_close(series_at(value, ratio), expected["values"][step][key].double(),
                                           rtol=1e-5, atol=1e-6)
    assert all(update["W_in__0"] is None for update in trace.updates)
    assert model.state["W_in__0"] == {}

    # Restoring a real step must restore the unsupported-transform refusal, even at zero base lr.
    stepped = {**rules, "W_in": replace(rules["W_in"], lr=Mono())}
    refused = limit_reference(d, base, lr=0.0, rules=stepped, **CHEAP)
    assert [(gap.name, gap.category, gap.triage) for gap in refused.out_of_reach] == [
        ("W_in", "transform", UNSUPPORTED)]
    assert refused.rows == []


@pytest.mark.parametrize("tied", [False, True], ids=["plain", "shared-uses"])
@pytest.mark.parametrize("base_optimizer", [ADAM, MUON, SGD], ids=lambda o: o.name)
def test_unstepped_parameter_under_every_base_optimizer(base_optimizer, tied):
    """lr=None freezes the parameter (every use) whatever the rest's optimizer; a restored step is refused."""
    import torch
    from tensor_engine.calculus import Assignment
    from tensor_engine.tp.finite import finite_trace

    g = Graph()
    hidden = g.dim("hidden")
    h = g.linear(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), hidden, "W_h")
    if tied:
        h = g.linear(h, hidden, "W_h2", shared="W_h")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    optimizer = Assignment([(lambda p, _: p.name == "W_h", LION, None), (lambda p, _: True, base_optimizer, None)],
                           "unstepped-lion")
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer)
    stepped = rules["W_h"]
    rules["W_h"] = replace(stepped, lr=None)
    base = {"in": 4, "hidden": 3, "out": 2}
    lr = base_lr(d.graph, base_optimizer)
    result = limit_reference(d, base, lr=lr, rules=rules, **CHEAP)
    assert result.applicable and result.rows, result.out_of_reach

    tokens, targets, inputs = limit_data(d.graph, base)
    finite = finite_trace(d.graph, d, rules, optimizer, base, {}, tokens, targets, 2, inputs=inputs, base_lr=lr)
    assert finite["grads"][0][("W_h", 0)].abs().max() > 0
    for step in range(3):
        torch.testing.assert_close(finite["params"][step]["W_h__0"], finite["params"][0]["W_h__0"], rtol=0, atol=0)
    assert not torch.equal(finite["params"][0]["W_out__0"], finite["params"][-1]["W_out__0"])

    refused = limit_reference(d, base, lr=lr, rules={**rules, "W_h": stepped}, **CHEAP)
    assert [(gap.name, gap.category, gap.triage) for gap in refused.out_of_reach] == [("W_h", "transform", UNSUPPORTED)]


def routed_graph(mono: bool, normalize: bool):
    g = Graph()
    d_model, experts = g.dim("d_model", width=1), g.dim("experts", base_size=4)
    top = Mono() if mono else g.dim("topk", base_size=2)
    x = g.norm(g.linear(g.input("tokens", g.dim("vocab")), d_model, "embed"), "ln")
    scores = g.act(g.linear(x, experts, "W_router"), "sigmoid", "scores")
    values = g.grouped(x, experts, d_model, "W_expert")
    routed = g.route(scores, values, experts, top, "routed", normalize=normalize,
                     **({"top_base_size": 2} if mono else {}))
    g.loss(g.linear(routed, g.dim("out"), "unembed"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("normalize", [False, True])
def test_fixed_mono_routing_reference_matches_dim_routing(normalize):
    base = {"vocab": 8, "d_model": 8, "experts": 4, "out": 8, "topk": 2}
    dim_d, mono_d = (derive_for(routed_graph(mono, normalize), SGD) for mono in (False, True))
    expected = run(dim_d, base, **CHEAP)
    assert expected.applicable and expected.rows, expected.out_of_reach
    assert_rows_are_compares(run(mono_d, {k: v for k, v in base.items() if k != "topk"}, **CHEAP), expected.rows)


def test_every_op_and_parameter_out_of_reach_is_listed(monkeypatch):
    """Plant two missing primitive rules under Lion: every affected op and trained parameter is listed."""
    case = conformance_cases()["score_bias"]
    d = derive_for(case.graph(), LION)
    monkeypatch.setattr(type(PRIMITIVES["score_bias"]), "limit", Primitive.limit)
    monkeypatch.setattr(type(PRIMITIVES["softmax"]), "limit", Primitive.limit)
    missing = [op for op in d.graph.ops if not has_limit_rule(op.kind)]
    assert {"score_bias", "softmax"} <= {op.kind for op in missing}
    gaps = run(d, dict(case.kwargs)["base"]).out_of_reach
    assert [(g.name, g.category, g.kind) for g in gaps[:len(missing)]] == [
        (op.output.name, "op", op.kind) for op in missing]
    assert [(g.name, g.category) for g in gaps[len(missing):]] == [
        (n, "transform") for n, p in d.graph.params.items() if p.trainable]
    assert all(g.triage == UNSUPPORTED for g in gaps)


@pytest.mark.parametrize("kind", ["score_bias", "masked_score_maps", "group_softmax"])
def test_fixed_score_maps_reference_rows_are_compares(kind):
    g = Graph()
    n, classes = g.dim("width", width=1), g.dim("classes")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "embed")
    base = {"in": 8, "width": 8, "classes": 4}
    if kind == "group_softmax":
        h.layout = ("batch", Mono(), n)
        h = g.group_softmax(h, 1, (0, 1, 0, 0), "probabilities")
    else:
        heads, head_dim, rows = g.dim("heads", width=1), g.dim("head_dim"), g.dim("rows", base_size=3)
        base.update(heads=2, head_dim=4, rows=3)
        q, k, v = (g.linear(h, (heads, head_dim), f"W_{c}") for c in "qkv")
        scores = g.contract(q, k, head_dim, "scores", scale=None, free_axes=("width",))
        if kind == "masked_score_maps":
            scores = g.keymask(scores, "masked", "window", count=2)
        index = ((0, 1, -1, 2), (1, 1, 2, 0), (2, 0, 0, 1), (0, 2, 1, -1))
        scores = g.score_bias(scores, "biased", rows, index, (heads,), zero_init=False, param_name="table")
        if kind == "masked_score_maps":
            scores = g.offset(scores, "shifted", value=0.5)
            scores = g.scale(scores, Mono(), "scaled", base_factor=2)
            scores = g.reshape(scores, scores.dims, "viewed")
        probabilities = g.softmax(scores, "probabilities", mask="none")
        h = g.reshape(g.attend(probabilities, v, "attended"), (n,), "merged")
    g.loss(g.linear(h, classes, "readout"), CROSS_ENTROPY)
    d = derive_in_limit_regime(g, SGD, base)
    result = run(d, base, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, **CHEAP))
    keys = {(row.quantity, row.name) for row in result.rows}
    assert {("forward", "probabilities"), ("grad", "embed")} <= keys
    if kind != "group_softmax":
        assert {("forward", "biased"), ("grad", "biased"), ("update", "table")} <= keys


def test_op_gaps_stand_when_parameterize_refuses_an_unsettled_derivation(monkeypatch):
    """The op gaps need no rules: an unsettled derivation does not hide them behind its own refusal."""
    monkeypatch.setattr(type(PRIMITIVES["act"]), "limit", Primitive.limit)
    d = replace(derive_for(mlp(), SGD), unsettled=("streams stopped",))
    missing = [op for op in d.graph.ops if not has_limit_rule(op.kind)]
    assert missing
    gaps = run(d, {"in": 8, "hidden": 8, "out": 8}, **CHEAP).out_of_reach
    assert [(g.name, g.category, g.kind) for g in gaps] == [(op.output.name, "op", op.kind) for op in missing]



def test_op_gaps_stand_when_planted_rules_omit_a_parameter(monkeypatch):
    """The op gaps read no rules: a rule set missing a parameter (which `rule_for` refuses) does not hide them."""
    monkeypatch.setattr(type(PRIMITIVES["act"]), "limit", Primitive.limit)
    d = derive_for(mlp(), SGD)
    rules = dict(parameterize(d, SGD))
    rules.pop(next(iter(d.graph.params)))
    missing = [op for op in d.graph.ops if not has_limit_rule(op.kind)]
    gaps = run(d, {"in": 8, "hidden": 8, "out": 8}, rules=rules, **CHEAP).out_of_reach
    assert [(g.name, g.category, g.kind) for g in gaps] == [(op.output.name, "op", op.kind) for op in missing]

def test_verdicts_set_each_rows_kind():
    """`verdicts` and `_first_steps` set the kind with the verdict: one row of each of their branches."""
    engine = {("update", name): Fraction(claim) if claim is not None else None
              for name, claim in (("larger", 0), ("none", None), ("agree", 0), ("smaller", 0), ("zero", 0),
                                  ("tied", 0))}
    tp = {"larger": 1, "none": 1, "agree": 0, "smaller": -1, "zero": None, "tied": -1}
    raw = [("update", name, 1, None if e is None else Fraction(e), 1.0) for name, e in tp.items()]
    assert {r.name: r.kind for r in verdicts(raw, engine)} == {
        "larger": "real", "none": "real", "agree": "agree", "smaller": "real", "zero": "real", "tied": "real"}
    # flagged: uncalibrated particle-noise diagnostic; seen at a larger order by a replica: real above the engine's order, unresolved at it,
    # judged at the replica's order below it (every seed is below the engine's: still TP smaller)
    noisy = ParticleNoise(seeds=2, family=1, flagged={("update", "larger", 1)},
                          larger={("update", "smaller", 1): Fraction(-1, 2), ("update", "none", 1): 2,
                                  ("update", "tied", 1): 0})
    judged = {r.name: r for r in verdicts(raw, engine, noisy)}
    assert {name: r.kind for name, r in judged.items()} == {
        "larger": "unresolved", "none": "real", "agree": "agree", "smaller": "real", "zero": "real", "tied": "unresolved"}
    assert judged["smaller"].tp == Fraction(-1, 2) and judged["smaller"].verdict == "TP smaller"

    def first_steps(steps, tp=Fraction(-1), stated=()):
        """The kind `_first_steps` gives a step-1 row read at ``tp`` where the engine's update orders are ``steps``
        (the last one held), its steady order r^0, its parameter stating ``stated``."""
        ahead = Orders([{"update": {"x": Estimate.read(m, False)}} for m in steps],
                       {"update": {"x": Estimate(Mono.of(width=0))}}, (), layer_readings=[{} for _ in steps])
        (row,) = _first_steps([Row("update", "x", 1, Fraction(0), tp, 1.0, "TP smaller", kind="real")], ahead,
                              {"depth": 2.0}, {"x": stated})
        return row.kind
    assert first_steps([Mono.of(width=Fraction(-1, 2))]) == "real"         # the engine predicts another order here
    assert first_steps([Mono.of(width=-1)]) == "onset"                     # its order at no fixed step
    assert first_steps([Mono.of(width=-1), Mono.of(width=-1), Mono.of(width=0)]) == "onset"     # from step 3
    # exactly zero at every step against the steady r^0: onset only under the stated cancellation
    assert first_steps([None], tp=None, stated=(EXACT_CANCELLATION,)) == "onset"
    assert first_steps([None], tp=None) == "real"
    # zero at step 1, then the steady width order with another depth order: reached from step 2 in what rows compare
    assert first_steps([None, Mono.of(width=0, depth=-1)], tp=None) == "onset"
    assert first_steps([Mono.of(width=0)], tp=None) == "real"              # the engine predicts r^0 here


def test_the_fixed_point_is_the_first_step_every_order_holds():
    """`Orders.fixed_point`: the first step from which every quantity's orders are the last step's, not the length of
    the recorded steps (`orders` records one step past it)."""
    zero, small = Mono.of(width=0), Mono.of(width=Fraction(-1, 2))

    def fixed(delta, update):
        steps = [{"delta": {"x": Estimate.read(d, False)}, "update": {"x": Estimate.read(u, False)}}
                 for d, u in zip(delta, update, strict=True)]
        return Orders(steps, {}, (), layer_readings=[{} for _ in steps]).fixed_point()
    assert fixed([zero, zero], [zero, zero]) == 1
    assert fixed([small, zero], [zero, zero]) == 2
    assert fixed([zero, zero, zero], [small, small, zero]) == 3
    assert fixed([None, zero, zero], [zero, zero, zero]) == 2


def _cited_from_the_fixed_point(d, ahead, kwargs) -> set:
    """Runs ``d``'s limit; asserts each row from onset's fixed point cites `TRAINED_ALIGNMENT` exactly where it is TP
    smaller and its order rests on the alignment; returns the cited rows."""
    result = run(d, kwargs["base"], base_depth=kwargs["base_depth"], steps=3, robust=0, virtual=32, sample=128)
    fixed = ahead.fixed_point()
    cited = set()
    for r in result.rows:
        if r.quantity in STEP_QUANTITIES and r.step - STEP_QUANTITIES[r.quantity][1] >= fixed:
            quantity = STEP_QUANTITIES[r.quantity][0]
            verdict = r.verdict.removeprefix("open (limit refused): ")     # refused: the query's undetermined Adam step
            rests = r.kind in ("real", "refused") and verdict.startswith("TP smaller") and ahead.rests_on_alignment(
                quantity, r.name)
            assert (TRAINED_ALIGNMENT.name in r.note) == rests, r
            cited |= {(r.quantity, r.name, r.step)} if rests else set()
    return cited


def test_rows_at_the_fixed_point_on_the_training_alignment_cite_it_and_stay_real():
    """fuzz 34's minimal recipe (`experiments.onset_attainment`): a depth read whose query gradient rests on the
    training-scale alignment (`Orders.trained_alignment`). Its unaligned bracket's gradient is an upper bound only, so
    no eps is sized from it (`solve.size_eps`): the eps-damped onset is stated and the update rests on the alignment.
    With eps forced to the training-scale gradient (negative control) the unaligned bracket's step is damped: the limit
    keeps it r^-1/2 below the engine's from onset's fixed point, and exactly the real rows from there resting on it
    cite it."""
    optimizer, parts = RECIPES["fuzz 34"]
    recipe = Recipe.from_json("".join(parts))
    graph, kwargs = build_recipe(recipe), measure_kwargs(recipe)
    d = derive_for(graph, optimizer)
    ahead = orders(d, optimizer)
    assert TRAINED_ALIGNMENT in ahead.stated and ahead.rests_on_alignment("grad", "read_out30")
    assert ahead.lower.estimate("grad", "read_out30", 1).status == "upper_bound"
    assert d.params["read_out30"].eps_gradient is None and EPS_DAMPED_ONSET in d.param_stated["read_out30"]
    assert ahead.rests_on_alignment("update", "read_out30")
    forced = copy.copy(d)
    forced.params = {name: replace(r, eps_gradient=r.grad) for name, r in d.params.items()}
    forced.orders_memo = {}
    ahead = orders(forced, optimizer)
    assert ahead.rests_on_alignment("update", "read_out30")
    cited = _cited_from_the_fixed_point(forced, ahead, kwargs)
    assert {("update", "read_out30", k) for k in range(ahead.fixed_point(), 4)} <= cited


def test_no_order_of_an_mlp_rests_on_the_training_alignment():
    """The statement is derived, not blanket: an MLP's orders reach their fixed point under the init-scale coherence
    too, so neither the orders nor any parameter carry it."""
    build, _, _ = GRAPHS["mlp"]
    for optimizer in (SGD, ADAM):
        d = derive_for(build(), optimizer)
        ahead = orders(d, optimizer)
        assert ahead.trained_alignment == {} and TRAINED_ALIGNMENT.name not in {s.name for s in ahead.stated}
        assert not any(s.name == TRAINED_ALIGNMENT.name for stated in d.param_stated.values() for s in stated)


def test_a_gradient_alone_on_the_alignment_is_stated_only_where_a_rule_reads_it():
    """Adam's step is scale-invariant and its eps sits at the smallest reading of both brackets, so the transformer's
    W_q / W_k, whose gradients alone rest on the training-built alignment (not their updates), state nothing; a
    gradient-coupled L2 decay, sized against that gradient, states it on exactly them (negative control)."""
    from tensor_engine.calculus import Chain, Elementwise
    from tests.derivation_grid import GRAPHS as GRID

    coupled = Chain(Elementwise(), gradient_coupled_l2=True)
    for optimizer, stated in ((ADAM, False), (coupled, True)):
        d = derive_for(GRID["transformer"](), optimizer)
        rests = orders(d, optimizer).trained_alignment
        alone = rests["grad"] - rests.get("update", frozenset())
        assert alone == {"W_q0", "W_k0", "W_q1", "W_k1"} and not rests.get("delta")
        assert {n for n, s in d.param_stated.items() if TRAINED_ALIGNMENT in s} == (alone if stated else set())


@pytest.mark.parametrize("refusal", [InvalidState, NoLimit])
def test_a_refused_unaligned_recurrence_leaves_every_fixed_point_order_on_the_alignment(monkeypatch, refusal):
    """Where only the init-scale recurrence (``aligned`` false) refuses a state, no fixed-point order is shown free of
    the training-built alignment: every nonzero one rests on it (stated with the refusal's message), and the orders
    themselves are the aligned recurrence's (Adam). SGD's steps are sized at the peak over both brackets
    (`onset.peak_gradients`): without the lower one no peak is derived, so the derivation is unsettled with that
    refusal and its orders are refused, not read off the aligned bracket alone."""
    import tensor_engine.onset as onset_module

    clean = orders(derive_for(mlp(), ADAM), ADAM)
    recurrence = onset_module._recurrence

    def refusing(derivation, optimizer, damping, reading, peak, open_slices, aligned):
        if not aligned:
            raise refusal("refused")
        return recurrence(derivation, optimizer, damping, reading, peak, open_slices, aligned)
    monkeypatch.setattr(onset_module, "_recurrence", refusing)
    d = derive_for(mlp(), SGD)
    assert not d.settled and any("the onset recurrence the steps are sized by was refused" in u for u in d.unsettled)
    with pytest.raises(DerivationError, match="peak_gradients: a recurrence is refused"):
        orders(d, SGD)
    ahead = orders(derive_for(mlp(), ADAM), ADAM)
    assert ahead.update == clean.update and TRAINED_ALIGNMENT.refused_by(refusal("refused")) in ahead.stated
    assert all(ahead.rests_on_alignment("update", p) for p in clean.update[-1])
    zero = [n for n, v in ahead.delta[-1].items() if v is None]       # an exactly-zero order rests on nothing
    assert zero and not any(ahead.rests_on_alignment("delta", n) for n in zero)


def test_an_unsettled_derivation_is_a_refusal_not_a_crash():
    """`parameterize` refuses an unsettled derivation (`Derivation.unsettled`): the reference reports it as a run
    refusal, naming why."""
    from tensor_engine import limit_reference

    d = derive_for(mlp(), SGD)
    result = limit_reference(replace(d, unsettled=("streams stopped",)), {"in": 8, "hidden": 8, "out": 8}, lr=0.1,
                             steps=1, robust=0, virtual=8, sample=16)
    (refusal,) = result.out_of_reach
    assert not result.rows and refusal.kind == "unsettled" and refusal.triage == UNSUPPORTED
    assert "streams stopped" in refusal.reason


def test_orders_are_memoised_on_what_they_read():
    """One recurrence per read: SGD damps nothing, so the damped and free reads are one object; an entry `derive_for`
    left differs in what it read (premises stated after it); a copy with other scales, or another peak, reads anew."""
    d = derive_for(mlp(), SGD)
    ahead = orders(d, SGD)
    assert orders(d, SGD) is ahead and orders(d, SGD, damping=False) is ahead     # SGD damps nothing: one recurrence
    assert all(read[6] != d.stated for read, out in d.orders_memo.values() if out is not ahead)
    assert orders(d, SGD, peak={}) is not ahead                 # sized otherwise: read anew
    moved = replace(d, scales={**d.scales})
    assert orders(moved, SGD) is not ahead and orders(moved, SGD).update == ahead.update


def _keys_joined_from_a_zero_part() -> Graph:
    """Two windowed score parts joined along the keys, the second's keys and values zero at init: at a state where they
    are still zero, the second part's scores vanish though its window is nonzero (no zeta limit)."""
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
    return g


def test_a_forced_start_sized_at_the_recurrences_peak_settles():
    """SGD with the stream forced to its start's change: sized at the init-scale reading (every parameter at its grown
    part, a state at no one time) its stream gradient did not settle, so the derivation was unsettled and the
    recurrence refused that state; sized at the recurrence's peak (`onset.peak_gradients`) it settles, every step
    derived."""
    d = derive_for(readout_into_stack(), SGD, Assumptions(grown_starts=("mid",)))
    assert d.settled and not d.issues
    out = orders(d, SGD)
    assert out.converged and out.lower is not None
    assert all(r.grad_peak is not None for r in d.params.values() if r.mu is not None)


def test_a_recurrence_refusing_a_state_leaves_every_attainment_undetermined():
    """Where onset's recurrence refuses a state (a forward with no limit as a zero-init part vanishes), no order is
    shown attained at a fixed step: every trained parameter states that refusal, with its message, not the
    training-built alignment. No settled zoo derivation whose recurrence raises `InvalidState` is known."""
    d = derive_for(_keys_joined_from_a_zero_part(), ADAM)
    assert d.settled
    with pytest.raises(NoLimit, match="forward vanishes") as refused:
        orders(d, ADAM)
    trained = [name for name, r in d.params.items() if r.mu is not None]
    stated = REFUSED_RECURRENCE.refused_by(refused.value)
    assert str(refused.value) in stated.statement
    assert trained and all(stated in d.param_stated[name] for name in trained)
    assert not any(s.name == TRAINED_ALIGNMENT.name for stated in d.param_stated.values() for s in stated)


_CAP = ScaleTooComplex("a reduced scale of 4 monomials (more than 3)")


def test_a_recurrence_state_outgrowing_the_scale_cap_leaves_every_attainment_undetermined(monkeypatch):
    """A recurrence state outgrowing the scale cap is refused as an unsettled one is (`InvalidState`): every trained
    parameter states `REFUSED_RECURRENCE` with the cap's message; the derivation is not refused."""
    def capped(*args, **kwargs):
        raise _CAP
    monkeypatch.setattr(onset, "state", capped)
    d = derive_for(mlp(2), ADAM)
    trained = [name for name, r in d.params.items() if r.mu is not None]
    stated = REFUSED_RECURRENCE.refused_by(_CAP)
    assert str(_CAP) in stated.statement and REFUSED_RECURRENCE not in d.stated
    assert trained and all(stated in d.param_stated[name] for name in trained)


@pytest.mark.parametrize("refusal", [InvalidState("invalid training state"), _CAP])
def test_an_unaligned_recurrence_outgrowing_the_scale_cap_has_no_order_to_compare_with(monkeypatch, refusal):
    """The init-coherence recurrence outgrowing the scale cap leaves every order resting on the alignment, as its
    refusing a state does: the trained alignment is every order the aligned recurrence derives, stated with the
    refusal's message."""
    d = derive_for(mlp(2), ADAM)
    real = onset._recurrence

    def recurrence(derivation, optimizer, damping, reading, peak, open_slices, aligned):
        if not aligned:
            raise refusal
        return real(derivation, optimizer, damping, reading, peak, open_slices, aligned)
    monkeypatch.setattr(onset, "_recurrence", recurrence)
    out = onset._orders(d, ADAM, True, None, {}, {})
    assert out.trained_alignment and TRAINED_ALIGNMENT.refused_by(refusal) in out.stated
    assert str(refusal) in out.stated[-1].statement and TRAINED_ALIGNMENT not in out.stated
    assert out.trained_alignment["update"] == {n for n, v in out.update[-1].items() if v is not None}


_ZETA, _WIDTH = Mono.from_dict({"zero[W_out]": 1}), Mono.of(hidden=1)


@pytest.mark.parametrize("excess, tensor, refused", [
    (_ZETA, "h1", True),                                    # grows as W_out vanishes: fails, not "no limit"
    (_WIDTH - _ZETA, "h1", False),                          # vanishes with W_out on a tensor nonzero at init
    (_WIDTH - _ZETA, "W_out", True),                        # W_out's output still zero: read at its bound, n^1
    (mono_max([_WIDTH - _ZETA, -_WIDTH]), "h1", False),     # an envelope: its zeta-free part is below 1
    (mono_min([_WIDTH + _ZETA, _WIDTH / 2]), "h1", True)])  # its rising monomial is dropped (an over-read): n^1/2
def test_a_forward_requirement_is_read_at_the_state(monkeypatch, excess, tensor, refused):
    """A failed forward requirement (planted) at init, where zero-init W_out is exactly zero: read as W_out vanishes,
    and on a tensor still zero also at the bound its forward is reported at; refused as an invalid state. The planted
    reading runs on its own derivation: `init_forward` is memoised on the one it reads."""
    d = derive_for(mlp_zero_readout(), ADAM)
    real, unplanted = onset.forward_scales, init_forward(derive_for(mlp_zero_readout(), ADAM))

    calls = []

    def planted(*args):
        calls.append(args)
        return real(*args)[0], [Violation(tensor, "forward", "violated: planted", excess)]
    monkeypatch.setattr(onset, "forward_scales", planted)
    if refused:
        with pytest.raises(InvalidState, match="invalid forward state: violated: planted"):
            init_forward(d)
    else:
        assert init_forward(d) == unplanted
    assert calls


def test_a_planted_lr_fault_is_real_from_its_first_step():
    """W_in's lr lowered by r^-1/2: its change and update are below what onset predicts at every step, before its fixed
    point (step 2) too, so each row is real, none open."""
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    d, rules, _ = _planted(graph)
    planted = {**rules, "W_in": replace(rules["W_in"], lr=rules["W_in"].lr + Mono.of(width=Fraction(-1, 2)))}
    caught = run(d, base, base_depth=base_depth, rules=planted, steps=2, robust=0)
    output = next(op.output.name for op in graph.ops if op.param is not None and op.param.name == "W_in")
    assert orders(d, SGD).fixed_point() == 2
    assert caught.kinds[("delta", output)] == {1: "real", 2: "real"}
    assert caught.kinds[("update", "W_in")] == {1: "real", 2: "real"}
    assert caught.open == []
    assert run(d, base, base_depth=base_depth, rules=rules, steps=2, robust=0).open == []


def scalar_gate(broadcast: bool = True, final_norm: bool = True) -> Graph:
    """h + sigmoid(W_gate h) W_f h read through a final norm (unless not ``final_norm``): one gate copied over the
    features (``broadcast``) or one per feature."""
    g = Graph()
    d_in, d, one, out = g.dim("in"), g.dim("d", width=1), g.dim("one"), g.dim("out")
    h = g.linear(g.input("x", d_in), d, "embed")
    gate = g.act(g.linear(h, one if broadcast else d, "W_gate"), "sigmoid", name="gate")
    if broadcast:
        gate = g.expand(g.reshape(gate, (), "scalar"), (d,), "gate_d", new=(0,))
    res = g.add(h, g.mul(gate, g.linear(h, d, "W_f"), "gated"), "res")
    g.loss(g.linear(g.norm(res, "ln_f") if final_norm else res, out, "head"), CROSS_ENTROPY)
    return g


GATE_BASE = {"in": 8, "d": 16, "one": 1, "out": 8}


def test_a_copy_sums_common_part_is_stated_on_the_parameters_it_sets():
    """`solve._copy_param_stated`: the scalar gate's weight, whose training-scale gradient is coherent only through the
    common part of the gate's copies, rests on it; no other parameter does, and a per-feature gate has no copy sum."""
    def resting(d):
        return {name for name, items in d.param_stated.items()
                if any(s.name == f"{COPY_COMMON_PREFIX}gate_d" for s in items)}
    assert resting(derive_for(scalar_gate(), SGD)) == {"W_gate"}
    assert resting(derive_for(scalar_gate(broadcast=False), SGD)) == set()


def test_nondegeneracy_needs_a_stated_part_a_test_at_that_step_and_the_engines_order_without_it():
    """`_nondegeneracy` on one TP-smaller row of the scalar gate's gradient at theta_1: open ("nondegeneracy") only at
    the order the engine predicts with the gate's common part zero (n^-1/2, `onset.orders` ``reading``), only where the
    limit tested the gate's sum against zero at theta_1 (a parity zero, an unrelated tensor or another step does not
    count), only where it told no entry of that sum from zero at the engine's order of the sum (a mean told only at a
    lower order, or at another step, does not count), and only where the engine states the part on a parameter."""
    d = derive_for(scalar_gate(), SGD)
    engine = scalar_exp(orders(d, SGD).at("tensor_grad", "scalar", 2))      # the sum's order at theta_1

    def judged(tp, floors, derivation=d, told=None):
        row = Row("grad", "scalar", 1, Fraction(0), tp, 1.0, "TP smaller", kind="real")
        return _nondegeneracy([row], derivation, SGD, True, floors, told or {})[0]
    tested = {("tensor", "scalar@0", 1): 0.26}
    assert judged(Fraction(-1, 2), tested).kind == "nondegeneracy"
    assert judged(Fraction(-1, 2), tested, told={("tensor", "scalar@0", 1): engine}).kind == "real"
    assert judged(Fraction(-1, 2), tested, told={("tensor", "scalar@0", 1): engine - Fraction(1, 2)}).kind == \
        "nondegeneracy"
    assert judged(Fraction(-1, 2), tested, told={("tensor", "scalar@0", 2): engine}).kind == "nondegeneracy"
    part = next(p for p in common_parts(d) if p.stated == f"{COPY_COMMON_PREFIX}gate_d")
    without = orders(d, SGD, True, reading=part.without)        # what the mean-zero reading adds, each cited
    added = "".join(f"; {s.name}: {s.statement}" for s in without.stated[1:] if s.name != TRAINED_ALIGNMENT.name)
    assert judged(Fraction(-1, 2), tested).note == (f"open: rests on '{COPY_COMMON_PREFIX}gate_d'; the limit does not "
                                                     f"tell its mean from zero below 0.26 sd at this step{added}")
    assert "cannot resolve any mean" in judged(Fraction(-1, 2), {("tensor", "scalar@0", 1): math.inf}).note
    assert judged(Fraction(-1, 2), {}).kind == "real"
    assert judged(Fraction(-1, 2), {("tensor", "gate@0", 1): 0.26}).kind == "real"
    assert judged(Fraction(-1, 2), {("tensor", "scalar@0", 0): 0.26, ("tensor", "scalar@0", 2): 0.26}).kind == "real"
    assert judged(Fraction(-1), tested).kind == "real"
    assert judged(Fraction(-1, 2), {("tensor", "scalar@0", 0): 0.26, ("tensor", "scalar@0", 2): 0.26}).kind == "real"
    unstated = derive_for(scalar_gate(), SGD, Assumptions(copy_common=()))
    assert judged(Fraction(-1, 2), tested, unstated).kind == "real"


def test_a_broadcast_gains_floor_is_its_tape_sum_and_nothing_else():
    """The q-norm gain's stated broadcast mean is tested where the tape sums the gain's gradient over the heads: a
    tensor-kind node ``q_norm__layer`` (`LimitModel._param_key`; ``.map`` appended through a parameter map). That floor
    makes its update, TP-smaller at the mean-zero reading's order (SGD: linear in the gradient), open; the norm's output
    tensor of the same name, another gain's sum or another step leaves it real. Under Adam the same holds: eps is
    unsized behind the gain's one-sided training gradient, so the mean-zero step is damped to the same order."""
    def read(optimizer):
        d = derive_for(GRAPHS["transformer"][0](), optimizer)
        (part,) = [p for p in common_parts(d) if p.stated == f"{BROADCAST_MEAN_PREFIX}q_norm"]
        steady, zero_mean = (scalar_exp(o.at("update", "q_norm", 2))
                             for o in (orders(d, optimizer), orders(d, optimizer, reading=part.without)))

        def judged(floors, tp):
            row = Row("update", "q_norm", 2, steady, tp, 1.0, "TP smaller", kind="real")
            return _nondegeneracy([row], d, optimizer, True, floors, {})[0]
        return steady, zero_mean, judged
    engine, tp, judged = read(SGD)
    assert tp < engine
    hit = judged({("tensor", "q_norm__0", 1): 0.81}, tp)
    assert hit.kind == "nondegeneracy" and f"rests on '{BROADCAST_MEAN_PREFIX}" in hit.note
    assert judged({("tensor", "q_norm__0.map", 1): 0.81}, tp).kind == "nondegeneracy"     # through a parameter map
    assert judged({("tensor", "q_norm@0", 1): 0.81}, tp).kind == "real"
    assert judged({("tensor", "k_norm__0", 1): 0.81}, tp).kind == "real"
    assert judged({("tensor", "q_norm__0", 2): 0.81}, tp).kind == "real"
    adam, adam_zero_mean, judged = read(ADAM)
    # q_norm's training gradient is an upper bound only, so Adam's eps is unsized (`EPS_DAMPED_ONSET`): the mean-zero
    # gradient's step is damped to TP's order, and the floor explains it as under SGD
    assert adam == engine and adam_zero_mean == tp
    assert judged({("tensor", "q_norm__0", 1): 0.81}, tp).kind == "nondegeneracy"


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_a_common_part_below_the_particle_floor_is_a_nondegeneracy_row(optimizer):
    """At 32 particles the limit may not tell the scalar gate's common part from zero (its mean is about 0.04 of the
    per-coordinate spread at width 16; the limit resolves it at 1024 particles and agrees, findings 2026-11-06). Each
    gradient row after the first step is classified by its order: one the limit resolved sits at the engine's own
    derived order and agrees; one below its floor sits at the mean-zero reading's (`common_parts`) and is a
    nondegeneracy row resting on the stated part, not a real one."""
    d = derive_for(scalar_gate(), optimizer)
    rows = reference_rows(d, GATE_BASE, steps=3, robust=0, virtual=32, sample=128)
    (part,) = common_parts(d)
    own, zero = orders(d, optimizer, True), orders(d, optimizer, True, reading=part.without)
    gate = [r for r in rows if r.quantity == "grad" and r.name in ("scalar", "gate", "W_gate") and r.step in (1, 2)]
    assert len(gate) == 6
    for r in gate:
        quantity, shift = STEP_QUANTITIES[r.quantity]
        resolved, mean_zero = (scalar_exp(o.at(quantity, r.name, r.step - shift), None) for o in (own, zero))
        assert resolved != mean_zero and r.tp in (resolved, mean_zero)
        if r.tp == resolved:
            assert r.kind == "agree" and r.engine == resolved
        else:
            assert r.kind == "nondegeneracy" and f"open: rests on '{COPY_COMMON_PREFIX}gate_d'" in r.note
    assert any(r.kind == "nondegeneracy" for r in gate)         # the case's subject: a part below the floor
    assert not [r for r in rows if r.kind == "real" and r.quantity == "grad"]


def test_a_planted_lr_fault_at_the_mean_zero_order_stays_real_where_the_limit_resolves_the_mean():
    """Without ln_f the limit tells the scalar gate's common part from zero at 32 particles (its gradient rows agree
    with the engine), so W_gate's lr lowered by r^-1/2, whose update then sits at the order the engine gives with the
    mean zero, is real at every step past the onset: a resolved mean is the engine's common part present in the limit
    (before `Resolution.told`, any tested floor made these rows nondegeneracy)."""
    d = derive_for(scalar_gate(final_norm=False), SGD)
    clean = reference_rows(d, GATE_BASE, steps=3, robust=0, virtual=32, sample=128)
    assert {r.step: r.kind for r in clean if (r.quantity, r.name) == ("grad", "scalar")} == {0: "onset", 1: "agree",
                                                                                             2: "agree"}
    rules = parameterize(d, SGD)
    planted = {**rules, "W_gate": replace(rules["W_gate"], lr=rules["W_gate"].lr + Mono.of(width=Fraction(-1, 2)))}
    rows = {r.step: r for r in reference_rows(d, GATE_BASE, rules=planted, steps=3, robust=0, virtual=32, sample=128)
            if (r.quantity, r.name) == ("update", "W_gate")}
    (part,) = common_parts(d)
    zero_mean = orders(d, SGD, True, reading=part.without)
    for step in (2, 3):
        assert rows[step].tp == scalar_exp(zero_mean.at("update", "W_gate", step)) < rows[step].engine
        assert rows[step].kind == "real", rows[step]


def _parallel_block(eps_at_training: bool):
    """parallel_block's Adam derivation; ``eps_at_training``: each eps forced to its training-scale gradient, not the
    smallest reading of its run (`solve.size_eps`), so a step whose gradient falls below that is damped."""
    d = derive_for(parallel_block(), ADAM)
    if eps_at_training:
        d = copy.copy(d)
        d.params = {name: replace(r, eps_gradient=r.grad) for name, r in d.params.items()}
        d.orders_memo = {}
    return d


def _parallel_block_rows(d, rules=None):
    from experiments.tp_reference import generic_bases
    base, _ = generic_bases(d.graph)
    return reference_rows(d, base, rules=rules, steps=3, robust=0, virtual=32, sample=128)


@copied
def _clean_parallel_block_rows(eps_at_training: bool):
    return _parallel_block_rows(_parallel_block(eps_at_training))


@pytest.mark.slow
def test_rows_downstream_of_a_copy_sum_read_its_mean_zero_through_the_built_shares():
    """parallel_block's W_k is shared by the heads (k_rep): with the copy sum's mean zero its gradient is incoherent.
    With each eps at its run's smallest reading, Adam's steps are scale-invariant at every gradient the reading gives:
    it lowers W_k's and k's gradient alone, exactly the rows it gives nondegeneracy, and no row is real. With eps
    forced to the training gradient (negative control) the incoherent gradient's step is damped: the part of the
    embedding's change built through W_k^T shrinks, k barely changes and W_q's gradient (through k) falls with it;
    `onset.orders` re-derives the built shares under the reading (with the derivation's steady shares those rows
    stayed real, docs/research/tp_reference_report.md, pass 2), and onset's over-read step 1 (F8) and the state it
    builds stay real: no derived bound covers a transient row."""
    d, rows = _parallel_block(False), _clean_parallel_block_rows(False)
    (part,) = [p for p in common_parts(d) if p.stated == f"{COPY_COMMON_PREFIX}k_rep"]
    own, zero_mean = orders(d, ADAM), orders(d, ADAM, reading=part.without)

    def lowered(r):
        quantity, shift = STEP_QUANTITIES[r.quantity]
        k = r.step - shift
        return k >= 1 and scalar_exp(zero_mean.at(quantity, r.name, k)) != scalar_exp(own.at(quantity, r.name, k))
    found = {(r.quantity, r.name, r.step): r for r in rows if r.kind == "nondegeneracy"}
    assert set(found) == {(r.quantity, r.name, r.step) for r in rows if r.quantity in STEP_QUANTITIES and lowered(r)}
    assert found and all(f"open: rests on '{COPY_COMMON_PREFIX}k_rep'" in r.note for r in found.values())
    assert not [r for r in rows if r.kind == "real"]
    rows = _clean_parallel_block_rows(True)
    downstream = {("grad", "W_q", 2), ("update", "W_q", 3), ("delta", "k_rope", 3), ("delta", "probs", 3)}
    found = {(r.quantity, r.name, r.step): r for r in rows if r.kind == "nondegeneracy"}
    assert downstream <= set(found)
    assert all(f"open: rests on '{COPY_COMMON_PREFIX}k_rep'" in found[key].note for key in downstream)
    # step 2's changes follow the damped step: read as upper bounds, a TP-smaller row there is no claim the engine
    # derived exactly, so it stays real and says so
    assert {(r.quantity, r.step) for r in rows if r.kind == "real"} == {("delta", 1), ("delta", 2), ("grad", 1),
                                                                        ("update", 2)}
    assert all("the engine's step order is upper bound" in r.note for r in rows
               if r.kind == "real" and (r.quantity, r.step) == ("delta", 2))


@pytest.mark.slow
def test_planted_lr_faults_stay_real_downstream_of_a_stated_mean_and_off_it():
    """lr lowered by r^-1/2 on W_q (downstream of k_rep's stated mean) and on W_up (downstream of no stated part): each
    one's update rows are real at every step, though the limit tested the k_rep sums there (the mean-zero reading does
    not give the planted order). With eps forced to the training gradient, where W_q's step-3 update is nondegeneracy
    without the fault (`test_rows_downstream_of_a_copy_sum_read_its_mean_zero_through_the_built_shares`)."""
    d, clean = _parallel_block(True), _clean_parallel_block_rows(True)
    rules = parameterize(d, ADAM)
    planted = {**rules, **{name: replace(rules[name], lr=rules[name].lr + Mono.of(width=Fraction(-1, 2)))
                           for name in ("W_q", "W_up")}}
    kinds = {(r.quantity, r.name, r.step): r.kind for r in _parallel_block_rows(d, planted)}
    assert {(r.quantity, r.name, r.step): r.kind for r in clean}[("update", "W_q", 3)] == "nondegeneracy"
    assert [kinds[("update", name, step)] for name in ("W_q", "W_up") for step in (1, 2, 3)] == ["real"] * 6


def test_reading_the_derivations_own_assumptions_reproduces_its_orders():
    """`onset.orders` re-derives the built shares a ``reading`` implies at the derivation's scales: reading the
    derivation's own assumptions gives its own shares, so the same orders."""
    for graph in (parallel_block(), GRAPHS["transformer"][0]()):
        d = derive_for(graph, ADAM)
        ahead, again = orders(d, ADAM), orders(d, ADAM, reading=d.assumptions)
        assert [getattr(again, q) for q in ("grad", "update", "tensor_grad", "delta")] == \
            [getattr(ahead, q) for q in ("grad", "update", "tensor_grad", "delta")]
        assert again.stated == ahead.stated


def _kinds(rows, quantities=None) -> dict:
    return {(r.quantity, r.name, r.step): r.kind for r in rows
            if r.quantity != "limit" and (quantities is None or r.quantity in quantities)}


@pytest.mark.parametrize("path", ["replica", "noisy limit", "saturated noisy limit"])
def test_a_refusal_of_a_replica_or_the_noisy_limit_reaches_only_the_rows_reading_it(monkeypatch, path):
    """A replica (`robust`) refusing every row of its own leaves the main rows as they were (it only untests rows of
    the particle-noise diagnostic); a refusal of the mask-drawing limit (`noise`) refuses its noise rows only, and a
    saturated one gives none and says so; every other row keeps its clean kind."""
    import tensor_engine.tp.compare as module
    kwargs = {**CHEAP, "robust": 2 if path == "replica" else 0, "noise": path != "replica"}
    if path == "replica":
        build, base, base_depth = GRAPHS["mlp"]
        d = derive_for(build(), SGD)
    else:       # noise rows need random ops
        d, base, base_depth = derive_for(dropout_mlp(p=0.2), SGD), {"in": 8, "hidden": 16, "out": 4}, None
    clean = reference_rows(d, base, base_depth, **kwargs)
    assert_decided(clean)
    others = {"forward", "delta", "grad", "update"}
    if path == "replica":
        real, real_noise, replicas = module.limit_rows, module.particle_noise, []

        def planted(*args, **kw):       # a replica refusing every row, an init-fluctuation one among them
            model, trace, rows, reads = real(*args, **kw)
            if "seed" not in kw:
                return model, trace, rows, reads
            rows = [*rows, ("forward*", "planted", 0, Fraction(0), 1.0)]
            return model, trace, rows, {module.read_key(*row[:3]): frozenset({"planted"}) for row in rows}

        def noise(rows, run, *args):
            replicas.append(run(module.replica_seed(0, 1), 1))
            return real_noise(rows, run, *args)
        monkeypatch.setattr(module, "limit_rows", planted)
        monkeypatch.setattr(module, "particle_noise", noise)
    elif path == "noisy limit":
        real = module.LimitModel.noise

        def planted(self, *args, **kw):
            out = real(self, *args, **kw)
            self.refuse("planted noisy refusal")
            self.noise_refused = {key: frozenset({"planted noisy refusal"}) for key in out}
            return out
        monkeypatch.setattr(module.LimitModel, "noise", planted)
    else:
        real, calls = module.LimitModel.train, []

        def planted(self, *args, **kw):
            trace = real(self, *args, **kw)
            calls.append(trace)
            if len(calls) % 2 == 0:      # the second limit of `limit_rows` is the mask-drawing one
                trace.saturated, trace.saturation = 1, "planted"
            return trace
        monkeypatch.setattr(module.LimitModel, "train", planted)
    rows = reference_rows(d, base, base_depth, **kwargs)
    assert _kinds(rows, others) == _kinds(clean, others)
    stated = [r.verdict for r in rows if r.name == "refusal"]
    if path == "replica":       # the particle-noise test sees none of its rows: they are untested, not judged
        assert replicas == [[]] and _kinds(rows) == _kinds(clean) and stated == []
    elif path == "noisy limit":
        noise = _kinds(rows, {"noise"})
        assert noise and set(noise.values()) == {"refused"} and noise.keys() == _kinds(clean, {"noise"}).keys()
        assert stated == ["open (limit refused): mask-drawing limit: planted noisy refusal"]
    else:
        assert _kinds(clean, {"noise"}) and _kinds(rows, {"noise"}) == {}
        assert stated == ["open (limit refused): mask-drawing limit: no noise rows: LIMIT SATURATES: planted"]


@pytest.mark.parametrize("refused", [False, True])
def test_saturation_is_a_real_row_unless_its_input_is_refused(monkeypatch, refused):
    """The "LIMIT SATURATES" row, made by `compare` from a trace whose run it marks saturated: real, or refused when the
    saturating input reads a refusal (`Trace.saturation_refused`)."""
    import tensor_engine.tp.compare as module
    real = module.limit_rows

    def saturating(*args, **kwargs):
        model, trace, _, _ = real(*args, **kwargs)
        trace.saturated, trace.saturation = 1, "planted growth"
        trace.saturation_refused = frozenset({"planted refusal"} if refused else ())
        return model, trace, module.tp_orders(trace, 1), module.row_refusals(trace, {}, 1)
    monkeypatch.setattr(module, "limit_rows", saturating)
    build, base, base_depth = GRAPHS["mlp"]
    rows = reference_rows(derive_for(build(), SGD), base, base_depth, **CHEAP)
    (row,) = [r for r in rows if r.name == "saturation"]
    assert row.kind == ("refused" if refused else "real")
    assert row.verdict == ("open (limit refused): " if refused else "") + "LIMIT SATURATES: planted growth"
    assert [r.name for r in rows if r.quantity == "limit" and r.kind not in ("agree", "refused", "real")] == []


def test_a_deliberate_refusal_is_out_of_reach(monkeypatch):
    error = LimitRefusal("declared gap")
    monkeypatch.setattr("tensor_engine.tp.reference.compare", lambda *_, **__: (_ for _ in ()).throw(error))
    build, base, base_depth = GRAPHS["mlp"]
    result = run(derive_for(build(), SGD), base, base_depth=base_depth)
    (gap,) = result.out_of_reach
    assert not result.applicable and result.rows == []
    assert (gap.name, gap.category, gap.kind, gap.reason, gap.triage) == (
        "run", "run refusal", "LimitRefusal", "declared gap", UNSUPPORTED)
    assert gap.where.startswith("test_tp_reference.py:")


@pytest.mark.parametrize("error", [ValueError("bad"), NotImplementedError("unfinished"), KeyError("k")],
                         ids=lambda e: type(e).__name__)
def test_a_bug_in_the_limit_propagates_instead_of_a_refusal(monkeypatch, error):
    monkeypatch.setattr("tensor_engine.tp.reference.compare", lambda *_, **__: (_ for _ in ()).throw(error))
    build, base, base_depth = GRAPHS["mlp"]
    with pytest.raises(type(error)):
        run(derive_for(build(), SGD), base, base_depth=base_depth)


def test_an_engine_derivation_error_from_parameterize_propagates(monkeypatch):
    def broken(*_, **__):
        raise CertificateValidationError("certificate failed")
    monkeypatch.setattr("tensor_engine.tp.reference.parameterize", broken)
    build, base, base_depth = GRAPHS["mlp"]
    with pytest.raises(CertificateValidationError):
        run(derive_for(build(), SGD), base, base_depth=base_depth)


def test_real_of_a_refused_reference_raises(monkeypatch):
    monkeypatch.setattr("tensor_engine.tp.reference.compare",
                        lambda *_, **__: (_ for _ in ()).throw(LimitRefusal("declared gap")))
    build, base, base_depth = GRAPHS["mlp"]
    result = run(derive_for(build(), SGD), base, base_depth=base_depth)
    with pytest.raises(ValueError, match="declared gap"):
        result.real


def test_other_runtime_errors_propagate(monkeypatch):
    def fail(*_, **__):
        raise RuntimeError("other")
    monkeypatch.setattr("tensor_engine.tp.reference.compare", fail)
    build, base, base_depth = GRAPHS["mlp"]
    with pytest.raises(RuntimeError, match="other"):
        run(derive_for(build(), SGD), base, base_depth=base_depth)


def _planted(graph):
    """SGD's derivation and rules, and the rules with W_h1's init raised by r^1/2."""
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    return d, rules, {**rules, "W_h1": replace(rules["W_h1"], init_std=rules["W_h1"].init_std + Mono.of(
        width=Fraction(1, 2)))}


def test_planted_init_fault_is_a_tp_larger_row():
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    d, rules, planted = _planted(graph)
    clean = run(d, base, base_depth=base_depth, rules=rules, steps=1)
    assert clean.applicable, clean.out_of_reach
    assert clean.real == []
    assert_decided(clean.rows)
    caught = run(d, base, base_depth=base_depth, rules=planted, steps=1)
    layer_output = next(op.output.name for op in graph.ops if op.param is not None and op.param.name == "W_h1")
    assert any(r.verdict.startswith("TP LARGER") and r.name == layer_output for r in caught.real)
    assert caught.kinds[("forward", layer_output)] == {0: "real"}


def test_planted_fault_that_grows_logits_is_a_real_disagreement():
    build, base, base_depth = GRAPHS["mlp"]
    d, _, planted = _planted(build())
    caught = run(d, base, base_depth=base_depth, rules=planted, steps=2)
    assert [r.verdict.split(":")[0] for r in caught.real] == ["LIMIT DIVERGES"]


def _refusal(d, base):
    """The one run refusal of the reference on ``d``."""
    result = limit_reference(d, base, lr=base_lr(d.graph, d.row_steps[0]), **CHEAP)
    assert not result.rows
    (refusal,) = result.out_of_reach
    return refusal


def test_a_rope_buffer_requires_a_provider_and_accepts_a_declared_family():
    from tensor_engine import RotaryFrequencies

    g = Graph(positions=Mono.of(positions=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.rope(g.linear(g.input("x", d_in), n, "W_in"), "rotated", over=n, buffer="inv_freq")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    d, base = derive_for(g, ADAM), {"in": 8, "hidden": 16, "out": 8}
    refusal = _refusal(d, base)
    assert (refusal.kind, refusal.triage) == ("LimitRefusal", UNSUPPORTED)
    assert "inv_freq" in refusal.reason
    buffers = {"inv_freq": RotaryFrequencies()}
    result = run(d, base, buffers=buffers, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, buffers=buffers, **CHEAP))
    assert ("forward", "rotated") in result.kinds
    assert ("grad", "rotated") in result.kinds


@pytest.mark.parametrize("kind", ["rope", "offset", "scale"])
def test_fixed_buffer_reference_rows_match_compare(kind):
    import torch

    graph = Graph()
    x = graph.input("x", graph.dim("in"), encoding="dense")
    if kind == "rope":
        y = graph.rope(x, "mapped", over=x.dims[0], buffer="table", inverse=True, position_scale=0.5)
        table = torch.tensor([0.7, 0.2, 0.01])
    else:
        y = graph.offset(x, "mapped", table="table") if kind == "offset" else graph.scale(x, Mono(), "mapped")
        y.producer.attrs.update(buffer="table", physical_rank=3, buffer_axis=2, table_divide=True)
        table = torch.linspace(0.5, 1.5, 6)
    hidden = graph.linear(y, graph.dim("hidden", width=1), "W_in")
    graph.loss(graph.linear(hidden, graph.dim("out"), "W_out"), CROSS_ENTROPY)
    d, base = derive_for(graph, SGD), {"in": 6, "hidden": 8, "out": 3}
    buffers = {"table": table}
    result = run(d, base, buffers=buffers, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, buffers=buffers, **CHEAP))
    assert ("forward", "mapped") in result.kinds


@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_completep_transformer_with_alibi_family_rows_are_compares(optimizer):
    """The zoo's ALiBi table is a buffer with a declared width family (`AlibiSlopes`): the limit runs it, and the rows
    are `compare`'s (no claim about their kinds)."""
    from experiments.tp_reference import graph_of
    graph, base, base_depth = graph_of("zoo", "completep_transformer")
    d = derive_in_limit_regime(graph, optimizer, base, base_depth) if optimizer is MUON \
        else derive_for(graph, optimizer)
    result = run(d, base, base_depth=base_depth, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, base_depth, **CHEAP))
    assert ("forward", "scores_alibi") in result.kinds


def test_inconsistent_merge_bases_are_refused_up_front_naming_the_dims():
    """A merge of (heads, head_dim) into d_model at bases whose entry counts differ would reshape wrongly."""
    d = derive_for(attention_block(grow="heads"), ADAM)
    base = {"vocab": 8, "d_model": 16, "heads": 4, "head_dim": 8}
    with pytest.raises(ValueError, match=r"heads.*head_dim.*d_model"):
        limit_reference(d, base, lr=0.02, **CHEAP)
    assert limit_reference(d, {**base, "d_model": 32}, lr=0.02, **CHEAP).applicable


def test_a_parameter_that_does_not_reach_the_loss_is_left_out_of_the_limit():
    """The derivation leaves it out (`Derivation.unreached`: an issue, a rule with no coefficients); the limit runs on
    the graph it derives, and every row agrees."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
    g.linear(h, n, "W_dead")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert "parameter W_dead does not reach the loss" in d.issues and d.unreached == {"W_dead"}
    assert parameterize(d, ADAM)["W_dead"].lr is None
    result = limit_reference(d, {"in": 8, "hidden": 16, "out": 8}, lr=base_lr(d.graph, d.row_steps[0]), **CHEAP)
    assert result.rows and not result.out_of_reach and "W_dead" not in {r.name for r in result.rows}
    assert {r.kind for r in result.rows} <= {"agree", "convention"}


def _tied_norm(eps: float):
    """Gemma's shape: a tied embedding with a sqrt(d) input factor into a fixed-eps RMSNorm, at the tied readout's init
    n^-1, so the norm reads an n^-1/2 input; ADAM's derivation."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed", scale=Mono.of(width=Fraction(1, 2)))
    y = g.act(g.linear(g.norm(h, "ln", gain=False, eps=eps), d, "W"), "relu", name="y")
    g.loss(g.linear(g.norm(y, "ln_f", gain=False, eps=eps), vocab, "head", shared="embed", scale=None,
                    free_axes=("width",)), CROSS_ENTROPY)
    return derive_for(g, ADAM, init={"embed": Mono.of(width=-1)})


@pytest.mark.parametrize("eps", [1e-6, 1e-12])
def test_a_norm_eps_crossover_is_carried_per_row_and_the_limit_judges_its_rows(eps):
    """The norm's eps outgrows its input's moment along width: its forward row and the rows reading it hold only below
    a crossover. The limit holds eps at the derived moment's scale (the derivation's regime), so every row is judged
    and agrees, whatever eps."""
    d = _tied_norm(eps)
    (own,) = [c for c in d.crossovers[("forward", "ln")] if c.holds == "below"]
    assert all(own in d.crossovers[key] for key in (("forward", "W"), ("forward", "y"), ("delta", "head")))
    result = run(d, {"vocab": 16, "d": 16}, **CHEAP)
    assert [r.kind for r in result.rows if r.kind in ("real", "crossover")] == []


def test_only_rows_recorded_past_an_unheld_crossover_are_crossover_rows():
    """With the norm's eps not held, W's forward and the embedding's gradient (the norm's backward), both recorded on
    ln's eps crossover (`Derivation.crossovers`), read past it: "crossover". The embedding's forward (upstream) and
    its update row (none is recorded) stay real, as every row does where the run held the eps."""
    d = _tied_norm(1e-6)

    def kinds(held):
        rows = [Row(quantity, name, step, Fraction(0), Fraction(-1), 1.0, "TP smaller", kind="real")
                for quantity, name, step in (("forward", "W", 0), ("forward", "embed", 0), ("grad", "embed", 0),
                                             ("update", "embed", 1))]
        return [r.kind for r in _past_crossovers(rows, d, held)]
    assert kinds(set()) == ["crossover", "real", "crossover", "real"]
    assert kinds({"ln"}) == ["real"] * 4


def test_a_callers_bad_robust_is_an_error_not_out_of_reach():
    build, base, base_depth = GRAPHS["mlp"]
    d = derive_for(build(), SGD)
    for kwargs in ({"robust": 1}, {"robust": 2, "virtual": 30}):
        with pytest.raises(ValueError, match="robust"):
            run(d, base, base_depth=base_depth, **{**CHEAP, **kwargs})


@pytest.mark.parametrize("param", ["embed", "W"])
def test_a_planted_fault_on_either_side_of_the_held_eps_stays_real(param):
    """An init raised by r^1/2 upstream of the norm (the embedding) or downstream of it (W, whose rows rest on its eps
    crossover): the run in the derivation's regime still catches it."""
    d = _tied_norm(1e-6)
    rules = parameterize(d, ADAM)
    planted = {**rules, param: replace(rules[param], init_std=rules[param].init_std + Mono.of(width=Fraction(1, 2)))}
    assert run(d, {"vocab": 16, "d": 16}, rules=planted, **CHEAP).real


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_a_change_built_through_a_fixed_size_tensor_is_independent_of_the_weight(optimizer):
    """copy_sum with its copies' map and readout frozen: the change the readout W_out reads is W_c applied to V's update,
    built from finitely many sums over growing coordinates (V's output is fixed-size), so in the limit it does not
    depend on W_out (no built share) and the limit agrees on every row; trained copies build it through W_c's update."""
    d = derive_for(copy_sum(trainable=False), optimizer)
    assert d.assumptions.propagation.share("W_out") is None
    assert derive_for(copy_sum(), optimizer).assumptions.propagation.share("W_out") is not None
    result = run(d, {dim: 16 for dim in d.graph.dims}, **{**CHEAP, "steps": 2})
    assert result.applicable, result.out_of_reach
    assert result.real == []
    assert_decided(result.rows)


@pytest.mark.parametrize("desiderata", [None, ()], ids=["default", "stability"])
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_a_diluted_tied_heads_own_fraction_agrees_with_the_limit(optimizer, desiderata):
    """Gemma's shape (`tp_models.diluted_tied_head`): the head reads its embedding's own rows at a fraction of its input
    (`Derivation.own_fractions`), and every row agrees with the limit, the init logits' included, both under the default
    desiderata and at stability alone (where the embedding's init is not held at its update's, `non_lazy`)."""
    g = diluted_tied_head()
    d = derive_for(g, optimizer) if desiderata is None else derive_for(g, optimizer, Assumptions(desiderata=desiderata))
    assert "head" in d.own_fractions and not [i for i in d.issues if "LINEAR_INIT_COHERENT" in i]
    result = run(d, {"vocab": 16, "d": 16}, **CHEAP)
    assert result.applicable, result.out_of_reach
    assert result.kinds[("forward", "head")][0] == "agree"
    assert result.real == []
    assert_decided(result.rows)


def test_the_lp_reads_the_own_fraction_so_the_embedding_init_is_the_largest_stable_one():
    """At stability alone the derived embedding init is the largest one whose evaluation keeps the head O(1): one
    eighth above it the head's coherent own-row term outgrows O(1) (the LP holds the final norm's divisor at the term it
    attains, `_LPContext._proved`)."""
    g, a = diluted_tied_head(), Assumptions(desiderata=())
    d = derive_for(g, ADAM, a)
    s = d.scales["embed"]
    above = {**d.scales, "embed": replace(s, sigma=s.sigma + Mono.of(width=Fraction(1, 8)))}
    issues = evaluate(g, above, d.assumptions, d.evaluated_factors).issues
    assert any(i.startswith("violated: head is O(1) at init") for i in issues), issues


def test_a_norm_divisor_inside_an_own_row_term_is_held_at_the_term_it_attains():
    """With the block scaled down the final norm's input can sit below O(1): the LP must read that divisor at the term
    it attains (`_LPContext._proved` does not prove a term row through its own variable), so the derived
    parameterization's evaluation violates nothing."""
    d = derive_for(diluted_tied_head(Mono.of(width=Fraction(-1, 4))), ADAM, Assumptions(desiderata=()))
    assert "head" in d.own_fractions
    assert not [i for i in d.issues if i.startswith("violated:")], d.issues


@pytest.mark.slow
@pytest.mark.corpus
@pytest.mark.parametrize("name", ["hf_gemma", "hf_gemma3"])
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_gemmas_init_logits_agree_with_the_limit(name, optimizer):
    """The community corpus's Gemma models (`experiments.tp_reference`, its settings): the tied head's own fraction is
    derived and the init logits row agrees with the limit."""
    from experiments.tp_reference import SETTINGS, graph_of
    g, base, base_depth = graph_of("corpus", name)
    d = derive_for(g, optimizer)
    assert "logits" in d.own_fractions
    result = limit_reference(d, base, base_depth=base_depth, lr=base_lr(g, optimizer), **SETTINGS)
    assert result.applicable, result.out_of_reach
    assert result.kinds[("forward", "logits")][0] == "agree"


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
@pytest.mark.parametrize("kind", ["avg", "max"])
def test_spatial_pool_inside_a_depth_stack_reference_runs_through_training(kind, optimizer):
    graph = Graph()
    d, d_ff = graph.dim("d_model", width=1), graph.dim("d_ff", width=1)
    embedded = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), d, "W_e")
    stream = graph.stream(embedded, "stream", depth=Mono.of(depth=1))
    hidden = graph.linear(graph.norm(stream, "ln"), d_ff, "W_a")
    spatial = graph.reshape(hidden, hidden.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", d_ff, 2, 2), source_batch_axis=0)
    pooled = graph.spatial_pool(spatial, "pool", {"kind": kind, "kernel_size": 2})
    tokens = graph.reshape(pooled, pooled.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 1, d_ff), source_batch_axis=0)
    branch = graph.linear(graph.act(tokens, "relu", name="act"), d, "W_b")
    out = graph.residual(stream, branch, "res")
    graph.loss(graph.linear(graph.norm(out, "ln_f"), graph.dim("out"), "W_out"), CROSS_ENTROPY)
    base = {"in": 16, "d_model": 16, "d_ff": 16, "out": 8}
    d = derive_in_limit_regime(graph, optimizer, base, base_depth={"stream": 2})
    result = run(d, base, base_depth={"stream": 2}, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, {"stream": 2}, **CHEAP))
    assert any(row.name == "pool" and row.quantity == "forward" for row in result.rows)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_spatial_unfold_inside_a_depth_stack_reference_runs_through_training(optimizer):
    from tensor_engine.exponents import ONE

    graph = Graph()
    d, d_ff, taps = graph.dim("d_model", width=1), graph.dim("d_ff", width=1), graph.dim("taps")
    embedded = graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), d, "W_e")
    stream = graph.stream(embedded, "stream", depth=Mono.of(depth=1))
    hidden = graph.linear(graph.norm(stream, "ln"), d_ff, "W_a")
    spatial = graph.reshape(hidden, hidden.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", d_ff, 2, 2), source_batch_axis=0)
    windows = graph.unfold(spatial, (d_ff, taps), "unfold", {
        "kind": "spatial", "kernel_size": (2, 2), "dilation": (1, 1), "padding": (0, 0), "stride": (1, 1),
        "split_taps": True})
    tokens = graph.reshape(windows, windows.dims, "tokens", order=(0, 3, 1, 2))
    tokens.layout = ("batch", ONE, d_ff, taps)
    averaged = graph.position_reduce(tokens, "mean", keepdim=True)
    branch = graph.linear(graph.act(averaged, "relu", name="act"), d, "W_b")
    out = graph.residual(stream, branch, "res")
    graph.loss(graph.linear(graph.norm(out, "ln_f"), graph.dim("out"), "W_out"), CROSS_ENTROPY)
    base = {"in": 16, "d_model": 16, "d_ff": 16, "taps": 4, "out": 8}
    d = derive_in_limit_regime(graph, optimizer, base, base_depth={"stream": 2})
    result = run(d, base, base_depth={"stream": 2}, **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, {"stream": 2}, **CHEAP))
    assert any(row.name == "unfold" and row.quantity == "forward" for row in result.rows)
