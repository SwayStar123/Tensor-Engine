"""`limit_reference`: the caller's derivation against the Tensor Programs limit, its rows those of `tp.compare`, what is
out of its reach, and a planted fault it must catch."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from experiments.tp_engine_check import GRAPHS, TRANSFORMER_BASE
from tensor_engine import (ADAM, LION, MUON, SGD, Mono, derive, derive_for, derive_in_limit_regime, limit_reference,
                           parameterize)
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.primitives import PRIMITIVES, Primitive, conformance_cases
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import ParticleNoise, Row, _first_steps, compare, rank_regime_mismatches, verdicts
from tensor_engine.tp.reference import (UNSUPPORTED, UNSUPPORTED_OR_ERROR, data, has_limit_rule, kind_of,
                                        supported_kinds)

LR = {"sgd": 0.5, "adam": 0.02}
CHEAP = {"steps": 1, "robust": 0, "virtual": 32, "sample": 128}


def reference_rows(d, base, optimizer, base_depth=None, rules=None, **kwargs):
    """`compare` called directly on the reference's inputs."""
    tokens, targets, inputs = data(d.graph, base)
    rules = parameterize(d, optimizer) if rules is None else rules
    return compare(d.graph, d, rules, optimizer, base, tokens, targets, base_depth=base_depth, inputs=inputs,
                   base_lr=LR[optimizer.name], base_eps=BASE_EPS, **kwargs)


def assert_rows_are_compares(result, expected_rows):
    """The reference ran, saw the rows (not none) `compare` gives on the same inputs, and reads their kinds."""
    assert result.applicable, result.out_of_reach
    assert expected_rows
    assert [str(r) for r in result.rows] == [str(r) for r in expected_rows]
    assert result.agreement == {(r.quantity, r.name): {s.step: kind_of(s) for s in expected_rows
                                                      if (s.quantity, s.name) == (r.quantity, r.name)}
                                for r in expected_rows}
    assert [str(r) for r in result.real] == [str(r) for r in expected_rows if kind_of(r) == "real"]


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_are_compares_at_a_small_limit(optimizer):
    """Plumbing at one step and 32 virtual particles; no claim about the rows."""
    build, base, base_depth = GRAPHS["mlp"]
    d = derive_for(build(), optimizer)
    result = limit_reference(d, optimizer, base, base_depth=base_depth, lr=LR[optimizer.name], **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, base, optimizer, base_depth, **CHEAP))


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_are_compares(optimizer):
    build, base, base_depth = GRAPHS["mlp"]
    d = derive_for(build(), optimizer, init_independent_of=("depth",))
    result = limit_reference(d, optimizer, base, base_depth=base_depth, lr=LR[optimizer.name])
    assert_rows_are_compares(
        result, reference_rows(d, base, optimizer, base_depth, steps=3, robust=2, virtual=128, sample=512))
    assert result.real == []


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_transformer_rows_are_compares(optimizer):
    """One step on one layer (more steps cost minutes in the limit)."""
    d = derive_for(transformer(n_layers=1), optimizer)
    result = limit_reference(d, optimizer, TRANSFORMER_BASE, lr=LR[optimizer.name], **CHEAP)
    assert_rows_are_compares(result, reference_rows(d, TRANSFORMER_BASE, optimizer, **CHEAP))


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
        result = limit_reference(d, optimizer, base, base_depth=base_depth, lr=LR[optimizer.name], **CHEAP)
        assert_rows_are_compares(result, reference_rows(d, base, optimizer, base_depth, **CHEAP))
        (row,) = [r for r in result.rows if (r.quantity, r.name) == key]
        assert row.engine == d.forward["W_h1"].get("width") and result.agreement[key] == {0: "agree"}
        rows.append(row)
    assert rows[0].tp != rows[1].tp


def test_a_derivation_for_another_optimizer_is_refused():
    build, base, _ = GRAPHS["mlp"]
    with pytest.raises(ValueError, match="derived for sgd, not adam"):
        limit_reference(derive_for(build(), SGD), ADAM, base, lr=0.02)
    with pytest.raises(ValueError, match="derived for no optimizer"):
        limit_reference(derive(build()), ADAM, base, lr=0.02)


def test_a_full_rank_derivation_is_out_of_reach_and_the_limit_regime_one_runs():
    """Muon derived at rank "full" reads a counted rank growing with width the fixed-batch limit does not realise: every
    such parameter (`rank_regime_mismatches`) is out of reach, naming the helper; the limit-regime derivation runs."""
    build, base, base_depth = GRAPHS["mlp"]
    full = derive_for(build(), MUON)
    mismatched = rank_regime_mismatches(full)
    assert mismatched
    result = limit_reference(full, MUON, base, base_depth=base_depth, lr=0.02, **CHEAP)
    assert [(g.name, g.kind, g.triage) for g in result.out_of_reach] == [
        (name, "rank regime", UNSUPPORTED) for name in mismatched]
    assert all("derive_in_limit_regime" in g.reason for g in result.out_of_reach) and result.rows == []
    d, counted = derive_in_limit_regime(build(), MUON, base, base_depth)
    assert rank_regime_mismatches(d) == {}
    result = limit_reference(d, counted, base, base_depth=base_depth, lr=0.02, **CHEAP)
    assert result.applicable and result.rows


def test_optimizer_without_a_limit_rule_lists_every_parameter():
    graph = mlp(depth=1)
    result = limit_reference(derive_for(graph, LION), LION, GRAPHS["mlp"][1], lr=0.02)
    assert not result.applicable and result.rows == []
    assert [g.name for g in result.out_of_reach] == [n for n, p in graph.params.items() if p.trainable]
    assert all(g.reason and g.triage == UNSUPPORTED for g in result.out_of_reach)
    assert supported_kinds([SGD, ADAM, LION])["unsupported_optimizers"] == ["lion"]


def test_every_op_and_parameter_out_of_reach_is_listed(monkeypatch):
    """The score_bias case under Lion, with a planted second kind without a limit rule (softmax): every op of both
    kinds and every trained parameter is listed."""
    case = conformance_cases()["score_bias"]
    d = derive_for(case.graph(), LION)
    monkeypatch.setattr(type(PRIMITIVES["softmax"]), "limit", Primitive.limit)
    missing = [op for op in d.graph.ops if not has_limit_rule(op.kind)]
    assert {"score_bias", "softmax"} <= {op.kind for op in missing}
    result = limit_reference(d, LION, dict(case.kwargs)["base"], lr=0.02)
    assert [(g.name, g.kind) for g in result.out_of_reach[:len(missing)]] == [(op.output.name, op.kind) for op in missing]
    assert [g.name for g in result.out_of_reach[len(missing):]] == [n for n, p in d.graph.params.items() if p.trainable]
    assert all(g.triage == UNSUPPORTED for g in result.out_of_reach)


def _verdict_rows():
    """One row of every verdict family `tp.compare` assigns (in `verdicts` and `_first_steps`), made by them."""
    engine = {("update", name): Fraction(claim) if claim is not None else None
              for name, claim in (("larger", 0), ("none", None), ("agree", 0), ("smaller", 0), ("zero", 0))}
    tp = {"larger": 1, "none": 1, "agree": 0, "smaller": -1, "zero": None}
    raw = [("update", name, 1, None if e is None else Fraction(e), 1.0) for name, e in tp.items()]
    rows = verdicts(raw, engine)
    larger = {("update", "smaller", 1): -1, ("update", "none", 1): 2}
    noisy = ParticleNoise(seeds=2, family=1, flagged={("update", "larger", 1)}, larger=larger)
    rows += verdicts(raw, engine, noisy)
    rows += [Row("deviation", "x", 1, None, None, 0.0, "unavailable"), Row("limit", "n", 0, None, None, 0.0, "agree")]
    def ahead(predicted, first):
        return SimpleNamespace(at=lambda *_: predicted, first=lambda *_: first, stated=())
    smaller = [Row("update", "x", 1, Fraction(0), Fraction(-1), 1.0, "TP smaller") for _ in range(3)]
    rows += _first_steps(smaller[:1], ahead(Mono.of(width=Fraction(-1, 2)), 2))     # predicts another order here
    rows += _first_steps(smaller[1:2], ahead(Mono.of(width=-1), None))      # its order at no fixed step
    rows += _first_steps(smaller[2:], ahead(Mono.of(width=-1), 3))          # its order from step 3
    return rows


def _saturation_rows(monkeypatch):
    """The "LIMIT SATURATES" row, made by `compare` from a trace whose run it marks saturated."""
    import tensor_engine.tp.compare as module
    real = module.limit_rows

    def saturating(*args, **kwargs):
        model, trace, rows = real(*args, **kwargs)
        trace.saturated = 1
        trace.issues.append("planted growth")
        return model, trace, rows
    monkeypatch.setattr(module, "limit_rows", saturating)
    build, base, base_depth = GRAPHS["mlp"]
    return [r for r in reference_rows(derive_for(build(), SGD), base, SGD, base_depth, **CHEAP)
            if r.verdict.startswith("LIMIT SATURATES")]


def test_kind_of_maps_every_verdict_family_compare_produces(monkeypatch):
    saturation = _saturation_rows(monkeypatch)
    assert len(saturation) == 1
    kinds = {}
    for row in _verdict_rows() + saturation:
        kinds.setdefault(row.verdict.split(";")[0].split(": seeds")[0], set()).add(kind_of(row))
    assert kinds == {"agree": {"agree"}, "TP LARGER": {"real"}, "TP larger (engine: no change)": {"real"},
                     "TP smaller (exactly zero)": {"real"}, "LIMIT SATURATES: planted growth": {"real"},
                     "TP smaller": {"real", "onset"},
                     "unresolved": {"unresolved"}, "unavailable": {"unresolved"},
                     "noise (particle error dominates the term at this particle count): TP LARGER": {"noise"}}


def test_kind_of_refuses_an_unknown_verdict():
    with pytest.raises(ValueError, match="unknown"):
        kind_of(Row("update", "x", 1, None, None, 0.0, "TP somewhere else"))


@pytest.mark.parametrize("error, triage", [(NotImplementedError("declared gap"), UNSUPPORTED),
                                           (ValueError("bad"), UNSUPPORTED_OR_ERROR)])
def test_refusals_are_out_of_reach_with_their_triage(monkeypatch, error, triage):
    monkeypatch.setattr("tensor_engine.tp.reference.compare", lambda *_, **__: (_ for _ in ()).throw(error))
    build, base, base_depth = GRAPHS["mlp"]
    result = limit_reference(derive_for(build(), SGD), SGD, base, base_depth=base_depth, lr=0.5)
    (gap,) = result.out_of_reach
    assert not result.applicable and result.rows == []
    assert (gap.name, gap.kind, gap.reason, gap.triage) == ("run", type(error).__name__, str(error), triage)
    assert gap.where.startswith("test_tp_reference.py:")


def test_other_runtime_errors_propagate(monkeypatch):
    def fail(*_, **__):
        raise RuntimeError("other")
    monkeypatch.setattr("tensor_engine.tp.reference.compare", fail)
    build, base, base_depth = GRAPHS["mlp"]
    with pytest.raises(RuntimeError, match="other"):
        limit_reference(derive_for(build(), SGD), SGD, base, base_depth=base_depth, lr=0.5)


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
    assert limit_reference(d, SGD, base, base_depth=base_depth, lr=0.5, rules=rules, steps=1).real == []
    caught = limit_reference(d, SGD, base, base_depth=base_depth, lr=0.5, rules=planted, steps=1)
    layer_output = next(op.output.name for op in graph.ops if op.param is not None and op.param.name == "W_h1")
    assert any(r.verdict.startswith("TP LARGER") and r.name == layer_output for r in caught.real)
    assert caught.agreement[("forward", layer_output)] == {0: "real"}


def test_planted_fault_that_grows_logits_is_a_real_disagreement():
    build, base, base_depth = GRAPHS["mlp"]
    d, _, planted = _planted(build())
    caught = limit_reference(d, SGD, base, base_depth=base_depth, lr=0.5, rules=planted, steps=2)
    assert [r.verdict.split(":")[0] for r in caught.real] == ["LIMIT DIVERGES"]
