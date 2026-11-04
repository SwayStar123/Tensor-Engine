"""The fuzzer's Tensor Programs check: applicability, agreement with `tp.compare`, and a planted fault it must catch."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from experiments.fuzz.tp_check import UNSUPPORTED, UNSUPPORTED_OR_ERROR, kind_of, limit_rows, supported_kinds
from experiments.tp_engine_check import GRAPHS, TRANSFORMER_BASE, data as driver_data
from tensor_engine import ADAM, LION, SGD, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.primitives import conformance_cases
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.compare import ParticleNoise, Row, _first_steps, compare, verdicts


def reference_rows(graph, base, optimizer, base_depth=None, **kwargs):
    """`compare` called as `tp_engine_check` does, on the driver's own data."""
    d = derive_for(graph, optimizer, init_independent_of=("depth",))
    tokens, targets = driver_data(graph, base)
    return compare(graph, d, parameterize(d, optimizer), optimizer, base, tokens, targets, base_depth=base_depth,
                   base_lr=0.5 if optimizer is SGD else 0.02, base_eps=BASE_EPS, **kwargs)


def keys(rows):
    return {(r.quantity, r.name, r.step) for r in rows}


def assert_agrees_with_compare(result, expected_rows):
    """The adapter ran, saw the reference's rows (not none), and calls the same ones real."""
    assert result.applicable, result.reason
    assert expected_rows
    assert keys(result.rows) == keys(expected_rows)
    assert keys(d for d in result.disagreements if d.kind == "real") == keys(
        r for r in expected_rows if kind_of(r) == "real")


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_and_real_set_match_compare_at_a_small_limit(optimizer):
    """Plumbing at one step and 32 virtual particles: the adapter and `compare` agree; no claim about the rows."""
    build, base, base_depth = GRAPHS["mlp"]
    kwargs = {"steps": 1, "robust": 0, "virtual": 32, "sample": 128}
    result = limit_rows(build(), optimizer, base, base_depth=base_depth, **kwargs)
    assert_agrees_with_compare(result, reference_rows(build(), base, optimizer, base_depth, **kwargs))


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_mlp_rows_and_real_set_match_compare(optimizer):
    build, base, base_depth = GRAPHS["mlp"]
    result = limit_rows(build(), optimizer, base, base_depth=base_depth)
    assert_agrees_with_compare(
        result, reference_rows(build(), base, optimizer, base_depth, steps=3, robust=2, virtual=128, sample=512))
    assert result.real == []


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=lambda o: o.name)
def test_transformer_rows_and_real_set_match_compare(optimizer):
    """One step on one layer (more steps cost minutes in the limit)."""
    kwargs = {"steps": 1, "robust": 0, "virtual": 32, "sample": 128}
    result = limit_rows(transformer(n_layers=1), optimizer, TRANSFORMER_BASE, **kwargs)
    assert_agrees_with_compare(result, reference_rows(transformer(n_layers=1), TRANSFORMER_BASE, optimizer, **kwargs))


def test_optimizer_without_a_limit_rule_is_unsupported():
    by_optimizer = limit_rows(mlp(depth=1), LION, GRAPHS["mlp"][1])
    assert not by_optimizer.applicable and by_optimizer.reason and by_optimizer.triage == UNSUPPORTED
    assert by_optimizer.error_type == "NotImplementedError"
    assert "lion" in supported_kinds()["unsupported_optimizers"]


def test_graph_with_a_kind_without_a_limit_rule_is_unsupported():
    missing = supported_kinds()["missing_kinds"]
    cases = conformance_cases()
    kind = next(k for k in missing if k in cases)
    case = cases[kind]
    result = limit_rows(case.graph(), ADAM, dict(case.kwargs)["base"])
    assert not result.applicable and result.triage == UNSUPPORTED
    assert any(f"{k!r}" in result.reason for k in missing)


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
    return [r for r in reference_rows(build(), base, SGD, base_depth, steps=1, robust=0, virtual=32, sample=128)
            if r.verdict.startswith("LIMIT SATURATES")]


def test_kind_of_maps_every_verdict_family_compare_produces(monkeypatch):
    saturation = _saturation_rows(monkeypatch)
    assert len(saturation) == 1
    kinds = {}
    for row in _verdict_rows() + saturation:
        kinds.setdefault(row.verdict.split(";")[0].split(": seeds")[0], set()).add(kind_of(row))
    assert kinds == {"agree": {None}, "TP LARGER": {"real"}, "TP larger (engine: no change)": {"real"},
                     "TP smaller (exactly zero)": {"real"}, "LIMIT SATURATES: planted growth": {"real"},
                     "TP smaller": {"real", "onset"},
                     "unresolved": {"unresolved"}, "unavailable": {"unresolved"},
                     "noise (particle error dominates the term at this particle count): TP LARGER": {"noise"}}


def test_kind_of_refuses_an_unknown_verdict():
    with pytest.raises(ValueError, match="unknown"):
        kind_of(Row("update", "x", 1, None, None, 0.0, "TP somewhere else"))


@pytest.mark.parametrize("error, triage", [(NotImplementedError("declared gap"), UNSUPPORTED),
                                           (ValueError("bad"), UNSUPPORTED_OR_ERROR)])
def test_refusals_are_not_applicable_with_their_triage(monkeypatch, error, triage):
    monkeypatch.setattr("experiments.fuzz.tp_check.compare", lambda *_, **__: (_ for _ in ()).throw(error))
    build, base, base_depth = GRAPHS["mlp"]
    result = limit_rows(build(), SGD, base, base_depth=base_depth)
    assert not result.applicable and result.triage == triage
    assert result.error_type == type(error).__name__ and result.reason == str(error) and result.disagreements == []


def test_other_runtime_errors_propagate(monkeypatch):
    def fail(*_, **__):
        raise RuntimeError("other")
    monkeypatch.setattr("experiments.fuzz.tp_check.compare", fail)
    build, base, base_depth = GRAPHS["mlp"]
    with pytest.raises(RuntimeError, match="other"):
        limit_rows(build(), SGD, base, base_depth=base_depth)


def test_planted_init_fault_is_a_tp_larger_row():
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    planted = dict(rules)
    planted["W_h1"] = replace(rules["W_h1"], init_std=rules["W_h1"].init_std + Mono.of(width=Fraction(1, 2)))
    assert limit_rows(graph, SGD, base, base_depth=base_depth, rules=rules, steps=1).real == []
    caught = limit_rows(graph, SGD, base, base_depth=base_depth, rules=planted, steps=1)
    layer_output = next(op.output.name for op in graph.ops if op.param is not None and op.param.name == "W_h1")
    assert any(d.verdict.startswith("TP LARGER") and d.name == layer_output for d in caught.real)


def test_planted_fault_that_grows_logits_is_a_real_disagreement():
    build, base, base_depth = GRAPHS["mlp"]
    graph = build()
    d = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(d, SGD)
    planted = {**rules, "W_h1": replace(rules["W_h1"], init_std=rules["W_h1"].init_std + Mono.of(width=Fraction(1, 2)))}
    caught = limit_rows(graph, SGD, base, base_depth=base_depth, rules=planted, steps=2)
    assert [d.verdict.split(":")[0] for d in caught.real] == ["LIMIT DIVERGES"]
