"""Each emitted coefficient's verification status (`tensor_engine.verification`): its weakest link, never stronger than
what its derivation read."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, derive_for, export_rules, lint, load_rules, parameterize, validate, verification
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.sde import Undetermined
from tensor_engine.verification import Level
from tests import known_misses


@pytest.fixture(scope="module")
def mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


def test_every_coefficient_carries_every_claim_and_assumption_of_its_derivation(mlp):
    d, rules = mlp
    uncredited = {c for c in d.claims_read if not verification.credited(c)}
    assert uncredited and d.stated
    for rule in rules.values():
        assert set(rule.verification) == {c for c in COEFFICIENTS if getattr(rule, c) is not None}
        for v in rule.verification.values():
            assert uncredited <= set(v.uncredited) and {s.name for s in (*d.stated, *rule.assumes)} == set(v.stated)
            assert v.level is Level.STATED


def test_the_record_does_not_depend_on_what_ran_before(mlp):
    """A process-wide cache that swallowed a read would charge a later derivation with fewer claims."""
    derive_for(M.transformer(), ADAM)
    assert derive_for(M.mlp(2), SGD).claims_read == mlp[0].claims_read


def test_a_claim_without_a_credit_record_is_uncredited(mlp, monkeypatch):
    d, _ = mlp
    monkeypatch.setattr(verification, "BRIDGES", {})
    assert set(verification.verified(d).uncredited) >= d.claims_read


def _bare(graph, claims, stated=(), issues=()):
    return SimpleNamespace(source=graph, graph=graph, claims_read=frozenset(claims), stated=tuple(stated),
                           unresolved=list(issues))


def test_proved_needs_every_link_credited_and_nothing_stated_or_unresolved(mlp, monkeypatch):
    d, _ = mlp
    monkeypatch.setattr(verification, "BRIDGES", {"a": "rule", "b": "conditional"})
    graph = d.source
    assert verification.verified(_bare(graph, {"a"})).level is Level.PROVED
    derived = verification.verified(_bare(graph, {"a", "b"}))
    assert derived.level is Level.DERIVED and derived.uncredited == ("b",)
    assert verification.verified(_bare(graph, {"a"}, stated=d.stated[:1])).level is Level.STATED
    unresolved = verification.verified(_bare(graph, {"a"}, issues=("violated: h is O(1)",)))
    assert unresolved.level is Level.STATED and unresolved.issues == ("violated: h is O(1)",)


def test_an_op_kind_declaring_no_claim_is_an_uncredited_link(monkeypatch):
    graph = M.deep_transformer()
    monkeypatch.setattr(verification, "BRIDGES", {})
    found = verification.verified(_bare(graph, ()))
    assert "stream rules" in found.uncredited and found.level is Level.DERIVED


def test_an_undetermined_coefficient_is_undetermined_whatever_it_reads(mlp):
    d, rules = mlp
    rule = replace(rules["W_h1"], lr=Undetermined("a test"))
    found = verification.statuses(d, {"W_h1": rule}, ())["W_h1"]
    assert found["lr"].level is Level.UNDETERMINED and found["init_std"].level is Level.STATED


def test_a_miss_fails_its_parameter_and_a_tensor_miss_every_parameter(mlp):
    _, rules = mlp
    own = verification.failed(rules, {"W_h1": ("delta W_h1 off",)})
    assert {v.level for v in own["W_h1"].verification.values()} == {Level.CONFORMANCE_FAILED}
    assert own["W_out"] is rules["W_out"]
    shared = verification.failed(rules, {"h1": ("forward h1 off",)})
    assert all(v.level is Level.CONFORMANCE_FAILED and v.misses == ("forward h1 off",)
               for rule in shared.values() for v in rule.verification.values())


def test_executed_misses_are_grouped_by_checked_name():
    off, on = (validate.Check("delta", name, 0.0, measured, 0.01, 8) for name, measured in (("W_out", 1.0), ("h", 0.0)))
    assert set(validate.misses([off, on], 0.25)) == {"W_out"}


def test_lint_reports_the_coefficients_a_conformance_run_fails(mlp):
    d, _ = mlp
    found = lint(d.source, SGD, derivation=d, conformance={"W_out": ("delta W_out off",)})
    assert [(f.params, f.reason) for f in found if f.kind == "conformance"] == [(("W_out",), "delta W_out off")]


def test_a_listed_release_miss_fails_its_coefficients(mlp, monkeypatch):
    _, rules = mlp
    model = known_misses.RELEASE_MODELS[0]
    monkeypatch.setattr(known_misses, "MISSES", (known_misses.Miss("g", "k", "1.3x", "undiagnosed", "todo", model=model,
                                                                   params=("W_out",)),))
    out = verification.failed(rules, known_misses.failed_params(model))
    assert {v.level for v in out["W_out"].verification.values()} == {Level.CONFORMANCE_FAILED}
    assert all(out[name] is rule for name, rule in rules.items() if name != "W_out")


def test_the_status_survives_the_json_export(mlp):
    d, rules = mlp
    loaded = load_rules(export_rules(d, rules, optimizer=SGD, base_sizes={"width": 32}))
    assert {n: r.verification for n, r in loaded.rules.items()} == {n: r.verification for n, r in rules.items()}


def test_the_summary_counts_every_coefficient_once(mlp):
    _, rules = mlp
    found = dict(reversed(part.split(" ", 1)) for part in verification.counts(rules).split(", "))
    assert list(found) == [level.value for level in reversed(Level)]
    assert sum(map(int, found.values())) == sum(len(r.verification) for r in rules.values())
