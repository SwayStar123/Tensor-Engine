"""Each emitted coefficient's verification status (`tensor_engine.verification`): its weakest link, never stronger than
what its derivation read."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tensor_engine import (ADAM, SGD, UnitInit, certificate, core, derive_for, export_rules, lint, load_rules,
                           parameterize, validate, verification)
from tensor_engine.exponents import Mono, Var
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.sde import Undetermined
from tensor_engine.verification import Level
from tests import known_misses


needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")


@pytest.fixture(scope="module")
def mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


def test_every_coefficient_carries_every_claim_and_assumption_of_its_derivation(mlp):
    d, rules = mlp
    uncredited = {c for c in d.claims_read if not verification.credited(c)}
    stated = {s.name for s in (*d.stated, *(s for f in d.param_stated.values() for s in f),
                               *(s for r in rules.values() for s in r.assumes))}
    assert uncredited and stated
    assert any(stated - {s.name for s in rule.assumes} for rule in rules.values())     # the union reaches beyond each
    for rule in rules.values():
        assert set(rule.verification) == {c for c in COEFFICIENTS if getattr(rule, c) is not None}
        for v in rule.verification.values():
            assert uncredited <= set(v.uncredited) and set(v.stated) == stated and v.level is Level.STATED


def test_claims_read_while_rendering_are_charged(monkeypatch):
    """`parameterize`'s own reads (the optimizer calculus, eps sizing) reach every coefficient."""
    from tensor_engine import parameterization
    from tensor_engine.claims.core import claims_computed
    d, seen, statuses = derive_for(M.mlp(2), ADAM), [], verification.statuses
    monkeypatch.setattr(parameterization, "statuses", lambda d, rules, read: seen.append(set(read)) or
                        statuses(d, rules, read))
    with claims_computed() as read:
        rules = parameterize(d, ADAM)
    assert seen == [read] and read - set(d.claims_read)
    assert all(read - set(d.claims_read) <= set(v.uncredited) | {c for c in read if verification.credited(c)}
               for rule in rules.values() for v in rule.verification.values())


def test_a_replayed_rule_call_logs_its_computed_claims_in_another_block():
    """`rule_memo` replays a recorded call's coef / value reads (`Logs.computed`) into the block it is replayed in."""
    from tensor_engine import rule_memo
    from tensor_engine.claims import EQUICORRELATED_SUM
    from tensor_engine.claims.core import claims_computed
    with rule_memo.scope():
        rule_memo.once(("test",), (), lambda: EQUICORRELATED_SUM.coef(0, "effective"))
        with claims_computed() as replayed:
            rule_memo.once(("test",), (), lambda: None)
    assert EQUICORRELATED_SUM.name in replayed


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
                           unresolved=list(issues), decided=())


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


def test_a_miss_fails_every_determined_coefficient(mlp):
    """Every row reads the scales upstream and the LP couples them: a miss implicates every coefficient."""
    _, rules = mlp
    undetermined = {**rules, "W_h1": replace(rules["W_h1"], verification={
        **rules["W_h1"].verification, "lr": replace(rules["W_h1"].verification["lr"], level=Level.UNDETERMINED)})}
    out = verification.failed(undetermined, ["param W_out: off"])
    assert {(n, c): v.level for n, r in out.items() for c, v in r.verification.items() if v.level is not
            Level.CONFORMANCE_FAILED} == {("W_h1", "lr"): Level.UNDETERMINED}
    assert all(v.misses == ("param W_out: off",) for r in out.values() for v in r.verification.values())
    assert verification.failed(rules, []) == rules


def test_executed_misses_are_the_failing_checks_of_a_run():
    checks = [validate.Check(q, name, 0.0, measured, 0.01, 8)
              for q, name, measured in (("delta", "W_out", 1.0), ("param", "W_out", 1.0), ("delta", "h", 0.0))]
    found = validate.misses(checks, 0.25)
    assert len(found) == 2 and {line.split()[0] for line in found} == {"delta", "param"}


def test_lint_reports_the_coefficients_a_conformance_run_fails(mlp):
    d, rules = mlp
    found = lint(d.source, SGD, derivation=d, conformance=["param W_out: off"])
    assert [(set(f.params), f.reason) for f in found if f.kind == "conformance"] == [(set(rules), "param W_out: off")]


def test_a_listed_release_miss_fails_its_coefficients(mlp, monkeypatch):
    _, rules = mlp
    model = known_misses.RELEASE_MODELS[0]
    monkeypatch.setattr(known_misses, "MISSES", (known_misses.Miss("g", "k", "1.3x", "undiagnosed", "todo",
                                                                   model=model),))
    out = verification.failed(rules, known_misses.model_misses(model))
    assert {v.level for r in out.values() for v in r.verification.values()} == {Level.CONFORMANCE_FAILED}
    assert verification.failed(rules, known_misses.model_misses(known_misses.RELEASE_MODELS[1])) == rules


def test_the_status_survives_the_json_export_and_is_never_upgraded_there(mlp):
    d, rules = mlp
    failed = verification.failed(rules, ["delta h1: off"])
    loaded = load_rules(export_rules(d, failed, optimizer=SGD, base_sizes={"width": 32}))
    assert {n: r.verification for n, r in loaded.rules.items()} == {n: r.verification for n, r in failed.items()}
    attention = derive_for(M.attention_block(), ADAM)       # derives a score factor
    data = export_rules(attention, verification.failed(parameterize(attention, ADAM), ["delta scores: off"]),
                        optimizer=ADAM, base_sizes={"width": 16, "seq": 8, "heads": 2})
    assert data["factors"] and {f["level"] for f in data["factors"].values()} == {"conformance-failed"}
    upgraded = {**rules, "W_out": replace(rules["W_out"], verification={
        c: replace(v, level=Level.PROVED) for c, v in rules["W_out"].verification.items()})}
    with pytest.raises(ValueError, match="not the rendered one"):
        export_rules(d, upgraded, optimizer=SGD, base_sizes={"width": 32})


def test_the_summary_counts_every_coefficient_once(mlp):
    _, rules = mlp
    found = dict(reversed(part.split(" ", 1)) for part in verification.counts(rules).split(", "))
    assert list(found) == [level.value for level in reversed(Level)]
    assert sum(map(int, found.values())) == sum(len(r.verification) for r in rules.values())


def test_the_summary_names_the_parameters_at_each_level(mlp):
    _, rules = mlp
    undetermined = {**rules, "W_h1": replace(rules["W_h1"], verification={
        **rules["W_h1"].verification, "lr": replace(rules["W_h1"].verification["lr"], level=Level.UNDETERMINED)})}
    lines = verification.summary(undetermined).splitlines()
    assert lines[0] == verification.counts(undetermined)
    w_h1 = "W_h1 [" + " ".join(c for c in rules["W_h1"].verification if c != "lr") + "]"
    assert lines[1:] == [f"stated: {', '.join(w_h1 if n == 'W_h1' else n for n in rules)}", "undetermined: W_h1 [lr]"]


@pytest.fixture(scope="module")
def certified_mlp():
    d, emitted = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    return d, emitted, certificate.check(emitted)


@needs_core
def test_a_coefficient_drops_the_premises_its_exponents_certificates_do_not_read(certified_mlp):
    """The unit gauge's multiplier and init std are sigma alone: they keep a checkable certificate premise only where a
    certified proof of sigma reads it; lr reads the uncertified gradient and keeps its whole charge."""
    d, emitted, reports = certified_mlp
    premises = certificate.exponent_premises(d, emitted, reports)
    rules = parameterize(d, ADAM, UnitInit())
    after = verification.narrowed(rules, d, premises)
    scope = {s.name for s in (*d.stated, *(s for found in d.param_stated.values() for s in found))}
    checkable = {s.name for s in verification.charged(d, rules) if verification.checkable(s)}
    for name, rule in rules.items():
        sigma = premises.get(Var("sigma", name))
        for c, v in rule.verification.items():
            narrowed = after[name].verification[c]
            if c in ("multiplier", "init_std") and sigma is not None:
                dropped = set(v.stated) - set(narrowed.stated)
                assert dropped and dropped <= scope & checkable and not dropped & sigma, (name, c)
                assert set(v.stated) & sigma <= set(narrowed.stated)
                assert set(narrowed.stated) <= set(v.stated) and narrowed.issues == v.issues
            else:
                assert narrowed == v, (name, c)


@needs_core
def test_an_exponent_uncertified_or_not_the_derivations_narrows_nothing(certified_mlp):
    """Planted: a sigma whose certified value is not the derivation's, and a premise map naming no proof."""
    d, emitted, reports = certified_mlp
    rules = parameterize(d, ADAM, UnitInit())
    planted = replace(d, params={**d.params, "W_h1": replace(d.params["W_h1"], sigma=Mono.of(width=-3))})
    assert certificate.exponent_premises(planted, emitted, reports)[Var("sigma", "W_h1")] is None
    assert certificate.exponent_premises(d, emitted, reports)[Var("sigma", "W_h1")] is not None
    unproved = {v: None for v in certificate.exponent_premises(d, emitted, reports)}
    assert all(r.verification == rules[n].verification for n, r in verification.narrowed(rules, d, unproved).items())


@needs_core
def test_a_premise_the_checker_cannot_name_stays_charged(certified_mlp):
    """Only the rests table's premises can appear in a read: a stated premise outside it is kept though no read names
    it."""
    d, emitted, reports = certified_mlp
    after = verification.narrowed(parameterize(d, ADAM), d, certificate.exponent_premises(d, emitted, reports))
    outside = {s.name for s in d.stated if not verification.checkable(s)}
    assert outside and all(outside <= set(v.stated) for r in after.values() for v in r.verification.values())
