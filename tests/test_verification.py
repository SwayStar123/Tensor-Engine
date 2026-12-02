"""Each emitted coefficient's verification status (`tensor_engine.verification`): its weakest link, never stronger than
what its derivation read."""
import copy
import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import (ADAM, SGD, derive, derive_for, export_rules, lint, load_rules, parameterize, validate,
                           verification)
from tensor_engine.assumptions import DECAY_STEP_STATIONARITY
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import COEFFICIENTS, MultiplierFree, UnitInit, _rendered
from tensor_engine.sde import TrainingScale, Undetermined
from tensor_engine.solve import eps_sized_for
from tensor_engine.verification import Level
from tests import known_misses

MATCHED = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))     # every stepped rule gets a schedule
# distinct per field, so no shared shift cancels in a difference (UnitInit's sigma - alpha cancels any sigma shift)
SIGMA, MU, GRAD = Mono.of(width=Fraction(1, 3)), Mono.of(width=Fraction(1, 5)), Mono.of(width=Fraction(-1, 7))


@pytest.fixture(scope="module")
def mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


@pytest.fixture(scope="module")
def adam_mlp():
    d = derive_for(M.mlp(2), ADAM)
    return d, parameterize(d, ADAM)


def _reads(d, optimizer=SGD, gauge=MultiplierFree(), training=None):
    return _rendered(d, optimizer, gauge, training, "update", None)[2]


def test_every_coefficient_shares_the_derivation_existing_on_every_link_of_the_solve(adam_mlp):
    """No LP narrowing: every coefficient's `exists` part is the derivation's every LP link."""
    d, rules = adam_mlp
    lp = verification.exists(d)
    assert set(lp.stated) == {s.name for s in verification.charged(d, {})} == {s.name for s in d.stated}
    assert {c for c in d.claims_read if not verification.credited(c)} <= set(lp.uncredited)
    assert lp.issues == tuple(map(str, d.unresolved)) and lp.stated and lp.uncredited
    for rule in rules.values():
        assert set(rule.verification) == {c for c in COEFFICIENTS if getattr(rule, c) is not None}
        assert all(v.exists == lp for v in rule.verification.values())


@pytest.mark.parametrize("graph", [lambda: M.mlp(2), M.transformer, lambda: M.topk_moe(True)],
                         ids=["mlp", "transformer", "topk_moe"])
def test_an_unsized_derivation_drops_no_assumption_from_any_coefficient(graph):
    """Rendering sizes eps for the optimizer (`eps_sized_for`), which can state more: the existence part is the sized
    derivation's, so every assumption of either derivation, and each rule's, reaches its coefficients."""
    d = derive(graph())
    rules = parameterize(d, ADAM)
    sized = eps_sized_for(d, ADAM)
    lp = {s.name for s in (*verification.charged(d, {}), *verification.charged(sized, {}))}
    assert lp - {s.name for s in verification.charged(d, {})}       # sizing states more: the case under test
    for rule in rules.values():
        assert all(lp <= set(v.stated) for v in rule.verification.values())
        assert {s.name for s in rule.assumes} <= {s for v in rule.verification.values() for s in v.stated}


def test_a_coefficient_reading_the_solve_carries_every_lp_link_and_its_rendering_only_its_own(adam_mlp):
    d, rules = adam_mlp
    lp, reads = verification.exists(d), _reads(d, ADAM)
    readers = [(rule.verification[c], reads[n][c]) for n, rule in rules.items() for c in rule.verification]
    assert any(r.solve for _, r in readers) and any(not r.solve for _, r in readers)
    for v, r in readers:
        for link in ("uncredited", "stated", "issues"):
            assert (set(getattr(lp, link)) <= set(getattr(v.value, link))) is r.solve or not getattr(lp, link)
        assert {s.name for s in r.stated} <= set(v.value.stated)
    w_h1 = rules["W_h1"].verification       # decay sets the radius, so the gradient scale: every step field rests on it
    assert all(DECAY_STEP_STATIONARITY.name in w_h1[c].value.stated for c in ("lr", "eps", "weight_decay"))
    assert DECAY_STEP_STATIONARITY.name not in {*w_h1["init_std"].value.stated, *w_h1["multiplier"].value.stated,
                                                *lp.stated}
    for rule in rules.values():     # nothing a rule rests on is dropped
        assert {s.name for s in rule.assumes} <= {s for v in rule.verification.values() for s in v.stated}


def test_a_level_is_never_stronger_than_either_part(adam_mlp):
    _, rules = adam_mlp
    order = list(Level).index
    found = [v for rule in rules.values() for v in rule.verification.values()]
    assert {v.value.level for v in found} - {v.exists.level for v in found}     # some value part is stronger
    assert all(order(v.level) <= min(order(v.value.level), order(v.exists.level)) for v in found)


def test_a_tampered_existence_or_value_part_is_refused_on_load(adam_mlp):
    """The existence part is exported once; emptied with every value part and each level raised to match, the
    assumptions the rules rest on name no part any more."""
    d, rules = adam_mlp
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})))
    assert load_rules(copy.deepcopy(data)).rules == rules
    empty = dict.fromkeys(("uncredited", "stated", "issues"), [])
    data["exists"] = empty
    for parameter in data["parameters"].values():
        for entry in parameter["entries"].values():
            if "value" in entry:
                entry.update(value=empty, level="proved")
    with pytest.raises(ValueError, match="no verification part names its assumptions"):
        load_rules(data)


def _shifted(d):
    """``d`` with every solve-decided scale a renderer reads moved off the solution."""
    def move(m, by):
        return None if m is None else m + by
    return replace(d, params={name: replace(
        r, sigma=move(r.sigma, SIGMA), mu=move(r.mu, MU), grad=move(r.grad, GRAD), grad_peak=move(r.grad_peak, GRAD),
        eps_gradient=move(r.eps_gradient, GRAD), proven_grad=move(r.proven_grad, GRAD),
        layer_grads=tuple(move(g, GRAD) for g in r.layer_grads)) for name, r in d.params.items()})


def _solve_probe(d, gauge, training=MATCHED, unread=()) -> tuple[set, set, set]:
    """(the coefficients declared not to read the solve, those of them a moved solve changes, the declared readers it
    changes), each as (rule, coefficient); ``unread``: coefficients planted as declared solve-free (`Reads.solve`)."""
    _, rules, reads = _rendered(d, ADAM, gauge, training, "update", None)
    moved = _rendered(_shifted(d), ADAM, gauge, training, "update", None)[1]
    free = {(n, c) for n, by in reads.items() for c, r in by.items()
            if (not r.solve or c in unread) and getattr(rules[n], c) is not None}
    changed = {(n, c) for n, rule in rules.items() for c in COEFFICIENTS if getattr(rule, c) != getattr(moved[n], c)}
    readers = {(n, c) for n, rule in rules.items() for c in COEFFICIENTS if getattr(rule, c) is not None} - free
    assert {c for _, c in changed & readers} == {c for _, c in readers}     # power: every reader kind moves somewhere
    return free, changed & free, changed - free


@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=lambda g: g.name)
@pytest.mark.parametrize("model", ["mlp", "transformer"])
def test_a_coefficient_declared_solve_free_renders_the_same_off_the_solution(model, gauge):
    """The gauge's (`Gauge.reads_solve`) and the 1 - beta clocks' declarations, executed: moving every solved scale
    leaves each declared solve-free coefficient as rendered and moves every declared reader kind (the probe's power)."""
    d = derive_for(getattr(M, model)() if model == "transformer" else M.mlp(2), ADAM)
    free, wrong, readers = _solve_probe(d, gauge)
    unread = {c for c in ("multiplier", "init_std") if c not in gauge.reads_solve}
    assert {c for _, c in free} == unread | {"one_minus_beta1", "one_minus_beta2"}
    assert not wrong and {c for _, c in readers} == {"lr", "eps", "weight_decay", *gauge.reads_solve}


def test_the_solve_probe_catches_a_wrong_solve_free_declaration():
    """Planted: a gauge declaring its reader solve-free, and a rule's lr declared so (`Reads.solve` False)."""
    class Unread(MultiplierFree):
        reads_solve = ()
    d = derive_for(M.mlp(2), ADAM)
    free, wrong, _ = _solve_probe(d, Unread())
    assert {c for _, c in wrong} == {"init_std"} and wrong <= free
    free, wrong, _ = _solve_probe(d, MultiplierFree(), unread=("lr",))
    assert {c for _, c in wrong} == {"lr"} and wrong <= free


def test_claims_read_while_rendering_are_charged(monkeypatch):
    """`parameterize`'s own reads (the optimizer calculus, eps sizing) reach every coefficient reading the solve or a
    rendering computation, and no other."""
    from tensor_engine import parameterization
    from tensor_engine.claims.core import claims_computed
    d, seen, statuses = derive_for(M.mlp(2), ADAM), [], verification.statuses
    monkeypatch.setattr(parameterization, "statuses", lambda d, rules, read, reads: seen.append((set(read), reads)) or
                        statuses(d, rules, read, reads))
    with claims_computed() as read:
        rules = parameterize(d, ADAM)
    ((found, reads),) = seen
    rendering = {c for c in read - set(d.claims_read) if not verification.credited(c)}
    assert found == read and rendering
    charged = {(rendering <= set(v.value.uncredited), reads[n][c].solve or reads[n][c].rendering)
               for n, rule in rules.items() for c, v in rule.verification.items()}
    assert charged == {(True, True), (False, False)}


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
                           param_stated={}, unresolved=list(issues))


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
    found = verification.statuses(d, {"W_h1": rule}, (), _reads(d))["W_h1"]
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
    assert lines[:2] == [verification.counts(undetermined), verification.parts(undetermined)]
    w_h1 = "W_h1 [" + " ".join(c for c in rules["W_h1"].verification if c != "lr") + "]"
    assert lines[2:] == [f"stated: {', '.join(w_h1 if n == 'W_h1' else n for n in rules)}", "undetermined: W_h1 [lr]"]


def test_the_summary_counts_each_value_part_once_and_the_shared_existence(adam_mlp):
    d, rules = adam_mlp
    value, shared = verification.parts(rules).removeprefix("value given success: ").split("; derivation exists: ")
    found = dict(reversed(part.split(" ", 1)) for part in value.split(", "))
    assert list(found) == ["proved", "derived", "stated"] and int(found["proved"]) and int(found["stated"])
    assert sum(map(int, found.values())) == sum(len(r.verification) for r in rules.values())
    lp = verification.exists(d)
    assert shared == f"stated ({len(lp.stated)} assumptions, {len(lp.uncredited)} uncredited claims, 0 issues)"
