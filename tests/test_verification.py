"""Each emitted coefficient's verification status (`tensor_engine.verification`): its weakest link, never stronger than
what its derivation read."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, derive_for, export_rules, lint, load_rules, parameterize, validate, verification
from tensor_engine.model_zoo import models as M
from tensor_engine.assumptions import Kind, Stated
from tensor_engine.parameterization import COEFFICIENTS, MultiplierFree
from tensor_engine.sde import Undetermined
from tensor_engine.verification import Level
from tests import known_misses
from tensor_engine.primitives.route import moe_block


@pytest.fixture(scope="module")
def mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


def test_every_coefficient_carries_every_claim_and_premise_of_its_derivation(mlp):
    """The union of premises reaches every coefficient a gauge does not fix; a fixed one (`Gauge.fixes`) reads nothing."""
    d, rules = mlp
    uncredited = {c for c in d.claims_read if not verification.credited(c)}
    found = (*d.stated, *(s for f in d.param_stated.values() for s in f), *(s for r in rules.values() for s in r.assumes))
    premises = {s.name for s in found if s.kind is Kind.PREMISE}
    assert uncredited and premises
    assert any(premises - {s.name for s in rule.assumes} for rule in rules.values())     # the union reaches beyond each
    for rule in rules.values():
        assert set(rule.verification) == {c for c in COEFFICIENTS if getattr(rule, c) is not None}
        for c, v in rule.verification.items():
            if c in MultiplierFree.fixes:
                assert v == verification.Verification(Level.CONVENTION)
            else:
                assert uncredited <= set(v.uncredited) and set(v.stated) == premises and v.level is Level.STATED


def test_only_premises_are_charged_and_the_rest_is_given_once(mlp):
    """A choice, declaration or structure name is on no coefficient; `given` and the derivation's line report it."""
    d, rules = mlp
    names = {s.name for s in verification.charged(d, rules)}
    given = verification.given(d, rules)
    assert {n for found in given.values() for n in found} == {n for n in names if Stated.kind_of(n) is not Kind.PREMISE}
    assert not {n for found in given.values() for n in found} & {n for r in rules.values()
                                                                  for v in r.verification.values() for n in v.stated}
    line = verification.stable_given(d, rules)
    assert line.startswith("stable given ") and all(n in line for found in given.values() for n in found)
    routed = derive_for(moe_block(), ADAM)     # a router sized by its own step: a convention, given once
    rules = parameterize(routed, ADAM)
    choices = verification.given(routed, rules).get(Kind.CHOICE, ())
    assert "router's own maximality" in choices
    assert choices and not set(choices) & {n for r in rules.values() for v in r.verification.values() for n in v.stated}


def test_every_name_has_a_kind_and_every_kind_a_name():
    """`KINDS` tags each `Stated` name the engine builds (a literal, a module constant or a stem) and nothing else."""
    import ast
    import pathlib
    from tensor_engine import assumptions
    emitted = set()
    for path in pathlib.Path(assumptions.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Stated" and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant):
                    emitted.add(arg.value)
                elif isinstance(arg, ast.JoinedStr):
                    first = arg.values[0]
                    emitted.add(first.value if isinstance(first, ast.Constant) else
                                first.value.id if isinstance(first.value, ast.Name) else None)
                elif isinstance(arg, ast.IfExp):
                    emitted |= {arg.body.value, arg.orelse.value}
                elif isinstance(arg, ast.Name):
                    emitted.add(arg.id)
    from tensor_engine import narrowing, solve
    constants = {name: getattr(module, name) for module in (assumptions, narrowing, solve) for name in dir(module)}
    emitted = {constants[n] if n in constants and isinstance(constants[n], str) else n for n in emitted}
    emitted |= {s.name for s in constants.values() if isinstance(s, Stated)}
    emitted -= {"item"}     # `rules_data` rebuilds an exported name
    stems = set(assumptions.STEMS)
    assert None not in emitted and stems <= emitted
    unknown = sorted(n for n in emitted if n.isupper() or n.isidentifier() and n not in assumptions.KINDS)
    assert not unknown, f"names not resolved to strings: {unknown}"
    assert emitted == set(assumptions.KINDS)
    assert Stated("a user rule's premise", "a statement").kind is Kind.PREMISE     # untagged: charged


def test_claims_read_while_rendering_are_charged(monkeypatch):
    """`parameterize`'s own reads (the optimizer calculus, eps sizing) reach every coefficient."""
    from tensor_engine import parameterization
    from tensor_engine.claims.core import claims_computed
    d, seen, statuses = derive_for(M.mlp(2), ADAM), [], verification.statuses
    monkeypatch.setattr(parameterization, "statuses", lambda d, rules, read, fixed: seen.append(set(read)) or
                        statuses(d, rules, read, fixed))
    with claims_computed() as read:
        rules = parameterize(d, ADAM)
    assert seen == [read] and read - set(d.claims_read)
    assert all(read - set(d.claims_read) <= set(v.uncredited) | {c for c in read if verification.credited(c)}
               for rule in rules.values() for v in rule.verification.values() if v.level is not Level.CONVENTION)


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


def test_a_miss_fails_every_determined_coefficient(mlp):
    """Every row reads the scales upstream and the LP couples them: a miss implicates every coefficient but a gauge's
    constant."""
    _, rules = mlp
    undetermined = {**rules, "W_h1": replace(rules["W_h1"], verification={
        **rules["W_h1"].verification, "lr": replace(rules["W_h1"].verification["lr"], level=Level.UNDETERMINED)})}
    out = verification.failed(undetermined, ["param W_out: off"])
    assert {(n, c): v.level for n, r in out.items() for c, v in r.verification.items() if v.level is not
            Level.CONFORMANCE_FAILED} == {("W_h1", "lr"): Level.UNDETERMINED,
                                          **{(n, "multiplier"): Level.CONVENTION for n in rules}}
    assert all(v.misses == (() if v.level is Level.CONVENTION else ("param W_out: off",))
               for r in out.values() for v in r.verification.values())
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
    assert {(c, v.level) for r in out.values() for c, v in r.verification.items()} == {
        (c, Level.CONVENTION if c == "multiplier" else Level.CONFORMANCE_FAILED) for r in rules.values()
        for c in r.verification}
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


def test_a_loaded_convention_stands_only_where_the_gauge_fixes_one(mlp):
    """The loader takes `convention` for a multiplier of the multiplier-free gauge, never for another coefficient or
    a factor, even with every link cleared."""
    d, rules = mlp
    data = export_rules(d, rules, optimizer=SGD, base_sizes={"width": 32})
    assert data["parameters"]["W_h1"]["entries"]["multiplier"]["level"] == "convention"
    load_rules(data)
    entry = data["parameters"]["W_h1"]["entries"]["init_std"]
    entry["level"], entry["verification"] = "convention", {k: [] for k in entry["verification"]}
    with pytest.raises(ValueError, match="expected level 'proved', got 'convention'"):
        load_rules(data)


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
    stated = {n: " ".join(c for c in rules[n].verification if c not in ("multiplier", "lr" if n == "W_h1" else ""))
              for n in rules}
    assert lines[1:] == [f"convention: {', '.join(f'{n} [multiplier]' for n in rules)}",
                         f"stated: {', '.join(f'{n} [{stated[n]}]' for n in rules)}", "undetermined: W_h1 [lr]"]
