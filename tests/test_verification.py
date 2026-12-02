"""Each emitted coefficient's verification status (`tensor_engine.verification`): its weakest link, never stronger than
what its derivation read."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import (ADAM, SGD, derive_for, export_rules, lint, load_rules, parameterize, torch_ops, validate,
                           verification)
from tensor_engine.assumptions import Decision, NotDerived
from tensor_engine.claims import CLAIMS, LINEAR_INIT_FORWARD
from tensor_engine.claims.core import per_use_reads, reading_at
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import COEFFICIENTS
from tensor_engine.sde import Undetermined
from tensor_engine.verification import Level
from tests import known_misses
from tests.derivation_grid import GRAPHS
from tests.models_pretrained import pretrained
from tests.plants.validate import dropped_premise
from tests.test_measurable import build


@pytest.fixture(scope="module")
def mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


def test_every_coefficient_carries_every_claim_and_assumption_of_its_derivation(mlp):
    d, rules = mlp
    uncredited = {c for c in d.claims_read if not verification.credited(c, d)}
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
    monkeypatch.setattr(parameterization, "statuses", lambda d, rules, read, uses: seen.append(set(read)) or
                        statuses(d, rules, read, uses))
    with claims_computed() as read:
        rules = parameterize(d, ADAM)
    assert seen == [read] and read - set(d.claims_read)
    assert all(read - set(d.claims_read) <= set(v.uncredited) | {c for c in read if verification.credited(c, d)}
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


# ----- per-use credit (`Claim.per_use`, `verification.per_use_withheld`) ---------------------------------------------

def _pretrained_lookup():
    """The transformer with only its embedding table pretrained: a lookup whose table is no random draw."""
    graph = M.transformer()
    return pretrained(graph, set(graph.params) - {"embed"})


def _per_use(d) -> set[str]:
    return {c for c in d.claims_read if CLAIMS[c].per_use}


def _premises(claim: str) -> set[str]:
    return {s.name for s in CLAIMS[claim].per_use}


def _uncredited(rules) -> set[str]:
    return {c for rule in rules.values() for v in rule.verification.values() for c in v.uncredited}


@pytest.mark.parametrize("name", ["mlp2_relu", "transformer"])
def test_a_per_use_claim_is_credited_where_every_use_decides_its_premises(name):
    """Every read is a forward rule's at a use whose weight is a draw its input is independent of: the derivation
    records the premises decided, states neither and credits the claim in every coefficient."""
    d = derive_for(GRAPHS[name](), ADAM)
    read = _per_use(d)
    decided = {item.name for item in d.decided if item.outcome is Decision.DERIVED}
    assert read and d.per_use_credited == read
    assert all(_premises(c) <= decided and not _premises(c) & {s.name for s in d.stated} for c in read)
    assert not read & _uncredited(parameterize(d, ADAM))


@pytest.mark.parametrize("graph", [GRAPHS["deep_modern_tied_pos"], GRAPHS["pretrained_mlp"], _pretrained_lookup],
                         ids=["tied_head", "pretrained_mlp", "pretrained_lookup"])
def test_a_per_use_claim_stays_uncredited_and_stated_where_a_use_does_not_decide_it(graph):
    """A tied head reads its own embedding; a pretrained weight, a lookup's table included, is no random draw: its
    premises stay stated, so no coefficient credits the claim."""
    d = derive_for(graph(), ADAM)
    read = _per_use(d)
    assert read and not d.per_use_credited & read
    assert all(_premises(c) <= {s.name for s in d.stated} for c in read)
    rules = parameterize(d, ADAM)
    assert read <= _uncredited(rules) and {v.level for r in rules.values() for v in r.verification.values()} == {
        Level.STATED}


def test_a_forward_read_neither_decided_nor_stated_is_unresolved():
    """With the matrix uses stating no per-use premise (`dropped_premise`), the tied readout's read is an unresolved
    issue on its weight, which lint reports, never a silent credit."""
    dropped, clean = dropped_premise(True), dropped_premise(False)
    found = [i for i in dropped.issues if isinstance(i, NotDerived) and "neither decided" in i]
    assert [(i.params, i.split(":")[0]) for i in found] == [(("embed",), "linear_init_forward read at readout")]
    assert not [i for i in clean.issues if "neither decided" in i] and not dropped.per_use_credited
    assert ("undetermined", ("embed",)) in {(f.kind, f.params) for f in lint(dropped.source, ADAM, derivation=dropped)}


def test_a_per_use_read_outside_a_forward_rule_is_withheld():
    """The uses whose forward reads credit the claim withhold it read in any other rule's direction."""
    d = derive_for(M.mlp(2), ADAM)
    with per_use_reads() as uses:
        parameterize(d, ADAM)
    forward = {(name, use) for name, use in uses if isinstance(use, tuple) and use[1] == "forward"}
    assert forward and not verification.per_use_withheld(d, forward)[0]
    for direction in ("delta", "backward", "param_activation"):
        moved = {(name, (op, direction)) for name, (op, _) in forward}
        assert verification.per_use_withheld(d, moved)[0] == {name for name, _ in forward}


def test_a_per_use_claim_read_while_rendering_without_its_reads_is_withheld():
    """A rendering read of a per-use claim credits only with its per-use reads (`parameterize` passes them)."""
    d = derive_for(M.mlp(2), ADAM)
    with per_use_reads() as uses:
        parameterize(d, ADAM)
    name = LINEAR_INIT_FORWARD.name
    assert name in d.per_use_credited and {n for n, _ in uses} == {name}
    assert name in verification.verified(d, rendered={name}).uncredited
    assert name not in verification.verified(d, rendered={name}, uses=uses).uncredited
    assert name in verification.verified(d, rendered={name}, uses={(name, None)}).uncredited


def test_a_replayed_computation_logs_its_per_use_reads_under_the_use_it_is_replayed_in():
    """`rule_memo` replays a recorded read made outside any rule under the replay's use, and one made in a rule under
    that rule's."""
    from tensor_engine import rule_memo
    a, b = M.mlp(2).ops[:2]

    def compute():
        LINEAR_INIT_FORWARD.coef(0, "x")
        with reading_at(a, "forward"):
            LINEAR_INIT_FORWARD.coef(0, "x")
    with rule_memo.scope():
        rule_memo.once(("test",), (), compute)
        with per_use_reads() as uses, reading_at(b, "delta"):
            assert rule_memo.once(("test",), (), lambda: pytest.fail("not replayed")) is None
    assert uses == {(LINEAR_INIT_FORWARD.name, (b, "delta")), (LINEAR_INIT_FORWARD.name, (a, "forward"))}


def test_per_use_credit_control_a_weight_read_on_its_own_transpose():
    """Wf reads W on a detached W^T c (`tied_roundtrip`): through the shipped op, W's output on that input over its
    output on the input's coordinates shuffled (the identity's value, which no alignment with W changes) grows like the
    coherent n / code (at least 4 times over n = 16 -> 256), and untied it does not; the derivation withholds the
    claim's credit and states its premises at the tied use only."""
    def ratio(tied: bool, n: int) -> float:
        graph = M.tied_roundtrip(tied)
        model, inputs = build(graph, {d.name: n if d.name == "hidden" else d.extent or 8 for d in graph.dims.values()})
        with torch.no_grad():
            a = model(None, record=True, inputs=inputs)[1]["a_detached"][0]
        w = model.params["W__0"].detach()
        torch.manual_seed(0)
        shuffled = torch.stack([torch_ops.linear(a[..., torch.randperm(n)], w, 1, 1).pow(2).mean() for _ in range(64)])
        return (torch_ops.linear(a, w, 1, 1).pow(2).mean() / shuffled.mean()).item()
    tied, untied = [[ratio(t, n) for n in (16, 256)] for t in (True, False)]
    assert tied[1] >= 4 * tied[0] and untied[1] < 4 * untied[0], (tied, untied)
    for is_tied in (True, False):
        d = derive_for(M.tied_roundtrip(is_tied), ADAM)
        assert (LINEAR_INIT_FORWARD.name in d.per_use_credited) is not is_tied
        assert (_premises(LINEAR_INIT_FORWARD.name) <= {s.name for s in d.stated}) is is_tied
