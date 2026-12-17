"""Every rule the engine returns at a per-axis product where several axes grow together is reported with the parameters
it applies to: the other solved inits held and joint rules not derived are stated in `Derivation.stated`, and each such
parameter's rule (`Rule.assumes`, exported as ``rests_on``) rests on the same statement restricted to itself; crossed
fans' inits held (`solve._crossed_fans`), stable below their joint bound, are `NotMaximal` issues."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, Mono, derive_for, export_rules, parameterize, solve
from tensor_engine.assumptions import Assumptions, Checked, NotDerived, NotMaximal, Verdict
from tensor_engine.model_zoo.models import hourglass, readout_into_stack, two_stage_stack
from tensor_engine.primitives.route import moe_block


def crossed_fans(graph, axes) -> set[str]:
    """The parameters (nonzero init) whose fan_out grows along one of ``axes`` and fan_in along another."""
    def grows(dims) -> set[str]:
        return {a for dim in dims for a in dim.size.axes if a in axes}
    return {name for name, p in graph.params.items()
            if not p.zero_init and grows(p.out_dims) - grows(p.in_dims) and grows(p.in_dims) - grows(p.out_dims)}


def stated(d, name: str):
    found = [s for s in d.stated if s.name == name]
    assert len(found) == 1, [s.name for s in d.stated]
    return found[0]


def clt_writes(monkeypatch):
    """Read a stack's zero-init writes as a CLT sum over depth (as before `solve._built_writes`): readout_into_stack's
    merge init then floats on the depth diagonals. Read as shipped (at the stated depth coherence) its joint solve is
    certified and merge's init depth-free: no grid graph holds a crossed fan on init-independent rays."""
    monkeypatch.setattr(solve, "_built_writes", lambda *args: {})


def crossed(d) -> dict[str, NotMaximal]:
    return {issue.params[0]: issue for issue in d.issues if isinstance(issue, NotMaximal) and "crossed_fans" in issue}


def test_every_verdict_is_stated_for_its_parameters():
    """Each verdict is stated for its owners (every parameter and factor if None), grouped by kind; a held crossed fan's
    verdicts are its `NotMaximal` issue and a per-axis product kept, and it is not listed among the other held
    inits."""
    graph = hourglass()
    group = "every sigma over (inner, outer): held, its coupling is returned from a certified atlas only (probe)"
    verdicts = [Verdict(Checked.HELD, ("merge", "split"), group),
                Verdict(Checked.HELD, ("split",), "sigma[split]: a crossed fan's init, held on the rays along depth "
                                                  "(init_independent_of)"),
                Verdict(Checked.KEPT, ("W_b",), "mu[W_b]: inner, outer coupled but pieces not identified"),
                Verdict(Checked.KEPT, ("W_a",), "alpha[W_a]: coupled in axis groups that do not add up")]
    d = SimpleNamespace(joint_optimality_unchecked=verdicts, coupled={}, held_inits=("W_in", "split", "W_out"),
                        held_maximal=(), params={name: SimpleNamespace(sigma=Mono()) for name in graph.params},
                        evaluated_factors={}, factors={}, assumptions=Assumptions(), violations=())
    items, by_param, issues = solve._held_stated(graph, d)
    assert [s.name for s in items] == ["inits held on joint rays", "per-axis product kept"]
    held, kept = items
    assert [issue.params for issue in issues] == [("merge",), ("split",)]
    merge, split = issues
    assert group in merge and group in split and "init_independent_of" in split and "init_independent_of" not in merge
    assert held.at == ("W_in", "W_out")
    assert kept.at == ("W_a", "W_b", "merge", "split")
    assert kept.reasons[:2] == ("W_a: alpha[W_a]: coupled in axis groups that do not add up",
                                "W_b: mu[W_b]: inner, outer coupled but pieces not identified")
    assert f"merge: {group}" in kept.reasons and kept.reasons[3].startswith(f"split: {group}, sigma[split]: ")
    assert {name for name, s in by_param.items() if s[-1].name == "per-axis product kept"} == {
        "W_b", "W_a", "merge", "split"}
    own = {name: [item.statement for item in items] for name, items in by_param.items()}
    assert by_param["merge"] == (replace(kept, at=("merge",), reasons=(f"merge: {group}",)),)
    assert own["W_in"] == [held.statement.replace("W_in, W_out", "W_in")]
    whole = SimpleNamespace(joint_optimality_unchecked=[Verdict(Checked.KEPT, None, "every coupled rule: not sampled")],
                            coupled={}, held_inits=(), held_maximal=(), params=dict.fromkeys(graph.params),
                            evaluated_factors={}, factors={"gain": Mono()})
    items, by_param, issues = solve._held_stated(graph, whole)
    assert [s.name for s in items] == ["per-axis product kept"] and set(by_param) == {*graph.params, "gain"}
    assert not issues


@pytest.fixture(scope="module")
def held_stack():
    graph = two_stage_stack()
    return graph, derive_for(graph, ADAM)


def test_a_crossed_init_held_on_budget_reports_its_gap_and_exports_it(held_stack):
    """two_stage_stack's merge atlas exhausts its work: merge's init is held at its per-axis product, a `NotMaximal`
    issue naming that init, its joint bound and the gap between them, exported with the rules' diagnostics."""
    graph, d = held_stack
    (issue,) = crossed(d).values()
    assert issue.params == ("merge",) and "budget exhausted" in issue
    uses = [solve.use_norm(op) for op in graph.ops if op.param is not None and op.param.name == "merge"]
    bound = solve.mono_min((-n.fan_in / 2).min(n.fan_out / 2 - n.fan_in) for n in uses if n.kind == "spectral")
    sigma = d.params["merge"].sigma
    assert sigma.le(bound) and not bound.le(sigma)          # stable, and short of the joint bound on some ray
    assert f"held at {sigma}" in issue and f"by at most {bound - sigma}" in issue
    rules = parameterize(d, ADAM)
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"outer": 32, "inner": 32, "depth_a": 2, "depth_b": 2})
    assert str(issue) in str(exported)
    assert stated(d, "inits held on joint rays").at == ("a.down", "a.up", "b.up", "embed", "head")


def test_a_crossed_init_held_above_its_joint_bound_is_not_derived(held_stack):
    """The held init is the product of per-axis minima, below the joint bound by construction, so a held init above that
    bound is not reachable from a derivation (a held sigma would be): `_crossed_init_held` reports it `NotDerived`."""
    graph, d = held_stack
    uses = [solve.use_norm(op) for op in graph.ops if op.param is not None and op.param.name == "merge"]
    bound = solve.mono_min((-n.fan_in / 2).min(n.fan_out / 2 - n.fan_in) for n in uses if n.kind == "spectral")
    assert isinstance(solve._crossed_init_held(graph, {}, "merge", d.params["merge"].sigma, "why", []), NotMaximal)
    above = solve._crossed_init_held(graph, {}, "merge", bound + Mono.of(width=1, outer=1), "why", [])
    assert isinstance(above, NotDerived) and above.params == ("merge",) and "exceeds the largest stable init" in above


@pytest.mark.parametrize("moved, failing, refused", [
    ("merge", "violated: merge changes by O(1) per step", True),
    ("a.up", "violated: a.up changes by O(1) per step", False)], ids=["entered", "upstream"])
def test_a_crossed_init_held_is_refused_only_where_a_failed_requirement_reads_it(monkeypatch, moved, failing, refused):
    """No zoo derivation's returned rules fail a requirement at a held crossed init; here every evaluation of
    two_stage_stack reads ``moved``'s step times min(inner, outer), 1 on every axis and above it on the joint rays.
    merge's step fails rows merge's held init enters (its change's W dx term): `NotDerived`, recorded failed. a.up's
    fails only stage a's rows, upstream of merge's: still a `NotMaximal` gap, recorded bounded."""
    original = solve._evaluated

    def moved_step(graph, scales, *args, **kwargs):
        if moved in scales and scales[moved].mu is not None:
            mu = scales[moved].mu + Mono.of(outer=1).min(Mono.of(inner=1))
            scales = {**scales, moved: replace(scales[moved], mu=mu, grown=mu)}
        return original(graph, scales, *args, **kwargs)

    monkeypatch.setattr(solve, "_evaluated", moved_step)
    d = derive_for(two_stage_stack(), ADAM)
    assert any(issue.startswith(failing) for issue in d.issues)
    (issue,) = (i for i in d.issues if getattr(i, "params", None) == ("merge",))
    outcome = [o.outcome.value for o in d.decided if o.name == "crossed-fan inits held"]
    if refused:
        assert isinstance(issue, NotDerived) and outcome == ["failed"] and failing in issue
    else:
        assert isinstance(issue, NotMaximal) and outcome == ["bounded"]


@pytest.mark.parametrize("factor", [Mono.of(outer=-1), Mono.of(inner=-2, outer=-2)], ids=str)
def test_a_crossed_init_held_is_bounded_with_its_uses_multiplier(factor):
    """A multiplier on merge's use moves its held stored init by the inverse factor and leaves the effective init
    sigma + factor unchanged: the stored init is bounded by its uses' stable bound over that factor, so it is still a
    `NotMaximal` gap, not `NotDerived`."""
    graph = two_stage_stack()
    for op in graph.ops:
        if op.param is not None and op.param.name == "merge":
            op.attrs["factor"] = factor
    d = derive_for(graph, ADAM)
    (issue,) = (i for i in d.issues if i.params == ("merge",) and "held at" in i)
    uses = [solve.use_norm(op) for op in graph.ops if op.param is not None and op.param.name == "merge"]
    bound = solve.mono_min((-n.fan_in / 2).min(n.fan_out / 2 - n.fan_in) for n in uses if n.kind == "spectral")
    assert isinstance(issue, NotMaximal), issue
    assert (d.params["merge"].sigma + factor).le(bound) and f"keep stable, {bound - factor} " in issue


def test_a_crossed_init_whose_shares_oscillate_is_held_and_stated():
    """moe_block under SGD: with the router's init floated the built shares oscillate between envelopes; the router's
    init is held (master's rules), stated, and not listed among the other held inits."""
    d = derive_for(moe_block(), SGD)
    held = crossed(d)["W_router"]
    assert "every crossed fan's init: held" in held and "oscillating" in held
    assert "W_router" not in stated(d, "inits held on joint rays").at


def test_a_crossed_init_held_on_init_independent_rays_is_stated(monkeypatch):
    clt_writes(monkeypatch)
    d = derive_for(readout_into_stack(final_norm=True), SGD, init_independent_of=("depth",))
    assert "sigma[merge]: a crossed fan's init, held on the rays along depth" in crossed(d)["merge"]


def test_a_coupled_init_whose_evaluation_fails_is_held_and_stated(monkeypatch):
    """Evaluated at its returned rules a crossed fan's coupled init fails (here forced): it is held and stated."""
    original = solve._at_returned_rules

    def failing(graph, d, refuse=False):
        if refuse:
            raise solve._UnverifiedInits("fails its evaluation at the returned rules (forced)")
        return original(graph, d, refuse)

    monkeypatch.setattr(solve, "_at_returned_rules", failing)
    graph = hourglass()
    d = derive_for(graph, ADAM)
    held = crossed(d)
    assert "every crossed fan's init: held, as the coupled derivation fails" in held["merge"]
    verdict, = [v for v in d.joint_optimality_unchecked if v.reason.startswith("every crossed fan's init")]
    assert set(verdict.owners) == crossed_fans(graph, {a for p in graph.params.values()
                                                       for dim in (*p.out_dims, *p.in_dims) for a in dim.size.axes})
    assert "every crossed fan's init" in held["split"] and d.params["merge"].sigma == d.scales["merge"].sigma


def test_held_inits_name_only_the_inits_not_solved_jointly():
    """hourglass's crossed fans are solved on joint rays (coupled); its other inits are held, stated by name (its built
    shares are derived at them: tests/test_held_init_certificates.py)."""
    d = derive_for(hourglass(), ADAM)
    assert not crossed(d)
    assert d.held_inits == ("W_a", "W_b", "W_in", "W_out") and d.floated_inits == ("merge", "split")
    assert stated(d, "inits held on joint rays").at == ("W_a", "W_b", "W_in", "W_out")


def test_a_joint_rule_left_at_its_product_is_stated():
    """readout_into_stack under SGD: the steps coupled over (depth, inner, outer) have no identified pieces."""
    d = derive_for(readout_into_stack(), SGD)
    kept = stated(d, "per-axis product kept")
    assert kept.reasons[0].startswith("merge: mu[merge]: depth, inner, outer coupled but pieces not identified")
    own = [s for s in parameterize(d, SGD)["mid.down"].assumes if s.name == kept.name]
    assert len(own) == 1 and own[0].at == ("mid.down",) and own[0].reasons[0].startswith("mid.down: mu[mid.down]: ")


def test_a_crossed_init_held_is_recorded_bounded_and_a_refused_one_failed(held_stack, monkeypatch):
    """two_stage_stack's held merge init is recorded `crossed-fan inits held` BOUNDED (its `NotMaximal`). The refusal
    (`NotDerived`), unreachable from a derivation (above), is recorded FAILED and counted unchecked, by substituting the
    refusal `_crossed_init_held` returns for a held init above the joint bound."""
    from tools import assumption_reach as reach
    _, d = held_stack
    outcomes = {o.outcome.value for o in d.decided if o.name == "crossed-fan inits held"}
    assert outcomes == {"bounded"} and "merge" in crossed(d)
    real = solve._crossed_init_held

    def refused(graph, factors, name, sigma, why, failing):
        return real(graph, factors, name, sigma + Mono.of(width=1, outer=1, inner=1), why, failing)

    monkeypatch.setattr(solve, "_crossed_init_held", refused)
    failed = derive_for(two_stage_stack(), ADAM)
    assert [(o.outcome.value, o.reason) for o in failed.decided if o.name == "crossed-fan inits held"] == \
        [("failed", "merge: not derived")]
    assert any(isinstance(i, NotDerived) and i.params == ("merge",) for i in failed.issues)
    rules = [parameterize(d, ADAM)]
    plain = reach.assess(replace(d, decided=()), rules, "m", {})
    held = tuple(o for o in failed.decided if o.name == "crossed-fan inits held")     # not #339's own records
    data = reach.assess(replace(d, decided=held), rules, "m", {})
    assert reach.counts(data)["failed records"] == 1 and reach.unchecked(data) == reach.unchecked(plain) + 1
