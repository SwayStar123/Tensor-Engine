"""The far side of a floored divisor's crossover (`tensor_engine.far_side`): the branch its moment moves into, derived
with that branch declared, checked for self-consistency, and read field by field into `Rule.past_crossover`."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, derive_for, far_side, parameterize
from tensor_engine.assumptions import FAR_SIDE_CONTINUATION, own_floor_rows
from tensor_engine.crossover import FLOORED_DIVISOR
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.parameterization import (COMPARED, STEP_FIELDS, PastCrossover, _changed, _continued, _continues,
                                            factor_branches, format_table, require_branch)
from tensor_engine.primitives.base import EPS_DOMINATED, EPS_FREE
from tensor_engine.primitives.norm import Norm
from tensor_engine.primitives.route import SelectionTail
from tensor_engine.solve import floor_reading
from tensor_engine.validate import SMALL_SIZES, engine_slope, off
from tests.derivation_grid import GRAPHS
from tests.test_norm_eps_dominance import (P402_EPS, SEEDS, _conformance, _evidence, _gelu_feed, _scaled_mlp,
                                          far_values)

B = Mono.of(width=-1)       # control B's multiplier: moment order -2 along width


def test_past_bs_crossover_every_coefficient_is_the_floor_bound_builds():
    """B (base moment 1e-2, eps-free, ends at 100x): its far side is the eps-dominated branch, consistent, and every
    coefficient past it is the one the same graph derives floor-bound at its base (multiplier 1e-4). W_in and W_out keep
    theirs (nothing gated, applied past 100x); the gain's differing fields carry the far side's, refused there."""
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)
    rules = parameterize(d, ADAM)
    floor = parameterize(derive_for(_scaled_mlp(B, 1e-4), ADAM), ADAM)
    chain = far_side.chain(d, "width", "past")
    (regime,) = chain.regimes
    assert chain.why is None and regime.flipped == (("norm", EPS_DOMINATED),) and regime.at == pytest.approx(100)
    assert far_side.inconsistency(regime.derivation, ["norm"], ["norm"], "width", "past") is None
    assert all(far_values(rule) == {name: getattr(floor[rule.param], name) for name in COMPARED}
               for rule in rules.values())
    assert not rules["W_in"].past_crossover and not rules["W_out"].past_crossover
    (gain,) = rules["norm"].past_crossover
    differ = {name for name in COMPARED if getattr(rules["norm"], name) != getattr(floor["norm"], name)}
    assert differ and not gain.fields and {name for name, _ in gain.beyond} == differ
    assert FAR_SIDE_CONTINUATION in rules["norm"].assumes
    for name in ("W_in", "W_out"):
        require_branch(rules[name], {"width": 128}, STEP_FIELDS + ("init_std", "multiplier"))
    require_branch(rules["norm"], {"width": 64}, STEP_FIELDS)
    with pytest.raises(DerivationError, match=f"lr = {floor['norm'].lr}, .* past crossover at width ~100x"):
        require_branch(rules["norm"], {"width": 128}, STEP_FIELDS)
    assert "^ norm: " in format_table(rules) and "^ W_in" not in format_table(rules)


def test_below_bs_floor_bound_onset_every_coefficient_is_the_eps_free_builds():
    """B floor-bound at its base (multiplier 1e-4) leaves its branch below 0.1x: the far side down the axis is the
    eps-free branch, and its coefficients are the ones the graph derives eps-free at its base (multiplier 1e-1)."""
    d = derive_for(_scaled_mlp(B, 1e-4), ADAM)
    rules = parameterize(d, ADAM)
    free = parameterize(derive_for(_scaled_mlp(B, 1e-1), ADAM), ADAM)
    (regime,) = far_side.chain(d, "width", "below").regimes
    assert regime.flipped == (("norm", EPS_FREE),) and regime.at == pytest.approx(0.1)
    assert all(far_values(rule) == {name: getattr(free[rule.param], name) for name in COMPARED}
               for rule in rules.values())
    assert [p.side for rule in rules.values() for p in rule.past_crossover] == ["below"]


@pytest.mark.slow       # ~3 min: at 3 seeds the step rows are underpowered (k se above the band), 12 decide them
def test_past_bs_crossover_the_eps_dominated_exponents_hold_on_the_shipped_path():
    """The far side's graph (the engine's copy with the branch declared) measured along width entirely past 100x: every
    row is derived (none undetermined by a floored divisor: its executed rows stay on the declared branch) and passes
    its calibrated band, while the near side's gain-gradient exponent is off there (the base graph's own rows past
    100x: `test_norm_eps_dominance`)."""
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)
    (regime,) = far_side.chain(d, "width", "past").regimes
    past_widths = (256, 512, 1024)
    checks = _conformance(regime.derivation.graph, past_widths, 4 * SEEDS)
    undetermined = {key: c.undetermined for key, c in checks.items() if c.undetermined is not None}
    assert not [key for key, why in undetermined.items() if FLOORED_DIVISOR in why], undetermined
    assert {("grad", "W_in"), ("forward", "norm"), ("param", "norm")} <= checks.keys()
    failures = off([c for c in checks.values() if c.undetermined is None], SMALL_SIZES)
    assert not failures, failures
    near = engine_slope(d.params["norm"].grad, "width", past_widths)      # the near side's gain gradient
    assert abs(checks["param", "norm"].measured - near) > 3 * SMALL_SIZES


def test_a_branch_whose_moment_turns_back_or_whose_trained_moment_leaves_it_is_not_derived():
    """Two inconsistent far sides: an eps-dominated branch declared on a growing moment (an L2 norm over the width: its
    branch ends at once), and
    `readout_into_stack`'s, whose input changes at order 0 against its init's outer^-1/2: the trained moment leaves the
    eps-dominated branch, so every field resting on it stays undetermined with that reason."""
    grows = derive_for(_scaled_mlp(Mono(), 1e-1, kind="l2", branch=EPS_DOMINATED), ADAM)
    assert "turns back to its epsilon" in far_side.inconsistency(grows, ["norm"], ["norm"], "width", "past")
    d = derive_for(GRAPHS["readout_stack"](), ADAM)
    chain = far_side.chain(d, "outer", "past")
    assert not chain.regimes and chain.pending == ("mid.norm",) and "the trained moment leaves" in chain.why
    found = [p for rule in parameterize(d, ADAM).values() for p in rule.past_crossover]
    assert found and all(p.fields and not p.beyond and p.why == chain.why for p in found)


def _chain_graph() -> Graph:
    """x -> W_in -> width^-1 (1e-2 at the base) -> gainless RMS norm n1 -> width^-1/2 (1e-1) -> RMS norm n2 -> W_out:
    n1's eps-free branch ends first; past it n1 is linear, so n2's moment falls faster."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), B, "s1", base_factor=1e-2)
    h = g.scale(g.norm(h, "n1", eps=P402_EPS, gain=False), Mono.of(width=Fraction(-1, 2)), "s2", base_factor=1e-1)
    g.loss(g.linear(g.norm(h, "n2", eps=P402_EPS), d_out, "W_out"), CROSS_ENTROPY)
    return g


def _moment(d, name: str):
    """(order along width, eps over its base value) of ``name``'s divisor in ``d``."""
    op = next(op for op in d.graph.ops if op.output.name == name)
    found = floor_reading(op, d.graph, {t: d.forward[t.name] for t in d.graph.tensors.values()})
    return found.moment.get("width"), found.eps


def test_two_divisors_crossing_along_one_axis_form_a_chain_placed_by_continuity():
    """n1 ends first; in its far regime n2's moment, continued from its value at n1's end, falls at its new order and
    meets eps at r1 (eps / m(r1))^(1 / order), not where its base order would place it; past both, every coefficient is
    the last regime's."""
    d = derive_for(_chain_graph(), ADAM)
    first, second = far_side.chain(d, "width", "past").regimes
    assert (first.flipped, second.flipped) == ((("n1", EPS_DOMINATED),), (("n2", EPS_DOMINATED),))
    order, q = _moment(d, "n1")
    assert first.at == pytest.approx(q ** (1 / float(order)))
    base_order, q = _moment(d, "n2")
    new_order, _ = _moment(first.derivation, "n2")
    assert new_order != base_order and second.orders["n2"] == (("width", new_order),)
    at_start = q * first.at ** -float(base_order)        # eps over n2's moment at n1's end
    assert second.at == pytest.approx(first.at * at_start ** (1 / float(new_order)), rel=1e-12)
    assert second.at != pytest.approx(q ** (1 / float(base_order)))
    rules = parameterize(d, ADAM)
    last = parameterize(second.derivation, ADAM)
    assert all(far_values(rule) == {name: getattr(last[rule.param], name) for name in COMPARED}
               for rule in rules.values())
    assert {p.tensor for rule in rules.values() for p in rule.past_crossover} == {"n2"}


def test_several_divisors_crossing_at_underived_locations_have_no_derived_order():
    """`readout_into_stack` with its final norm: both norms' locations along outer are not derived, so which crosses
    first is not: nothing is derived past them (no regime enumerated), and every field resting on either says so."""
    d = derive_for(GRAPHS["readout_stack_final_norm"](), ADAM)
    chain = far_side.chain(d, "outer", "past")
    assert not chain.regimes and chain.pending == ("final", "mid.norm") and "order of their crossings" in chain.why
    found = [p for rule in parameterize(d, ADAM).values() for p in rule.past_crossover]
    assert {p.tensor for p in found} == {"final", "mid.norm"} and all(p.why == chain.why for p in found)


def test_one_divisor_at_an_underived_location_still_has_its_far_side():
    """A GELU feed leaves the norm's location unknown; it alone crosses, so its far side is derived and every field it
    changes is gated at an underived ratio (any build off the base's)."""
    d = derive_for(_gelu_feed(1.0), ADAM)
    (regime,) = far_side.chain(d, "width", "past").regimes
    assert regime.at is None and regime.flipped == (("norm", EPS_DOMINATED),)
    rules = parameterize(d, ADAM)
    far = parameterize(regime.derivation, ADAM)
    assert all(far_values(rule) == {name: getattr(far[rule.param], name) for name in COMPARED}
               for rule in rules.values())
    found = [p for rule in rules.values() for p in rule.past_crossover]
    assert found and all(p.at is None and not p.fields for p in found)


def test_a_derived_factors_far_side_is_its_far_derivations():
    """A free factor after a gainless norm (eps 0.1, ends at ~3.16x): past it the norm is linear and the factor grows to
    hold its output; its branch entry carries the far derivation's factor, compared exactly."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), B, "scaled")
    g.loss(g.linear(g.scale(g.norm(h, "norm", eps=1e-1, gain=False), None, "free"), d_out, "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    (regime,) = far_side.chain(d, "width", "past").regimes
    far = regime.derivation.factors["free"]
    assert far != d.factors["free"]
    assert [(p.fields, p.beyond) for p in factor_branches(d)["free"]] == [((), (("factor", far),))]


def _stopping_graph() -> Graph:
    """x -> W_in -> width^-1 (1e-2) -> gainless RMS norm n1 -> GELU, feeding RMS norms n2 and n3 (each to its own
    loss): their moments are flat at the base and fall only past n1's end (~10x), where neither is located."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), B, "s1", base_factor=1e-2)
    a = g.act(g.norm(h, "n1", eps=P402_EPS, gain=False), "gelu", name="act")
    for i in ("2", "3"):
        g.loss(g.linear(g.norm(a, "n" + i, eps=P402_EPS), d_out, "W_out" + i), CROSS_ENTROPY)
    return g


def test_fields_a_derived_regime_keeps_are_refused_where_the_chain_stops_after_it():
    """n1's far regime is derived and keeps W_in's coefficients (no base entry gates them), but in it n2 and n3 cross
    at no derived location, so the chain stops: every field resting on them there is undetermined from that regime's
    start, applied before it and refused past it."""
    d = derive_for(_stopping_graph(), ADAM)
    chain = far_side.chain(d, "width", "past")
    (regime,) = chain.regimes
    assert chain.pending == ("n2", "n3") and chain.at == regime.at == pytest.approx(10)
    assert "from the last derived regime's start, 10x" in chain.why
    rules = parameterize(d, ADAM)
    assert far_values(rules["W_in"]) == {name: getattr(rules["W_in"], name) for name in COMPARED}
    stopped = rules["W_in"].past_crossover
    assert {p.tensor for p in stopped} == {"n2", "n3"}
    assert all(p.why == chain.why and p.at == pytest.approx(10) and not p.beyond and set(p.fields) >= set(STEP_FIELDS)
               for p in stopped)
    require_branch(rules["W_in"], {"width": 8}, STEP_FIELDS)
    with pytest.raises(DerivationError, match="eps-dominated branch of n2 .*order of their crossings"):
        require_branch(rules["W_in"], {"width": 16}, STEP_FIELDS)


def test_a_coefficient_one_side_does_not_derive_is_undetermined_without_raising():
    """`_changed` with the key absent before or after a regime: every field the other side has is undetermined, named
    as such, never compared."""
    (regime,) = far_side.chain(derive_for(_scaled_mlp(B, 1e-1), ADAM), "width", "past").regimes
    values = {"lr": Mono(), "eps": B}
    for before, after, side in ((values, None, "far side"), (None, values, "regime before it")):
        (p,) = _changed(regime, "width", "past", before, after)
        assert p.fields == ("lr", "eps") and not p.beyond and p.why == f"the {side} derives no such coefficient"
    assert _changed(regime, "width", "past", None, None) == []


def _declared_chain(branches: dict[str, str]):
    g = _chain_graph()
    for op in g.ops:
        if op.output.name in branches:
            op.attrs["branch"] = branches[op.output.name]
    return derive_for(g, ADAM)


def test_every_declared_divisor_is_checked_not_only_the_just_flipped(monkeypatch):
    """n1 declared eps-free on its falling moment (its branch ends at once) under a consistent n2: checking n2 alone
    passes, checking both names n1; along the chain, the second regime's check receives both declared names."""
    d = _declared_chain({"n1": EPS_FREE, "n2": EPS_DOMINATED})
    assert far_side.inconsistency(d, ["n2"], ["n2"], "width", "past") is None
    assert far_side.inconsistency(d, ["n1", "n2"], ["n2"], "width", "past").startswith("n1: on its eps-free branch")
    seen = []

    def recorded(far, names, flipped, axis, side):
        seen.append((names, flipped))
        return None

    monkeypatch.setattr(far_side, "inconsistency", recorded)
    far_side.chain(derive_for(_chain_graph(), ADAM), "width", "past")
    assert seen == [(["n1"], ["n1"]), (["n1", "n2"], ["n2"])]


def _base_entry() -> PastCrossover:
    return PastCrossover(("lr",), "norm", "width", "past", 100.0, EPS_FREE, (("width", Fraction(-2)),))


def test_a_far_regimes_crossover_on_an_axis_the_base_does_not_record_gates_every_field():
    """Past B's crossover a far regime recording a crossover along heads that the base's entries for the key do not
    hold: every field of that key is undetermined past the regime's start, naming it; one the base records gates
    nothing."""
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)
    lr = {"k": {"lr": Mono()}}
    elsewhere = PastCrossover(("lr",), "n9", "heads", "past", 5.0, EPS_FREE, (("heads", Fraction(-1)),))
    (p,) = _continued(d, {"k": (_base_entry(),)}, lr, lambda far: (lr, {"k": (elsewhere,)}))["k"]
    assert (p.fields, p.tensor, p.axis, p.beyond) == (("lr",), "norm", "width", ())
    assert p.at == pytest.approx(100) and p.why.endswith("n9 along heads (past)")
    known = (_base_entry(), elsewhere)
    assert _continued(d, {"k": known}, lr, lambda far: (lr, {"k": (elsewhere,)}))["k"] == ()


def test_a_crossing_the_base_records_only_for_another_key_still_gates_this_one():
    """X crossing along heads is recorded in K2's base entries only: past B's crossover K1's far entries hold it, so
    K1's fields are undetermined from there; K2's, whose base entries hold it, are not (the gate is per key)."""
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)
    x = PastCrossover(("lr",), "X", "heads", "past", 5.0, EPS_FREE, (("heads", Fraction(-1)),))
    lr = {"K1": {"lr": Mono()}, "K2": {"lr": Mono()}}
    found = _continued(d, {"K1": (_base_entry(),), "K2": (_base_entry(), x)}, lr,
                       lambda far: (lr, {"K1": (x,), "K2": (x,)}))
    (p,) = found["K1"]
    assert p.fields == ("lr",) and p.at == pytest.approx(100) and p.why.endswith("X along heads (past)")
    assert found["K2"] == ()


def _two_axis_graph() -> Graph:
    """x -> W_in -> heads^-1 width^-1 (1e-2) -> gainless RMS norm n1 -> RMS norm n2 -> W_out: n1 ends on both axes."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=-1, heads=-1), "s1", base_factor=1e-2)
    g.loss(g.linear(g.norm(g.norm(h, "n1", eps=P402_EPS, gain=False), "n2", eps=P402_EPS), d_out, "W_out"),
           CROSS_ENTROPY)
    return g


def test_past_a_crossover_on_one_axis_the_other_axis_is_not_derived():
    """Each axis's far regime holds n2's crossing along the other axis, which the base's entries do not (n1's onset
    back is its recorded crossing reversed): a build past n1's end on either axis has every field undetermined, unless
    n1's own rows are read above eps there (it has not flipped)."""
    rules = parameterize(derive_for(_two_axis_graph(), ADAM), ADAM)
    for rule in rules.values():
        gates = {p.axis: p for p in rule.past_crossover if p.tensor == "n1"}
        assert gates.keys() == {"width", "heads"}
        for axis, other in (("width", "heads"), ("heads", "width")):
            assert gates[axis].at == pytest.approx(10) and set(gates[axis].fields) == set(COMPARED)
            assert gates[axis].why == ("past the flip of n1, the far side crosses where the base records no "
                                       f"crossover: n2 along {other} (past)")
        # n2's rest on n1's rows
        require_branch(rule, {"width": 8, "heads": 1}, COMPARED, **_evidence({"n1"}, {"width": 8}))
        with pytest.raises(DerivationError, match="n2 along heads"):
            require_branch(rule, {"width": 16, "heads": 1}, COMPARED)
        # n1's rows read above eps there: it has not flipped, so its base branch's coefficients hold
        assert require_branch(rule, {"width": 16, "heads": 1}, COMPARED, **_evidence({"n1"}, {"width": 16})) == (
            own_floor_rows("n1"),)


def test_a_far_side_that_renders_no_coefficients_leaves_the_base_entries_undetermined():
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)

    def fails(far):
        raise DerivationError("planted")

    (p,) = _continued(d, {"k": (_base_entry(),)}, {"k": {"lr": Mono()}}, fails)["k"]
    assert p.fields == ("lr",) and p.why == "the far side renders no coefficients: planted"


def test_a_far_crossing_matching_the_bases_name_but_not_its_orders_or_location_gates_every_field():
    """A far entry is covered only by the key's base entry with equal orders and location: moved orders or a moved
    location gate every field; an identical entry, or a declared divisor's crossing back at the same ratio rounded the
    other way, gates nothing."""
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)
    lr = {"k": {"lr": Mono()}}
    x = PastCrossover(("lr",), "X", "heads", "past", 5.0, EPS_FREE, (("heads", Fraction(-1)),))

    def gated(far_entry, base_entry=x):
        return _continued(d, {"k": (_base_entry(), base_entry)}, lr, lambda far: (lr, {"k": (far_entry,)}))["k"]

    assert gated(x) == ()
    for moved in (replace(x, orders=(("heads", Fraction(-2)),)), replace(x, at=6.0)):
        (p,) = gated(moved)
        assert p.fields == ("lr",) and p.why.endswith("X along heads (past)")
    own = replace(_base_entry(), axis="heads", orders=(("heads", Fraction(-2)),), at=100.0)
    back = replace(own, side="below", at=math.nextafter(100.0, math.inf))
    assert gated(back, own) == ()
    (p,) = gated(replace(back, at=101.0), own)
    assert p.why.endswith("norm along heads (below)")


def test_a_far_selection_the_base_does_not_hold_gates_the_fields_it_names():
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)
    tail = SelectionTail("r", (Fraction(2), (("experts", Fraction(1)),)), (Fraction(4), ()), (Fraction(8), ()))
    selection = PastCrossover(("eps",), "r", "experts", "selection", None, "unselected members", tail.selected[1],
                              tail=tail)
    values = {"k": {"lr": Mono(), "eps": B}}
    (p,) = _continued(d, {"k": (_base_entry(),)}, values, lambda far: (values, {"k": (selection,)}))["k"]
    assert p.fields == ("eps",) and p.at == pytest.approx(100) and "reads a selection the base does not" in p.why
    held = (_base_entry(), selection)
    assert _continued(d, {"k": held}, values, lambda far: (values, {"k": (selection,)}))["k"] == (selection,)


def test_a_stop_at_a_premised_location_gates_under_its_premise(monkeypatch):
    """n2's flip, fed by n1, is refused (its consistency check planted to fail) after n1's regime: its entries gate
    from n2's location under n1's rows above eps, so an unconfirmed build off the base is refused, a confirmed one
    only past the location."""
    real = far_side.inconsistency
    monkeypatch.setattr(far_side, "inconsistency", lambda far, names, flipped, axis, side: "planted"
                        if "n2" in names else real(far, names, flipped, axis, side))
    d = derive_for(_chain_graph(), ADAM)
    chain = far_side.chain(d, "width", "past")
    assert len(chain.regimes) == 1 and chain.why == "planted" and chain.premise == ("n1",)
    (stop,) = [p for p in parameterize(d, ADAM)["W_out"].past_crossover if p.why == "planted"]
    assert stop.premise == ("n1",) and stop.at == pytest.approx(chain.at)
    with pytest.raises(DerivationError, match="planted"):
        require_branch(parameterize(d, ADAM)["W_out"], {"width": 2}, COMPARED)
    rule = parameterize(d, ADAM)["W_out"]
    require_branch(rule, {"width": 2}, COMPARED, **_evidence({"n1"}, {"width": 2}))
    with pytest.raises(DerivationError, match="planted"):
        require_branch(rule, {"width": 2 * chain.at}, COMPARED, **_evidence({"n1"}, {"width": 2 * chain.at}))


def test_every_stop_gates_every_finite_divisor_of_the_last_regime(monkeypatch):
    """Each kind of stop leaves the next regime unknown, so ``ahead`` is every divisor of the last regime meeting eps
    at a finite ratio: the unknown order (`_stopping_graph`, whose one regime keeps n1, flipped there, whose branch no
    longer ends up the axis), a late location (B's far side read back down), a divisor whose rules read no floor-bound
    branch, and a cycle of declarations. Through `_continued`, n1's entry in that regime gains the stop's why."""
    stopping = derive_for(_stopping_graph(), ADAM)
    order = far_side.chain(stopping, "width", "past")
    assert order.ahead == ("n1", "n2", "n3") and "order of their crossings" in order.why
    lr = {"k": {"lr": Mono()}}
    base = PastCrossover(("lr",), "n1", "width", "past", 10.0, EPS_DOMINATED, (("width", Fraction(-2)),))
    own = replace(base, at=3.0, branch=EPS_FREE)
    (p,) = _continued(stopping, {"k": (base,)}, lr, lambda far: (lr, {"k": (own,)}))["k"]
    assert p.tensor == "n1" and p.why == order.why and p.at == pytest.approx(order.at)
    (regime,) = far_side.chain(derive_for(_scaled_mlp(B, 1e-1), ADAM), "width", "past").regimes
    late = far_side.chain(regime.derivation, "width", "below")
    assert late.ahead == ("norm",) and "which may then lie off its branch" in late.why
    monkeypatch.setattr(Norm, "floor_branches", False)
    ruleless = far_side.chain(derive_for(_scaled_mlp(B, 1e-1), ADAM), "width", "past")
    assert not ruleless.regimes and ruleless.ahead == ("norm",) and "read no floor-bound branch" in ruleless.why
    monkeypatch.undo()
    monkeypatch.setattr(far_side, "_ends", lambda d, name, order, step: True)
    monkeypatch.setattr(far_side, "inconsistency", lambda far, names, flipped, axis, side: None)
    cycle = far_side.chain(derive_for(_scaled_mlp(B, 1e-1), ADAM), "width", "past")
    assert len(cycle.regimes) == 2 and cycle.ahead == ("norm",) and cycle.why == "the regimes along width cycle"


def _flattening(branches: dict[str, str] | None = None) -> Graph:
    """x -> W_in -> width^-1/2 (1e-2) -> gainless RMS norm n1 -> 1e-4 -> L2 norm n2 over the width: n2's floor-bound
    moment grows (order 1) and leaves its floor first (~3.16x); n1's ends at 100x, past which n2's moment is flat."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    branches = branches or {}
    h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), Mono.of(width=Fraction(-1, 2)), "s1", base_factor=1e-2)
    h = g.scale(g.norm(h, "n1", eps=P402_EPS, gain=False, branch=branches.get("n1")), Mono(), "s2", base_factor=1e-4)
    g.loss(g.linear(g.norm(h, "n2", eps=P402_EPS, kind="l2", branch=branches.get("n2")), d_out, "W_out"),
           CROSS_ENTROPY)
    return g


def test_an_earlier_flip_flattened_by_a_later_one_keeps_its_branch():
    """n2 flips first; n1's later flip flattens n2's moment where n2's regime left it, on its eps-free branch:
    consistent. The same flat moment just flipped would stay at its epsilon: refused."""
    d = derive_for(_flattening({"n1": EPS_DOMINATED, "n2": EPS_FREE}), ADAM)
    assert _moment(d, "n2")[0] == 0
    assert far_side.inconsistency(d, ["n1", "n2"], ["n1"], "width", "past") is None
    assert "flipped at its epsilon, it stays there" in far_side.inconsistency(d, ["n1", "n2"], ["n1", "n2"],
                                                                                "width", "past")


def test_a_flattening_chain_stops_at_its_first_flip_located_by_a_bound():
    """Why no chain reaches the flattening's two regimes: n2 is downstream of n1, so its base value is a bound (n1's
    output), and n1, upstream, moves at the same order whether or not n2 has flipped, so it crosses in the base
    regime too: two crossings, the earliest at a bound, stop the chain."""
    d = derive_for(_flattening(), ADAM)
    op = next(op for op in d.graph.ops if op.output.name == "n2")
    assert not floor_reading(op, d.graph, {t: d.forward[t.name] for t in d.graph.tensors.values()}).exact
    assert _moment(d, "n1")[0] == _moment(derive_for(_flattening({"n2": EPS_FREE}), ADAM), "n1")[0] != 0
    chain = far_side.chain(d, "width", "past")
    assert not chain.regimes and chain.pending == ("n1", "n2") and "n2: located only by a bound" in chain.why


def _bounded_graph(b_at: float = 20) -> Graph:
    """Two norms on their eps-free branches, each to its own loss: A (L2 over a width dim with no declared base size,
    so its base value is a lower bound) is eps-free at least through 10x and may cross only later; B (RMS, moment
    order -2) meets eps exactly at ``b_at``."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    loose = g.dim("loose", width=1)
    x = g.input("x", d_in)
    a = g.scale(g.linear(x, loose, "W_a"), B, "sa", base_factor=(10 * P402_EPS) ** 0.5)
    g.loss(g.linear(g.norm(a, "A", eps=P402_EPS, kind="l2"), d_out, "W_outa"), CROSS_ENTROPY)
    b = g.scale(g.linear(x, n, "W_b"), B, "sb", base_factor=b_at * P402_EPS ** 0.5)
    g.loss(g.linear(g.norm(b, "B", eps=P402_EPS), d_out, "W_outb"), CROSS_ENTROPY)
    return g


def test_a_divisor_located_only_by_a_bound_leaves_the_order_past_it_underived():
    """A's 10x is a bound, B's 20x exact: at 30x the build may be in the B-only regime, which reading A first skips.
    The order is not derived, so every field on either is refused from A's bound on and admitted before it."""
    d = derive_for(_bounded_graph(), ADAM)
    chain = far_side.chain(d, "width", "past")
    assert not chain.regimes and chain.pending == ("A", "B") and chain.at == pytest.approx(_located(d, "A"))
    assert "located only by a bound" in chain.why
    for rule in parameterize(d, ADAM).values():
        require_branch(rule, {"width": 8}, COMPARED)
        with pytest.raises(DerivationError, match="located only by a bound"):
            require_branch(rule, {"width": 30}, COMPARED)


def test_a_branch_declared_on_a_divisor_with_no_epsilon_is_refused():
    """eps 0: no floored divisor, so no branch to declare; undeclared, the norm's output stays scale-invariant."""
    def graph(branch):
        g = Graph()
        d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
        h = g.scale(g.linear(g.input("x", d_in), n, "W_in"), B, "s", base_factor=1e-2)
        g.loss(g.linear(g.norm(h, "norm", eps=0, branch=branch), d_out, "W_out"), CROSS_ENTROPY)
        return g
    with pytest.raises(DerivationError, match="norm: branch 'eps-dominated' declared, but its divisor has no epsilon"):
        derive_for(graph(EPS_DOMINATED), ADAM)
    d = derive_for(graph(None), ADAM)
    assert d.forward["s"] != Mono() and d.forward["norm"] == Mono()


def test_kept_fields_admitted_past_a_crossover_state_the_continuation():
    """Control B: W_in's fields are kept past 100x, so its admission there rests on the far side too."""
    rules = parameterize(derive_for(_scaled_mlp(B, 1e-1), ADAM), ADAM)
    assert not rules["W_in"].past_crossover and FAR_SIDE_CONTINUATION in rules["W_in"].assumes


def _located(d, name: str) -> float:
    """Where ``name``'s moment, moving at its base order from its base value, meets eps."""
    order, q = _moment(d, name)
    return q ** (1 / float(order))


@pytest.mark.parametrize("side, b_at", [("past", 5), ("below", 0.2)])
def test_an_exact_flip_before_a_bound_is_ordered_and_the_bound_flip_follows(side, b_at):
    """B exactly crosses first; A, located only by a bound, alone crosses after it: two regimes."""
    d = derive_for(_bounded_graph(b_at) if side == "past" else _bounded_below(b_at), ADAM)
    first, second = far_side.chain(d, "width", side).regimes
    branch = EPS_DOMINATED if side == "past" else EPS_FREE
    assert (first.flipped, second.flipped) == ((("B", branch),), (("A", branch),))
    assert (first.at, second.at) == (pytest.approx(_located(d, "B")), pytest.approx(_located(d, "A")))


def _after_bound(third: bool = False) -> Graph:
    """x -> W_in -> RMS norm n0 (flat) -> width^-1 -> gainless norm n1 -> RMS norm n2 (and n3): n1's location rests on
    n0's rows above eps (a premised bound, ~2.24x); n2's (n3's) moment is flat until n1 flips, then falls."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    h = g.norm(g.linear(g.input("x", d_in), n, "W_in"), "n0", eps=P402_EPS, gain=False)
    h = g.norm(g.scale(h, B, "s1", base_factor=(10 * P402_EPS) ** 0.5), "n1", eps=P402_EPS, gain=False)
    for name in ("n2", "n3") if third else ("n2",):
        g.loss(g.linear(g.norm(h, name, eps=P402_EPS), d_out, "W_" + name), CROSS_ENTROPY)
    return g


def test_a_premised_location_is_a_bound():
    d = derive_for(_after_bound(), ADAM)
    op = next(op for op in d.graph.ops if op.output.name == "n1")
    found = floor_reading(op, d.graph, {t: d.forward[t.name] for t in d.graph.tensors.values()})
    assert found.known and found.premise and not found.exact
    first = far_side.chain(d, "width", "past").regimes[0]
    assert first.flipped == (("n1", EPS_DOMINATED),) and first.premise


def test_past_a_bound_flip_one_later_crossing_continues_located_by_a_bound():
    """n2, flat until n1's flip, falls only past it: a later true flip delays it, so its location by continuity from
    n1's bound, from its own base value, is a bound too."""
    d = derive_for(_after_bound(), ADAM)
    first, second = far_side.chain(d, "width", "past").regimes
    order, q = _moment(d, "n2")
    new_order, _ = _moment(first.derivation, "n2")
    assert order == 0 and second.flipped == (("n2", EPS_DOMINATED),)
    assert second.at == pytest.approx(first.at * q ** (1 / float(new_order)))


def test_past_a_bound_flip_two_later_crossings_stop():
    """n2 and n3 both cross past n1's bound start, at a location that is a bound: their order is not derived."""
    d = derive_for(_after_bound(third=True), ADAM)
    chain = far_side.chain(d, "width", "past")
    (regime,) = chain.regimes
    order, q = _moment(d, "n2")
    new_order, _ = _moment(regime.derivation, "n2")
    assert order == 0 and chain.pending == ("n2", "n3")
    assert chain.at == pytest.approx(regime.at * q ** (1 / float(new_order)))
    assert chain.why.startswith(f"n2, n3: located only by a bound ({chain.at:g}x along width)")


def _bounded_below(b_at: float = 0.05) -> Graph:
    """Floor-bound norms, each to its own loss, whose moments grow down the axis: A (after a flat RMS norm, its base
    value an upper bound) holds its floor at least down to 0.1x; B meets eps exactly at ``b_at``."""
    g = Graph()
    d_in, n, d_out = g.dim("in", base_size=16), g.dim("hidden", base_size=32, width=1), g.dim("out", base_size=8)
    x = g.input("x", d_in)
    a = g.norm(g.linear(x, n, "W_a"), "n0", eps=P402_EPS, gain=False)
    a = g.scale(a, B, "sa", base_factor=0.1 * P402_EPS ** 0.5)
    g.loss(g.linear(g.norm(a, "A", eps=P402_EPS), d_out, "W_outa"), CROSS_ENTROPY)
    b = g.scale(g.linear(x, n, "W_b"), B, "sb", base_factor=b_at * P402_EPS ** 0.5)
    g.loss(g.linear(g.norm(b, "B", eps=P402_EPS), d_out, "W_outb"), CROSS_ENTROPY)
    return g


def test_below_the_base_a_divisor_located_only_by_a_bound_leaves_the_order_past_it_underived():
    d = derive_for(_bounded_below(), ADAM)
    chain = far_side.chain(d, "width", "below")
    assert not chain.regimes and chain.pending == ("A", "B") and chain.at == pytest.approx(_located(d, "A"))
    assert "A: located only by a bound" in chain.why
    for rule in parameterize(d, ADAM).values():
        require_branch(rule, {"width": 0.5}, COMPARED)
        with pytest.raises(DerivationError, match="located only by a bound"):
            require_branch(rule, {"width": 1 / 30}, COMPARED)


def test_only_fields_admitted_past_a_crossover_state_the_continuation():
    """A key with no crossing entry, with only a selection's, or whose every gated field stays gated past the
    regime does not rest on the far side; one whose gated field a regime admits, or changes, does."""
    d = derive_for(_scaled_mlp(B, 1e-1), ADAM)
    tail = SelectionTail("r", (Fraction(2), (("experts", Fraction(1)),)), (Fraction(4), ()), (Fraction(8), ()))
    selection = PastCrossover(("eps",), "r", "experts", "selection", None, "unselected members", tail.selected[1],
                              tail=tail)
    entry = _base_entry()
    assert not _continues(d, (), ())
    assert not _continues(d, (selection,), (selection,))
    assert not _continues(d, (entry,), (replace(entry, why="still gated"),))
    assert _continues(d, (entry,), ())
    start = far_side.chain(d, "width", "past").regimes[0].at
    assert _continues(d, (entry,), (replace(entry, at=2 * start, why="gated only further on"),))
    assert _continues(d, (), (replace(entry, fields=(), beyond=(("lr", B),)),))
    g = _scaled_mlp(B, 1e-1)
    g.loss(g.linear(g.input("y", g.dim("side", base_size=16)), g.dims["out"], "W_side"), CROSS_ENTROPY)
    rules = parameterize(derive_for(g, ADAM), ADAM)
    assert FAR_SIDE_CONTINUATION in rules["W_in"].assumes and FAR_SIDE_CONTINUATION not in rules["W_side"].assumes
    stopped = parameterize(derive_for(_stopping_graph(), ADAM), ADAM)["W_in"]     # gated again from n1's regime on
    assert stopped.past_crossover and FAR_SIDE_CONTINUATION not in stopped.assumes
    d = derive_for(_after_bound(third=True), ADAM)
    chain, admitted = far_side.chain(d, "width", "past"), parameterize(d, ADAM)["W_in"]
    assert {p.at for p in admitted.past_crossover} == {chain.at} and chain.at > chain.regimes[0].at
    assert FAR_SIDE_CONTINUATION in admitted.assumes
