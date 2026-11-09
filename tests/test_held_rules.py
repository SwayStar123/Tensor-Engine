"""Every rule the engine returns at a per-axis product where several axes grow together is stated, with the parameters
it applies to, in `Derivation.stated`, and each such parameter's rule (`Rule.assumes`, exported as ``rests_on``) rests
on the same statement restricted to itself:
crossed fans' inits held (`solve._crossed_fans`), the other solved inits held, and joint rules not derived."""
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, derive_for, export_rules, parameterize, solve
from tensor_engine.assumptions import Checked, Verdict
from tensor_engine.model_zoo.models import hourglass, readout_into_stack, two_stage_stack
from tensor_engine.primitives.route import moe_block



def stated(d, name: str):
    found = [s for s in d.stated if s.name == name]
    assert len(found) == 1, [s.name for s in d.stated]
    return found[0]


def test_every_verdict_is_stated_for_its_parameters():
    """Each verdict is stated for its owners (every rule if None), grouped by kind; a held crossed fan is not listed
    among the other held inits."""
    graph = hourglass()
    group = "every sigma over (inner, outer): held, its coupling is returned from a certified atlas only (probe)"
    verdicts = [Verdict(Checked.HELD, ("merge", "split"), group),
                Verdict(Checked.HELD, ("split",), "sigma[split]: a crossed fan's init, held on the rays along depth "
                                                  "(init_independent_of)"),
                Verdict(Checked.KEPT, ("W_b",), "mu[W_b]: inner, outer coupled but pieces not identified"),
                Verdict(Checked.KEPT, ("W_a",), "alpha[W_a]: coupled in axis groups that do not add up")]
    d = SimpleNamespace(joint_optimality_unchecked=verdicts, coupled={}, held_inits=("W_in", "split", "W_out"),
                        params=dict.fromkeys(graph.params))
    items, by_param = solve._held_stated(d)
    assert [s.name for s in items] == ["crossed-fan inits held", "inits held on joint rays", "per-axis product kept"]
    crossed, held, kept = items
    assert crossed.statement.startswith(f"merge: {group}; split: {group}, sigma[split]: ")
    assert held.statement.startswith("W_in, W_out: ")
    assert kept.statement.startswith("W_a: alpha[W_a]: coupled in axis groups that do not add up; W_b: mu[W_b]: ")
    assert {name for name, s in by_param.items() if s[-1].name == "per-axis product kept"} == {"W_b", "W_a"}
    own = {name: [item.statement for item in items] for name, items in by_param.items()}
    tail = crossed.statement[crossed.statement.index(". Each"):]
    assert own["merge"] == [f"merge: {group}" + tail]
    assert own["W_in"] == [held.statement.replace("W_in, W_out", "W_in")]
    whole = SimpleNamespace(joint_optimality_unchecked=[Verdict(Checked.KEPT, None, "every coupled rule: not sampled")],
                            coupled={}, held_inits=(), params=dict.fromkeys(graph.params))
    items, by_param = solve._held_stated(whole)
    assert [s.name for s in items] == ["per-axis product kept"] and set(by_param) == set(graph.params)


def test_a_crossed_init_held_on_budget_is_stated_in_its_rule_and_export():
    """two_stage_stack's merge atlas exhausts its work: merge's init is held, stated, in its rule and its export."""
    d = derive_for(two_stage_stack(), ADAM)
    held = stated(d, "crossed-fan inits held")
    assert held.statement.startswith("merge: every sigma over (inner, outer)") and "budget exhausted" in held.statement
    rules = parameterize(d, ADAM)
    own = [s for s in rules["merge"].assumes if s.name == held.name]
    assert own and own[0].statement.startswith("merge: ") and held.name not in {s.name for s in rules["b.up"].assumes}
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"outer": 32, "inner": 32, "depth_a": 2, "depth_b": 2})
    assert own[0].statement in [item["statement"] for item in exported["parameters"]["merge"]["rests_on"]]
    assert stated(d, "inits held on joint rays").statement.startswith("a.down, a.up, b.up, embed, head: ")


def test_a_crossed_init_whose_shares_oscillate_is_held_and_stated():
    """moe_block under SGD: with the router's init floated the built shares oscillate between envelopes; the router's
    init is held (master's rules), stated, and not listed among the other held inits."""
    d = derive_for(moe_block(), SGD)
    held = stated(d, "crossed-fan inits held")
    assert held.statement.startswith("W_router: every crossed fan's init: held") and "oscillating" in held.statement
    assert "W_router" not in stated(d, "inits held on joint rays").statement.split(":")[0]


def test_a_crossed_init_held_on_init_independent_rays_is_stated():
    d = derive_for(readout_into_stack(final_norm=True), SGD, init_independent_of=("depth",))
    held = stated(d, "crossed-fan inits held")
    assert held.statement.startswith("merge: sigma[merge]: a crossed fan's init, held on the rays along depth")


def test_a_coupled_init_whose_evaluation_fails_is_held_and_stated(monkeypatch):
    """Evaluated at its returned rules a crossed fan's coupled init fails (here forced): it is held and stated."""
    original = solve._at_returned_rules

    def failing(graph, d, refuse=False):
        if refuse:
            raise solve._UnverifiedInits("fails its evaluation at the returned rules (forced)")
        return original(graph, d, refuse)

    monkeypatch.setattr(solve, "_at_returned_rules", failing)
    d = derive_for(hourglass(), ADAM)
    held = stated(d, "crossed-fan inits held")
    assert held.statement.startswith("merge: every crossed fan's init: held, as the coupled derivation fails")
    assert "split: every crossed fan's init" in held.statement and d.params["merge"].sigma == d.scales["merge"].sigma


def test_held_inits_name_only_the_inits_not_solved_jointly():
    """hourglass's crossed fans are solved on joint rays (coupled); its other inits are held, stated by name."""
    d = derive_for(hourglass(), ADAM)
    assert not [s for s in d.stated if s.name == "crossed-fan inits held"]
    assert stated(d, "inits held on joint rays").statement.startswith("W_a, W_b, W_in, W_out: ")


@pytest.mark.slow
def test_a_joint_rule_left_at_its_product_is_stated():
    """readout_into_stack under SGD: the steps coupled over (depth, inner, outer) have no identified pieces."""
    d = derive_for(readout_into_stack(), SGD)
    kept = stated(d, "per-axis product kept")
    assert kept.statement.startswith("merge: mu[merge]: depth, inner, outer coupled but pieces not identified")
    own = [s for s in parameterize(d, SGD)["mid.down"].assumes if s.name == kept.name]
    assert len(own) == 1 and own[0].statement.startswith("mid.down: mu[mid.down]: ") and "merge" not in own[0].statement


def test_a_sampled_coupled_rule_is_stated_in_its_rule_and_export():
    """moe_block under Adam: the rules composed on sampled rays (no certified atlas) are stated, each on its own rule
    and in its export; no other rule rests on it."""
    d = derive_for(moe_block(), ADAM)
    sampled = stated(d, "coupled rules sampled")
    owners = {v.owners[0] for v in d.coupled.values() if v.kind is Checked.SAMPLED}
    assert owners and all(f"{name}: " in sampled.statement for name in owners)
    rules = parameterize(d, ADAM)
    exported = export_rules(d, rules, optimizer=ADAM, base_sizes={"experts": 8, "granularity": 2, "width": 64})
    for name, rule in rules.items():
        own = [s.statement for s in rule.assumes if s.name == sampled.name]
        assert len(own) == (name in owners) and all(s.startswith(f"{name}: ") for s in own), name
        assert set(own) <= {item["statement"] for item in exported["parameters"][name]["rests_on"]}
