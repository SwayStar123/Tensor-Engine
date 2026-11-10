"""Every rule the engine returns at a per-axis product where several axes grow together is stated, with the parameters
it applies to, in `Derivation.stated`, and each such parameter's rule (`Rule.assumes`, exported as ``rests_on``) rests
on the same statement restricted to itself:
crossed fans' inits held (`solve._crossed_fans`), the other solved inits held, and joint rules not derived."""
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, SGD, derive_for, export_rules, parameterize, solve
from tensor_engine.model_zoo.models import hourglass, readout_into_stack, two_stage_stack
from tensor_engine.primitives.route import moe_block

KEPT = solve.PRODUCT_KEPT


def stated(d, name: str):
    found = [s for s in d.stated if s.name == name]
    assert len(found) == 1, [s.name for s in d.stated]
    return found[0]


def test_every_unchecked_note_is_stated_for_its_parameters():
    """Each note kind maps to its parameters: a held group's crossed fans, a held crossed fan, the retry's every
    crossed fan, a coupled step's owner, a free multiplier's and a built share's parameter, and a whole group."""
    graph = hourglass()
    notes = [f"every sigma over (inner, outer): held, its coupling is returned from a certified atlas only (probe); "
             f"{KEPT}",
             f"sigma[split]: a crossed fan's init, held on the rays along depth (init_independent_of); {KEPT}",
             f"every crossed fan's init: held, as the coupled derivation probes; {KEPT}",
             f"mu[W_b]: inner, outer coupled but pieces not identified; {KEPT}",
             f"alpha[W_a]: coupled in axis groups that do not add up; {KEPT}",
             "built share of W_out: its evaluation does not settle inside the cone; the per-axis share 1 is kept, "
             "joint optimality is not checked"]
    d = SimpleNamespace(joint_optimality_unchecked=notes, held_inits=("W_in", "W_a", "W_b", "W_out"), held_maximal=(),
                        params=dict.fromkeys(graph.params))
    items, by_param = solve._held_stated(graph, d)
    assert [s.name for s in items] == ["crossed-fan inits held", "inits held on joint rays", "per-axis product kept"]
    crossed, held, kept = items
    assert crossed.statement.startswith("merge: every sigma over (inner, outer)") and "split: every sigma" in crossed.statement
    assert "init_independent_of" in crossed.statement and "the coupled derivation probes" in crossed.statement
    assert held.statement.startswith("W_in, W_a, W_b, W_out: ")
    assert {name for name, s in by_param.items() if s[-1].name == "per-axis product kept"} == {"W_b", "W_a", "W_out"}
    own = {name: [item.statement for item in items] for name, items in by_param.items()}
    tail = crossed.statement[crossed.statement.index(". Each"):]
    assert own["merge"] == ["merge: " + crossed.statement.split("merge: ", 1)[1].split("; split: ")[0] + tail]
    assert own["W_in"] == [held.statement.replace("W_in, W_a, W_b, W_out", "W_in")]
    whole = SimpleNamespace(joint_optimality_unchecked=[f"every sigma / mu / alpha over (inner, outer): no stable "
                                                        f"point along inner=1, outer=1 (probe); {KEPT}"],
                            held_inits=(), held_maximal=(), params=dict.fromkeys(graph.params))
    items, by_param = solve._held_stated(graph, whole)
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
    """hourglass's crossed fans are solved on joint rays (coupled); its other inits are held, stated by name (its built
    shares are derived at them: tests/test_held_init_certificates.py)."""
    d = derive_for(hourglass(), ADAM)
    assert not [s for s in d.stated if s.name == "crossed-fan inits held"]
    assert d.held_inits == ("W_a", "W_b", "W_in", "W_out") and d.floated_inits == ("merge", "split")
    assert stated(d, "inits held on joint rays").statement.startswith("W_a, W_b, W_in, W_out: ")


@pytest.mark.slow
def test_a_joint_rule_left_at_its_product_is_stated():
    """readout_into_stack under SGD: the steps coupled over (depth, inner, outer) have no identified pieces."""
    d = derive_for(readout_into_stack(), SGD)
    kept = stated(d, "per-axis product kept")
    assert kept.statement.startswith("merge: mu[merge]: depth, inner, outer coupled but pieces not identified")
    own = [s for s in parameterize(d, SGD)["mid.down"].assumes if s.name == kept.name]
    assert len(own) == 1 and own[0].statement.startswith("mid.down: mu[mid.down]: ") and "merge" not in own[0].statement
