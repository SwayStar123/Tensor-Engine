"""A routed member's lr under a sign step reads P_eff = 1 + n q off a count (claims.ROUTED_EFFECTIVE_POSITIONS) whose
dropped term n q leads at the base: its rule runs at the count's stable end, and `finite_width.moving` executes the
exact factor where declared counts give P_eff at both builds (`Rule.count_law`)."""
import json
import math

import pytest
import torch

from tensor_engine import ADAM, LION, Mono, derive_for, export_rules, finite_width, load_rules, parameterize
from tensor_engine.assumptions import BALANCED_EXPOSURE, SAFE_END
from tensor_engine.effective_positions import routed
from tensor_engine.errors import OpenBranchConstants
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import AxisRatios
from tests.cached import copied
from tests.rank_counts import with_base_counts

MEMBERS = ("W_router", "W_gate", "W_up", "W_down")
POSITIONS = 32
BASE_LR, BASE_WD = 1e-3, 0.1


@copied
def _moe(counted: bool):
    """Under Lion (a sign step with no eps); ``counted``: its base uses declared, ``POSITIONS`` per step."""
    graph = moe_block()
    d = derive_for(with_base_counts(graph, {}, POSITIONS) if counted else graph, LION)
    return d, parameterize(d, LION)


@pytest.mark.parametrize("optimizer", [LION, ADAM], ids=["lion", "adam"])
def test_a_routed_members_rule_runs_at_its_counts_stable_end(optimizer):
    """Each member's lr is its limit lowered by (N0 / N)^1/2 along experts (P_eff's dropped term n q to the power its
    gain reads it by), states `SAFE_END`, and exports that exponent; its decay follows (wd lr fixed). The shared
    expert, read densely, has no count law."""
    d = derive_for(moe_block(), optimizer)
    rules = parameterize(d, optimizer)
    data = export_rules(d, rules, optimizer=optimizer, base_sizes={"width": 32, "experts": 4, "granularity": 1})
    for name in MEMBERS:
        rule, law = rules[name], rules[name].count_law
        assert law.shift == Mono.of(experts=-1) and rule.lr == law.stable_end, name
        assert SAFE_END in rule.assumes, name
    for name in ("W_router", "W_gate", "W_up"):
        assert rules[name].lr == Mono.of(width=-1, experts="-1/2") and rules[name].lr + rules[name].weight_decay == Mono()
    assert rules["W_shared_up"].count_law is None and SAFE_END not in rules["W_shared_up"].assumes
    loaded = load_rules(json.loads(json.dumps(data))).rules
    assert all((loaded[name].lr, loaded[name].count_law) == (rules[name].lr, rules[name].count_law) for name in MEMBERS)


@pytest.mark.parametrize("ratio", [2, 8])
def test_declared_counts_execute_the_exact_factor_and_decay_follows(ratio):
    """With its base uses declared, W_up's lr along experts is its limit times (P_eff(N) / P_eff(N0))^1/2, P_eff =
    1 / E[1/M] (`effective_positions.routed` at k / N), its premises recorded; its decay moves by the inverse; a batch
    ratio (which the SDE scales the lr along) leaves that factor as it is."""
    d, rules = _moe(True)
    branched = {}
    moving = finite_width.moving(d, rules, "experts", {})
    recorded = finite_width.moving(d, rules, "experts", branched)
    q = MOE_BASE["topk"] / MOE_BASE["experts"]
    exact = math.sqrt(routed(POSITIONS, q / ratio).value / routed(POSITIONS, q).value)
    for build in (AxisRatios({"experts": ratio}), AxisRatios({"experts": ratio, "batch": 4})):
        lr = recorded(rules["W_up"].lr, build, "W_up.lr")
        assert lr.value(build) == pytest.approx(exact, rel=1e-9), build
        assert moving(rules["W_up"].weight_decay, build, "W_up.weight_decay").value(build) == pytest.approx(1 / exact)
    assert 1 / math.sqrt(ratio) < exact < 1       # inside the bracket, above its stable end
    assert BALANCED_EXPOSURE in branched["W_up", "lr"].premises and SAFE_END not in branched["W_up", "lr"].premises
    with pytest.raises(OpenBranchConstants, match="branches move apart"):     # only its coherent branch moves
        moving(rules["W_down"].lr, AxisRatios({"experts": ratio}), "W_down.lr")


def test_an_undeclared_count_executes_the_stable_end_and_says_so():
    """No base uses declared: W_up executes its rule's stable end, recorded as resting on `SAFE_END`; the router,
    whose declared count does not move along experts (`finite_width.counted` reads it densely), likewise."""
    for counted, name in ((False, "W_up"), (True, "W_router")):
        d, rules = _moe(counted)
        branched = {}
        build = AxisRatios({"experts": 4})
        lr = finite_width.moving(d, rules, "experts", branched)(rules[name].lr, build, f"{name}.lr")
        assert lr == rules[name].lr and branched[name, "lr"].premises == (SAFE_END,), name


def test_param_groups_render_the_stable_end_without_a_derivation():
    """The stock renderer (`exponents.joint`) executes each member's rule: (N0 / N)^1/2 along experts, its decay
    following; the shared expert keeps its own factor. W_down's stable end lowers only its coherent branch, so its
    branches move apart: refused, its constants open."""
    d, rules = _moe(False)
    def groups(names):
        params = {name: torch.zeros(1, requires_grad=True) for name in names}
        return {g["name"]: g for g in param_groups(params, rules, AxisRatios({"experts": 4}), BASE_LR, None,
                                                    base_betas=(0.9, 0.99), base_weight_decay=BASE_WD, optimizer=LION,
                                                    graph=d.graph)}
    with pytest.raises(OpenBranchConstants, match="W_down.lr"):
        groups(("W_down",))
    groups = groups(("W_router", "W_gate", "W_up", "W_shared_up"))
    for name in ("W_router", "W_gate", "W_up"):
        assert groups[name]["lr"] == pytest.approx(BASE_LR / 2) and groups[name]["weight_decay"] == pytest.approx(
            BASE_WD * 2), name
    assert groups["W_shared_up"]["lr"] == BASE_LR and groups["W_shared_up"]["weight_decay"] == BASE_WD
