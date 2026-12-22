import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import LION, derive_for, parameterize
from tensor_engine.assumptions import SAFE_END
from tensor_engine.coefficient_interval import spread
from tensor_engine.primitives.route import moe_block
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import AxisRatios
from tensor_engine.validate import Check
from tests.cached import copied

MEMBERS = ("W_router", "W_gate", "W_up", "W_down")
BASE_LR, BASE_WD = 1e-3, 0.1


@copied
def _moe():
    """Under Lion: a sign step with no eps, so its groups render where an Adam member's eps refuses
    (`SelectionTail`)."""
    d = derive_for(moe_block(), LION)
    return d, parameterize(d, LION)


def _groups(axis: str, ratio: int, names) -> dict:
    d, rules = _moe()
    params = {name: torch.zeros(1, requires_grad=True) for name in names}
    return {g["name"]: g for g in param_groups(params, rules, AxisRatios({axis: ratio}), BASE_LR, None,
                                                base_betas=(0.9, 0.99), base_weight_decay=BASE_WD, optimizer=LION,
                                                graph=d.graph)}


@pytest.mark.parametrize("ratio", [2, 32])
def test_a_routed_members_lr_along_experts_executes_its_count_laws_safe_end(ratio):
    """A routed member's sign step reads P_eff = 1 + n q (claims.ROUTED_EFFECTIVE_POSITIONS), q = k / N: its coherent
    lr ~ P_eff^1/2 / fan_in moves along experts within [(N0 / N)^1/2, 1], the dropped term n q leading at the base
    (16 at `MOE_BASE`). Rendered: the safe end (N0 / N)^1/2, its decay following at lr wd fixed (`SAFE_END`); the
    rule's limit reading alone gives 1, by the sign law 1.25x too large at x2 and 2.7x at x32 at the MoE case's sizes
    (fan-in 32, 32 positions, k = 2). The shared expert, read densely, keeps its factor."""
    groups = _groups("experts", ratio, (*MEMBERS, "W_shared_up"))
    for name in MEMBERS:
        assert groups[name]["lr"] == pytest.approx(BASE_LR / math.sqrt(ratio), rel=1e-12), name
        assert groups[name]["weight_decay"] == pytest.approx(BASE_WD * math.sqrt(ratio), rel=1e-12), name
    assert groups["W_shared_up"]["lr"] == BASE_LR and groups["W_shared_up"]["weight_decay"] == BASE_WD


@pytest.mark.parametrize("axis", ["width", "granularity"])
def test_a_count_law_moves_no_lr_along_an_axis_that_holds_its_terms_apart(axis):
    """Along width n q is fixed, along granularity k and N move together: both terms move alike, the factor is the
    rule's own (W_gate's n^-1, W_up's at granularity 1)."""
    d, rules = _moe()
    groups = _groups(axis, 2, ("W_gate",))
    assert groups["W_gate"]["lr"] == pytest.approx(BASE_LR * rules["W_gate"].lr.value(AxisRatios({axis: 2})))
    assert spread(rules["W_gate"], AxisRatios({axis: 2})) == 0.0
    for name in MEMBERS:
        assert spread(rules[name], AxisRatios({"experts": 2})) == pytest.approx(-0.5 * math.log(2)), name


def test_a_row_a_safe_end_lr_reaches_is_gated_against_its_interval():
    """A row whose lr executes at its safe end sits up to ln(top / executed) below its derived slope (an update at most
    linear in its lr): inside the spread it passes; beyond it, or above the derived slope, it fails as without one."""
    base = Check("delta", "routed", 0.0, -0.22, 0.006, 56, spread=(-0.5, 0.0), stated=(SAFE_END,))
    assert base.failure(0.25, 0.05) is None
    assert replace(base, spread=(0.0, 0.0)).failure(0.25, 0.05) is None        # within the allowance alone
    assert replace(base, measured=-0.70).failure(0.25, 0.05) is None
    assert replace(base, measured=-0.80).failure(0.25, 0.05) is not None
    assert replace(base, measured=-0.70, spread=(0.0, 0.0)).failure(0.25, 0.05) is not None
    assert replace(base, measured=0.30).failure(0.25, 0.05) is not None
