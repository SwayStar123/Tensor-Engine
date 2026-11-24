"""Decay readings (`decay_reading`): each group's step share, and the declared run's c choosing between the horizon and
fixed-point readings where the share is below 1, checked against the executed decay recursion (claim `decay_box`)."""
import json
import math
from fractions import Fraction
from functools import cache

import pytest
import torch

from tensor_engine import (ADAM, SGD, DerivationError, Mono, derive, derive_for, export_rules, load_rules,
                           parameterize)
from tensor_engine.decay_reading import (DECAY_BOX, DECAY_FIXED_POINT, DecayReading, DecayRun, readings,
                                         step_shares)
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.sde import Undetermined
from tensor_engine.torch_bridge import param_groups
from tensor_engine.validate import _ratios
from tests import references as ref
from tests.derivation_grid import GRAPHS

HALF = Mono.of(depth="-1/2")
# runs on either side of the horizon reading's edge at base lr 1e-2 (c = 0.04, 1, 40), the last declared coherent
RUNS = (DecayRun(1e-2, 0.1, 40), DecayRun(1e-2, 0.25, 400), DecayRun(1e-2, 10, 400, coherent=True))


@cache
def _derived(name, optimizer=ADAM):
    return derive_for(GRAPHS[name](), optimizer)


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_a_zero_init_stores_only_its_steps(name):
    d = _derived(name)
    shares = step_shares(d)
    assert all(shares[param] == ONE for param, r in d.params.items() if r.mu is not None and r.sigma is None)


@pytest.mark.parametrize("alpha", [Fraction(1), Fraction(1, 2)])
def test_a_blocks_step_share_is_l_to_the_alpha_minus_one(alpha):
    """One copy's update moves its block by L^-1 against the init's L^-alpha, so a block's own share is L^(alpha - 1)
    and every other group's 1: at alpha = 1 no group's share is below 1."""
    shares = step_shares(derive_for(deep_transformer(branch_scale=Mono.of(depth=-alpha)), ADAM))
    assert {share for share in shares.values()} == {ONE, Mono.of(depth=alpha - 1)}


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_unit_share_groups_move_no_coefficient(name, optimizer):
    """Where the step share is 1, every run renders the rule without a run: its shared lr wd is the only reading."""
    d = _derived(name, optimizer)
    plain = parameterize(d, optimizer)
    for run in RUNS:
        rules = parameterize(d, optimizer, run=run)
        for param, rule in rules.items():
            if rule.step_share is None or rule.step_share == ONE:
                assert rule == plain[param], (param, run)
                assert rule.decay_readings == () and DECAY_BOX not in rule.assumes


def test_without_a_run_the_horizon_reading_states_its_box():
    rules = parameterize(_derived("deep_alpha_half"), ADAM)
    lazy = [r for r in rules.values() if r.step_share is not None and r.step_share != ONE]
    assert lazy and all(DECAY_BOX in r.assumes and r.decay_reading is None for r in lazy)


def _lazy(run):
    return {name: r for name, r in parameterize(_derived("deep_alpha_half"), ADAM, run=run).items()
            if r.step_share is not None and r.step_share != ONE}


def test_the_runs_c_chooses_the_reading():
    """Below the horizon reading's edge it is chosen; past it a run not declared coherent is undetermined in c, never a
    default, and a coherent one takes lr wd ~ step share, the horizon rule times the share."""
    plain = parameterize(_derived("deep_alpha_half"), ADAM)
    small, band, large = (_lazy(run) for run in RUNS)
    for name, rule in small.items():
        assert rule.decay_reading is DecayReading.HORIZON and rule.weight_decay == plain[name].weight_decay
    for rule in band.values():
        assert isinstance(rule.weight_decay, Undetermined) and rule.decay_reading is None
        assert rule.weight_decay.reason.startswith("undetermined in c")
    for name, rule in large.items():
        assert rule.decay_reading is DecayReading.FIXED_POINT
        assert rule.weight_decay == plain[name].weight_decay + rule.step_share
        assert DECAY_FIXED_POINT in rule.assumes


def test_a_scale_invariant_weight_never_takes_the_fixed_point_reading():
    wd, reading, both, _ = readings("g", ONE, HALF, RUNS[2], invariant=True)
    assert isinstance(wd, Undetermined) and reading is None and len(both) == 2


def _decay(lr, d, steps, u):
    """The executed recursion W <- (1 - d) W - lr u from W_0 = 1: (init remnant, learned part) after ``steps``."""
    remnant, learned = 1.0, 0.0
    for _ in range(steps):
        remnant, learned = (1 - d) * remnant, (1 - d) * learned - lr * u
    return remnant, abs(learned)


def _reading(rule, which):
    reading = next(r for r in rule.decay_readings if r.reading is which)
    (cross,) = reading.holds
    return cross, -float(rule.step_share.get(cross.axis))


@pytest.mark.parametrize("run", [DecayRun(1e-2, 0.25, 400), DecayRun(1e-2, 2.0, 400)])
def test_horizon_crossover_is_where_the_attained_box_meets_the_remnant(run):
    """A constant step attains the box (`decay_box`'s sharpness); under the horizon reading (lr ~ X^-rho, lr wd fixed)
    the executed recursion's learned part equals the init's remnant at the recorded crossover."""
    cross, rho = _reading(next(iter(_lazy(run).values())), DecayReading.HORIZON)
    remnant, learned = _decay(run.lr * cross.crossover ** -rho, run.lr * run.weight_decay, int(run.steps), 1.0)
    assert learned == pytest.approx(remnant, rel=1e-9)


def test_fixed_point_crossover_is_where_its_remnant_meets_its_coherent_box():
    """A constant step (a coherent learned part) under the fixed-point reading (lr, lr wd ~ X^-rho): the executed
    recursion's learned part equals the remnant at the recorded crossover, exceeds it below, falls short above."""
    run = RUNS[2]
    cross, rho = _reading(next(iter(_lazy(run).values())), DecayReading.FIXED_POINT)
    d = run.lr * run.weight_decay
    remnant, learned = _decay(run.lr * cross.crossover ** -rho, d * cross.crossover ** -rho, int(run.steps), 1.0)
    assert learned == pytest.approx(remnant, rel=1e-9)
    for ratio, below in ((1.0, True), (cross.crossover / 2, True), (2 * cross.crossover, False)):
        remnant, learned = _decay(run.lr * ratio ** -rho, d * ratio ** -rho, int(run.steps), 1.0)
        assert (remnant < learned) is below, ratio


def test_the_horizon_and_fixed_point_edges_coincide():
    """A coherent run takes exactly one reading at the base on either side of (1 - q) / q = wd."""
    wd, steps = 0.5, 1000
    edge = -math.expm1(-math.log1p(wd) / steps) / wd
    chosen = [readings("g", ONE, HALF, DecayRun(edge * f, wd, steps, coherent=True), False)[1] for f in (0.999, 1.001)]
    assert chosen == [DecayReading.HORIZON, DecayReading.FIXED_POINT]


def test_param_groups_render_a_chosen_reading_only_within_its_range():
    run = RUNS[2]
    name, rule = next(iter(_lazy(run).items()))
    (cross,) = next(r for r in rule.decay_readings if r.reading is rule.decay_reading).holds
    params = {name: torch.zeros(2, requires_grad=True)}

    def groups(ratio, wd=run.weight_decay, steps=run.steps):
        return param_groups(params, {name: rule}, _ratios("depth", ratio), run.lr, 1e-8, base_betas=(0.9, 0.99),
                            base_weight_decay=wd, base_steps=steps)

    assert groups(2.0)[0]["weight_decay"] == run.weight_decay * rule.weight_decay.value(_ratios("depth", 2.0))
    with pytest.raises(DerivationError, match="undetermined in c"):
        groups(2 * cross.crossover)
    for wd, steps in ((2 * run.weight_decay, run.steps), (run.weight_decay, 2 * run.steps), (run.weight_decay, None)):
        with pytest.raises(ValueError, match="chosen for a run"):
            groups(2.0, wd, steps)


def test_a_reading_on_two_axes_holds_on_their_joint_ray():
    """Within the range along each axis alone, outside it on the joint ray: rho (ln X + ln Y) passes the threshold."""
    _, reading, both, _ = readings("g", ONE, Mono.of(depth="-1/2", heads="-1/2"), RUNS[2], False)
    fixed = next(r for r in both if r.reading is reading)
    alone = fixed.holds[0].crossover ** 0.75
    assert fixed.outside({"depth": alone}) is None and fixed.outside({"heads": alone}) is None
    assert fixed.outside({"depth": alone, "heads": alone}) is not None


def test_a_long_horizon_saturates_instead_of_overflowing():
    wd, reading, both, _ = readings("g", ONE, HALF, DecayRun(1e-3, 0.1, 1e7, coherent=True), False)
    assert reading is DecayReading.FIXED_POINT and both[0].holds[0].crossover == math.inf


def test_no_decay_has_one_reading():
    assert readings("g", ONE, HALF, DecayRun(1e-2, 0.0, 100), False)[1:3] == (DecayReading.HORIZON, ())


@pytest.mark.parametrize("run", RUNS)
def test_readings_round_trip_the_rules_data(run):
    d = _derived("deep_alpha_half")
    rules = parameterize(d, ADAM, run=run)
    raw = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 16, "depth": 2},
                                             run=run)))
    assert load_rules(raw).rules == rules


def test_run_is_refused_beside_the_init_radius():
    with pytest.raises(ValueError, match="reading of its own"):
        parameterize(_derived("deep_alpha_half"), ADAM, decay_radius="init", run=RUNS[0])


def test_the_horizon_edge_follows_the_box_bound():
    """The horizon reading holds from the base exactly while (1 - q) / q <= wd, q = (1 - lr wd)^steps (`decay_box`:
    its box U / (wd s) (1 - q) at most the remnant q)."""
    wd, steps = 0.5, 1000
    edge = -math.expm1(-math.log1p(wd) / steps) / wd
    below, above = (DecayRun(edge * f, wd, steps) for f in (0.999, 1.001))
    assert readings("g", ONE, HALF, below, False)[1] is DecayReading.HORIZON
    assert isinstance(readings("g", ONE, HALF, above, False)[0], Undetermined)      # not declared coherent


def test_fixed_point_reading_is_completeps_alpha_half_decay():
    """The papers' alpha = 1/2 decay cells the default reading disagrees with (CompleteP's hidden lr*lambda ~ L^-1/2,
    Complete(d)P's 'Rest' gain row) are the fixed-point reading's, which a large-c coherent run chooses."""
    d = derive(deep_transformer(branch_scale=HALF, biases=True), init_independent_of=("depth",), optimizer=ADAM)
    rules = parameterize(d, ADAM, run=RUNS[2])
    records = {**{("COMPLETEP_ALPHA_HALF", name): claimed for (name, quantity), claimed
                  in ref.COMPLETEP_ALPHA_HALF.items() if quantity == "weight_decay"},
               **{("COMPLETE_D_P_REST_WD_ALPHA_HALF", name): claimed for (name, _), claimed
                  in ref.COMPLETE_D_P_REST_WD_ALPHA_HALF.items()}}
    disputed = [key for key in records if (*key, "weight_decay") in ref.KNOWN_DISAGREEMENTS]
    assert disputed
    for record, name in records:
        assert rules[name].weight_decay == records[record, name], (record, name)
    assert {rules[name].decay_reading for _, name in disputed} == {DecayReading.FIXED_POINT}


def test_unequal_rates_hold_on_the_joint_ray_even_where_one_axis_saturates():
    """A slow axis's crossover past the float range must not hide the fast axis's finite one."""
    run = DecayRun(1e-3, 0.1, 2e5, coherent=True)
    _, reading, both, _ = readings("g", ONE, Mono.of(depth=-1, heads="-1/200"), run, False)
    fixed = next(r for r in both if r.reading is reading)
    crossings = {c.axis: c.crossover for c in fixed.holds}
    assert crossings["heads"] == math.inf and math.isfinite(crossings["depth"])
    assert fixed.outside({"depth": 2 * crossings["depth"]}) is not None
    assert fixed.outside({"depth": crossings["depth"] / 2}) is None


def test_the_horizon_reading_fails_below_its_edge_on_a_smaller_model():
    """Under the horizon reading a smaller model's larger step share lifts the box above the remnant: a run just
    inside the edge at the base is outside it at half the depth."""
    wd, steps = 0.5, 1000
    edge = -math.expm1(-math.log1p(wd) / steps) / wd
    wd_rule, reading, both, _ = readings("g", ONE, HALF, DecayRun(edge * 0.999, wd, steps), False)
    horizon = next(r for r in both if r.reading is reading)
    assert reading is DecayReading.HORIZON and horizon.outside({"depth": 1.0}) is None
    assert horizon.outside({"depth": 0.5}) is not None


def test_coherence_alone_decides_past_the_edge():
    plain, coherent = (readings("g", ONE, HALF, DecayRun(1e-2, 10, 400, coherent=flag), False)[1] for flag in
                       (False, True))
    assert (plain, coherent) == (None, DecayReading.FIXED_POINT)


def test_param_groups_refuse_an_infeasible_decay_step():
    run = RUNS[2]
    name, rule = next(iter(_lazy(run).items()))
    with pytest.raises(DerivationError, match="lr \\* weight_decay"):
        param_groups({name: torch.zeros(2, requires_grad=True)}, {name: rule}, _ratios("depth", 1e-3), run.lr, 1e-8,
                     base_betas=(0.9, 0.99), base_weight_decay=run.weight_decay, base_steps=run.steps)
