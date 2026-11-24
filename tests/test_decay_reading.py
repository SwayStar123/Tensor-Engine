"""Decay readings (`decay_reading`): each group's step share, and the declared run's c choosing between the horizon and
fixed-point readings where the share is below 1, checked against the executed decay recursion (claim `decay_box`)."""
import json
import math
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
# runs on either side of every band of `readings` at base lr 1e-2 (c = 0.04, 1, 40)
RUNS = (DecayRun(1e-2, 0.1, 40), DecayRun(1e-2, 0.25, 400), DecayRun(1e-2, 10, 400))


@cache
def _derived(name, optimizer=ADAM):
    return derive_for(GRAPHS[name](), optimizer)


@pytest.mark.parametrize("name", sorted(GRAPHS))
def test_step_share_is_at_most_one_and_one_for_a_zero_init(name):
    d = _derived(name)
    for param, share in step_shares(d).items():
        assert share.le(ONE), (param, share)
        if d.params[param].sigma is None:
            assert share == ONE, param


def test_alpha_one_blocks_step_their_stored_size():
    """At alpha = 1 a block's step moves its use's output by what it stores (one copy is not lazy), so no group has
    a share below 1; alpha = 1/2 makes the block matrices' and pre-norm gains' L^-1/2 of it."""
    assert set(step_shares(derive_for(deep_transformer(), ADAM)).values()) == {ONE}
    assert any(share != ONE for share in step_shares(_derived("deep_alpha_half")).values())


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
    """Small c keeps the horizon reading's lr wd ~ X^0; c inside the band is undetermined in c, never a default; large
    c takes lr wd ~ step share, whose rule is the horizon one times the share."""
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


@pytest.mark.parametrize("run", [DecayRun(1e-2, 0.25, 400), DecayRun(1e-2, 2.0, 400)])
def test_horizon_crossover_is_where_the_attained_box_meets_the_remnant(run):
    """A constant step attains the box (`decay_box`'s sharpness); under the horizon reading (lr ~ X^-rho, lr wd fixed)
    the learned part equals the remnant at the recorded crossover."""
    rule = next(iter(_lazy(run).values()))
    horizon = next(r for r in rule.decay_readings if r.reading is DecayReading.HORIZON)
    (cross,) = horizon.holds
    rho = -float(rule.step_share.get(cross.axis))
    d = run.lr * run.weight_decay
    remnant, learned = _decay(run.lr * cross.crossover ** -rho, d, int(run.steps), 1.0)
    assert learned == pytest.approx(remnant, rel=run.horizon * d)      # e^-c against (1 - d)^steps


def test_fixed_point_holds_its_coherent_box_below_its_crossover():
    """Below the recorded crossover the fixed-point reading's (lr, lr wd ~ X^-rho) remnant is below even the coherent
    learned part it holds; past the crossover far enough it is not (the crossover is conservative, not vacuous)."""
    run = RUNS[2]
    rule = next(iter(_lazy(run).values()))
    fixed = next(r for r in rule.decay_readings if r.reading is DecayReading.FIXED_POINT)
    (cross,) = fixed.holds
    rho = -float(rule.step_share.get(cross.axis))
    d = run.lr * run.weight_decay
    for ratio in (1.0, cross.crossover):
        remnant, learned = _decay(run.lr * ratio ** -rho, d * ratio ** -rho, int(run.steps), 1.0)
        assert remnant < learned, ratio
    far = 1e3 * cross.crossover
    remnant, learned = _decay(run.lr * far ** -rho, d * far ** -rho, int(run.steps), 1.0)
    assert remnant > learned


def test_param_groups_render_a_chosen_reading_only_within_its_range():
    run = RUNS[2]
    name, rule = next(iter(_lazy(run).items()))
    (cross,) = next(r for r in rule.decay_readings if r.reading is rule.decay_reading).holds
    params = {name: torch.zeros(2, requires_grad=True)}
    kw = dict(base_eps=1e-8, base_betas=(0.9, 0.99))
    within = param_groups(params, {name: rule}, _ratios("depth", 2.0), run.lr, base_weight_decay=run.weight_decay, **kw)
    assert within[0]["weight_decay"] == run.weight_decay * rule.weight_decay.value(_ratios("depth", 2.0))
    with pytest.raises(DerivationError, match="undetermined in c"):
        param_groups(params, {name: rule}, _ratios("depth", 2 * cross.crossover), run.lr,
                     base_weight_decay=run.weight_decay, **kw)
    with pytest.raises(ValueError, match="chosen for another run"):
        param_groups(params, {name: rule}, _ratios("depth", 2.0), run.lr, base_weight_decay=2 * run.weight_decay, **kw)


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


def test_band_edges_follow_the_box_bound():
    """The horizon reading holds from the base exactly while c <= ln(1 + wd) (`decay_box`: box U / (wd s) times
    e^c - 1 at most the remnant)."""
    wd, steps = 0.5, 1000
    edge = math.log1p(wd)
    below, above = (DecayRun(edge / (wd * steps) * f, wd, steps) for f in (0.999, 1.001))
    assert readings("g", ONE, HALF, below, False)[1] is DecayReading.HORIZON
    assert readings("g", ONE, HALF, above, False)[1] is not DecayReading.HORIZON


def test_fixed_point_reading_is_completeps_alpha_half_decay():
    """The papers' alpha = 1/2 decay cells the default reading disagrees with (CompleteP's hidden lr*lambda ~ L^-1/2,
    Complete(d)P's 'Rest' gain row) are the fixed-point reading's, which a large-c run chooses."""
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
