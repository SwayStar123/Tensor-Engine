"""Decay readings (`decay_reading`): each group's step share, and the declared run's c choosing between the horizon and
fixed-point readings where the share is below 1, checked against the executed decay recursion (claim `decay_box`)."""
import json
import math
from dataclasses import replace
from fractions import Fraction
from functools import cache

import pytest
import torch

from tensor_engine import (ADAM, SGD, DerivationError, Envelope, Graph, Mono, derive, derive_for, export_rules,
                           load_rules, parameterize)
from tensor_engine.assumptions import DECAY_EQUILIBRIUM
from tensor_engine.decay_reading import (DECAY_BOX, DECAY_EDGE, DECAY_FIXED_POINT, DECAY_HORIZON, DecayReading,
                                         DecayRun, holds_at, readings, step_shares)
from tensor_engine.exponents import ONE, mono_min
from tensor_engine.param_geometry import step_positions
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.primitives.route import Run, executed_steps
from tensor_engine.sde import Undetermined
from tensor_engine.torch_bridge import param_groups
from tensor_engine.validate import _ratios
from tests import references as ref
from tests.derivation_grid import GRAPHS, MATCHED_SCALE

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
    d = _derived("deep_alpha_half") if alpha == Fraction(1, 2) else derive_for(
        deep_transformer(branch_scale=Mono.of(depth=-alpha)), ADAM)
    shares = step_shares(d)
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


@cache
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
                            base_weight_decay=wd, base_steps=steps, stock=True)

    assert groups(2.0)[0]["weight_decay"] == run.weight_decay * rule.weight_decay.value(_ratios("depth", 2.0))
    with pytest.raises(DerivationError, match="undetermined in c"):
        groups(2 * cross.crossover)
    for wd, steps in ((2 * run.weight_decay, run.steps), (run.weight_decay, 2 * run.steps), (run.weight_decay, None)):
        with pytest.raises(ValueError, match="chosen for a run"):
            groups(2.0, wd, steps)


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


@pytest.mark.parametrize("run", RUNS)
def test_a_reading_chosen_at_the_edge_rests_on_its_unit_sizes(run):
    """`readings` places the edge between the horizon and fixed-point readings with ||W_0|| / U at 1 (`DECAY_EDGE`):
    every decaying group's reading states it, and its rule rests on it, exported as such."""
    assert DECAY_EDGE in readings("g", ONE, HALF, run, False)[3]
    d = _derived("deep_alpha_half")
    rules = parameterize(d, ADAM, run=run)
    lazy = [name for name, r in rules.items() if r.step_share is not None and r.step_share != ONE]
    assert lazy and all(DECAY_EDGE in rules[name].assumes for name in lazy)
    raw = export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 16, "depth": 2}, run=run)
    assert all(DECAY_EDGE.name in [s["name"] for s in raw["parameters"][name]["rests_on"]] for name in lazy)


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


def test_coherence_alone_decides_past_the_edge():
    plain, coherent = (readings("g", ONE, HALF, DecayRun(1e-2, 10, 400, coherent=flag), False)[1] for flag in
                       (False, True))
    assert (plain, coherent) == (None, DecayReading.FIXED_POINT)


def test_param_groups_refuse_an_infeasible_decay_step():
    run = RUNS[2]
    name, rule = next(iter(_lazy(run).items()))
    with pytest.raises(DerivationError, match="lr \\* weight_decay"):
        param_groups({name: torch.zeros(2, requires_grad=True)}, {name: rule}, _ratios("depth", 1e-3), run.lr, 1e-8,
                     base_betas=(0.9, 0.99), base_weight_decay=run.weight_decay, base_steps=run.steps, stock=True)


def test_param_groups_read_a_decay_reading_s_range_at_this_build_s_steps():
    """The run record is the base run's; the retention q = (1 - lr wd)^T is this build's: a horizon reading chosen at
    40 steps does not hold over 4e6, given as a pair's second count or by a trainer's rule at a moved D / B."""
    run = RUNS[0]
    name, rule = next(iter(_lazy(run).items()))
    assert rule.decay_reading is DecayReading.HORIZON
    params = {name: torch.zeros(2, requires_grad=True)}

    def groups(steps, rule=rule, **moved):
        return param_groups(params, {name: rule}, {"depth": 1.0, "width": 1.0, **moved}, run.lr, 1e-8,
                            base_betas=(0.9, 0.99), base_weight_decay=run.weight_decay, base_steps=steps, stock=True)

    trainer = Run(Fraction(int(run.steps)), math.floor)
    for steps in (run.steps, (run.steps, run.steps), trainer):
        assert groups(steps)[0]["weight_decay"] == run.weight_decay
    assert groups((run.steps, run.steps), tokens=1e5)[0]["weight_decay"] == run.weight_decay
    for steps, moved in (((run.steps, 1e5 * run.steps), {}), (trainer, {"tokens": 1e5})):
        with pytest.raises(DerivationError, match="undetermined in c"):
            groups(steps, **moved)
    with pytest.raises(DerivationError, match="executed steps at the target are not derived"):
        groups(run.steps, tokens=1e5)
    assert rule.step_positions == {"batch"} and groups(trainer, width=2.0)[0]["weight_decay"] == run.weight_decay
    with pytest.raises(DerivationError, match=r"tokens per optimizer step move along \['seq'\]"):
        groups(trainer, seq=4.0, rule=replace(rule, step_positions=frozenset({"seq"})))
    with pytest.raises(DerivationError, match=r"tokens per optimizer step may move along \['width'\]"):
        groups(trainer, width=2.0, rule=replace(rule, step_positions=None))     # not rendered: any axis
    assert groups((run.steps, run.steps), seq=4.0)[0]["weight_decay"] == run.weight_decay


def test_every_rule_carries_the_runs_tokens_per_step_not_its_own_uses():
    """A head reading one vector per example (after pooling) has per-step uses B, the body B seq: the tokens per step
    are the run's, so the head's rule names seq too, and its decay steps refuse a Run moving seq."""
    g = Graph()
    x = g.input("x", g.dim("in"))
    body = g.linear(x, g.dim("d", width=1), "W", uses=Mono.of(seq=1))
    g.loss(g.linear(body, g.dim("out"), "V"))
    rules = parameterize(derive_for(g, ADAM), ADAM)
    assert rules["V"].step_positions == rules["W"].step_positions == {"batch", "seq"}
    assert "move along ['seq']" in executed_steps({}, {"seq": 4}, Run(Fraction(40), math.floor),
                                                  rules["V"].step_positions)


@pytest.mark.parametrize("case", ["patches", "mixed", "written", "untyped", "heads", "envelope"])
def test_a_feature_dim_a_parameter_is_broadcast_over_decides_the_tokens_per_step_or_refuses(case):
    """A bias broadcast over input patches the graph declares no positions: whether they are tokens is undecided (a
    token-mixing gain over them, or a dim a token-mixing linear writes on their axis, too), so a Run moving them
    refuses. A projection followed by pooling alone does not establish heads (one input id makes the same graph a
    learned token table); paired coverage and an explicit budget identify them. An envelope count is undecided."""
    g = Graph(paired_features=True)
    patches, c = g.dim("patches", patches=1), g.dim("c", width=1)
    if case in ("untyped", "heads", "envelope"):
        h = g.linear(g.input("x", g.dim("in")), (patches, c), "W")
    else:
        h = g.input("x", (patches, c), encoding="dense")
    if case == "mixed":
        h = g.gain(h, "mix", (patches, c))
    rows = g.dim("q", patches=1) if case == "written" else patches
    if case == "written":
        h = g.linear(h, (rows, c), "mix")
    h = g.bias(h, "b", dims=(c,))
    if case in ("heads", "envelope"):
        g.loss(g.contract(h, h, c, "scores"))
    else:
        g.loss(g.linear(g.feature_reduce(h, (rows,), (c,), "pool", "mean", (-2,), False), g.dim("out"), "V"))
    if case == "envelope":
        h.producer.attrs["uses"] = mono_min([Mono.of(batch=1), Mono.of(seq=1)])
    positions = step_positions(g)
    assert positions == ({"batch"} if case == "heads" else None)
    moved = executed_steps({}, {"patches": 4}, Run(Fraction(40), math.floor), positions)
    assert (moved == (40, 40)) if case == "heads" else "may move along ['patches']" in moved


@pytest.mark.parametrize("normalized", [False, True], ids=["fixed-action", "normalized"])
def test_param_groups_refuse_a_run_whose_tokens_per_step_move_along_the_graphs_positions(normalized):
    """With the graph, a Run's T = D / B misses a move of the positions per example: refused there, a width move and
    each build's own steps admitted."""
    run = RUNS[0]
    positions = Mono.of(seq=1)
    assert step_positions(deep_transformer(branch_scale=HALF, positions=positions)) == {"batch", "seq"}
    # Both blocks are position-wise: a mixing step would refuse the seq move before reading the run's steps.
    g = Graph(positions=positions)
    if normalized:
        width = g.dim("d", width=1)
        h = g.stream(g.linear(g.input("x", g.dim("in")), width, "embed"), "stream", depth=Mono.of(depth=1))
        branch = g.linear(g.norm(h, "ln"), width, "W")
    else:
        width = g.dim("d")
        x = g.linear(g.input("x", g.dim("in", width=1), encoding="dense"), width, "embed")
        h = g.stream(x, "stream", depth=Mono.of(depth=1))
        # Keep the block's P_eff fixed: the tested move is the run's, not an lr crossover.
        branch = g.linear(h, width, "W", positions=ONE)
    g.loss(g.linear(g.residual(h, branch, "res", scale=HALF), g.dim("out"), "V"))
    d = derive_for(g, ADAM)
    name, rule = next((n, r) for n, r in parameterize(d, ADAM, run=run).items() if r.decay_reading is not None)
    params = {name: torch.zeros(*[2] * len(d.graph.params[name].shape), requires_grad=True)}
    trainer = Run(Fraction(int(run.steps)), math.floor)

    def groups(steps, **moved):
        return param_groups(params, {name: rule}, {"depth": 1.0, "width": 1.0, "seq": 1.0, **moved}, run.lr, 1e-8,
                            base_betas=(0.9, 0.99), base_weight_decay=run.weight_decay, base_steps=steps,
                            optimizer=ADAM, graph=d.graph)

    with pytest.raises(DerivationError, match=r"tokens per optimizer step move along \['seq'\]"):
        groups(trainer, seq=4.0)
    for steps, moved in ((trainer, {"width": 2.0}), ((run.steps, run.steps), {"seq": 4.0})):
        assert groups(steps, **moved)[0]["weight_decay"] == run.weight_decay


def test_the_range_reads_the_actual_share_and_recurrence():
    """An envelope share min(X^-1, Y^-1) at X = Y = 2 is 1/2, not the per-axis product 1/4: the coherent fixed-point
    group at base lr 0.1, wd 1, 20 steps renders lr wd 0.05, retention 0.95^20 below its box's share 1 - q, so it holds;
    the horizon reading at the same share holds where the remnant still leads (2 steps), and the fixed-point one fails
    where its decay has not acted (lr wd 0.005)."""
    share = Mono.of(depth=-1)
    envelope = mono_min([share, Mono.of(heads=-1)]).value({"depth": 2.0, "heads": 2.0})
    assert envelope == 0.5
    assert holds_at(DecayReading.FIXED_POINT, envelope, 0.1, 0.1, 0.5, 20)
    assert holds_at(DecayReading.HORIZON, envelope, 0.1, 0.1, 1.0, 2)
    assert not holds_at(DecayReading.FIXED_POINT, 0.05, 0.1, 0.1, 0.05, 20)


def test_the_fixed_point_reading_drops_the_equilibrium_premise():
    """A coherent learned part has K_a = (1 + a) / (1 - a): the fixed-point reading states its own premise instead of
    `decay equilibrium`; the horizon reading keeps it, with its objective stated."""
    large, small = _lazy(RUNS[2]), _lazy(RUNS[0])
    assert all(DECAY_FIXED_POINT in r.assumes and DECAY_EQUILIBRIUM not in r.assumes for r in large.values())
    assert all(DECAY_HORIZON in r.assumes and DECAY_EQUILIBRIUM in r.assumes for r in small.values())


def test_coherent_must_be_a_bool():
    with pytest.raises(TypeError, match="bool"):
        DecayRun(1e-2, 10, 400, coherent="false")


def test_a_run_is_refused_beside_batch_and_duration_schedules():
    with pytest.raises(ValueError, match="schedules"):
        parameterize(_derived("deep_alpha_half"), ADAM, training=MATCHED_SCALE, run=RUNS[0])


def test_unequal_tied_shares_and_an_unled_forward_are_undetermined():
    """One decay coefficient cannot serve uses with unequal shares (a tied embedding read as its readout); a use whose
    forward does not carry the parameter's own init has no stored scale to read the share against."""
    tied = step_shares(_derived("deep_modern_tied_pos"))["embed"]
    assert isinstance(tied, Undetermined) and "unequal" in tied.reason
    unled = [s for s in step_shares(_derived("deep_normalized_alpha_half")).values() if isinstance(s, Undetermined)]
    assert unled and all("does not carry its own init apart from other terms" in s.reason for s in unled)
    rules = parameterize(_derived("deep_modern_tied_pos"), ADAM, run=RUNS[2])
    assert isinstance(rules["embed"].weight_decay, Undetermined)
    assert parameterize(_derived("deep_modern_tied_pos"), ADAM, run=RUNS[0])["embed"].decay_reading \
        is DecayReading.HORIZON


def test_a_nonzero_bias_added_to_a_larger_input_reads_its_own_stored_scale():
    """y = x + b with x = Theta(1): the share is b's step over b's init, not over y."""
    d = _derived("mlp2_unitbias")
    shares = step_shares(d)
    for name in ("b_in", "b_h1", "b_out"):
        assert d.params[name].sigma is not None
        assert shares[name] == d.params[name].mu - d.params[name].sigma, name


def test_an_envelope_share_is_rendered_at_its_actual_value():
    """MoE W_down's share is an envelope (min(1, granularity^-1/2 n^1/2)): `param_groups` reads its value at the
    rendered sizes, so a coherent fixed-point group renders where `holds_at` at that value says it holds and is refused
    where it says it does not."""
    run = DecayRun(1e-2, 10, 400, coherent=True)
    rule = parameterize(_derived("moe"), ADAM, run=run)["W_down"]
    # its eps's selection tail is not under test: unlocated on a graph recording no positions per step
    # (`route.SelectionTail`), it refuses any move of N, granularity's included
    rule = replace(rule, past_crossover=tuple(p for p in rule.past_crossover if p.tail is None))
    assert rule.decay_reading is DecayReading.FIXED_POINT and isinstance(rule.step_share, Envelope)
    params = {"W_down": torch.zeros(2, requires_grad=True)}
    found = []
    for ratio in (4.0, 1e6):
        ratios = _ratios("granularity", ratio)
        lr, wd = run.lr * rule.lr.value(ratios), run.weight_decay * rule.weight_decay.value(ratios)
        inside = holds_at(rule.decay_reading, min(1.0, rule.step_share.value(ratios)), lr, run.lr, wd, run.steps)
        # W_down's lr envelope moves apart along granularity alone (`exponents.moved` refuses it): read every
        # coefficient normalised at the base, as `GraphModel` does, since the share's range is under test
        kw = dict(base_betas=(0.9, 0.99), base_weight_decay=run.weight_decay, base_steps=run.steps,
                  moving=lambda value, ratios, what: value, stock=True)
        found.append(inside)
        with pytest.raises(DerivationError, match=r"tokens per optimizer step may move along \['granularity'\]"):
            param_groups(params, {"W_down": rule}, ratios, run.lr, 1e-8, **kw)
        kw["base_steps"] = (run.steps, run.steps)
        if inside:
            assert param_groups(params, {"W_down": rule}, ratios, run.lr, 1e-8, **kw)[0]["weight_decay"] == wd
        else:
            with pytest.raises(DerivationError, match="fixed_point reading does not hold"):
                param_groups(params, {"W_down": rule}, ratios, run.lr, 1e-8, **kw)
    assert found == [True, False]       # both branches exercised: the far size leaves the reading's range


def test_an_undetermined_share_round_trips_and_holds_only_at_the_base():
    d = _derived("deep_modern_tied_pos")
    rules = parameterize(d, ADAM, run=RUNS[0])
    raw = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 16, "depth": 2,
                                                                                   "positions": 16}, run=RUNS[0])))
    assert load_rules(raw).rules == rules and isinstance(rules["embed"].step_share, Undetermined)
    params = {"embed": torch.zeros(2, requires_grad=True)}
    kw = dict(base_betas=(0.9, 0.99), base_weight_decay=RUNS[0].weight_decay, base_steps=RUNS[0].steps, stock=True)
    param_groups(params, {"embed": rules["embed"]}, _ratios("depth", 1.0), RUNS[0].lr, 1e-8, **kw)
    with pytest.raises(DerivationError, match="only the base build"):
        param_groups(params, {"embed": rules["embed"]}, _ratios("depth", 2.0), RUNS[0].lr, 1e-8, **kw)
