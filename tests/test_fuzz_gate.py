"""The fuzzer's mismatch gate (experiments/fuzz/gate.py) and its planted-mutant power (experiments/fuzz/mutants.py).

The statistic is checked on synthetic slopes against its null (pure seed noise fires at most at the stated level; a
persistent offset fires; a finite-size bias leaves its linear residual), the sequential looks, the calibrated band on
the held-out conformance cases at fresh seeds (its run-level false-positive rate's upper bound against a ceiling, and
the fraction of quantities it resolves), and the power on planted mutants (recovered at their footprint).
"""
import dataclasses
import math
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
from scipy.stats import binom, binomtest

from experiments.fuzz import gate, mutants
from experiments.fuzz.gate import CALIBRATED, SlopeStat
from experiments.fuzz.graphs import OPTIMIZERS
from experiments.release import coord
from tensor_engine import Graph, Mono, crossover, derive_for, onset, solve, validate
from tensor_engine.bounds import LOWER, UPPER
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.crossover import LOWERS
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import mlp, readout_into_stack
from tensor_engine.objectives import CROSS_ENTROPY
from tests.test_crossovers import _floored

pytestmark = pytest.mark.usefixtures("one_thread")

RATIOS = gate.extended((1, 2, 4))
SEEDS = gate.LOOKS[-1]
# Chosen before the held-out half was measured at fresh seeds: the least fraction of observable quantities a run set
# must resolve (the calibration half resolves 0.97). Its fires are allowed up to `gate.admitted`.
RESOLVED_FLOOR = 0.8


def synthetic(rng, profile, sd, seeds=SEEDS, ratios=RATIOS) -> SlopeStat:
    """A quantity along width whose engine exponent is 0 and whose per-seed log RMS is ``profile`` (one value per
    ratio) plus N(0, sd) at each ratio."""
    logs = np.asarray(profile, dtype=float) + sd * rng.standard_normal((seeds, len(ratios)))
    x = tuple(np.log(np.array(ratios, dtype=float)))
    return SlopeStat("forward", "x", 1, tuple(ratios), x, 0.0, tuple(map(tuple, np.exp(logs))), axis="width",
                     optimizer="adam")


def slope(offset, ratios=RATIOS):
    return offset * np.log(np.array(ratios, dtype=float))


def resolved(verdicts) -> float:
    observable = [v for v in verdicts if v.verdict != "unobservable"]
    return sum(v.verdict in ("agree", "mismatch") for v in observable) / len(observable)


# ----- the statistic on synthetic slopes ------------------------------------------------------------------------------

def test_the_estimate_is_the_slope_of_a_power_law_and_ignores_its_constant():
    rng = np.random.default_rng(5)
    for ratios in (RATIOS, (2, 8, 32), (1, 4, 16, 64)):
        s = synthetic(rng, 3.0 + slope(0.37, ratios), 0.0, ratios=ratios)
        assert s.estimates() == pytest.approx(np.full(SEEDS, 0.37))


def test_the_statistic_is_validate_s_own_at_the_same_seeds():
    """`gate.slopes` on a measured graph: each quantity it judges (`gate.QUANTITIES`) has the engine slope and seed-mean
    slope of `validate.conformance` at the same seeds and step (its mean per-seed slope, `Check.measured`), its side and
    floor the check's and its shift its step-1 reading's crossovers' range on these ratios (`gate._shift`,
    `step_reach`)."""
    base = {"in": 16, "hidden": 32, "out": 16}
    stats = gate.slopes(mlp, ADAM, "width", ratios=RATIOS, looks=(3,), steps=(1,), base=base, batch=2, seq=2)
    checks = {(c.quantity, c.name): c for c in validate.conformance(mlp(), ADAM, "width", RATIOS, base, seeds=3,
                                                                     batch=2, seq=2) if c.quantity in gate.QUANTITIES}
    reached, sampled = gate.step_reach(gate.judged(mlp(), ADAM, base, {}, batch=2, seq=2)[1], ADAM, "width", 1)
    compared = [s for s in stats if s.reason is None]
    assert {(s.quantity, s.name) for s in compared} == set(checks)
    assert any(s.shift != (0.0, 0.0) for s in compared)       # a crossover reaches some row
    for s in compared:
        c = checks[s.quantity, s.name]
        shift = gate._shift(reached.get((s.quantity, s.name), ()), RATIOS, s.x, sampled)
        assert (s.engine, s.side, s.shift, s.floor) == (c.engine, c.side, shift, c.floor), (s, c)
        assert s.measured == pytest.approx(c.measured, abs=1e-12), (s, c)


def test_a_trained_crossover_absent_at_step_one_does_not_hide_a_step_one_miss():
    """readout_into_stack under SGD along its inner width: the trained reading's crossover lowers merge's change, the
    step-1 reading (its step-1 updates) has none. Step 1 is judged at its own reading, so a slope under the exponent
    fires there; at the trained reading's range the same slope would be unresolved or agree."""
    d = derive_for(readout_into_stack(), SGD)
    key = ("delta", "merge")
    trained, first = (gate.step_reach(d, SGD, "inner", step)[0].get(key, ()) for step in (2, 1))
    assert any(r.direction == LOWERS for r in trained) and not any(r.direction == LOWERS for r in first)
    x = tuple(np.log(np.array(RATIOS, dtype=float)))
    rng = np.random.default_rng(4)
    stat = dataclasses.replace(synthetic(rng, slope(-0.5), 0.02), quantity="delta", name="merge")
    at = {step: dataclasses.replace(stat, shift=gate._shift(reach, RATIOS, x, False))
          for step, reach in ((1, first), (2, trained))}
    assert at[1].shift[0] == 0 and at[2].shift[0] < 0
    assert CALIBRATED.judge([at[1]])[0].verdict == "mismatch"
    assert CALIBRATED.judge([at[2]])[0].verdict != "mismatch"


@pytest.mark.parametrize("cycle", [False, True])
def test_a_reach_read_off_sampled_hops_leaves_the_shift_unresolved(cycle):
    """A lowering identity reach (a cycle's or not) of a derivation that read hops sampled
    (`crossover.CYCLE_PERSISTS`, which no verdict states): no range, so a slope its derived range fires on is
    unresolved; so is a row no crossover reaches (that none does rests on the sample too)."""
    found = crossover.Crossover("t", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (), 0.5, 2,
                                None, (), True)
    reach = (crossover.Reach(found, crossover.LOWERS, Fraction(1), cycle=cycle),)
    x = tuple(np.log(np.array(RATIOS, dtype=float)))
    derived = gate._shift(reach, RATIOS, x, False)
    assert all(map(math.isfinite, derived)) and gate._shift((), RATIOS, x, False) == (0.0, 0.0)
    sampled = gate._shift(tuple(dataclasses.replace(r, sampled=True) for r in reach), RATIOS, x, True)
    assert sampled == gate._shift((), RATIOS, x, True) == (-math.inf, math.inf)
    stat = synthetic(np.random.default_rng(4), slope(-5.0), 0.02)
    verdicts = [CALIBRATED.judge([dataclasses.replace(stat, shift=shift)])[0].verdict for shift in (derived, sampled)]
    assert verdicts == ["mismatch", "unresolved"]


def test_a_refused_step_one_reading_takes_the_held_readings_reach_and_premise(monkeypatch):
    """Where step 1's own reading refuses, `validate._checks` compares the held reading's other rows: `step_reach`
    gives that reading's reach and whether it read hops sampled (planted on `solve._reach`), not an empty reach
    without a premise."""
    reach = solve._reach

    def sampled_reach(d, axis):
        found = reach(d, axis)
        return found._replace(stated=(*found.stated, crossover.CYCLE_PERSISTS))

    def refused(*args):
        raise validate.UNSOLVED[0]("planted: the step-one reading refuses")
    monkeypatch.setattr(solve, "_reach", sampled_reach)
    monkeypatch.setattr(validate, "first_step_reading", refused)
    _, d = gate.judged(mlp(), ADAM, {"in": 16, "hidden": 32, "out": 16}, {}, batch=2, seq=2)
    reached, sampled = gate.step_reach(d, ADAM, "width", 1)
    assert reached and reached == validate.held_reading(d).crossover_reach("width") and sampled


@pytest.mark.parametrize("sampling", ["step one", "derivation"])
def test_a_steps_rows_carry_the_sampled_premise_of_the_reading_their_reach_comes_from(monkeypatch, sampling):
    """`gate.slopes` on mlp, whose step-3 reading is its derivation and whose step-1 reading is its own
    (`step_reach`), with one of them reading its hops sampled (`crossover.CYCLE_PERSISTS`, planted on `solve._reach`):
    every compared row of that step is unresolved on both sides, a row no crossover reaches included, and the other
    step's rows keep their derived ranges (a step-1 reading made after the derivation's reach was read does not
    inherit its reach statements, `solve.Memo`)."""
    marked, derived = set(), []
    reach, judged, compared_reading = solve._reach, gate.judged, validate.compared_reading

    def sampled_reach(d, axis):
        found = reach(d, axis)
        if id(d) not in marked:
            return found
        rows = {key: tuple(dataclasses.replace(r, sampled=True) for r in rs) for key, rs in found.rows.items()}
        return crossover.Reached(rows, (*found.stated, crossover.CYCLE_PERSISTS))

    def judged_marking(*args, **kwargs):
        graph, d = judged(*args, **kwargs)
        derived.append(d)
        if sampling == "derivation":
            marked.add(id(d))
            d.crossover_reach("width")      # read before the step-1 reading is made
        return graph, d

    def first_marking(d, optimizer=None, *, first_pass):
        found = compared_reading(d, optimizer, first_pass=first_pass)
        if sampling == "step one" and optimizer is not None:
            marked.add(id(found))
        return found

    monkeypatch.setattr(solve, "_reach", sampled_reach)
    monkeypatch.setattr(gate, "judged", judged_marking)
    monkeypatch.setattr(validate, "compared_reading", first_marking)
    stats = gate.slopes(mlp, ADAM, "width", ratios=RATIOS, looks=(3,), steps=(1, 3),
                        base={"in": 16, "hidden": 32, "out": 16}, batch=2, seq=2)
    sampled_step = 1 if sampling == "step one" else 3
    (d,) = derived
    assert validate.held_reading(d) is d
    for step in (1, 3):
        reached, sampled = gate.step_reach(d, ADAM, "width", step)
        compared = [s for s in stats if s.step == step and s.reason is None]
        assert compared and sampled == (step == sampled_step)
        if sampled:
            assert all(s.shift == (-math.inf, math.inf) for s in compared)
            assert any((s.quantity, s.name) not in reached for s in compared)     # no reach, unresolved all the same
        else:
            assert all(s.shift == gate._shift(reached.get((s.quantity, s.name), ()), RATIOS, s.x, False)
                       for s in compared)
            assert any(all(map(math.isfinite, s.shift)) for s in compared)


def _routed_write() -> Graph:
    """A growing top-1 MoE, whose route re-selects (its held reading is not its derivation), then a zero-init dense
    write, whose forward rows read its update's sign coherence (an identity crossover lowering them)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    experts, ff, topk = g.dim("experts", base_size=1, width=1), g.dim("ff", width=1), g.dim("topk", base_size=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    scores = g.act(g.linear(x, experts, "gate"), "sigmoid", "scores")
    hidden = g.act(g.grouped(x, experts, ff, "expert_up"), "relu", "expert_hidden")
    h = g.add(h, g.route(scores, g.grouped(hidden, experts, d, "expert_down"), experts, topk, "routed"), "res")
    up = g.act(g.linear(g.norm(h, "ln2"), ff, "up"), "relu")
    h = g.add(h, g.linear(up, d, "down", zero_init=True), "write")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


ROUTED_BASE = {"vocab": 16, "d_model": 16, "experts": 4, "ff": 16, "topk": 1}
WRITE = ("forward", "write")


@pytest.mark.parametrize("step", [1, 3])
def test_a_readings_forward_rows_take_the_reach_of_the_reading_they_are_compared_with(step):
    """The step's reading (`step_reach`, `validate.compared_reading`): its forward rows' reach is the probe of the
    reading they are compared with, its change rows' that of the evaluation they come from, its premises stated on the
    reading. Step 1's forward is measured at init (`onset.init_reading`: down exactly zero), whose probe in the limit
    reaches no forward row; a later step's is the derivation's, whose sweep's sign-coherence crossover lowers the write
    below the grid: there the gate's range and the coordinate check's law are derived (1e2cd51: mixed, unbounded)."""
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    reading = validate.compared_reading(d, ADAM if step == 1 else None, first_pass=step == 1)
    assert reading is not d
    reached, sampled = reading.crossover_reach("width"), crossover.CYCLE_PERSISTS in reading.reach_stated("width")
    assert crossover.CROSSOVER_PROBE in reading.reach_stated("width") and "width" not in d.memo.reach
    assert gate.step_reach(d, ADAM, "width", step) == (reached, sampled)
    parent, evaluation = reading.reach_on
    own, theirs = parent.crossover_reach("width"), evaluation.crossover_reach("width")
    assert {key: found for key, found in reached.items() if key[0] == "forward"} == {
        key: found for key, found in own.items() if key[0] == "forward"}
    assert {key: found for key, found in reached.items() if key[0] == "delta"} == {
        key: found for key, found in theirs.items() if key[0] == "delta"}
    if step == 1:
        init = onset.init_reading(d)
        assert parent.limit_axes == init.limit_axes == {"zero[down]"} and reading.forward == init.forward
        assert not any(key[0] == "forward" for key in reached) and WRITE in d.crossover_reach("width")
        return
    x = tuple(np.log(np.array(RATIOS, dtype=float)))
    low, high = gate._shift(reached[WRITE], RATIOS, x, sampled)
    assert math.isfinite(low) and low < 0 and high == 0
    assert coord.row_law(reached[WRITE])[0] == LOWERS and coord.row_law(reached[WRITE])[3] is None
    assert [(r.direction, r.crossover.crossover < RATIOS[0]) for r in reached[WRITE]] == [(LOWERS, True)]
    assert parent is d


def test_an_init_measured_forward_row_is_judged_at_the_init_readings_reach():
    """`gate.slopes` on the routed write at step 1: its forward is measured before any step, down exactly zero, so the
    write's statistic carries the init reading's range (none reaches it: two-sided), not the trained derivation's
    sign-coherence allowance below its exponent (2da2c04: a negative allowance that could hide a miss)."""
    stats = gate.slopes(_routed_write, ADAM, "width", ratios=RATIOS, looks=(3,), steps=(1,), base=ROUTED_BASE,
                        batch=2, seq=4)
    (write,) = (s for s in stats if (s.quantity, s.name) == WRITE)
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    assert write.reason is None and write.shift == (0.0, 0.0)
    assert gate._shift(d.crossover_reach("width")[WRITE], RATIOS, write.x, False)[0] < 0
    init = onset.init_reading(d)
    assert write.shift == gate._shift(init.crossover_reach("width").get(WRITE, ()), RATIOS, write.x, False)
    assert write.engine == pytest.approx(float(init.forward["write"].at({"width": Fraction(1)})))


def test_the_coordinate_check_reads_an_init_measured_forward_row_off_the_init_reading():
    """`coord.criteria` on the routed write's held reading (`coord.reading`; `coord.measure` reads the forward at
    init): the write's forward row takes its exponent and law from the init reading (`coord.compared`), whose probe
    reaches it with nothing, so it is two-sided, not from the trained derivation, whose sign-coherence crossover lowers
    it (2da2c04: one-sided, its law fitted to init data)."""
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    held = validate.held_reading(d)
    widths = (16, 32, 64)
    rng = np.random.default_rng(0)
    rms = {width: {WRITE: list(1 + 0.01 * rng.standard_normal(3))} for width in widths}
    (row,) = coord.criteria("engine", held, widths, rms, coord.STEPS)
    assert (row["direction"], row["crossovers"]) == (None, [])
    assert coord.row_law(held.crossover_reach("width")[WRITE])[0] == LOWERS
    init = onset.init_reading(d)
    assert WRITE not in init.crossover_reach("width")
    assert row["predicted"] == pytest.approx(float(init.forward["write"].at({"width": Fraction(1)})))
    assert coord.compared(held).forward == init.forward != held.forward


def test_the_init_readings_crossovers_are_the_limits():
    """The routed write's init reading lists its crossovers in its zero-init limit: none along the limit's own axis,
    and none of the forward rule of ``down``, which vanishes there, on any row (9c2b810: listed on write, ln_f and head,
    which the trained derivation's listing reaches through it)."""
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    init = onset.init_reading(d)

    def down(of) -> set:
        return {key for key, found in of.crossovers.items()
                if any((c.tensor, c.quantity) == ("down", "forward") for c in found)}
    assert init.limit_axes and init.forward["down"] is None
    assert not any(c.axis in init.limit_axes for found in init.crossovers.values() for c in found)
    assert {("forward", name) for name in ("write", "ln_f", "head")} <= down(d) and not down(init)


NO_LIMIT_WHY = "the row has no limit as its zero-init parameters vanish"


REFUSED_INIT = "its init reading is refused: zn: its divisor's moment vanishes"


def test_the_gate_reads_each_row_of_a_refused_init_reading_undetermined_at_the_init_scale():
    """`gate.slopes` at the fuzz runs' init gradient scale on a graph whose init reading is refused (`NoLimit`): each
    forward, gradient, parameter and eps row is unresolved, by the refusal or as a structural zero, none a failure
    (a9e953e: the case raised, a failure record losing every row)."""
    stats = gate.slopes(partial(_floored, zero_normed=True), ADAM, "width", ratios=RATIOS, looks=(2,), steps=(1,),
                        base={"d_model": 16, "vocab": 32}, batch=2, seq=2, gradient_scale="init")
    read = {"forward", "grad", "param", "damped"}
    assert {s.quantity for s in stats if s.reason and REFUSED_INIT in s.reason} == read
    for s in stats:
        assert not s.failed, s
        if s.quantity in read:
            assert REFUSED_INIT in s.reason or s.reason.startswith("structural zero the engine predicts"), s


def test_a_refused_init_reading_sizes_no_row_on_its_first_gradient():
    """`validate.conformance` on that graph at the init scale: each row sized on a parameter's first gradient (its own
    and whole first update, its eps) is undetermined with the refusal (6bcbedc: an eps row went on to the checks of a
    determined gradient, stopping here at its executed branch's)."""
    checks = validate.conformance(_floored(zero_normed=True), ADAM, "width", RATIOS, {"d_model": 16, "vocab": 32},
                                  gradient_scale="init", batch=2, seq=2, seeds=2)
    sized = [c for c in checks if c.quantity in ("own", "update", "damped")]
    assert {(c.quantity, c.name) for c in sized} >= {(q, "z") for q in ("own", "update", "damped")}
    for c in sized:
        assert math.isnan(c.engine) and REFUSED_INIT in c.undetermined, c


def test_evidence_changing_no_record_reuses_the_derivations_first_step_reading():
    """Two measurement blocks of one derivation whose runs' evidence changes no crossover record read one memoised
    first-step reading (3a7791f: each block evaluated a fresh copy's and kept it in the shared memo):
    `validate._evidenced` is then the derivation itself."""
    base = {"d_model": 16, "vocab": 32}
    graph, d = gate.judged(_floored(), ADAM, base, {}, batch=2, seq=2)
    for block in range(2):
        validate.conformance(graph, ADAM, "width", RATIOS, base, batch=2, seq=2, seeds=2, seed_offset=2 * block,
                             derivation=d)
    assert [key[:2] for key in d.memo.orders if key[0] == "first step"] == [("first step", ADAM)]
    assert validate._evidenced(d, validate.Executed((0.0, 1.0), ADAM, True)) is d


def test_a_row_with_no_limit_is_mixed_alone(monkeypatch):
    """A change row of the routed write's init reading planted with no limit as ``down`` vanishes (on the reading and
    its probes' sweeps): every crossover it lists reaches it mixed, and every other row's reach stays (9c2b810: every
    row of the sweep mixed)."""
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    init = onset.init_reading(d)
    unpatched = init.crossover_reach("width")
    key, rise = ("delta", "write"), Mono.from_dict({"zero[down]": 1})
    rows = solve._row_scales
    monkeypatch.setattr(solve, "_row_scales", lambda fwd, change: {
        k: v + rise if k == key and v is not None else v for k, v in rows(fwd, change).items()})
    reached = dataclasses.replace(init, delta={**init.delta, "write": init.delta["write"] + rise}
                                  ).crossover_reach("width")
    assert init.limit_axes == {"zero[down]"} and reached[key]
    assert all((r.direction, r.why) == (crossover.MIXED, NO_LIMIT_WHY) for r in reached[key])
    assert {k: v for k, v in reached.items() if k != key} == {k: v for k, v in unpatched.items() if k != key}


def test_a_raised_probe_diverging_in_a_zero_init_limit_is_not_hopped(monkeypatch):
    """The routed write's init reading's raised probes derived to diverge (planted): hops are not read in its
    zero-init limit, so every crossover's listed rows are reached mixed with that cause, and none is hopped."""
    probed = solve._probed_rows

    def diverging(along, probe):
        return probed(along, probe) if probe is None or probe[1] > 0 else (None, {"planted": solve.DIVERGES})
    monkeypatch.setattr(solve, "_probed_rows", diverging)
    monkeypatch.setattr(solve, "_fixed_point", lambda along: pytest.fail("hopped in a zero-init limit"))
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    reached = onset.init_reading(d).crossover_reach("width")
    why = "its raised probe's sweep diverges (derived) and hops are not read in a zero-init limit"
    assert reached and all((r.direction, r.why) == (crossover.MIXED, why) for found in reached.values() for r in found)


@pytest.mark.parametrize("rows, listed", [("forward", "delta"), ("delta", "forward")])
def test_a_readings_rows_are_probed_under_the_crossovers_they_list(rows, listed):
    """A crossover only the other derivation's rows list is that sweep's claim: a ``rows`` row's crossover at another
    ratio, listed on a ``listed`` row alone (planted, as an evaluation at other scales gives it), is not probed on the
    ``rows`` rows' sweep, whose reach stays (a9a0bb4: read onto them a second time); the ``listed`` row's own, listed
    on it at another ratio, is probed on its sweep and reaches it."""
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    reading = validate.held_reading(d)
    reached = reading.crossover_reach("width")
    mine, theirs = (next(key for key, found in reached.items() if key[0] == part and found) for part in (rows, listed))
    twin, own = (dataclasses.replace(reached[key][0].crossover, crossover=2 * reached[key][0].crossover.crossover)
                 for key in (mine, theirs))
    planted = dataclasses.replace(reading, crossovers={
        **reading.crossovers, theirs: reading.crossovers[theirs] + (twin, own)}).crossover_reach("width")
    assert {key: found for key, found in planted.items() if key[0] == rows} == {
        key: found for key, found in reached.items() if key[0] == rows}
    assert own in [r.crossover for r in planted[theirs]]


def test_a_readings_forward_reach_does_not_rest_on_its_rows_lists():
    """The derivation probes itself under all its crossovers: its reading's forward row keeps the reach that probe
    reads where no forward row of the reading lists the crossover (planted; a1bf26e: the reach was dropped)."""
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    reading = validate.held_reading(d)
    reached = reading.crossover_reach("width")
    listed = {r.crossover for r in reached[WRITE]}
    unlisted = dataclasses.replace(reading, crossovers={
        key: found if key[0] != "forward" else tuple(c for c in found if c not in listed)
        for key, found in reading.crossovers.items()})
    assert listed and unlisted.crossover_reach("width")[WRITE] == reached[WRITE]


def test_a_readings_forward_probe_states_its_premises_on_the_reading(monkeypatch):
    """The derivation's raised probes derived to diverge and hopped, their hops reading the probe's rows sampled
    (planted; the held evaluation's probes are the shipped ones): the held reading's forward rows' reach is marked
    sampled and the reading states `crossover.CYCLE_PERSISTS` and `crossover.CYCLE_RATE`, read off the derivation's
    sweep, not its own."""
    probed = solve._probed_rows

    def diverging(along, probe):
        if along.assumptions.held_selection or probe is None or probe[1] > 0:
            return probed(along, probe)
        return None, {"planted": solve.DIVERGES}
    monkeypatch.setattr(solve, "_probed_rows", diverging)
    monkeypatch.setattr(solve, "_fixed_point", lambda along: ("planted",))
    monkeypatch.setattr(solve, "_hop_rates", lambda along, start, probe: solve._Hops(
        probed(along, probe)[0], {WRITE}, "planted: a sample"))
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    reading = validate.held_reading(d)
    reached = reading.crossover_reach("width")
    assert reached[WRITE] and all(r.sampled and r.cycle for r in reached[WRITE])
    assert not any(r.sampled for key, found in reached.items() if key[0] == "delta" for r in found)
    premises = {crossover.CYCLE_PERSISTS, crossover.CYCLE_RATE}
    assert premises <= set(reading.reach_stated("width")) and "width" not in d.memo.reach


def test_a_bound_is_judged_on_its_closed_side_only():
    rng = np.random.default_rng(8)
    below, above = synthetic(rng, slope(-1), 0.02), synthetic(rng, slope(1), 0.02)
    upper = [dataclasses.replace(s, side=UPPER) for s in (below, above)]
    lower = [dataclasses.replace(s, side=LOWER) for s in (below, above)]
    assert [v.verdict for v in CALIBRATED.judge([below, above])] == ["mismatch", "mismatch"]
    assert [v.verdict for v in CALIBRATED.judge(upper)] == ["agree", "mismatch"]
    assert [v.verdict for v in CALIBRATED.judge(lower)] == ["mismatch", "agree"]


def test_an_upper_bounds_floor_closes_it_from_below():
    """An upper bound with an attained floor (`validate.Check.floor`) at -1/2: a slope between agrees, one below the
    floor fires; without the floor the same slope agrees."""
    rng = np.random.default_rng(9)
    between, below = (synthetic(rng, slope(offset), 0.02) for offset in (-0.3, -1.2))
    floored = [dataclasses.replace(s, side=UPPER, floor=-0.5) for s in (between, below)]
    open_below = [dataclasses.replace(s, side=UPPER) for s in (between, below)]
    assert [v.verdict for v in CALIBRATED.judge(floored)] == ["agree", "mismatch"]
    assert [v.verdict for v in CALIBRATED.judge(open_below)] == ["agree", "agree"]


def test_a_crossover_range_shifts_both_closed_sides_and_the_exponent_stays_tested():
    """Sinkhorn's head change along width under Adam: its crossovers lower it, so its slope may sit below the exponent
    by their derived range (`SlopeStat.shift`) and stays a point prediction. X is judged beyond that range: inside it
    agrees, a persistent over-statement past it or any under-statement fires, and an unresolved end never agrees."""
    run = next(r for r in gate.case_runs(["sinkhorn"]) if r.name == "sinkhorn/width/adam")
    stats = gate.slopes(run.graph, OPTIMIZERS["adam"], "width", looks=(2,), steps=(1,),
                        **{**run.kwargs, "ratios": (1, 2, 4)})
    head = next(s for s in stats if s.key == ("delta", "head", 1))
    assert head.side is None and head.shift[0] < 0 == head.shift[1]
    rng = np.random.default_rng(3)

    def verdict(offset, shift):
        return CALIBRATED.judge([dataclasses.replace(synthetic(rng, slope(offset), 0.02), shift=shift)])[0].verdict

    assert [verdict(dev, (-0.2, 0.0)) for dev in (-0.15, -0.5, 0.3)] == ["agree", "mismatch", "mismatch"]
    assert [verdict(dev, (-math.inf, 0.0)) for dev in (-0.15, -0.5, 0.3)] == ["unresolved", "unresolved", "mismatch"]


def test_pure_seed_noise_fires_at_most_at_the_stated_level_over_every_look():
    """No band: nothing agrees, so every quantity is judged at every look; only the Student-t interval (Bonferroni
    over a run's quantities and looks) guards. Over many runs of 30 zero-mean quantities the run-level rate is not
    above alpha (one-sided binomial test at 0.01)."""
    rng = np.random.default_rng(0)
    g = gate.Gate(0.0)
    runs = 600
    fired = sum(gate.fires(g, [synthetic(rng, slope(0), 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue > 0.01, fired


def test_the_noise_interval_is_not_vacuous():
    """The same interval at a 10x looser level fires above alpha on pure noise: the detector can fire."""
    rng = np.random.default_rng(1)
    g = gate.Gate(0.0, alpha=0.5)
    runs = 400
    fired = sum(gate.fires(g, [synthetic(rng, slope(0), 0.2) for _ in range(30)]) for _ in range(runs))
    assert binomtest(fired, runs, gate.ALPHA, alternative="greater").pvalue < 1e-6, fired


def test_a_persistent_half_offset_fires_through_the_calibrated_band():
    rng = np.random.default_rng(2)
    for _ in range(50):
        stats = [synthetic(rng, slope(0), 0.1) for _ in range(29)] + [synthetic(rng, slope(0.5), 0.1)]
        assert [v.verdict for v in CALIBRATED.judge(stats)][-1] == "mismatch"


def test_a_finite_size_bias_leaves_the_slope_of_its_profile():
    """A log-RMS bias decaying like 1/size (or 1/sqrt(size)), sized to shift X by 0.8 of the calibrated band, shifts it
    by the least-squares slope of its profile over the ratios: inside the band, it agrees."""
    rng = np.random.default_rng(3)
    log_ratios = np.log(np.array(RATIOS, dtype=float))
    for power in (1, 0.5):
        profile = np.exp(-power * log_ratios)
        # 0.8: the shift plus its half-width over the seeds (about 0.005 at sd 0.02) stays inside the band
        bias = 0.8 * CALIBRATED.tolerance / abs(np.polyfit(log_ratios, profile, 1)[0]) * profile
        expected = float(np.polyfit(log_ratios, bias, 1)[0])
        (v,) = CALIBRATED.judge([synthetic(rng, bias, 0.02)])
        assert abs(v.deviation - expected) <= v.half_width and v.verdict == "agree", (v, expected)


def test_a_quantity_resolved_at_the_first_look_keeps_its_verdict_and_stops_the_run():
    """A clear agreement and a clear mismatch are decided on the first look's seeds; a quantity on the band's edge
    is judged on all of them and leaves the run pending until then."""
    rng = np.random.default_rng(6)
    clear = [synthetic(rng, slope(0), 0.02), synthetic(rng, slope(1), 0.02)]
    edge = synthetic(rng, slope(CALIBRATED.tolerance), 0.3)
    verdicts = CALIBRATED.judge([*clear, edge])
    assert [(v.verdict, v.seeds) for v in verdicts[:2]] == [("agree", gate.LOOKS[0]), ("mismatch", gate.LOOKS[0])]
    assert verdicts[2].verdict == "unresolved" and verdicts[2].seeds == gate.LOOKS[-1]
    assert not CALIBRATED.pending(clear)
    first = [dataclasses.replace(edge, values=edge.values[:gate.LOOKS[0]])]
    assert CALIBRATED.pending(first) and not CALIBRATED.pending([edge])


def test_the_excess_is_the_least_band_at_which_the_sequential_procedure_does_not_fire():
    """On runs mixing agreeing, edge and offset quantities: the run fires at band b iff b < `gate.excess`."""
    rng = np.random.default_rng(7)
    for _ in range(40):
        stats = [synthetic(rng, slope(o), sd) for o, sd in zip(rng.uniform(-0.4, 0.4, 6), rng.uniform(0.02, 0.4, 6))]
        e = gate.excess(stats)
        for band in np.linspace(0, 0.6, 61):
            assert gate.fires(gate.Gate(float(band)), stats) == (band < e), (band, e)


def test_failed_measurements_have_their_own_verdicts_and_fire():
    x = tuple(np.log(RATIOS))
    unobservable = SlopeStat("forward", "b", 1, RATIOS, x, None, (), "structural zero the engine predicts (onset)",
                             axis="width")
    zero = SlopeStat("delta", "h", 1, RATIOS, x, None, (), "unexpected zero RMS [0.0, 1.0, 1.0, 1.0]", "mismatch",
                     "width")
    diverged = SlopeStat("delta", "g", 1, RATIOS, x, None, (), "non-finite or negative RMS [nan, 1.0]", "diverged",
                         "width")
    verdicts = CALIBRATED.judge([unobservable, zero, diverged])
    assert [(v.verdict, v.reason) for v in verdicts] == [("unobservable", unobservable.reason),
                                                          ("mismatch", zero.reason), ("diverged", diverged.reason)]
    assert gate.excess([unobservable]) == -math.inf
    assert gate.excess([unobservable, zero]) == gate.excess([diverged]) == math.inf
    assert gate.fires(CALIBRATED, [diverged]) and not gate.fires(CALIBRATED, [unobservable])


def test_a_verdict_on_an_axis_or_optimizer_the_band_was_not_calibrated_on_is_flagged():
    rng = np.random.default_rng(4)
    width = synthetic(rng, slope(0), 0.1)
    seq, sgd = dataclasses.replace(width, axis="seq"), dataclasses.replace(width, optimizer="sgd")
    assert "seq" not in CALIBRATED.axes and "sgd" not in CALIBRATED.optimizers
    verdicts = CALIBRATED.judge([width, seq, sgd])
    assert [v.calibrated for v in verdicts] == [True, False, False] and "uncalibrated" in str(verdicts[1])


def test_the_split_is_stratified_and_a_new_kind_moves_no_other(monkeypatch):
    """Every held-out run's axes are calibrated ones; a new kind joining an axes group without its least hash (pool's,
    or the width group) leaves every other kind in its half."""
    calibration, held_out = gate.split()
    axes = {r.axis for r in gate.case_runs(calibration)}
    assert {r.axis for r in gate.case_runs(held_out)} <= axes
    cases = gate.conformance_cases()
    width = min((k for k, c in cases.items() if c.axes == ("width",)), key=gate._hash)
    for new, like in (("new_pool", "pool"), ("new_width", width)):
        assert gate._hash(new) > gate._hash(like)
        monkeypatch.setattr(gate, "conformance_cases", lambda: {**cases, new: cases[like]})
        grown = gate.split()
        assert [[k for k in half if k != new] for half in grown] == [calibration, held_out]
        monkeypatch.undo()


def test_band_selection_takes_the_quantile_excess_rounded_up_to_its_step():
    """20 runs at alpha 0.05: the 19th smallest excess. An excess on a step stays on it (0.07 / 0.01 is
    7.000000000000001 in floats); one above moves up; a failed run at the quantile leaves no band."""
    assert gate.select_band([0.0] * 18 + [0.07, 0.5]) == pytest.approx(0.07)
    assert gate.select_band([0.0] * 18 + [0.0701, 0.5]) == pytest.approx(0.08)
    assert gate.select_band([-1.0] * 20) == 0.0
    with pytest.raises(ValueError, match="no finite band"):
        gate.select_band([0.0] * 18 + [math.inf, math.inf])


def test_rates_cluster_by_kind():
    r = gate.rates({"a/width/adam": True, "a/width/muon": True, "b/width/adam": False})
    assert r["runs"][:2] == (2, 3) and r["kinds"][:2] == (1, 2)
    assert r["runs"][2] == gate.clopper_pearson(2, 3)


def test_the_held_out_allowance_rejects_a_rate_far_above_alpha():
    """At the held-out half's run count, a band firing runs at 0.30 passes `gate.admitted` with probability < 0.05."""
    runs = len(gate.case_runs(gate.split()[1]))
    assert binom.cdf(gate.admitted(runs), runs, 0.30) < 0.05, (runs, gate.admitted(runs))


# ----- planted mutants are recovered at their footprint ---------------------------------------------------------------

NAMED = [(kind, rule) for kind, rule in (("act", "forward"), ("linear", "forward"), ("linear", "backward"),
                                         ("linear", "delta"), ("act", "delta"), ("bias", "delta"))]


@pytest.fixture(scope="module")
def mlp_baseline():
    return mutants.baseline(mutants.config("mlp", "adam"), CALIBRATED)


# the act's change rows are upper bounds (`act_lipschitz`): raised, the measurement stays below them
HIDDEN = {"act.delta+1/2@width"}


@pytest.mark.parametrize("mutant", [mutants.Mutant(k, r, o) for k, r in NAMED for o in (mutants.HALF, -mutants.HALF)],
                         ids=str)
def test_a_planted_mutant_is_recovered_at_the_mutated_op(mutant, mlp_baseline):
    """Recovered, and at a mutated op unless the shift moves every row of the mutated rule there onto its derived
    bound's open side (an upper bound raised: the measurement may fall below it)."""
    run = mutants.config("mlp", "adam")
    recovery = mutants.recover(mutant, run, CALIBRATED, mlp_baseline)
    quantity = {"forward": "forward", "delta": "delta", "backward": "grad"}[mutant.rule]
    mutated = mutants.at_op(run.graph(), mutant)
    rows = [s for s in recovery.stats if s.quantity == quantity and s.name in mutated]
    hidden = bool(rows) and all(s.side == (UPPER if mutant.offset > 0 else LOWER) for s in rows)
    assert recovery.outcome == "recovered" and recovery.at_op != hidden == (str(mutant) in HIDDEN), recovery


@pytest.mark.slow
@pytest.mark.parametrize("mutant", [mutants.Mutant(k, r, o) for k, r in NAMED
                                    for o in (mutants.QUARTER, -mutants.QUARTER)], ids=str)
def test_a_quarter_offset_is_recovered_at_its_footprint(mutant, mlp_baseline):
    recovery = mutants.recover(mutant, mutants.config("mlp", "adam"), CALIBRATED, mlp_baseline)
    assert recovery.outcome == "recovered", recovery


def test_the_unmutated_mlp_does_not_fire_and_resolves(mlp_baseline):
    verdicts = CALIBRATED.judge(mutants.config("mlp", "adam").trusted_slopes(CALIBRATED))
    assert [str(v) for v in verdicts if v.verdict in gate.FIRES] == [] and mlp_baseline == frozenset()
    assert resolved(verdicts) >= RESOLVED_FLOOR, [str(v) for v in verdicts]


def test_a_fire_the_unmutated_run_already_has_is_no_evidence():
    """A mutant whose only footprint fire is a row the unmutated run fires on too is missed, not recovered."""
    mutant, run = mutants.Mutant("linear", "forward", mutants.HALF), mutants.config("mlp", "adam")
    recovered = mutants.recover(mutant, run, CALIBRATED, frozenset())
    fired = frozenset(mutants._key(v) for v in CALIBRATED.judge(recovered.stats) if v.verdict in gate.FIRES)
    assert recovered.outcome == "recovered" and fired
    assert mutants.recover(mutant, run, CALIBRATED, fired).outcome == "missed"


def test_a_mutant_is_restored_on_exit():
    from tensor_engine.primitives import PRIMITIVES
    before = PRIMITIVES["act"].forward
    with mutants.planted(mutants.Mutant("act", "forward", Fraction(1, 2))):
        assert PRIMITIVES["act"].forward != before
    assert "forward" not in vars(PRIMITIVES["act"]) and PRIMITIVES["act"].forward == before


def test_an_error_that_is_not_the_engines_refusal_propagates(monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError("not a refusal")
    monkeypatch.setattr(gate, "slopes", failing)
    with pytest.raises(RuntimeError, match="not a refusal"):
        mutants.recover(mutants.Mutant("act", "forward", Fraction(1, 2)), mutants.config("mlp", "adam"), CALIBRATED,
                        frozenset())


def test_power_counts_only_observable_mutants_and_reports_the_detection_limit():
    def recoveries(offset, outcomes):
        return [mutants.Recovery(mutants.Mutant("act", "forward", offset), "r", o) for o in outcomes]
    half = recoveries(mutants.HALF, ["recovered"] * 20 + ["missed", "absorbed", "rejected"])
    quarter = recoveries(-mutants.QUARTER, ["recovered"] * 3 + ["missed"] * 7)
    k, n, (lo, hi) = mutants.power(half)
    assert (k, n) == (20, 21) and lo < 20 / 21 < hi
    s = mutants.summary(half + quarter)
    assert s["offsets"]["1/2"]["absorbed"] == s["offsets"]["1/2"]["rejected"] == 1
    assert s["offsets"]["1/4"]["power"] == pytest.approx(0.3) and s["detection_limit"] == "1/2"


# ----- the calibrated band on the conformance cases -------------------------------------------------------------------

@pytest.mark.slow
def test_the_band_is_the_one_calibration_selects():
    runs = gate.calibration_runs()
    recalibrated = gate.calibrate({run.name: run.trusted_slopes() for run in runs}, looks=CALIBRATED.looks)
    assert recalibrated.tolerance == CALIBRATED.tolerance, recalibrated
    assert (recalibrated.axes, recalibrated.optimizers) == (CALIBRATED.axes, CALIBRATED.optimizers)


@pytest.mark.slow
def test_held_out_false_positive_rate_is_below_the_ceiling_at_fresh_seeds():
    """Every null run (`gate.null`) of the held-out kinds (`gate.split`) at seeds never used for calibration,
    documented deviations removed: at most `gate.admitted` runs fire, every run is on a calibrated axis and optimizer,
    and the gate resolves at least `RESOLVED_FLOOR` of the observable quantities."""
    runs = gate.null(gate.case_runs(gate.split()[1], seed_offset=gate.HELD_OUT))
    verdicts = {run.name: CALIBRATED.judge(run.trusted_slopes(CALIBRATED)) for run in runs}
    rates = gate.rates({name: any(v.verdict in gate.FIRES for v in vs) for name, vs in verdicts.items()})
    fired = {name: [str(v) for v in vs if v.verdict in gate.FIRES] for name, vs in verdicts.items()}
    assert rates["runs"][0] <= gate.admitted(len(runs)), (rates, {n: f for n, f in fired.items() if f})
    assert all(v.calibrated for vs in verdicts.values() for v in vs)
    assert resolved([v for vs in verdicts.values() for v in vs]) >= RESOLVED_FLOOR, rates


def _dead_parameter(kind: str):
    """An MLP beside a parameter no gradient reaches: no loss reads it (``unreached``) or a stop_gradient cuts it."""
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    x = g.input("x", d_in)
    h = g.act(g.linear(x, width, "W_in"), "relu", name="h")
    if kind == "unreached":
        g.linear(x, width, "W_dead")
    else:
        h = g.add(h, g.stop_gradient(g.linear(x, width, "W_dead"), "cut"), "h2")
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("kind", ["unreached", "gradient_cut"])
def test_a_dead_parameter_has_no_gradient_and_only_its_forward_rows_judged(kind):
    """A parameter no gradient reaches has none (not an unattained one, a bound: `solve.unattained_paths`): unreached,
    it gets no rule; cut, an init-only rule (no lr), and of its rows only the forward one is judged (`validate._checks`
    crashed reading a stop_gradient's backward rule for it)."""
    d = derive_for(_dead_parameter(kind), ADAM)
    assert not ({"W_dead"} & d.unattained_grads[0] or {"W_dead", "x"} & d.unattained_grads[1]), d.unattained_grads
    stats = gate.slopes(lambda: _dead_parameter(kind), ADAM, "width", ratios=(1, 2, 4), looks=(2,), steps=(1,),
                        base={"in": 8, "hidden": 8, "out": 4})
    judged = {(s.quantity, s.name) for s in stats if s.reason is None}
    assert {("param", "W_in"), ("param", "W_out"), ("grad", "h")} <= judged
    if kind == "unreached":
        assert "W_dead" not in d.params and [s.name for s in d.unstepped["W_dead"]] == ["unreached parameter"]
        assert not {key for key in judged if key[1] == "W_dead"}
    else:
        r = d.params["W_dead"]
        assert (r.sigma, r.mu, r.grad, r.param.trainable) == (ONE, None, None, False)
        assert {key for key in judged if key[1] in ("W_dead", "cut")} == {("forward", "W_dead"), ("forward", "cut")}
