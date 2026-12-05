"""Gate 1a.1's measurement design and its data-free certificate (`experiments.release.design`)."""

import argparse
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from experiments.fuzz import gate
from experiments.release import arms, coord, design
from tensor_engine import ADAM, Mono, crossover, solve, validate
from tests.test_fuzz_gate import ROUTED_BASE, WRITE, _routed_write

WIDTHS = list(coord.WIDTHS["llama"])
ARGS = argparse.Namespace(steps=coord.STEPS)


@pytest.fixture(scope="module")
def registered():
    return design.trace_arms(ARGS, "llama", WIDTHS)


@pytest.fixture(scope="module")
def pilot():
    """The search's first candidate: 8 x 128 positions, vocabulary 320."""
    return design.trace_arms(ARGS, "llama", WIDTHS, design.START)


@pytest.fixture(scope="module")
def registered_certificate(registered):
    return design.certificate(registered, WIDTHS, coord.STEPS)


@pytest.fixture(scope="module")
def pilot_certificate(pilot):
    return design.certificate(pilot, WIDTHS, coord.STEPS)


def _failures(records):
    return [r for r in records if r["reasons"]]


def test_the_registered_llama_design_certifies_and_is_what_the_search_returns(registered, registered_certificate):
    """The search steps from START past its window crossovers to 1 x 64, whose stream row's open decay bound has no
    power on K (`design._bounded`), then halves that row's crossovers' count to the registered 1 x 32."""
    records = registered_certificate
    assert records and not _failures(records) and design.refusal(registered, WIDTHS, coord.STEPS) is None
    found, _, tried = design.search(ARGS, "llama", WIDTHS, coord.STEPS, design.START, report=lambda line: None)
    assert found == design.DESIGN["llama"] and tried[-1] == (found, None)
    assert [layout for layout, _ in tried] == [design.START, design.Design(1, 64, 64), found]
    assert "the open decay bound has no power on K" in tried[1][1]


def test_the_pilot_design_is_refused_with_its_crossovers_and_proposes_one_past_its_window(pilot, pilot_certificate):
    records = pilot_certificate
    assert len(_failures(records)) == len(records) > 0
    assert all("crossovers at or above the smallest width" in r["reasons"][0] for r in records)
    reason = design.refusal(pilot, WIDTHS, coord.STEPS)
    assert "sign_update_coherence" in reason and "x12.57" in reason and "width 1608" in reason
    layout, why = design.proposal(design.START, pilot, WIDTHS, coord.STEPS,
                                  {(r["arm"], r["quantity"], r["tensor"]) for r in records})
    assert why is None and layout == design.Design(1, 64, 64)


def test_the_certificate_reads_the_crossovers_the_runs_trace_reaches(registered, pilot):
    """The derivation's counts are the design's: uses per step (batch x positions) and the head's fan-out."""
    for derived, layout in ((registered, design.DESIGN["llama"]), (pilot, design.START)):
        counts = {(r.crossover.claim, r.crossover.base[0].base)
                  for _, derivation, _ in derived.values()
                  for found in derivation.crossover_reach("width").values() for r in found}
        assert counts == {("sign_update_coherence", layout.uses), ("propagation_split", layout.vocab)}


def test_a_mixed_rows_separation_is_certified_by_both_polar_bounds(registered_certificate):
    mixed = [r for r in registered_certificate if r["law"] == "mixed"]
    assert mixed
    for r in mixed:
        assert r["largest"] < 1 and r["gaps"] == 1
        (k_low, k_high), (d_low, d_high) = r["k"], r["decayed"]
        assert k_high < d_low or d_high < k_low      # disjoint cross-sections
        k_bound, decayed_bound = r["bounds"]
        assert k_bound <= 0 and decayed_bound < 0    # K ⊂ {c·y ≤ 0}, d ⊙ K \ {0} ⊂ {c·y > 0}


def test_a_mixed_row_whose_sections_overlap_does_not_certify(pilot_certificate):
    """The pilot's crossovers sit at 12.57 x the base width, so the family also reaches end ratios far past the decay
    bounds' constants: their refusals (`design._bounded`, both sides) follow the overlap's."""
    (record,) = [r for r in pilot_certificate
                 if (r["arm"], r["tensor"], r["quantity"]) == ("engine", "blocks.stream", "delta")]
    overlap, *unpowered = record["reasons"][-3:]
    assert record["bounds"] is None and "the sections overlap" in overlap
    assert [why.split(":")[0] for why in unpowered] == [f"the {side} decay bound has no power on K"
                                                         for side in coord.SIDES]
    k, decayed = record["k"], record["decayed"]
    assert k[0] <= decayed[1] and decayed[0] <= k[1]


def test_a_mixed_row_with_disjoint_sections_but_a_crossover_in_the_window_fails_on_the_crossover_not_the_separation(
        pilot_certificate):
    """Its sections are disjoint, so d ⊙ K is separated; the crossover at 12.57 x the base width fails it, and with it
    both decay bounds' power (a law at that crossover weight ends within each bound's constant)."""
    (record,) = [r for r in pilot_certificate
                 if (r["arm"], r["tensor"], r["quantity"]) == ("engine", "out.weight", "delta")]
    assert record["bounds"][0] <= 0 and record["bounds"][1] < 0
    window, *unpowered = record["reasons"]
    assert "at or above the smallest width" in window
    assert [why.split(":")[0] for why in unpowered] == [f"the {side} decay bound has no power on K"
                                                         for side in coord.SIDES]


TIE = {"rate": "1", "atoms": [[], [["1/2", 4.0]], [["1", 4.0]]]}    # a tie's family: 1, √(1 + β / r), 1 + β / r
TIE_DROPS = [Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)]    # its law to fourth order at six widths


@pytest.mark.parametrize("shift", [-coord.DECAY, coord.DECAY])
def test_a_mixed_rows_certificate_reads_the_decay_tests_own_coordinates(shift):
    """The decay test (`coord.decay_exclusion`) reads the decayed fit's Z' = M'ᵀy (`coord.low_side` at e + shift, M' =
    diag(1/d) M), with null M'ᵀ(d⊙K) = MᵀK; a truth in K has its mean in M'ᵀK. The certificate's sections are those
    two cones' in the decayed fit's own map, on the side `coord.decay_shift` gives (lowering −DECAY, raising +DECAY)."""
    ratios = [2.0 ** k for k in range(6)]
    seeds = np.sqrt(1 + 2 / np.asarray(ratios)) * np.exp(0.01 * np.random.default_rng(0).standard_normal((12, 6)))
    fit, decayed = (coord.low_side(e, 2, TIE_DROPS, ratios, seeds, TIE) for e in (Fraction(0), shift))
    mapping = np.asarray(decayed["map"])
    k, d, bounds, failed = design._mixed(Fraction(2), Fraction(0), shift, TIE_DROPS, TIE, ratios)
    assert k == coord.cross_section(coord.cone_generators(fit, mapping))
    assert d == coord.cross_section(coord.cone_generators(decayed, mapping))
    assert np.allclose(d, coord.cross_section(coord.cone_generators(fit, np.asarray(fit["map"]))), rtol=1e-9, atol=1e-12)
    assert failed is None and bounds[0] <= 0 and bounds[1] < 0


def test_a_raising_rows_certificate_shifts_to_growth():
    """`coord.decay_shift`: the decay alternative lies on the side the one-sided slope check leaves open."""
    assert coord.decay_shift(crossover.LOWERS) == -coord.DECAY and coord.decay_shift(crossover.RAISES) == coord.DECAY
    up, down = (design._mixed(Fraction(2), Fraction(0), s, TIE_DROPS, TIE, [2.0 ** k for k in range(6)])
                for s in (coord.DECAY, -coord.DECAY))
    assert up[:2] != down[:2]


def test_the_search_does_not_certify_while_an_arm_is_not_derived(registered, monkeypatch):
    """An arm whose evaluation does not settle (`solve.Unsettled`) makes `coord.main` refuse (`design.refusal`), so the
    search reports no certified design, though every derived row certifies."""
    refused = solve.Unsettled(("the arm's evaluation does not settle",))
    derived = {**registered, "sp": (registered["sp"][0], refused, registered["sp"][2])}
    monkeypatch.setattr(design, "trace_arms", lambda *args, **kwargs: derived)
    found, records, tried = design.search(ARGS, "llama", WIDTHS, coord.STEPS, design.DESIGN["llama"],
                                          report=lambda line: None)
    assert found is None and design.refusal(derived, WIDTHS, coord.STEPS).startswith("sp - -: not derived")
    assert tried[0] == (design.DESIGN["llama"], "not derived: the arm's evaluation does not settle")
    assert not [r for r in records if r["derived"] and r["reasons"]]
    assert design.refusal(derived, WIDTHS, coord.STEPS, refused_arms=False) is None      # a diagnostic's reading


def _reach(ratio, power=2, leading=Fraction(1), dropped=Fraction(1, 2)):
    """An unmixed lowering reach of crossover ``ratio``: its law term β r^-rate, rate = power (leading − dropped)."""
    return crossover.Reach(crossover.Crossover("x", "delta", "width", "claim", "identity", leading, dropped, (), ratio,
                                               power, None, (), True), crossover.LOWERS, Fraction(1))


def test_the_decay_bounds_power_is_certified_on_the_whole_family():
    """`design._bounded`: a decay bound has power where every law of the row's family keeps its end ratio past the
    bound's constant. An unmixed row RMS^2 = a (1 + β / r), 0 ≤ β ≤ ratio, at Llama's widths: its end ratios lie in
    [m, 1], m = (1 + β̄ / 32) / (1 + β̄) at the box's corner (1 / 32 along an unknown ratio's unbounded β). The open
    side needs m > 32^-0.6 ≈ 0.125, the closed side's c = 8 m (`coord.family_end_ratio`) needs 1 < 8 m: the same
    condition, certified at ratio 0.5 (0.677) and 4 (0.225), not at 16 (0.088) or an unknown ratio. A mix: certified
    for the registered design's rows; a tie whose crossover sits far above the base width is not, on either side."""
    ratios = [2.0 ** k for k in range(6)]
    for ratio, certified in ((0.5, True), (4.0, True), (16.0, False), (None, False)):
        found = [design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (_reach(ratio),), None, ratios, side)
                 for side in coord.SIDES]
        assert [why is None for why in found] == [certified, certified], (ratio, found)
    for side in coord.SIDES:
        two, three = (design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (_reach(4.0),) * count, None, ratios,
                                      side) for count in (2, 3))
        assert two is None and three is not None      # the corners: (1 + 8 / 32) / 9 = 0.139, (1 + 12 / 32) / 13 = 0.106
    far = {"rate": "1", "atoms": [[], [["1", 64.0]]]}
    assert not any(design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (), far, ratios, side) is None
                   for side in coord.SIDES)
    near = {"rate": "1", "atoms": [[], [["1", 0.5]]]}
    assert all(design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (), near, ratios, side) is None
               for side in coord.SIDES)


def test_the_registered_llama_rows_decay_bounds_have_power(registered):
    for arm, derivation, positions in design._derivations(registered):
        for name in positions:
            for quantity in coord.QUANTITIES:
                reached = design._reaches(derivation, (quantity, name), coord.STEPS)
                if not reached:
                    continue
                direction = coord.row_law(reached)[0]
                why, power, _, _, mix = coord.law_terms(reached, len(WIDTHS))
                assert why is None
                exponent = (derivation.forward if quantity == "forward" else derivation.delta)[name]
                ratios = tuple(width / WIDTHS[0] for width in WIDTHS)
                for side in coord.SIDES:
                    assert design._bounded(direction, power, exponent.at({"width": Fraction(1)}), reached, mix,
                                           ratios, side) is None, (arm, quantity, name, side)


def test_the_unmixed_rule_certifies_exactly_disjoint_exponents_at_enough_widths():
    ratios = [2.0 ** k for k in range(6)]
    power, e = Fraction(2), Fraction(0)
    shift = -coord.DECAY
    assert design._linear(power, e, shift, [Fraction(1)], ratios) is None
    assert "meet the decayed ones" in design._linear(power, e, shift, [Fraction(3, 10)], ratios)     # 0 - 0.6 = -0.6 + 0
    assert "widths for" in design._linear(power, e, shift, [Fraction(1), Fraction(2)], ratios[:5])
    assert design._linear(power, e, shift, [Fraction(1), Fraction(2)], ratios) is None
    for drops in ([Fraction(1)], [Fraction(1), Fraction(2)]):    # the rule's claim: X and d ⊙ X are independent
        exps = [power * e, *(power * (e - d) for d in drops)]
        columns = [float(x) for x in (*exps, *(x - power * Fraction(3, 10) for x in exps))]
        matrix = np.stack([np.array(ratios) ** x for x in columns], axis=1)
        assert np.linalg.matrix_rank(matrix) == len(columns)


def test_a_family_of_astronomically_many_atoms_is_not_enumerated():
    def reach(ratio):
        found = crossover.Crossover("hc.fn", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1), cycle=True)

    reached = tuple(reach(0.5) for _ in range(28))
    derivation = argparse.Namespace(reach_stated=lambda axis: ())
    record = design._row("engine", derivation, ("delta", "dec.stream"), reached, WIDTHS, {})   # no hang, no crash
    assert record["law"] == "mixed" and (record["reaches"], record["gaps"]) == (28, 1)
    assert record["k"] is None and record["reasons"] == [f"law undetermined: {coord.mix_atoms(reached)}"]
    assert "its path mix reads 28 crossovers" in record["reasons"][0]     # `coord.mix_atoms`' own limit, MAX_FACTORS


@pytest.mark.parametrize("sampled", [False, True])
def test_a_rows_record_states_what_its_reaches_rest_on(sampled):
    """A design record states its reaches' premises (`coord.reach_stated`): in a derivation that read hops sampled
    every row carries `crossover.CYCLE_PERSISTS`, its own reach sampled or not, as the gate's rows do."""
    found = crossover.Crossover("hc.fn", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (), 0.5,
                                2, None, (), True)
    reached = (crossover.Reach(found, crossover.LOWERS, Fraction(1)),)
    derivation = argparse.Namespace(delta={"dec.stream": Mono.of(width=Fraction(-1))},
                                    reach_stated=lambda axis: (crossover.CYCLE_PERSISTS,) * sampled)
    record = design._row("engine", derivation, ("delta", "dec.stream"), reached, WIDTHS, {})
    assert crossover.CROSSOVER_PROBE.name in record["stated"]
    assert (crossover.CYCLE_PERSISTS.name in record["stated"]) == sampled


def test_a_certificate_reads_each_row_off_its_compared_reading(monkeypatch):
    """`design.certificate` on the routed write's held reading (`coord.reading`): its forward row, measured at init, is
    read off the init reading (`coord.compared`), where no crossover reaches it, so it is no low-side row; read off the
    held reading itself, its sign-coherence crossover would lower it and make it one."""
    _, d = gate.judged(_routed_write(), ADAM, ROUTED_BASE, {}, batch=2, seq=4)
    derived = {"engine": (None, validate.held_reading(d), ["write"])}

    def rows():
        return [(r["quantity"], r["tensor"]) for r in design.certificate(derived, WIDTHS, coord.STEPS)]
    assert WRITE not in rows()
    monkeypatch.setattr(coord, "compared", lambda held: held)
    assert WRITE in rows()


@pytest.mark.parametrize("sampled", [False, True])
def test_an_arm_whose_reach_was_read_sampled_certifies_only_on_that_premise(sampled, monkeypatch, capsys):
    """An arm whose gated row the (sampled) reach leaves unreached has no row record; where its reach read hops
    sampled, an arm record states `crossover.CYCLE_PERSISTS` (which rows are low-side rests on the sample), and the
    CLI's certification line carries it."""
    derivation = argparse.Namespace(forward={"dec.stream": Mono.of(width=Fraction(0))},
                                    delta={"dec.stream": Mono.of(width=Fraction(-1))},
                                    reach_stated=lambda axis: (crossover.CYCLE_PERSISTS,) * sampled,
                                    crossover_reach=lambda axis: {}, unsound_along=lambda ray: {})
    monkeypatch.setattr(coord, "compared", lambda held: held)     # the stand-in is the reading its rows compare with
    derived = {"engine": (None, derivation, ["dec.stream"])}
    records = design.certificate(derived, WIDTHS, coord.STEPS)
    premise = {"arm": "engine", "quantity": "-", "tensor": "-", "derived": True, "reasons": [],
               "stated": [crossover.CYCLE_PERSISTS.name]}
    assert records == [premise] * sampled and design.refusal(derived, WIDTHS, coord.STEPS) is None
    monkeypatch.setattr(design, "trace_arms", lambda *args: derived)
    monkeypatch.setattr("sys.argv", ["design", "--arch", "llama"])
    assert design.main() == 0
    *table, verdict = capsys.readouterr().out.splitlines()[1:]
    clean = "CERTIFIED: 0 of 0 rows certify"
    assert verdict == (clean + f"; engine stated: {crossover.CYCLE_PERSISTS.name}" if sampled else clean)
    assert table == (design.table(records) or [""])     # an empty table prints an empty line


def test_a_failed_search_candidate_counts_rows_only_and_carries_the_arm_premise(monkeypatch):
    """`design.search`'s line for a failing candidate counts row records only (an arm record is no row, as
    `design.main` counts) and names what the arms state, as a certified one does."""
    premise = crossover.CYCLE_PERSISTS.name
    records = [{"arm": "engine", "quantity": "delta", "tensor": "dec.stream", "derived": True,
                "reasons": ["planted"]},
               {"arm": "engine", "quantity": "-", "tensor": "-", "derived": True, "reasons": [], "stated": [premise]}]
    monkeypatch.setattr(design, "trace_arms", lambda *args: {})
    monkeypatch.setattr(design, "certificate", lambda *args: records)
    monkeypatch.setattr(design, "proposal", lambda *args: (None, "planted stop"))
    lines = []
    design.search(None, "llama", WIDTHS, coord.STEPS, design.START, lines.append)
    assert lines == [f"candidate {design.START}: 1 of 1 rows fail; engine stated: {premise}"]


def test_the_search_grid_rounds_down_strictly():
    assert [design.below(x) for x in (81.5, 128, 129, 2.5, 1.5, 1)] == [64, 64, 128, 2, 1, None]
    assert design.grid(32, 64) == design.Design(1, 32, 64) and design.grid(256, 64) == design.Design(2, 128, 64)


def test_a_cpu_run_at_a_failing_design_refuses_before_measuring(monkeypatch, capsys, tmp_path):
    def measured(*args, **kwargs):
        raise AssertionError("a seed ran")

    monkeypatch.setitem(design.DESIGN, "llama", design.START)
    monkeypatch.setattr(coord, "run_sample", measured)
    monkeypatch.setattr("sys.argv", ["coord", "--arch", "llama", "--seeds", "2", "--skip-conformance", "--out",
                                     str(tmp_path / "coord.json"), "--device", "cpu"])
    with pytest.raises(SystemExit) as exit_info:
        coord.main()
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "the measurement design is refused" in err and "crossovers at or above the smallest width" in err


def test_the_runs_config_reads_the_design(monkeypatch):
    layout = design.Design(2, 16, 64)
    cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=10), "llama", "engine", 128, 1, WIDTHS, layout)
    assert (cfg.batch_seqs, cfg.seq, cfg.vocab, cfg.tokens, cfg.micro_seqs) == (2, 16, 64, 2 * 16 * 10, 2)
    assert cfg.reference == {"width": WIDTHS[0], "depth": 1, "batch_seqs": 2, "tokens": 2 * 16 * 10, "trace_seqs": 2}
    assert arms._engine_key(cfg)[-1] == 2
    other = replace(cfg, reference={"batch_seqs": 256, "tokens": 10 ** 6})    # any other stage: the trace's own batch
    assert arms._engine_key(other)[-1] == arms.TRACE_BATCH
