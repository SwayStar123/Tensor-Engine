"""Gate 1a.1's measurement design and its data-free certificate (`experiments.release.design`)."""

import argparse
from dataclasses import replace
from fractions import Fraction
import numpy as np
from experiments.release import arms, coord, design
from tensor_engine import crossover


WIDTHS = list(coord.WIDTHS["llama"])
TIE = {"rate": "1", "atoms": [[], [["1/2", 4.0]], [["1", 4.0]]]}    # a tie's family: 1, √(1 + β / r), 1 + β / r
TIE_DROPS = [Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)]    # its law to fourth order at six widths


def test_a_raising_rows_certificate_shifts_to_growth():
    """`coord.decay_shift`: the decay alternative lies on the side the one-sided slope check leaves open."""
    assert coord.decay_shift(crossover.LOWERS) == -coord.DECAY and coord.decay_shift(crossover.RAISES) == coord.DECAY
    up, down = (design._mixed(Fraction(2), Fraction(0), s, TIE_DROPS, TIE, [2.0 ** k for k in range(6)])
                for s in (coord.DECAY, -coord.DECAY))
    assert up[:2] != down[:2]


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
    record = design._row("engine", None, ("delta", "dec.stream"), reached, WIDTHS, {})    # a hang or a crash fails
    assert record["law"] == "mixed" and (record["reaches"], record["gaps"]) == (28, 1)
    assert record["k"] is None and record["reasons"] == [f"law undetermined: {coord.mix_atoms(reached)}"]
    assert "its path mix reads 28 crossovers" in record["reasons"][0]     # `coord.mix_atoms`' own limit, MAX_FACTORS


def test_the_search_grid_rounds_down_strictly():
    assert [design.below(x) for x in (81.5, 128, 129, 2.5, 1.5, 1)] == [64, 64, 128, 2, 1, None]
    assert design.grid(32, 64) == design.Design(1, 32, 64) and design.grid(256, 64) == design.Design(2, 128, 64)


def test_the_runs_config_reads_the_design(monkeypatch):
    layout = design.Design(2, 16, 64)
    cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=10), "llama", "engine", 128, 1, WIDTHS, layout)
    assert (cfg.batch_seqs, cfg.seq, cfg.vocab, cfg.tokens, cfg.micro_seqs) == (2, 16, 64, 2 * 16 * 10, 2)
    assert cfg.reference == {"width": WIDTHS[0], "depth": 1, "batch_seqs": 2, "tokens": 2 * 16 * 10, "trace_seqs": 2}
    assert arms._engine_key(cfg)[-1] == 2
    other = replace(cfg, reference={"batch_seqs": 256, "tokens": 10 ** 6})    # any other stage: the trace's own batch
    assert arms._engine_key(other)[-1] == arms.TRACE_BATCH
