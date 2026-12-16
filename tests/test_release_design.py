"""Gate 1a.1's measurement design and its data-free certificate (`experiments.release.design`)."""

from fractions import Fraction
from experiments.release import coord, design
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
