"""Plants of the TP limit comparison's check (`tests.tp_checks.Family`), on comparisons of four seeds a side whose
finite RMS is the limit's times a factor, every row matched at both ratios (six bands): the clean deviations sit inside
their band, each fault outside it by enough that a band 1.5x too wide or too narrow fails a plant."""
from __future__ import annotations

from dataclasses import replace

from tests.plants import Plant
from tests.tp_checks import Comparison, Family, Sizing

SQUARES = (1.0, 1.02, 0.98, 1.01)       # a seed's mean square, about 1% scatter
SCATTERED = (0.2, 1.0, 1.8, 3.0)        # a band too wide to tell an exponent off by 1/2 at r = 8
SIZED = Sizing(8, 2.0, 6, faults=(0.86, 1.25))      # what the plants' families were sized for


def comparison(factors: dict, squares=SQUARES, names="abc", sizing=SIZED) -> Comparison:
    """Tensors ``names`` at step 0, at each width ratio of ``factors`` with its finite RMS ``factors[r]`` times the
    limit's."""
    rows = {}
    for name in names:
        row = rows.setdefault((0, (name, 0)), {"lim": {}, "fin": {}, "ok": {}, "squares": {}})
        for r, factor in factors.items():
            fin = [factor ** 2 * s for s in reversed(squares)]
            row["squares"][r] = (list(squares), fin)
            row["lim"][r], row["fin"][r] = (sum(x) / len(x) for x in (squares, fin))
            row["ok"][r] = True
    return Comparison(rows, [], [], tuple(factors), sizing=sizing)


def matched(cmp: Comparison, faults=(), missed=False) -> Family:
    """A family matching every row of ``cmp`` at each of its ratios, planting ``faults`` too (``missed``: every row a
    listed miss)."""
    family = Family()
    for r in cmp.ratios:
        family.match(cmp, r, faults=faults, misses=list(cmp.rows) if missed else ())
    return family


def growing(cmp: Comparison) -> Family:
    """A family checking only that no row of ``cmp`` grows between its ratios."""
    family = Family()
    family.converges(cmp)
    return family


CLEAN_FACTORS = {8: 1.07, 32: 1.07}
CLEAN = comparison(CLEAN_FACTORS)
CONVERGING = comparison({8: 1.0, 32: 1.08})

PLANTS = {
    "tests.tp_checks:Family.check": (
        Plant(lambda: matched(comparison({8: 1.15, 32: 1.15})).check(), lambda: matched(CLEAN).check(),
              raises=AssertionError),
        Plant(lambda: matched(comparison({8: 1.0, 32: 1.0}, SCATTERED)).check(), lambda: matched(CLEAN).check(),
              raises=AssertionError),
        # a fault outside a one-row band, inside the family's own
        Plant(lambda: matched(CLEAN, faults=(0.86,)).check(), lambda: matched(CLEAN, faults=(1.25,)).check(),
              raises=AssertionError),
        Plant(lambda: matched(CLEAN, missed=True).check(),
              lambda: matched(comparison({8: 1.15, 32: 1.15}), missed=True).check(), raises=AssertionError),
        Plant(lambda: matched(comparison(CLEAN_FACTORS, sizing=replace(SIZED, tests=5))).check(),
              lambda: matched(CLEAN).check(), raises=AssertionError),
        # planting a fault smaller than the seeds were sized for
        Plant(lambda: matched(comparison(CLEAN_FACTORS, sizing=replace(SIZED, faults=())), faults=(0.86,)).check(),
              lambda: matched(comparison(CLEAN_FACTORS, sizing=replace(SIZED, faults=()))).check(),
              raises=AssertionError),
        Plant(lambda: matched(comparison(CLEAN_FACTORS, sizing=replace(SIZED, sd=0.001))).check(),
              lambda: matched(CLEAN).check(), raises=AssertionError),
        # a pilot sd `bands.OPERATING` has no calibration at
        Plant(lambda: matched(comparison(CLEAN_FACTORS, sizing=replace(SIZED, sd=2.5))).check(),
              lambda: matched(CLEAN).check(), raises=AssertionError),
        Plant(lambda: growing(comparison({8: 1.0, 32: 1.25})).check(), lambda: growing(CONVERGING).check(),
              raises=AssertionError)),
}
