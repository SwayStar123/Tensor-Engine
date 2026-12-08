"""Plants of the TP limit comparison's checks (`tests.tp_checks`), on comparisons of four seeds a side whose finite RMS
is the limit's times a factor: the clean deviations sit at 0.7 of their band, the faults at 1.4 times it (8x for a
half-order control), so a band 1.5x too wide or too narrow fails a plant."""
from __future__ import annotations

from tests.plants import Plant
from tests.tp_checks import Comparison, check_converges, check_fires, check_matches

SQUARES = (1.0, 1.02, 0.98, 1.01)       # a seed's mean square, about 1% scatter
SCATTERED = (0.2, 1.0, 1.8, 3.0)        # a band too wide to tell an exponent off by 1/2 at r = 8


def comparison(factors: dict, squares=SQUARES, stated=(), refusals=()) -> Comparison:
    """Three tensors a, b, c at step 0, at each width ratio of ``factors`` with its finite RMS ``factors[r]`` times the
    limit's."""
    rows = {}
    for name in "abc":
        row = rows.setdefault((0, (name, 0)), {"lim": {}, "fin": {}, "ok": {}, "squares": {}})
        for r, factor in factors.items():
            fin = [factor ** 2 * s for s in reversed(squares)]
            row["squares"][r] = (list(squares), fin)
            row["lim"][r], row["fin"][r] = (sum(x) / len(x) for x in (squares, fin))
            row["ok"][r] = True
    return Comparison(rows, list(stated), list(refusals), tuple(factors))


CLEAN = comparison({8: 1.07, 32: 1.07})
CONVERGING = comparison({8: 1.0, 32: 1.08})

PLANTS = {
    "tests.tp_checks:check_matches": (
        Plant(lambda: check_matches(comparison({8: 1.15, 32: 1.15}), 8), lambda: check_matches(CLEAN, 8),
              raises=AssertionError),
        Plant(lambda: check_matches(CLEAN, 8, at_least=4), lambda: check_matches(CLEAN, 8), raises=AssertionError),
        Plant(lambda: check_matches(comparison({8: 1.0}, stated=[("a", "S")]), 8), lambda: check_matches(CLEAN, 8),
              raises=AssertionError),
        Plant(lambda: check_matches(comparison({8: 1.0}, refusals=["R"]), 8), lambda: check_matches(CLEAN, 8),
              raises=AssertionError)),
    "tests.tp_checks:check_fires": (
        Plant(lambda: check_fires(comparison({8: 1.0}, SCATTERED), 8, None, 8 ** 0.5),
              lambda: check_fires(CLEAN, 8, None, 8 ** 0.5), raises=AssertionError),
        Plant(lambda: check_fires(CLEAN, 8, {"z"}, 8 ** 0.5), lambda: check_fires(CLEAN, 8, None, 8 ** 0.5),
              raises=AssertionError),
        # outside a one-tensor band, inside the check's own (Bonferroni over all six rows)
        Plant(lambda: check_fires(CLEAN, 8, None, 0.86), lambda: check_fires(CLEAN, 8, None, 8 ** 0.5),
              raises=AssertionError)),
    "tests.tp_checks:check_converges": (
        Plant(lambda: check_converges(comparison({8: 1.0, 32: 1.17})), lambda: check_converges(CONVERGING),
              raises=AssertionError),
        Plant(lambda: check_converges(CONVERGING, {"z"}), lambda: check_converges(CONVERGING), raises=AssertionError)),
}
