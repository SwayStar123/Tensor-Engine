import math
from fractions import Fraction

import pytest
from scipy import stats

from experiments.release import coord, design
from tensor_engine import Mono
from tensor_engine.validate import n_tests
from tests.release_coord import _CHECKS, _derivation, _row, _run_coord

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_coord_compares_every_arm_with_its_own_derived_exponents"})

# at 3 seeds the μP and engine rows' slope checks need up to 4 (`Check.seeds_needed`, design 1 × 32); 5 power them all
COORD_RUN_SEEDS = 5
COORD_RUN_WIDTHS = (128, 256, 512, 1024)    # a tied row's path mix to second order (`coord.law_drops`)


@pytest.fixture(scope="module")
def coord_run(tmp_path_factory):
    return _run_coord(tmp_path_factory.mktemp("coord"), ",".join(map(str, COORD_RUN_WIDTHS)), 2, COORD_RUN_SEEDS,
                      engine_conformance=lambda cfg, **options: _CHECKS)


def test_coord_judges_the_rows_in_one_family_with_the_conformance_checks(coord_run):
    """One fail-class family per model run: the lack-of-fit level, and the slope margins', is the first look's
    `coord.test_level` over the slope checks, the fits and the conformance checks; the t-tests and decay exclusions
    run at the look's whole pass share (`coord.pass_level`)."""
    rows = coord_run[1]["criteria"]
    fits = [fit for row in rows for fit in row["low_side"]]
    slopes = [row for row in rows if row["slope"] is not None]
    level = coord.test_level(len(slopes) + len(fits) + n_tests(_CHECKS["width"]), 0)
    assert fits and slopes and {fit["level"] for fit in fits} == {level}
    assert {fit["pass_level"] for fit in fits} == {coord.pass_level(0)} and level < coord.pass_level(0)
    assert all(fit["threshold"] == pytest.approx(stats.t.isf(coord.pass_level(0), fit["df"])) for fit in fits)
    assert [row["slope_margin"] for row in slopes] == [coord.slope_check(row).margin(level) for row in slopes]


def test_coord_compares_every_arm_with_its_own_derived_exponents(coord_run, _derivation):
    code, result = coord_run
    assert {row["arm"] for row in result["criteria"]} == {"sp", "mup", "engine"}
    assert {(row["quantity"], row["tensor"]) for row in result["criteria"]} == {
        (quantity, tensor) for quantity in ("forward", "delta") for tensor in ("blocks.stream", "out.weight")}
    derivations = {arm: _derivation(arm) for arm in ("sp", "mup", "engine")}
    unsound = derivations["sp"].unsound_along({"width": Fraction(1)})
    fitted = 0
    powered, refused = [], []
    for row in result["criteria"]:
        assert math.isfinite(row["measured"])
        if row["arm"] == "sp" and (row["quantity"], row["tensor"]) in unsound:
            assert row["undetermined"] and row["predicted"] is None and row["passed"] is False and row["reported"]
            continue
        assert row["undetermined"] is None and math.isfinite(row["predicted"]) and row["reported"] is False
        d = derivations[row["arm"]]
        key = (row["quantity"], row["tensor"])
        found = tuple(r for r in d.crossover_reach("width").get(key, ()) if r.crossover.applies(coord.STEPS))
        below = [str(c) for c in d.crossovers_along("width", step=coord.STEPS).get(key, ()) if c.holds == "below"]
        assert row["direction"] == coord.row_law(found)[0] and row["crossovers"] == [
            f"{r.crossover} ({r.direction})" for r in found] + below
        assert len(row["low_side"]) == bool(found)
        fitted += bool(found)
        if row["arm"] != "sp":      # the engine and μP arms hold every check, powered, the low side included
            assert row["slope_seeds_needed"] is None and row["slope_failure"] is None, row
            assert all(fit["passed"] and fit["decay"]["D2_rejects"] for fit in row["low_side"]), row
            _, power, _, _, mix = coord.law_terms(found, len(COORD_RUN_WIDTHS)) if found else (None, 1, (), 0, None)
            ratios = tuple(width / COORD_RUN_WIDTHS[0] for width in COORD_RUN_WIDTHS)
            exponent = (d.forward if key[0] == "forward" else d.delta)[key[1]].at({"width": Fraction(1)})
            # they pass where both decay bounds have power on K at these widths (the stream's change: no, m κ < 1)
            both = all(design._bounded(row["direction"], power, exponent, found, mix, ratios, side) is None
                       for side in coord.SIDES)
            (powered if both else refused).append(row)
    assert fitted
    assert powered and {row["arm"] for row in powered} & {"engine"}
    assert all(row["passed"] is True for row in powered), powered
    assert not any(row["passed"] for row in refused), refused
    for arm in ("engine", "mup"):    # the logits' init scale and one-step change derived for the μP family
        assert _row(result, arm, "forward", "out.weight")["predicted"] == pytest.approx(-0.5)
        assert _derivation(arm).delta["out.weight"] == Mono()
    assert _row(result, "sp", "forward", "out.weight")["predicted"] != pytest.approx(-0.5)
    assert result["issues"]["sp"] and not result["issues"]["engine"]
    assert result["conformance_failures"] == []
    assert result["kind"] == "diagnostic" and result["verdict"] is None and result["passed"] is None and code == 0
