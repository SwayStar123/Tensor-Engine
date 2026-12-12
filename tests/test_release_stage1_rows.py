from dataclasses import replace
from fractions import Fraction
import math

import numpy as np
import pytest

from experiments.release import coord, design
from tensor_engine import crossover, solve
from tests.release_coord import (
    KEYS,
    LLAMA_WIDTHS,
    _criteria,
    _derivation,
    _fresh_derivation,
    _judged,
    _seeds,
    _slope_holds,
)


def _edge(arm, derivation, key, side, widths=(128, 256, 512)):
    """The slope ``side`` (+1 above, -1 below) of ``key``'s derived exponent at which its check turns: SLOPE_TOLERANCE
    plus the row's margin (`coord.slope_margin`, set by the seeds' spread alone), and that margin."""
    row = _slope_criteria(arm, derivation, key, 0.0, widths)
    margin = row["slope_margin"]
    assert margin > 0 and row["slope_powered"]
    return row["predicted"] + side * (coord.SLOPE_TOLERANCE + margin), margin


def test_coord_reads_a_quantity_resting_on_a_violated_requirement_as_undetermined(_derivation):
    """SP's residual branches outgrow the stream along width (its forward rule keeps only the stream's own term), and
    its SiLU reads an input growing with width: the stream's scales, and the logits' change, rest on those violations
    (`Derivation.unsound`) and read undetermined with them; so does the logits' init scale, behind the final norm,
    whose eps makes it scale-free only under a statement (`solve._scale_free`)."""
    derivation = _derivation("sp")
    unsound = derivation.unsound_along({"width": Fraction(1)})
    rows = _criteria("sp", derivation)
    assert {key for key, row in rows.items() if row["undetermined"]} == set(unsound) & set(rows) == {
        ("forward", "blocks.stream"), ("delta", "blocks.stream"), ("forward", "out.weight"), ("delta", "out.weight")}
    for key, violations in unsound.items():
        if key in rows:
            assert rows[key]["predicted"] is None and rows[key]["passed"] is False and rows[key]["reported"] is True
            assert rows[key]["measured"] == pytest.approx(1.0, abs=0.02)
            assert rows[key]["violations"] == [{"tensor": v.tensor, "quantity": v.quantity, "issue": v.issue}
                                               for v in violations]
            for tensor in {v.tensor for v in violations}:
                assert rows[key]["undetermined"].count(f"{tensor} (") == 1
            assert violations[0].issue in rows[key]["undetermined"]
            assert rows[key]["undetermined"].count(violations[0].issue) == 1
    assert any(v.issue.startswith("violated: branches of") for v in unsound["forward", "blocks.stream"])


def test_coord_reports_only_the_baselines_rows_resting_on_violated_requirements(_derivation):
    """SP (`UNSOUND_REPORTED`) is outside the theory's domain: its rows resting on violated requirements are reported,
    not failed. The same violations on the μP arm, and an SP row undetermined for another reason, are not."""
    sp = _derivation("sp")
    mup = replace(_derivation("mup"), unsound=sp.unsound)
    key = ("delta", "out.weight")
    assert _criteria("sp", sp)[key]["reported"] is True and coord.UNSOUND_REPORTED == ("sp",)
    row = _criteria("mup", mup)[key]
    assert row["undetermined"] and row["reported"] is False and row["passed"] is False
    sp = replace(sp, delta={k: v for k, v in sp.delta.items() if k != key[1]},
                 unsound={k: v for k, v in sp.unsound.items() if k != key})
    row = _criteria("sp", sp)[key]
    assert row["undetermined"] == "the derivation's delta exponent is None" and row["reported"] is False


def _slope_criteria(arm, derivation, key, slope, widths=(128, 256, 512)):
    """The row of ``key`` when every RMS grows like width^slope (three noisy seeds)."""
    rng = np.random.default_rng(0)
    rms = {width: {k: _seeds(float(width) ** (slope if k == key else 1.0), rng) for k in KEYS} for width in widths}
    return _judged(arm, derivation, widths, rms)[key]


FIRST_ORDER_SEEDS = len(LLAMA_WIDTHS) - 1    # a two-term law at Llama's widths: Hotelling needs seeds > p = 4


FOURTH_ORDER = "RMS^2 = a n^0 + b1 n^-1 + b2 n^-2 + b3 n^-3 + b4 n^-4"    # a tie's path mix at Llama's six widths


def _reached(derivation, key, *reaches):
    """A copy with ``key`` reached along width by ``reaches`` alone."""
    width = {**derivation.crossover_reach("width"), key: reaches}
    return replace(derivation, reach={**derivation.reach, "width": width})


def test_a_raising_rows_decay_exclusion_tests_growth_on_its_open_side():
    """A raising row's slope check bounds it below (`coord.slope_check`), so the decay it must exclude is growth: RMS
    times n^+DECAY (`coord.decay_shift`). On RMS^-2 = a + b/r (a crossover raising the row: coefficient −1) the
    decayed fit's leading exponent is −2·DECAY, the law itself is excluded, and the law times n^+DECAY is not."""
    claim = crossover.Crossover("c", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (), 0.5, 2,
                                None, (), True)
    reached = (crossover.Reach(claim, crossover.RAISES, Fraction(-1)),)
    ratios = [2.0 ** k for k in range(6)]
    law = (1 + 2 / np.asarray(ratios)) ** -0.5
    noise = np.exp(0.002 * np.random.default_rng(3).standard_normal((40, len(ratios))))
    level = coord.pass_level(0)
    for truth, excluded in ((law, True), (law * np.asarray(ratios) ** float(coord.DECAY), False)):
        why, (fit,), _ = coord.law_fit(reached, Fraction(0), ratios, truth * noise)
        assert why is None and fit["law"] == "RMS^-2 = a n^0 + b n^-1"
        assert fit["decayed"]["exponents"][0] == str(-2 * coord.DECAY)
        assert coord.decay_exclusion(fit, level)["D2_rejects"] is excluded


def _unsettled_raise(monkeypatch):
    """Report every raised probe's sweep (`solve._probed_rows`) as not settling, as a gain-1 cycle's does."""
    probed = solve._probed_rows

    def unsettled(along, probe, sweeps=None):
        rows, settled = probed(along, probe, sweeps)
        return rows, settled and (probe is None or probe[1] > 0)

    monkeypatch.setattr(solve, "_probed_rows", unsettled)


def test_a_diverging_raised_probe_names_its_cause_in_the_gate(monkeypatch):
    """A raised sweep that does not settle (`solve.PROBE_SWEEPS`) and whose hops do not grow periodically leaves the
    logits' change without a coefficient; coord's row names the crossovers and the cause."""
    _unsettled_raise(monkeypatch)
    monkeypatch.setattr(solve, "_hop_rates", lambda *args: None)
    derivation = _fresh_derivation("mup")
    key = ("delta", "out.weight")
    found = derivation.crossover_reach("width")[key]
    assert found and all(r.coefficient is None and "do not grow periodically" in r.why for r in found)
    row = _slope_criteria("mup", derivation, key, 1.0)
    assert all(f"{r.crossover} ({r.why})" in row["undetermined"] for r in found)


def test_coord_keeps_the_two_sided_check_for_a_row_without_crossovers(_derivation):
    derivation = _derivation("mup")
    key = ("forward", "out.weight")
    assert _slope_criteria("mup", derivation, key, 1.0)["predicted"] == pytest.approx(-0.5)
    assert coord.SLOPE_TOLERANCE == 0.15
    assert key not in derivation.crossover_reach("width")
    above, _ = _edge("mup", derivation, key, +1)
    below, _ = _edge("mup", derivation, key, -1)
    for slope, passes in ((below + 0.02, True), (below - 0.02, False), (above - 0.02, True), (above + 0.02, False)):
        row = _slope_criteria("mup", derivation, key, slope)
        assert row["direction"] is None and row["crossovers"] == [] and row["passed"] is passes


def _law_row(derivation, key, mean_square, seeds, rng, noise=0.005):
    """The judged row of ``key`` measured with RMS = sqrt(mean_square(n / 128)) times 1 + N(0, noise^2) per seed and
    width (multiplicative, at the measured seed spread); every other row's seeds as noisy at RMS 1."""
    rms = {width: {k: [(math.sqrt(mean_square(width / LLAMA_WIDTHS[0])) if k == key else 1.0)
                       * (1 + noise * rng.standard_normal()) for _ in range(seeds)] for k in KEYS}
           for width in LLAMA_WIDTHS}
    return _judged("mup", derivation, LLAMA_WIDTHS, rms)[key]


def test_coord_reads_a_mixed_row_through_its_rms_squared_whatever_its_coefficients(_derivation):
    """A mix's law is its RMS^2, a polynomial in the paths' z (`crossover.PATH_MIX`), so its power is 2 and its gap
    p (leading - dropped) / 2 whatever coefficient its reaches carry: tied reaches of coefficients 1/2 and 1 (unmixed
    laws of powers 4 and 2, undetermined together) give one RMS^2 law."""
    key = ("delta", "out.weight")
    first, second = _derivation("mup").crossover_reach("width")[key]
    halved = replace(first, coefficient=Fraction(1, 2))
    gap = Fraction(first.crossover.power) * (first.crossover.leading - first.crossover.dropped) / 2
    assert coord.row_law((halved, second)) == (crossover.LOWERS, 2, (gap,), None, True)
    unmixed = coord.row_law((replace(halved, tied=False), replace(second, tied=False)))
    assert unmixed[1] is None and "different powers" in unmixed[3]


def test_coord_reads_a_row_without_a_mix_to_first_order(_derivation):
    """A row no tied or cyclic reach mixes keeps the first-order law, without `crossover.PATH_MIX`, and an exact null
    (K = {0}: its D² is Hotelling's T²); a mixed one at three widths, which identify only the first order, is
    undetermined."""
    key = ("delta", "out.weight")
    derivation = _derivation("mup")
    found = derivation.crossover_reach("width")[key]
    assert all(r.tied and not r.cycle for r in found)
    row = _law_row(_reached(derivation, key, *(replace(r, tied=False) for r in found)), key,
                   lambda r: 0.05 + 0.15 / r, FIRST_ORDER_SEEDS, np.random.default_rng(0))
    (fit,) = row["low_side"]
    assert fit["law"] == "RMS^2 = a n^0 + b n^-1" and fit["order"] == 1 and row["passed"] is True
    ys = np.array([row["rms"][str(w)] for w in LLAMA_WIDTHS]).T ** 2
    z = ys @ coord.lack_of_fit_basis(fit["exponents"], fit["ratios"], np.ones(len(LLAMA_WIDTHS)))     # v = r^0
    centre = z.mean(axis=0)
    assert "mix" not in fit and fit["D2_reading"] == "Hotelling's T², exact"
    assert fit["p"] == len(LLAMA_WIDTHS) - 2
    assert fit["D2"] == pytest.approx(len(z) * centre @ np.linalg.solve(np.cov(z, rowvar=False), centre), rel=1e-9)
    assert "normaliser" not in fit and np.asarray(fit["map"]) == pytest.approx(coord.lack_of_fit_basis(
        fit["exponents"], fit["ratios"], np.ones(len(LLAMA_WIDTHS))))
    assert crossover.PATH_MIX.name not in row["stated"]
    mixed = _slope_criteria("mup", _derivation("mup"), key, -0.5)
    assert mixed["passed"] is False and mixed["low_side"] == []
    assert mixed["undetermined"] == ("its 3 widths do not identify the second order of its path mix, where a mix first "
                                     "departs from a pure power (`crossover.PATH_MIX`)")


def test_coord_reads_a_mixed_row_of_several_gaps_as_undetermined(_derivation):
    """The null set is derived for one gap (`crossover.PATH_MIX`): a tie of gaps 1/2 and 1, whose second order
    six widths identify, is undetermined, naming why."""
    derivation = _derivation("mup")
    key = ("delta", "out.weight")
    first, second = derivation.crossover_reach("width")[key]
    changed = replace(second, crossover=replace(second.crossover, dropped=Fraction(0)))
    derivation = _reached(derivation, key, first, changed)
    widths = LLAMA_WIDTHS
    assert len(widths) == 6
    gaps = coord.row_law(derivation.crossover_reach("width")[key])[2]
    assert gaps == (Fraction(1, 2), Fraction(1)) and coord.law_drops(gaps, True, len(widths))[2] is None
    rng = np.random.default_rng(0)
    row = _judged("mup", derivation, widths, {width: {k: _seeds(1.0, rng) for k in KEYS} for width in widths})[key]
    assert row["passed"] is False and row["low_side"] == [] and row["undetermined"] == (
        "its path mix has several gaps; the null set its lack-of-fit test rests on is derived for one gap "
        "(`crossover.PATH_MIX`)")


@pytest.mark.parametrize("kind", ["bound", "alternatives", "lower"])
def test_coord_reads_a_row_resting_on_a_crossover_of_a_claim_not_an_identity_as_undetermined(kind, _derivation):
    """The one-sided reading is derived only for identities: one crossover of another kind makes the row undetermined,
    naming it."""
    derivation = _derivation("mup")
    key = ("delta", "out.weight")
    first, *rest = derivation.crossover_reach("width")[key]
    changed = replace(first, crossover=replace(first.crossover, kind=kind))
    row = _slope_criteria("mup", _reached(derivation, key, changed, *rest), key, 1.0)
    assert row["passed"] is False and row["predicted"] is None and str(changed.crossover) in row["undetermined"]


def test_coord_compares_a_crossover_of_unknown_base_one_sided_and_reports_no_minimum_width(_derivation):
    """The one-sided slope check and the open decay bound do not depend on where the crossover is; the closed bound
    starts from K's least end ratio, which an unknown crossover leaves at its unbounded β's limit
    (`coord.family_end_ratio`), so an unmixed row it reaches holds every check but has no closed-bound power on K
    (`design._bounded`) and does not pass. A path mix's null set needs the crossover (`coord.mix_atoms`), so a mixed
    row reached by an unknown crossover is undetermined."""
    derivation = _derivation("mup")
    key = ("delta", "out.weight")
    first, *rest = derivation.crossover_reach("width")[key]
    unknown = replace(first, crossover=replace(first.crossover, crossover=None))
    unmixed = (replace(unknown, tied=False), *(replace(r, tied=False) for r in rest))
    derivation = _reached(derivation, key, *unmixed)
    row = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, FIRST_ORDER_SEEDS, np.random.default_rng(0))
    assert row["undetermined"] is None and row["direction"] == crossover.LOWERS
    assert _slope_holds(row) and row["slope_powered"] and row["decay_bounds"]["open"]["rejects"]
    assert all(fit["passed"] and fit["decay"]["D2_rejects"] for fit in row["low_side"])
    ratios = tuple(width / LLAMA_WIDTHS[0] for width in LLAMA_WIDTHS)
    power = coord.law_terms(unmixed, len(LLAMA_WIDTHS))[1]
    assert design._bounded(crossover.LOWERS, power, Fraction(0), unmixed, None, ratios, "closed") is not None
    assert row["passed"] is False
    assert row["local_min_widths"][0] is None
    derivation = _reached(derivation, key, unknown, *rest)
    row = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, 3, np.random.default_rng(0))
    assert "ratio is unknown" in row["undetermined"] and row["passed"] is False
