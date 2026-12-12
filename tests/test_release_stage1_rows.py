from dataclasses import replace
from fractions import Fraction
import math

import numpy as np
import pytest
from scipy import stats

from experiments.release import coord, design, seeds
from tensor_engine import ADAM, crossover, derive_for, solve
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.hyper_residual import conformance_graph
from tests.release_coord import (
    KEYS,
    LLAMA_WIDTHS,
    NOISE,
    _coord_args,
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


def test_coord_compares_a_row_resting_on_crossovers_one_sided(_derivation):
    """The logits' change rests on Adam's sign law (its uses per step: the run's batch x sequence length, traced) and
    the head's propagation split (its fan-out: the vocabulary), identity claims whose dropped terms lower its local
    slope (`Derivation.crossover_reach`): its slope check passes up to SLOPE_TOLERANCE above the derived exponent,
    however far below; below, the law the crossovers declare (tied: a path mix, at Llama's registered widths RMS^2 =
    a + b1 n^-1 + ... + b4 n^-4) is fitted (a steep decay fails it). Each crossover's own minimum width is reported,
    not gated."""
    cfg = coord._config(_coord_args(log2_lr=-10), "llama", "mup", 128, 1, [128, 256, 512])
    derivation = _derivation("mup")
    key = ("delta", "out.weight")
    found = derivation.crossover_reach("width")[key]
    assert {(r.crossover.claim, r.crossover.base[0].base) for r in found if r.crossover.tensor == "out.weight"} == {
        ("sign_update_coherence", cfg.batch_seqs * cfg.seq), ("propagation_split", cfg.vocab)}
    assert all(r.crossover.kind == "identity" and r.crossover.crossover is not None and r.direction == crossover.LOWERS
               for r in found)
    assert _slope_criteria("mup", derivation, key, 1.0, LLAMA_WIDTHS)["predicted"] == pytest.approx(0.0)
    assert coord.SLOPE_TOLERANCE == 0.15
    tolerance = coord.SLOPE_TOLERANCE
    edge, margin = _edge("mup", derivation, key, +1, LLAMA_WIDTHS)
    at_zero = _slope_criteria("mup", derivation, key, 0.0, LLAMA_WIDTHS)
    level = at_zero["low_side"][0]["level"]    # one family: the slope's margin at the run's level, as the fits
    assert margin == pytest.approx(stats.t.isf(level, 2) * at_zero["slope"]["se"]) and edge > tolerance
    for slope, holds in ((edge - 0.02, True), (edge + 0.02, False), (-1.15, True)):
        row = _slope_criteria("mup", derivation, key, slope, LLAMA_WIDTHS)
        assert row["measured"] == pytest.approx(slope, abs=0.02) and row["undetermined"] is None
        assert row["direction"] == crossover.LOWERS and _slope_holds(row) is holds
        (fit,) = row["low_side"]
        assert fit["law"] == FOURTH_ORDER and (slope < -1 or fit["a"] > 0)
        assert row["crossovers"] == [f"{r.crossover} (lowers)" for r in found]
        assert row["local_min_widths"] == [r.crossover.min_ratio(tolerance) * 128 for r in found]
    assert row["passed"] is False and fit["passed"] is False


FIRST_ORDER_SEEDS = len(LLAMA_WIDTHS) - 1    # a two-term law at Llama's widths: Hotelling needs seeds > p = 4


FOURTH_ORDER = "RMS^2 = a n^0 + b1 n^-1 + b2 n^-2 + b3 n^-3 + b4 n^-4"    # a tie's path mix at Llama's six widths


def _reached(derivation, key, *reaches):
    """A copy with ``key`` reached along width by ``reaches`` alone."""
    width = {**derivation.crossover_reach("width"), key: reaches}
    return replace(derivation, reach={**derivation.reach, "width": width})


def test_coord_compares_a_row_its_crossovers_raise_one_sided_below(_derivation):
    """A crossover whose claim the row reads with a negative coefficient (a P_eff read as 1 / P_eff) raises its local
    slope: the slope check passes down to SLOPE_TOLERANCE below the derived exponent, however far above; above, the
    mirrored law (`Reach.law`: coefficient -1/2 on the logits' sign law, RMS^-4 = a + b n^-1) is fitted, and must hold
    with a significantly positive (FIRST_ORDER_SEEDS: its lack-of-fit test needs more seeds than its 3 df)."""
    derivation = _derivation("mup")
    key = ("delta", "out.weight")
    (first, *_) = derivation.crossover_reach("width")[key]
    derivation = _reached(derivation, key, crossover.Reach(first.crossover, crossover.RAISES, Fraction(-1, 2)))
    rng = np.random.default_rng(0)
    kept = _law_row(derivation, key, lambda r: (0.03 + 0.15 / r) ** -0.5, FIRST_ORDER_SEEDS, rng)
    (fit,) = kept["low_side"]
    assert fit["law"] == "RMS^-4 = a n^0 + b n^-1" and kept["direction"] == crossover.RAISES
    assert kept["passed"] is True and kept["measured"] > 0.1
    edge, _ = _edge("mup", derivation, key, -1)
    for slope, holds in ((edge + 0.02, True), (edge - 0.02, False), (1.15, True)):
        assert _slope_holds(_slope_criteria("mup", derivation, key, slope)) is holds
    shrinking = _law_row(derivation, key, lambda r: r ** -0.4, FIRST_ORDER_SEEDS, rng)
    assert _slope_holds(shrinking) is False and shrinking["passed"] is False
    vanishing = _law_row(derivation, key, lambda r: 0.2 * r ** 0.5, FIRST_ORDER_SEEDS, rng)    # RMS^-4 ~ n^-1: a = 0
    assert _slope_holds(vanishing) is True and vanishing["passed"] is False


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


@pytest.mark.parametrize("case, reason", [
    ("mixed", "no one-sided reading along width: {} (the probes disagree in direction: per unit of the claim it "
              "falls by 1 when the claim is lowered and rises by -1 when raised, and moves by -1 with the whole gap "
              "lowered)"),
    ("both", "lower and raise"),
    ("breakpoint", "not derived, so neither is its law: {} (a breakpoint: the probes move it by 1 lowered and 2 raised "
                   "per unit of the claim)"),
    ("diverging", "not derived, so neither is its law: {} (the raised probe's sweep does not settle and its hops do "
                  "not grow periodically, so its response 5 gives the sign only)")])
def test_coord_reads_a_row_without_a_derived_one_sided_law_as_undetermined(case, reason, _derivation):
    """A crossover moving the row's slope both ways (`crossover.MIXED`), crossovers lowering and raising it, or one
    whose coefficient is not derived (a breakpoint, a diverging raised sweep) give no one-sided reading or law:
    undetermined, naming each crossover with its cause (`crossover.reach`)."""
    derivation = _derivation("mup")
    key = ("delta", "out.weight")
    (first, *_) = derivation.crossover_reach("width")[key]
    c = first.crossover
    step = crossover.PROBE * (c.leading - c.dropped)
    reaches = {"mixed": (crossover.reach(c, 0, -step, -step, -1),),
               "both": (first, crossover.Reach(c, crossover.RAISES, Fraction(-1, 2))),
               "breakpoint": (crossover.reach(c, 0, -step, 2 * step, -1),),
               "diverging": (crossover.reach(c, 0, 0, 5 * step, 0, diverging=True),)}[case]
    row = _slope_criteria("mup", _reached(derivation, key, *reaches), key, 1.0)
    assert row["passed"] is False and row["predicted"] is None and str(c) in row["undetermined"]
    assert reason.format(c) in row["undetermined"]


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


def test_a_raised_sweep_reported_unsettled_whose_hops_settle_derives_the_same_coefficients(monkeypatch, _derivation):
    """Llama's raised probes settle: read hop by hop (`solve._hop_rates`) they rise by nothing, so the coefficients
    are those of the settled sweeps."""
    expected = _derivation("mup").crossover_reach("width")
    _unsettled_raise(monkeypatch)
    derivation = _fresh_derivation("mup")
    assert derivation.crossover_reach("width") == expected
    assert any(r.coefficient is not None for rs in expected.values() for r in rs)
    assert crossover.CYCLE_RATE not in derivation.stated


@pytest.mark.parametrize("failure", ["fails", "does not settle"])
def test_a_failing_or_unsettled_probe_leaves_its_rows_mixed_naming_the_probe(monkeypatch, failure):
    probed = solve._probed_rows

    def failing_whole_gap(along, probe, sweeps=None):
        rows, settled = probed(along, probe, sweeps)
        if probe is None or probe[1] != 1:
            return rows, settled
        if failure == "fails":
            raise DerivationError("a test failure")
        return rows, False

    monkeypatch.setattr(solve, "_probed_rows", failing_whole_gap)
    derivation = _fresh_derivation("mup")
    key = ("delta", "out.weight")
    why = ("its whole-gap probe's sweep fails (a test failure)" if failure == "fails"
           else f"its whole-gap probe's sweep does not settle within {solve.PROBE_SWEEPS} sweeps")
    found = derivation.crossover_reach("width")[key]
    assert found and all((r.direction, r.why) == (crossover.MIXED, why) for r in found)
    assert why in _slope_criteria("mup", derivation, key, 1.0)["undetermined"]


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


def test_coord_low_side_requires_the_crossover_laws_leading_term(_derivation):
    """Below a one-sided row's derived exponent, the law its crossovers declare (the logits' change, a tie mixing paths
    read to fourth order at Llama's registered widths: RMS^2 = a + b1/n + ... + b4/n^4, `crossover.PATH_MIX`) must hold
    over the seeds with a leading term significantly positive: a change measured as that law, far below the derived 0,
    holds it (its decay exclusion, `coord.decay_exclusion`, is a separate pass-class test); one vanishing with
    width fails, fast (RMS^2 ~ 1/n^2: a = 0, the t-test, at 3 seeds) or slowly (RMS ~
    n^-0.3: the law does not fit, at 16 seeds, where `test_coord_mixed_low_side_fails_an_update_vanishing_with_width`
    shows its power), each passing the upper check. A single seed, or seeds that do not vary, give no standard error:
    undetermined. The lack of fit's level is this model's first look's fail share over its tests (here six: four slope
    checks, and two low-side fits, the stream's and the logits' change), the t-test's the look's pass share; the
    lack-of-fit D² is the distance of the seeds' residuals to
    the tie's null cone (`coord.mix_atoms`, the two-cone T±) against Hotelling's T²(1, 2) quantile."""
    derivation = _derivation("mup")
    key = ("delta", "out.weight")
    rng = np.random.default_rng(0)
    kept = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, 3, rng)
    (fit,) = kept["low_side"]
    assert fit["passed"] is True and _slope_holds(kept) and kept["measured"] < -coord.SLOPE_TOLERANCE
    assert fit["level"] == coord.test_level(6, 0) and fit["df"] == 2 and fit["p"] == 1    # 4 slopes, 2 fits
    assert fit["pass_level"] == coord.pass_level(0)
    assert fit["threshold"] == pytest.approx(stats.t.isf(fit["pass_level"], 2)) and fit["t"] >= fit["threshold"]
    reached = derivation.crossover_reach("width")[key]
    assert {k: v for k, v in fit["mix"].items() if k != "lead"} == coord.mix_atoms(reached)
    assert fit["mix"]["lead"] == fit["exponents"][0]
    assert len(fit["centre"]) == 2 and fit["D2_reading"] == "numerical"
    assert fit["D2_threshold"] == pytest.approx(stats.t.isf(fit["level"] / 2, 2) ** 2)    # T²(1, n - 1) = t²
    assert fit["D2"] <= fit["D2_threshold"]
    assert fit["law"] == FOURTH_ORDER and fit["order"] == 4
    fast =_law_row(derivation, key, lambda r: 0.2 / r ** 2, 3, rng)
    (fit,) = fast["low_side"]
    assert _slope_holds(fast) is True and fast["passed"] is False and fit["t"] < fit["threshold"]
    slow = _law_row(derivation, key, lambda r: 0.2 * r ** -0.6, 16, rng)
    (fit,) = slow["low_side"]
    assert _slope_holds(slow) is True and slow["passed"] is False and fit["t"] >= fit["threshold"]
    assert fit["D2"] > fit["D2_threshold"]
    for count, noise in ((1, 0.005), (3, 0.0)):
        row = _law_row(derivation, key, lambda r: 0.05 + 0.15 / r, count, rng, noise)
        assert row["passed"] is False and row["low_side"] == [] and "no standard error" in row["undetermined"]


def test_coord_reads_a_row_on_a_gain_one_cycle_as_a_mix(_derivation):
    """A row on a gain-1 cycle sums the paths through it k times, path k reading the claim with coefficient k mu (mu
    the growth per hop, `crossover.CYCLE_RATE`), with a path Gram matrix not derived: a mix (`crossover.PATH_MIX`) read
    through RMS^2 to the order its widths identify. The mHC stream's changes (mu = 1 on claims of power 2 and gap 1/2)
    get the derived power 2 and, at Llama's registered widths, drops 1/2, 1, 3/2 and 2: RMS^2 = a + b1/n + ... + b4/n^4.
    A row whose only mix is a cycle is fitted with that law, stating both, and its decay exclusion runs on the same
    family (`coord.decay_exclusion`)."""
    d = derive_for(conformance_graph(), ADAM, init_independent_of=("depth",))
    for key in (("delta", "res"), ("delta", "collapse")):
        reached = d.crossover_reach("width")[key]
        cycles = [r for r in reached if r.cycle]
        direction, power, gaps, why, mixed = coord.row_law(reached)
        assert cycles and why is None and direction == crossover.LOWERS and mixed
        assert (power, gaps) == (2, (Fraction(1, 2),))
        assert coord.law_drops(gaps, mixed, len(LLAMA_WIDTHS)) == (
            (Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)), 4, None)
    key = ("delta", "out.weight")
    derivation = _derivation("mup")
    (first, *rest) = derivation.crossover_reach("width")[key]
    reaches = (replace(first, tied=False, cycle=True), *(replace(r, tied=False) for r in rest))
    row = _law_row(_reached(derivation, key, *reaches), key, lambda r: 0.05 + 0.15 / r, 3, np.random.default_rng(0))
    (fit,) = row["low_side"]
    assert fit["law"] == FOURTH_ORDER and fit["order"] == 4
    assert fit["p"] == 1
    assert fit["passed"] is True and _slope_holds(row) and row["undetermined"] is None
    assert {crossover.CYCLE_RATE.name, crossover.PATH_MIX.name} <= set(row["stated"])
    assert fit["decayed"]["mix"] == {**fit["mix"], "lead": str(-2 * coord.DECAY)}


def test_a_mix_of_five_reaches_leaves_the_decay_not_excluded_at_ten_seeds(_derivation):
    """The cost of `crossover.PATH_MIX`'s products at a real row's shape (llama's residual stream change: four tied
    reaches crossing at 12.57, one at 4.57, coefficient 1, power 2, gap 1/2): for the change 0.05 + 0.15/r at 10 seeds
    the five-factor family's wider wedge d⊙K sits nearer (its planned noncentrality, `seeds.decay_noncentrality`, is a
    fraction of one reach's), so the decay exclusion does not reject and the row does not pass; with one of those
    reaches the same exclusion is certified and the row passes. Both laws hold."""
    key = ("delta", "out.weight")
    derivation = _derivation("mup")

    def reach(tensor, ratio):
        found = crossover.Crossover(tensor, "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1), tied=True)

    five = tuple(reach(tensor, ratio) for tensor, ratio in (("wv", 12.566370614359178), ("wo", 12.566370614359178),
                                                             ("w1", 12.566370614359178), ("w3", 12.566370614359178),
                                                             ("w2", 4.569589314312427)))
    found = {}
    for name, reaches in (("one", five[:1]), ("five", five)):
        row = _law_row(_reached(derivation, key, *reaches), key, lambda r: 0.05 + 0.15 / r, 10,
                       np.random.default_rng(0))
        (fit,) = row["low_side"]
        assert fit["passed"] is True and _slope_holds(row)
        found[name] = row, fit
    assert found["one"][0]["passed"] is True and found["one"][1]["decay"]["D2_rejects"] is True
    five = found["five"][1]["decay"]
    assert found["five"][0]["passed"] is False and five["D2_rejects"] is False
    assert 0 < seeds.decay_noncentrality(found["five"][1]) < seeds.decay_noncentrality(found["one"][1]) / 2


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


@pytest.mark.parametrize("side", coord.SIDES)
def test_an_uncrossed_row_vanishing_or_growing_like_the_decay_does_not_pass_inside_its_band(side, _derivation):
    """A row no crossover reaches (the mup stream at init) carries both decay bounds (`coord.criteria`): measured 0.3
    below its derived exponent (open side: vanishing) or above it (closed: growing), three seeds, 20 % noise, that
    side's null boundary, its bound rejects at most at its level and the row never passes (its slope check is
    unpowered there too); on its exponent both bounds reject and the row passes, and with only that side's bound
    swapped for a moved draw's, which does not reject, `coord.judge` fails it although its slope check still holds:
    the pass needs the bound."""
    derivation = _derivation("mup")
    key = ("forward", "blocks.stream")
    assert key not in derivation.crossover_reach("width")
    widths = LLAMA_WIDTHS
    exponent = float(derivation.forward["blocks.stream"].at({"width": Fraction(1)}))

    def row(shift, noise, rng):
        rms = {width: {k: [(width / widths[0]) ** ((exponent + shift) if k == key else 1.0)
                           * (1 + noise * rng.standard_normal()) for _ in range(3)] for k in KEYS} for width in widths}
        return _judged("mup", derivation, widths, rms)[key]

    moved = [row(float(coord.DECAY) * {"open": -1, "closed": 1}[side], 0.2, np.random.default_rng(seed))
             for seed in range(40)]
    assert all(r["direction"] is None and r["decay_bounds"] is not None for r in moved)
    assert not any(r["passed"] for r in moved)
    assert sum(r["decay_bounds"][side]["rejects"] for r in moved) <= 3      # level 0.0125 at the first look, 40 draws
    held = row(0.0, NOISE, np.random.default_rng(0))
    assert all(bound["rejects"] for bound in held["decay_bounds"].values()) and held["passed"]
    stray = next(r["decay_bounds"][side] for r in moved if not r["decay_bounds"][side]["rejects"])
    unbounded = {**held, "decay_bounds": {**held["decay_bounds"], side: dict(stray)}}
    coord.judge([unbounded], 0, 0)
    assert _slope_holds(unbounded) and unbounded["slope_powered"] and not unbounded["passed"]


def _look_row(derived, mean_square, seeds, rng, noise=NOISE):
    """The judged mup logits' change (a tie at Llama's widths) measured as ``mean_square`` at ``seeds`` seeds, from
    ``derived`` (the `_derivation` fixture)."""
    return _law_row(derived("mup"), ("delta", "out.weight"), mean_square, seeds, rng, noise)


def test_a_look_fails_on_a_rejection_passes_when_every_row_passes_and_otherwise_continues_to_the_cap(_derivation):
    """`coord.decide` on rows judged through `coord.criteria` from synthetic RMS: a row whose law and decay exclusion
    hold passes the look; one whose decay is not yet excluded (3 seeds at 5 % noise) continues, and fails as
    underpowered at the last look; a lack-of-fit rejection (RMS ~ n^-0.3 at 30 seeds), a missing row, a gated arm
    without tensors, or a conformance failure fails at once; a row undetermined for want of seeds (one seed) and an
    underpowered conformance check continue."""
    rng = np.random.default_rng(0)
    gated = {"mup": ["out.weight"]}
    passing = _look_row(_derivation, lambda r: 0.05 + 0.15 / r, 10, rng)
    assert passing["passed"] and passing["low_side"][0]["decay"]["D2_rejects"]
    assert coord.decide([passing], gated, [], ([], []), False) == ("PASS", [])
    early = _look_row(_derivation, lambda r: 0.05 + 0.15 / r, 3, rng, noise=0.05)
    (fit,) = early["low_side"]
    assert not (fit["decay"]["D2_rejects"] or fit["D2_rejects"] or early["slope_failure"] or early["passed"])
    assert coord.decide([early], gated, [], ([], []), False) == ("continue", ["mup delta out.weight"])
    assert coord.decide([early], gated, [], ([], []), True) == (
        "FAIL", ["underpowered at the cap: mup delta out.weight"])
    decayed = _look_row(_derivation, lambda r: 0.2 * r ** -0.6, 30, rng)
    assert decayed["low_side"][0]["D2_rejects"]
    verdict, reasons = coord.decide([decayed], gated, [], ([], []), False)
    assert verdict == "FAIL" and reasons == [f"mup delta out.weight: lack of fit rejects {FOURTH_ORDER}"]
    undetermined = _look_row(_derivation, lambda r: 0.05 + 0.15 / r, 1, rng)  # undetermined with one seed
    assert undetermined["undetermined"] and undetermined["seed_limited"]
    assert coord.decide([undetermined], gated, [], None, False)[0] == "continue"
    assert coord.decide([undetermined], gated, [], None, True)[0] == "FAIL"
    assert coord.decide([passing], gated, [("mup", "forward", "out.weight")], None, False) == (
        "FAIL", ["mup forward out.weight: missing"])
    assert coord.decide([passing], {**gated, "sp": []}, [], None, False) == ("FAIL", ["sp: no gated tensors"])
    assert coord.decide([passing], gated, [], (["width:x off"], []), False) == ("FAIL", ["width:x off"])
    assert coord.decide([passing], gated, [], ([], ["width:x underpowered"]), False) == (
        "continue", ["width:x underpowered"])
    assert coord.decide([{**passing, "passed": False, "reported": True}], gated, [], None, True) == ("PASS", [])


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


@pytest.mark.parametrize("crossover", [1.5, 8.0, None])
def test_coord_reads_a_row_measured_past_a_below_crossover_as_undetermined(crossover, _derivation):
    """A crossover below which the exponent holds (the rank reading's) bounds the measured widths (128-512 here):
    measured past it, or with it unknown, the row is undetermined, naming it; within it, the row is compared as if
    it rested on nothing (two-sided: the exponent holds exactly there) and still reports it."""
    derivation = _derivation("mup")
    key = ("forward", "out.weight")
    assert key not in derivation.crossovers_along("width", step=coord.STEPS)
    (first, *_) = derivation.crossovers[("delta", "out.weight")]
    # A crossover from a rank reading.
    below = replace(first, quantity="delta", holds="below", kind="alternatives", crossover=crossover)
    derivation = replace(derivation, crossovers={**derivation.crossovers, key: (below,)}, reach={})
    row = _slope_criteria("mup", derivation, key, -0.5)
    assert row["local_min_widths"] == []
    assert row["local_max_widths"] == [None if crossover is None else crossover * 128]
    if crossover is not None and crossover >= 512 / 128:
        assert row["undetermined"] is None and row["direction"] is None and row["crossovers"] == [str(below)]
        assert row["passed"] is True
    else:
        assert row["passed"] is False and row["predicted"] is None
        assert "measured across a crossover" in row["undetermined"] and str(below) in row["undetermined"]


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
