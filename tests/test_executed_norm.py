"""Muon's first step on the deterministic equivalent (`step_constants`) against the executed quintic, which divides each
realisation's G by its own ||G||_F (`newton_schulz.orthogonalise`), while `SpectralLaw.tau` is normalised at E ||G||_F^2.

The equivalent's finite-size error is not derived, so its band is calibrated, never chosen. Rule (`calibrated`): for
each statistic (Muon's gain; its size; the rank cap's count at each delta), budget = max over CALIBRATION (CAP_GRID)
shapes of |relative gap| + Z relative standard errors. Its output is frozen (`BUDGETS`, `COUNT_BUDGETS`): the
draws are seeded, so the rule recomputed returns it to rounding (`reproduced`), and a comparison on HELD_OUT
(CAP_HELD_OUT) shapes, each on its own seed, passes within the frozen budget + Z of its own standard errors,
so a fault the law carries on every shape widens no band. A rank-one gradient of flat parts is exact (no model term,
only the standard errors and float32's rounding)."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import step_constants as SC
from tensor_engine.claims import MUON_RANK_CAP
from tensor_engine.errors import FirstStepRefused
from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS, NEWTON_SCHULZ_STEPS, orthogonalise
from tensor_engine.step_constants import ISOLATED_VALUE, GradientLaw, Stat, StepContext, dense_columns
from tests import bands
from tests.patching import patch_claim, with_constants

pytestmark = pytest.mark.usefixtures("one_thread")

FLOAT32 = 1e-6              # relative rounding of the executed float32 quintic
DRAWS = 10000
CALIBRATION = [(8, 8, 8), (4, 16, 16), (8, 4, 16), (16, 8, 8), (3, 64, 64), (2, 64, 64), (32, 16, 16)]   # (uses, rows, cols)
HELD_OUT = [(6, 12, 12), (5, 32, 32), (12, 8, 24), (24, 12, 16), (4, 48, 64), (3, 40, 40), (20, 16, 16)]
RANK_ONE = [(8, 1, 64), (1, 16, 16)]
SEED_BASE = 1000            # a case's seed: its sizes as digits in this base, then whether it is held out
REFUSED = [(2, 2, 2), (8, 2, 64)]
CAP_GRID = [(8, 8, 8), (16, 16, 16), (32, 32, 32), (4, 16, 16), (8, 4, 16), (16, 8, 8)]
CAP_HELD_OUT = [(12, 12, 12), (24, 24, 24), (6, 8, 16), (12, 6, 12), (6, 24, 24), (20, 10, 10)]
CAP_DELTAS = [None, 0.15]       # the claim's (1/500: nearly every direction counts) and one that cuts a bulk's middle
# the rule's output on CALIBRATION and, per delta, on CAP_GRID, frozen 2026-12-02: re-frozen only from those shapes,
# with a change of the law
BUDGETS = {"gain": 0.0200285, "size": 0.0214346}
COUNT_BUDGETS = {None: 0.0160853, 0.15: 0.0404266}
FAULT = 1.05                    # planted: a law 5% high on every shape
PROFILES = {"moderate": [0.5] * 6 + [2.0] * 2, "strong": [0.2] * 3 + [3.4]}      # rows' relative variances
# the file's sampled bands, one family: gain and size per held-out and rank-one shape; per delta and held-out shape
# a count and the size's two ends; a norm root per profile and the flat one
COMPARISONS = 2 * (len(HELD_OUT) + len(RANK_ONE)) + 3 * len(CAP_DELTAS) * len(CAP_HELD_OUT) + len(PROFILES) + 1
Z = bands.z(tests=COMPARISONS)  # two-sided normal quantile, Bonferroni over them


def gradient_law(uses: int, rows: int, cols: int, profile=None, context=None) -> GradientLaw:
    x = Stat(1.0)
    return GradientLaw(rows, dense_columns(cols, uses, x), 1.0, Stat(0.1, profile=profile), float(uses), True, x,
                       context=context)


def tolerance(case, error: float, budget: float) -> float:
    """Relative band for a statistic with relative standard error ``error``: exact for a rank-one gradient of flat parts,
    else widened by ``budget``."""
    return Z * error + FLOAT32 + (0.0 if min(case) == 1 else budget)


def calibrated(comparisons) -> float:
    """The rule on (gap, standard error) comparisons: the worst |gap| + Z errors."""
    return max(abs(gap) + Z * error for gap, error in comparisons)


def reproduced(comparisons, frozen: float) -> bool:
    """Whether `calibrated` on ``comparisons`` returns ``frozen``, to the float32 quintic's rounding (seeded draws)."""
    return abs(calibrated(comparisons) - frozen) <= FLOAT32


def inside(case, comparison, budget: float) -> bool:
    """Whether a (gap, standard error) comparison on ``case`` lies inside ``budget``'s band (`tolerance`)."""
    gap, error = comparison
    return abs(gap) <= tolerance(case, error, budget)


@dataclass(frozen=True)
class Draws:
    """``DRAWS`` draws (seeded by the case and by ``held_out``) of G = scale Z1 Z2^T (uses columns
    each, scale making E ||G||_F^2 the law's `grad_f2`): the executed quintic's <G, O(G)> and ||O(G)||_F^2, G's singular values and norm, and the same step normalised at sqrt(E ||G||_F^2)
    (the fault: the equivalent's own normalisation) on the singular values, as it is and with each normalised singular
    value capped at 1 (as `SpectralLaw.values` caps tau)."""
    gain: np.ndarray
    square: np.ndarray
    s: np.ndarray
    norm: np.ndarray
    expected_norm: float
    fault_gain: np.ndarray
    fault_square: np.ndarray
    capped_gain: np.ndarray
    capped_square: np.ndarray


@functools.cache
def draws(case, held_out: bool = False) -> Draws:
    uses, rows, cols = case
    expected = math.sqrt(gradient_law(*case).grad_f2())
    scale = expected / math.sqrt(rows * cols * uses)
    gen = torch.Generator().manual_seed(((uses * SEED_BASE + rows) * SEED_BASE + cols) * 2 + held_out)
    columns = {name: np.empty(DRAWS) for name in ("gain", "square", "norm", "fault_gain", "fault_square", "capped_gain", "capped_square")}
    s = np.empty((DRAWS, min(case[1:])))
    with np.errstate(all="ignore"):         # the fault's quintic diverges on singular values past ~1.15
        for i in range(DRAWS):
            g = scale * (torch.randn(rows, uses, generator=gen, dtype=torch.float64)
                         @ torch.randn(cols, uses, generator=gen, dtype=torch.float64).T)
            o = orthogonalise(g.float()).double()
            columns["gain"][i], columns["square"][i] = (g * o).sum().item(), (o * o).sum().item()
            s[i] = torch.linalg.svdvals(g).numpy()
            p = SC.ns_iterate(5, s[i] / expected)
            columns["fault_gain"][i], columns["fault_square"][i] = (s[i] * p).sum(), (p * p).sum()
            p = SC.ns_iterate(5, np.minimum(s[i] / expected, 1.0))
            columns["capped_gain"][i], columns["capped_square"][i] = (s[i] * p).sum(), (p * p).sum()
            columns["norm"][i] = g.norm().item()
    return Draws(s=s, expected_norm=expected, **columns)


def gain_gap(gain: float, gains: np.ndarray) -> tuple[float, float]:
    """The relative gap of ``gain`` to the draws' mean, and its relative standard error."""
    return gain / gains.mean() - 1.0, gains.std(ddof=1) / math.sqrt(len(gains)) / gains.mean()


def fro_gap(fro: float, squares: np.ndarray) -> tuple[float, float]:
    """The same for the size sqrt(E ||O(G)||_F^2) (a square root halves the relative error)."""
    return fro / math.sqrt(squares.mean()) - 1.0, 0.5 * squares.std(ddof=1) / math.sqrt(len(squares)) / squares.mean()


def muon_comparisons(case, held_out: bool = False, fault: float = 1.0) -> dict[str, tuple[float, float]]:
    """(gap, standard error) of `muon_spectrum_response`'s gain and size (each times ``fault``) to the draws' through
    the shipped `orthogonalise` (default steps and eps), normalised by each draw's own norm."""
    response, d = SC.muon_spectrum_response(gradient_law(*case)), draws(case, held_out)
    return {"gain": gain_gap(fault * response.gain, d.gain), "size": fro_gap(fault * response.fro, d.square)}


def gain_error(case, gain: float, gains: np.ndarray) -> tuple[float, float]:
    """The relative gap of ``gain`` to the draws' mean, and its band."""
    gap, error = gain_gap(gain, gains)
    return gap, tolerance(case, error, BUDGETS["gain"])


def fro_error(case, fro: float, squares: np.ndarray) -> tuple[float, float]:
    """The same for the size."""
    gap, error = fro_gap(fro, squares)
    return gap, tolerance(case, error, BUDGETS["size"])


@pytest.mark.parametrize("name", BUDGETS)
def test_the_frozen_muon_budgets_are_the_rules_output(name):
    assert reproduced([muon_comparisons(case)[name] for case in CALIBRATION], BUDGETS[name])


@pytest.mark.parametrize("case", HELD_OUT)
def test_muons_gain_and_size_match_the_executed_quintic_on_held_out_shapes(case):
    """The law's gain and size against the executed quintic's, inside the band frozen from other shapes and seeds."""
    for name, comparison in muon_comparisons(case, held_out=True).items():
        assert inside(case, comparison, BUDGETS[name]), (case, name, comparison)


@pytest.mark.parametrize("name", BUDGETS)
def test_a_law_at_fault_on_every_shape_fails_the_frozen_band_and_its_reproduction(name):
    """Planted: `FAULT` in the law, on calibration and held-out shapes alike. A budget recomputed on it would grow with
    the fault; frozen, it is not reproduced, and every held-out comparison lies outside it."""
    assert not reproduced([muon_comparisons(case, fault=FAULT)[name] for case in CALIBRATION], BUDGETS[name])
    for case in HELD_OUT:
        assert not inside(case, muon_comparisons(case, held_out=True, fault=FAULT)[name], BUDGETS[name]), case


@pytest.mark.parametrize("case", [(6, 12, 12), (5, 32, 32), (3, 40, 40)])
def test_the_frozen_band_rejects_the_law_at_one_iteration_fewer(case):
    """Planted: the equivalent read through one quintic iteration fewer than the executed step lies outside the
    frozen gain band on held-out shapes of few uses. (The equivalent's own normalisation with values capped at 1
    does not on a bulk: its mean gain is inside the band of the reading on six of the seven held-out shapes, measured;
    the band tells the two normalisations apart on rank one and by the uncapped quintic's divergence only.)"""
    response = SC.muon_spectrum_response(gradient_law(*case), steps=NEWTON_SCHULZ_STEPS - 1)
    error, band = gain_error(case, response.gain, draws(case, held_out=True).gain)
    assert abs(error) > band, (case, error, band)


@pytest.mark.parametrize("case", RANK_ONE)
def test_muons_gain_and_size_are_exact_on_a_rank_one_gradient_of_flat_parts(case):
    """The same comparison with no model term: only the standard errors and float32's rounding."""
    response = SC.muon_spectrum_response(gradient_law(*case))
    d = draws(case)
    for error, band in (gain_error(case, response.gain, d.gain), fro_error(case, response.fro, d.square)):
        assert abs(error) <= band, (case, error, band)


@pytest.mark.parametrize("case", [(8, 1, 64), (1, 16, 16), (8, 8, 8), (8, 4, 16)])
def test_the_equivalents_own_normalisation_is_not_the_executed_one(case):
    """Planted: the same comparison with the simulation normalised at sqrt(E ||G||_F^2) lies outside the band. The
    quintic diverges on the draws whose singular value exceeds ~1.15 of it, so the fault's mean is non-finite (outside
    by definition; on bulk cases only where the draws are few enough to hit it: 1 and 6 of 10000 here): the comparison
    tells the two normalisations apart on rank one and on a small bulk."""
    response = SC.muon_spectrum_response(gradient_law(*case))
    d = draws(case)
    assert not np.isfinite(d.fault_gain).all()
    with np.errstate(invalid="ignore"):
        faults = (gain_error(case, response.gain, d.fault_gain), fro_error(case, response.fro, d.fault_square))
    for error, band in faults:
        assert not abs(error) <= band, (case, error, band)


@pytest.mark.parametrize("case", [(8, 1, 64), (1, 16, 16)])
def test_the_equivalents_normalisation_with_values_capped_at_one_is_not_the_executed_one_on_rank_one(case):
    """Planted: the finite version of the fault above (each normalised singular value capped at 1): a rank-one gradient's
    value is ||G||_F, not sqrt(xi) (-12% in gain, -17% in size, measured, against the exact band)."""
    response = SC.muon_spectrum_response(gradient_law(*case))
    d = draws(case)
    assert np.isfinite(d.capped_gain).all()
    for error, band in (gain_error(case, response.gain, d.capped_gain), fro_error(case, response.fro, d.capped_square)):
        assert abs(error) > band, (case, error, band)


@pytest.mark.parametrize("case", REFUSED)
@pytest.mark.parametrize("step", [SC.muon_spectrum_response, SC.muon_rank_cap_range])
def test_a_law_holding_values_above_the_norm_is_refused(case, step):
    """2 flat uses on 2 x 2 and 8 on 2 x 64: the equivalent holds singular values above ||G||_F, which the executed
    quintic's per-realisation norm does not."""
    with pytest.raises(FirstStepRefused, match=r"above \|\|G\|\|_F"):
        step(gradient_law(*case))


def executed_count(d: Draws, delta: float, norm) -> np.ndarray:
    """#{(s_j / (norm + eps))^2 >= delta^2} per draw (``norm``: each draw's ||G||_F, or the expected one)."""
    return ((d.s / (np.asarray(norm)[..., None] + NEWTON_SCHULZ_EPS)) ** 2 >= delta ** 2).sum(axis=1)


def cap_delta(monkeypatch, delta: float | None) -> float:
    """The claim's delta, or ``delta`` patched into it where given."""
    if delta is not None:
        patch_claim(monkeypatch, SC, "MUON_RANK_CAP", with_constants(MUON_RANK_CAP, delta=Fraction(delta)))
    return float(SC.MUON_RANK_CAP.value("delta"))


def law_count(case) -> float:
    """The law's count ((lower / lo)^2) of the rank cap on ``case`` under the claim as it now stands."""
    return (SC.muon_rank_cap_range(gradient_law(*case))[0] / float(MUON_RANK_CAP.value("lo"))) ** 2


def count_comparison(case, delta: float, held_out: bool = False, cut: float = 1.0,
                     fault: float = 1.0) -> tuple[float, float]:
    """(gap, standard error) of the law's count (times ``fault``), under the claim as the caller patched it to
    ``delta``, to the executed E #{(s_j / (||G||_F + eps))^2 >= (cut delta)^2} over the draws, each over its own norm."""
    d = draws(case, held_out)
    counts = executed_count(d, cut * delta, d.norm)
    return fault * law_count(case) / counts.mean() - 1.0, counts.std(ddof=1) / math.sqrt(DRAWS) / counts.mean()


def count_inside(comparison, budget: float) -> bool:
    """Whether a count's (gap, standard error) lies inside ``budget``'s band."""
    gap, error = comparison
    return abs(gap) <= budget + Z * error


@pytest.mark.parametrize("delta", CAP_DELTAS)
def test_the_frozen_count_budgets_are_the_rules_output(delta, monkeypatch):
    patched = cap_delta(monkeypatch, delta)
    assert reproduced([count_comparison(case, patched) for case in CAP_GRID], COUNT_BUDGETS[delta])


@pytest.mark.parametrize("delta", CAP_DELTAS)
@pytest.mark.parametrize("case", CAP_HELD_OUT)
def test_the_rank_cap_counts_the_executed_normalisation(case, delta, monkeypatch):
    """The law's count against the executed one (held out) inside the frozen budget; and the executed size inside
    [lower, upper]: the upper end (the claim's) up to the standard errors, the lower end (the equivalent's estimate of
    it, a root of its count) up to the standard errors and the budget, one-sided (the executed size is held above the
    lower end only)."""
    budget = COUNT_BUDGETS[delta]
    delta = cap_delta(monkeypatch, delta)
    hi = float(MUON_RANK_CAP.value("hi"))
    lower, upper = SC.muon_rank_cap_range(gradient_law(*case))
    d = draws(case, held_out=True)
    assert count_inside(count_comparison(case, delta, held_out=True), budget), case
    size = math.sqrt(d.square.mean())
    size_error = 0.5 * d.square.std(ddof=1) / math.sqrt(DRAWS) / size
    assert size >= lower / math.sqrt(1 + budget) - Z * size_error
    assert size <= upper + Z * size_error
    assert upper == pytest.approx(hi * math.sqrt(min(case)), rel=1e-6)


@pytest.mark.parametrize("delta", CAP_DELTAS)
def test_a_count_law_at_fault_on_every_shape_fails_the_frozen_band_and_its_reproduction(delta, monkeypatch):
    """Planted: `FAULT` in the law's count, on calibration and held-out shapes alike."""
    budget, patched = COUNT_BUDGETS[delta], cap_delta(monkeypatch, delta)
    assert not reproduced([count_comparison(case, patched, fault=FAULT) for case in CAP_GRID], budget)
    for case in CAP_HELD_OUT:
        assert not count_inside(count_comparison(case, patched, held_out=True, fault=FAULT), budget), case


@pytest.mark.parametrize("case", [(12, 12, 12), (24, 24, 24)])
def test_the_frozen_count_band_rejects_a_cut_a_tenth_off(case, monkeypatch):
    """Planted: the executed count at a cut a tenth above the law's lies outside the frozen count band."""
    comparison = count_comparison(case, cap_delta(monkeypatch, 0.15), held_out=True, cut=1.1)
    assert not count_inside(comparison, COUNT_BUDGETS[0.15])


@pytest.mark.parametrize("case", [(8, 8, 8), (8, 4, 16), (16, 8, 8)])
def test_the_count_check_tells_the_expected_norm_from_the_executed_one(case):
    """Planted: counting on singular values over sqrt(E ||G||_F^2) differs from the executed count (the per-draw norm)
    beyond the standard error of their paired difference, at a delta cutting the bulk (0.15)."""
    d = draws(case)
    executed, fault = executed_count(d, 0.15, d.norm), executed_count(d, 0.15, np.full(DRAWS, d.expected_norm))
    difference = fault - executed
    assert abs(difference.mean()) > Z * difference.std(ddof=1) / math.sqrt(DRAWS)


# ----- a rank-one gradient: one value at tau = 1, ||G||_F^2 over its mean a product of Gaussian quadratic forms

RANK_ONE_DRAWS = 1_000_000


def norm_root_draws(profile, cols: int) -> tuple[float, float]:
    """E (||G||_F^2 / E ||G||_F^2)^(1/2) and its standard error for G = R^1/2 z_1 z_2^T (one use; z_1 over the rows, z_2 over
    the cols), ||G||_F^2 = (z_1^T R z_1)(z_2^T z_2); R = diag(profile / mean), whose identity is checked on three explicit G."""
    rng = np.random.default_rng(len(profile) + cols)
    rows = len(profile)
    r = np.asarray(profile) / np.mean(profile)
    z1, z2 = rng.standard_normal((RANK_ONE_DRAWS, rows)), rng.standard_normal((RANK_ONE_DRAWS, cols))
    g = np.sqrt(r)[:, None] * z1[:3, :, None] * z2[:3, None, :]
    assert np.allclose(np.sum(g ** 2, axis=(1, 2)), (r * z1[:3] ** 2).sum(axis=1) * (z2[:3] ** 2).sum(axis=1))
    values = np.sqrt((r * z1 ** 2).sum(axis=1) * (z2 ** 2).sum(axis=1) / (r.sum() * cols))
    return float(values.mean()), float(values.std() / math.sqrt(RANK_ONE_DRAWS))


def rank_one_reading(profile, cols: int):
    """The rank-one law's E xi^(1/2) (`SpectralLaw.sum` at power 1/2 of 1), whether it is matched, and whether the
    law's step context states `ISOLATED_VALUE`."""
    context = StepContext(None, 1, 1, tracked=frozenset())
    law = gradient_law(1, len(profile), cols, np.asarray(profile) / np.mean(profile), context)
    spectrum, _ = SC.gradient_spectrum(law)
    assert spectrum.rank == 1.0 and spectrum.single.sum() == 1 and spectrum.tau[spectrum.single][0] == pytest.approx(1.0)
    return spectrum.sum(lambda tau: np.ones_like(tau), 0.5), spectrum.matched, ISOLATED_VALUE in context.stated


def test_a_rank_one_gradient_of_flat_parts_is_exact_and_unstated():
    """Flat rows and columns: ||G||_F^2 is a product of chi^2 forms, which the norm rule integrates: the law's E xi^(1/2)
    equals the draws' to their standard errors; `matched` is False and `ISOLATED_VALUE` is not stated."""
    law, matched, stated = rank_one_reading([1.0] * 8, 16)
    draw, error = norm_root_draws([1.0] * 8, 16)
    assert abs(law - draw) <= Z * error and not matched and not stated


@pytest.mark.parametrize("name", PROFILES)
def test_a_rank_one_gradient_over_nonflat_rows_is_a_gamma_match_and_stated(name):
    """A weighted chi^2 over the rows is read as a Gamma at its mean and variance: `matched`, `ISOLATED_VALUE` stated. The
    reading is not equal to the simulated E xi^(1/2) (the gap is resolved) but inside the derived moment bracket: for any
    xi >= 0 with E xi = 1, 1 / sqrt(E xi^2) <= E xi^(1/2) <= 1 (Jensen; Hoelder), and the Gamma match has the true E xi^2
    (the profile's (1 + 2 Sum r^2 / (Sum r)^2) (1 + 2 / cols)), so both lie in it and |law / draw - 1| <= sqrt(E xi^2) - 1.
    That bound is 25% and 66% here against measured gaps of -0.4% and -2.8% (measurements, not thresholds): it rules
    out little; the match has no tighter derived error."""
    law, matched, stated = rank_one_reading(PROFILES[name], 16)
    draw, error = norm_root_draws(PROFILES[name], 16)
    assert matched and stated
    r = np.asarray(PROFILES[name])
    second_moment = (1.0 + 2.0 * np.sum(r ** 2) / r.sum() ** 2) * (1.0 + 2.0 / 16)
    gap = abs(law / draw - 1.0)
    assert Z * error < gap <= math.sqrt(second_moment) - 1.0 + Z * error


def test_the_gamma_reading_check_fails_for_the_flat_reading_of_nonflat_rows():
    """Planted: a flat-rows law (a chi^2, exact) against the strongly non-flat draws is farther than the Gamma match."""
    flat, _, _ = rank_one_reading([1.0] * 4, 16)
    law, _, _ = rank_one_reading(PROFILES["strong"], 16)
    draw, error = norm_root_draws(PROFILES["strong"], 16)
    assert abs(flat / draw - 1.0) > abs(law / draw - 1.0) + Z * error
