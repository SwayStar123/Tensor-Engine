"""Muon's first step on the deterministic equivalent (`step_constants`) against the executed quintic, which divides each
realisation's G by its own ||G||_F (`newton_schulz.orthogonalise`), while `SpectralLaw.tau` is normalised at E ||G||_F^2.

The equivalent's finite-size error is not derived, so its budget is calibrated: per statistic (gain; size; the rank
cap's count at each delta) the worst upper confidence limit |gap| + z errors over CALIBRATION (CAP_GRID), frozen in
`BUDGETS` / `COUNT_BUDGETS` (seeded draws: `reproduced` to rounding). A held-out shape, on its own seed, has to
establish it: its own upper confidence limit fits the budget (`inside`); a fault is refuted by a lower limit above it
(`outside`). The calibration maximum has no coverage over shapes (an exchangeable one exceeds it w.p. 1 / (n + 1)),
and the count at the claim's delta on (12, 12, 12) refutes its budget: a listed miss (`REFUTED`,
`tests/known_misses.py`; todo O34). A rank-one gradient of flat parts is exact: its gap within its sampling error."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import step_constants as SC
from tensor_engine.claims import MUON_RANK_CAP
from tensor_engine.errors import FirstStepRefused
from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS, NEWTON_SCHULZ_STEPS, orthogonalise
from tensor_engine.step_constants import ISOLATED_VALUE, GradientLaw, Stat, StepContext, dense_columns
from tests import bands
from tests.known_misses import listed
from tests.patching import patch_claim, with_constants

pytestmark = pytest.mark.usefixtures("one_thread")

FLOAT32 = 1e-6              # relative rounding of the executed float32 quintic
RECORDED = 1e-6             # the digits a frozen number is recorded to (a seeded comparison reproduces to them)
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
# when the law, the seeds, the quantile or torch's generator changes
BUDGETS = {"gain": 0.0192843, "size": 0.0205641}
COUNT_BUDGETS = {None: 0.0157329, 0.15: 0.0391404}
REFUTED = listed("muon count budgets")      # held-out (case, delta) whose lower confidence limit is above its budget
FAULT = 1.05                    # planted: a law 5% high on every shape
PROFILES = {"moderate": [0.5] * 6 + [2.0] * 2, "strong": [0.2] * 3 + [3.4]}      # rows' relative variances


def gradient_law(uses: int, rows: int, cols: int, profile=None, context=None) -> GradientLaw:
    x = Stat(1.0)
    return GradientLaw(rows, dense_columns(cols, uses, x), 1.0, Stat(0.1, profile=profile), float(uses), True, x,
                       context=context)


def calibrated(comparisons) -> float:
    """The rule on (gap, standard error) comparisons: the worst upper confidence limit |gap| + z errors."""
    return max(abs(gap) + bands.z() * error for gap, error in comparisons)


def reproduced(comparisons, frozen: float) -> bool:
    """Whether `calibrated` on ``comparisons`` returns ``frozen`` to its recorded digits (seeded draws)."""
    return abs(calibrated(comparisons) - frozen) <= RECORDED


def inside(case, comparison, budget: float, tests: int = 2) -> bool:
    """Whether a (gap, standard error) comparison establishes |gap| <= ``budget`` at one of its function's ``tests``
    bands: its upper confidence limit fits. A rank-one gradient of flat parts is exact: its gap within its errors and
    float32's rounding."""
    gap, error = comparison
    reach = bands.z(tests=tests) * error
    return abs(gap) <= reach + FLOAT32 if min(case) == 1 else abs(gap) + reach <= budget


def outside(case, comparison, budget: float, tests: int = 2) -> bool:
    """Whether the comparison refutes |gap| <= ``budget``: its lower confidence limit exceeds it (rank one: the gap
    its errors and float32's rounding)."""
    gap, error = comparison
    return abs(gap) - bands.z(tests=tests) * error > (FLOAT32 if min(case) == 1 else budget)


@dataclass(frozen=True)
class Draws:
    """``DRAWS`` draws (seeded by the case and by ``held_out``) of G = scale Z1 Z2^T (uses columns each, scale making
    E ||G||_F^2 the law's `grad_f2`): the executed quintic's <G, O(G)> and ||O(G)||_F^2, G's singular values and norm,
    and the same step normalised at sqrt(E ||G||_F^2) (the fault: the equivalent's own normalisation) on the singular
    values, as it is and with each normalised singular value capped at 1 (as `SpectralLaw.values` caps tau)."""
    gain: np.ndarray
    square: np.ndarray
    s: np.ndarray
    norm: np.ndarray
    expected_norm: float
    fault_gain: np.ndarray
    capped_gain: np.ndarray
    capped_square: np.ndarray


@functools.cache
def draws(case, held_out: bool = False) -> Draws:
    uses, rows, cols = case
    expected = math.sqrt(gradient_law(*case).grad_f2())
    scale = expected / math.sqrt(rows * cols * uses)
    gen = torch.Generator().manual_seed(((uses * SEED_BASE + rows) * SEED_BASE + cols) * 2 + held_out)
    names = ("gain", "square", "norm", "fault_gain", "capped_gain", "capped_square")
    columns = {name: np.empty(DRAWS) for name in names}
    s = np.empty((DRAWS, min(case[1:])))
    with np.errstate(all="ignore"):         # the fault's quintic diverges on singular values past ~1.15
        for i in range(DRAWS):
            g = scale * (torch.randn(rows, uses, generator=gen, dtype=torch.float64)
                         @ torch.randn(cols, uses, generator=gen, dtype=torch.float64).T)
            o = orthogonalise(g.float()).double()
            columns["gain"][i], columns["square"][i] = (g * o).sum().item(), (o * o).sum().item()
            s[i] = torch.linalg.svdvals(g).numpy()
            p = SC.ns_iterate(5, s[i] / expected)
            columns["fault_gain"][i] = (s[i] * p).sum()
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


def muon_verdicts(verdict, case, response, gains: np.ndarray, squares: np.ndarray) -> tuple[bool, bool]:
    """``verdict`` (`inside` or `outside`) of ``response``'s gain and size against the draws' ``gains``, ``squares``
    at their frozen budgets."""
    return (verdict(case, gain_gap(response.gain, gains), BUDGETS["gain"]),
            verdict(case, fro_gap(response.fro, squares), BUDGETS["size"]))


@pytest.mark.parametrize("name", BUDGETS)
def test_the_frozen_muon_budgets_are_the_rules_output(name):
    assert reproduced([muon_comparisons(case)[name] for case in CALIBRATION], BUDGETS[name])


@pytest.mark.parametrize("case", HELD_OUT)
def test_muons_gain_and_size_match_the_executed_quintic_on_held_out_shapes(case):
    """The law's gain and size against the executed quintic's: each establishes the budget frozen from other shapes
    and seeds."""
    for name, comparison in muon_comparisons(case, held_out=True).items():
        assert inside(case, comparison, BUDGETS[name]), (case, name, comparison)


@pytest.mark.parametrize("name", BUDGETS)
def test_a_law_at_fault_on_every_shape_fails_the_frozen_band_and_its_reproduction(name):
    """Planted: `FAULT` in the law, on calibration and held-out shapes alike. A budget recomputed on it would grow with
    the fault; frozen, it is not reproduced, and every held-out comparison refutes it."""
    assert not reproduced([muon_comparisons(case, fault=FAULT)[name] for case in CALIBRATION], BUDGETS[name])
    for case in HELD_OUT:
        comparison = muon_comparisons(case, held_out=True, fault=FAULT)[name]
        assert outside(case, comparison, BUDGETS[name], tests=len(HELD_OUT)), case


@pytest.mark.parametrize("case", [(6, 12, 12), (5, 32, 32), (3, 40, 40)])
def test_the_frozen_band_rejects_the_law_at_one_iteration_fewer(case):
    """Planted: the equivalent read through one quintic iteration fewer than the executed step lies outside the
    frozen gain band on held-out shapes of few uses. (The equivalent's own normalisation with values capped at 1
    does not on a bulk: its mean gain is inside the band of the reading on six of the seven held-out shapes, measured;
    the band tells the two normalisations apart on rank one and by the uncapped quintic's divergence only.)"""
    response, d = SC.muon_spectrum_response(gradient_law(*case), steps=NEWTON_SCHULZ_STEPS - 1), draws(case, True)
    assert muon_verdicts(outside, case, response, d.gain, d.square)[0], case


@pytest.mark.parametrize("case", RANK_ONE)
def test_muons_gain_and_size_are_exact_on_a_rank_one_gradient_of_flat_parts(case):
    """The same comparison with no model term: only the standard errors and float32's rounding."""
    d = draws(case)
    assert all(muon_verdicts(inside, case, SC.muon_spectrum_response(gradient_law(*case)), d.gain, d.square)), case


@pytest.mark.parametrize("case", [(8, 1, 64), (1, 16, 16), (8, 8, 8), (8, 4, 16)])
def test_the_equivalents_own_normalisation_is_not_the_executed_one(case):
    """Planted: the simulation normalised at sqrt(E ||G||_F^2) has no finite mean to compare with: the quintic
    diverges on the draws whose singular value exceeds ~1.15 of it (on bulk cases a few of the 10,000: 1 and 6
    here, so by the draws' luck; on rank one hundreds)."""
    assert not np.isfinite(draws(case).fault_gain).all()


@pytest.mark.parametrize("case", [(8, 1, 64), (1, 16, 16)])
def test_the_equivalents_normalisation_with_values_capped_at_one_is_not_the_executed_one_on_rank_one(case):
    """Planted: the finite version of the fault above (each normalised singular value capped at 1): a rank-one gradient's
    value is ||G||_F, not sqrt(xi) (-12% in gain, -17% in size, measured, against the exact band)."""
    response = SC.muon_spectrum_response(gradient_law(*case))
    d = draws(case)
    assert np.isfinite(d.capped_gain).all()
    assert all(muon_verdicts(outside, case, response, d.capped_gain, d.capped_square)), case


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
    ``delta``, to the executed E #{(s_j / (||G||_F + eps))^2 >= (cut delta)^2} over the draws, each over its own norm.
    Where every draw counted alike the plug-in error is 0 though a rare other count stays possible: the error is then
    the standard-error equivalent of `unseen` such draws, each off by at most the rank."""
    d = draws(case, held_out)
    counts = executed_count(d, cut * delta, d.norm)
    error = counts.std(ddof=1) / math.sqrt(DRAWS)
    if counts.min() == counts.max():
        error = unseen(DRAWS) * min(case) / bands.z()
    return fault * law_count(case) / counts.mean() - 1.0, error / counts.mean()


def unseen(observed: int) -> float:
    """The Clopper-Pearson upper limit on the share of draws unlike ``observed`` that all came out alike, 1 -
    tail^(1 / observed), at the tail of the widest family a count is judged in (one band per held-out shape): its
    standard-error equivalent at one band then covers every quantile the file applies to it."""
    return 1.0 - stats.norm.sf(bands.z(tests=len(CAP_HELD_OUT))) ** (1.0 / observed)


def test_a_count_every_draw_fills_keeps_an_interval(monkeypatch):
    """On 6 uses of 8 x 16 every draw counts all 6 directions at the claim's delta: the comparison's reach is the
    limit on a draw that would not (`unseen`; above the rule of three's 95% figure, 3 / draws), not zero."""
    case, delta = (6, 8, 16), cap_delta(monkeypatch, None)
    d = draws(case, held_out=True)
    counts = executed_count(d, delta, d.norm)
    assert counts.min() == counts.max() == min(case)
    _, error = count_comparison(case, delta, held_out=True)
    assert bands.z() * error == pytest.approx(unseen(DRAWS)) and unseen(DRAWS) > 3 / DRAWS


@pytest.mark.parametrize("delta", CAP_DELTAS)
def test_the_frozen_count_budgets_are_the_rules_output(delta, monkeypatch):
    patched = cap_delta(monkeypatch, delta)
    assert reproduced([count_comparison(case, patched) for case in CAP_GRID], COUNT_BUDGETS[delta])


@pytest.mark.parametrize("case, delta", [(case, delta) for delta in CAP_DELTAS for case in CAP_HELD_OUT
                                         if (case, delta) not in REFUTED])
def test_the_rank_caps_count_is_established_on_held_out_shapes(case, delta, monkeypatch):
    """The law's count against the executed one on a held-out shape: its upper confidence limit fits the frozen
    budget (every held-out comparison but the listed misses, `REFUTED`)."""
    comparison = count_comparison(case, cap_delta(monkeypatch, delta), held_out=True)
    assert inside(case, comparison, COUNT_BUDGETS[delta], tests=1), comparison


@pytest.mark.parametrize("case, delta", REFUTED)
def test_the_count_budget_is_refuted_on_a_listed_held_out_shape(case, delta, monkeypatch):
    """A listed miss: a held-out count whose lower confidence limit is above the budget frozen from the calibration
    shapes, at its pinned gap and standard error (seeded draws: to the recorded digits). It fails once either
    moves."""
    assert case in CAP_HELD_OUT and delta in CAP_DELTAS
    gap, error = count_comparison(case, cap_delta(monkeypatch, delta), held_out=True)
    pinned = REFUTED[case, delta]
    assert max(abs(gap - pinned.value), abs(error - pinned.se)) <= RECORDED, "moved: update tests/known_misses.py"
    assert outside(case, (gap, error), COUNT_BUDGETS[delta], tests=1), "not refuted: remove it from known_misses"


@pytest.mark.parametrize("delta", CAP_DELTAS)
@pytest.mark.parametrize("case", CAP_HELD_OUT)
def test_the_executed_size_lies_in_the_rank_caps_bracket(case, delta, monkeypatch):
    """The executed size (held out) inside [lower, upper] to its confidence limits: above the lower end (the
    equivalent's estimate of the claim's, a root of its count, less the count's budget) and below the upper (the
    claim's)."""
    cap_delta(monkeypatch, delta)
    lower, upper = SC.muon_rank_cap_range(gradient_law(*case))
    d = draws(case, held_out=True)
    size = math.sqrt(d.square.mean())
    reach = bands.z(tests=2) * 0.5 * d.square.std(ddof=1) / math.sqrt(DRAWS) / size
    assert size - reach >= lower / math.sqrt(1 + COUNT_BUDGETS[delta])
    assert size + reach <= upper
    assert upper == pytest.approx(float(MUON_RANK_CAP.value("hi")) * math.sqrt(min(case)), rel=1e-6)


@pytest.mark.parametrize("delta", CAP_DELTAS)
def test_a_count_law_at_fault_on_every_shape_fails_the_frozen_band_and_its_reproduction(delta, monkeypatch):
    """Planted: `FAULT` in the law's count, on calibration and held-out shapes alike."""
    budget, patched = COUNT_BUDGETS[delta], cap_delta(monkeypatch, delta)
    assert not reproduced([count_comparison(case, patched, fault=FAULT) for case in CAP_GRID], budget)
    for case in CAP_HELD_OUT:
        comparison = count_comparison(case, patched, held_out=True, fault=FAULT)
        assert outside(case, comparison, budget, tests=len(CAP_HELD_OUT)), case


@pytest.mark.parametrize("case", [(12, 12, 12), (24, 24, 24)])
def test_the_frozen_count_band_rejects_a_cut_a_tenth_off(case, monkeypatch):
    """Planted: the executed count at a cut a tenth above the law's refutes the frozen count budget."""
    comparison = count_comparison(case, cap_delta(monkeypatch, 0.15), held_out=True, cut=1.1)
    assert outside(case, comparison, COUNT_BUDGETS[0.15], tests=1)


@pytest.mark.parametrize("case", [(8, 8, 8), (8, 4, 16), (16, 8, 8)])
def test_the_count_check_tells_the_expected_norm_from_the_executed_one(case):
    """Planted: counting on singular values over sqrt(E ||G||_F^2) differs from the executed count (the per-draw norm)
    beyond the standard error of their paired difference, at a delta cutting the bulk (0.15)."""
    d = draws(case)
    executed, fault = executed_count(d, 0.15, d.norm), executed_count(d, 0.15, np.full(DRAWS, d.expected_norm))
    difference = fault - executed
    assert abs(difference.mean()) > bands.z() * difference.std(ddof=1) / math.sqrt(DRAWS)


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
    assert abs(law - draw) <= bands.z() * error and not matched and not stated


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
    assert bands.z(tests=2) * error < gap <= math.sqrt(second_moment) - 1.0 + bands.z(tests=2) * error


def test_the_gamma_reading_check_fails_for_the_flat_reading_of_nonflat_rows():
    """Planted: a flat-rows law (a chi^2, exact) against the strongly non-flat draws is farther than the Gamma match."""
    flat, _, _ = rank_one_reading([1.0] * 4, 16)
    law, _, _ = rank_one_reading(PROFILES["strong"], 16)
    draw, error = norm_root_draws(PROFILES["strong"], 16)
    assert abs(flat / draw - 1.0) > abs(law / draw - 1.0) + bands.z() * error
