"""Muon's first step on the deterministic equivalent (`step_constants`) against the executed quintic, which divides each
realisation's G by its own ||G||_F (`newton_schulz.orthogonalise`), while `SpectralLaw.tau` is normalised at E ||G||_F^2.

Each comparison is judged at Z standard errors of the simulation plus, for a law read at finite size, a declared model
band: the equivalent's finite-size error is not derived (nor does it follow one size here), so the bands are declared
a little above the worst measured gap on these grids (EXECUTED_NORM_BUDGET: Muon's gain and size, 1.8% at 32 uses on
16 x 16 and at 3 on 64 x 64; RANK_CAP_COUNT_BUDGET: the rank cap's count, 3.7% at 8 uses on 4 x 16, delta 0.15; the
executed size is held
above the lower end only, one-sided). A rank-one gradient of flat
parts is exact (no model term, only the standard errors and float32's rounding)."""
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
from tensor_engine.newton_schulz import NEWTON_SCHULZ_EPS, orthogonalise
from tensor_engine.step_constants import ISOLATED_VALUE, GradientLaw, Stat, StepContext, dense_columns
from tests import bands
from tests.patching import patch_claim, with_constants

pytestmark = pytest.mark.usefixtures("one_thread")

Z = bands.z(tests=40)       # two-sided normal quantile, Bonferroni over the comparisons of this file
EXECUTED_NORM_BUDGET = 0.03     # budget: the equivalent's Muon gain and size at finite sizes (findings 2026-12-02)
RANK_CAP_COUNT_BUDGET = 0.04    # budget: its count of singular values above the cap's cut (findings 2026-12-02)
FLOAT32 = 1e-6              # relative rounding of the executed float32 quintic
DRAWS = 10000
GRID = [(8, 8, 8), (4, 16, 16), (8, 4, 16), (16, 8, 8), (3, 64, 64), (2, 64, 64), (8, 1, 64), (1, 16, 16),
        (32, 16, 16)]       # (uses, rows, cols)
REFUSED = [(2, 2, 2), (8, 2, 64)]
CAP_GRID = [(8, 8, 8), (16, 16, 16), (32, 32, 32), (4, 16, 16), (8, 4, 16), (16, 8, 8)]


def gradient_law(uses: int, rows: int, cols: int, profile=None, context=None) -> GradientLaw:
    x = Stat(1.0)
    return GradientLaw(rows, dense_columns(cols, uses, x), 1.0, Stat(0.1, profile=profile), float(uses), True, x,
                       context=context)


def tolerance(case, error: float) -> float:
    """Relative band for a statistic with relative standard error ``error``: exact for a rank-one gradient of flat parts."""
    return Z * error + FLOAT32 + (0.0 if min(case) == 1 else EXECUTED_NORM_BUDGET)


@dataclass(frozen=True)
class Draws:
    """``DRAWS`` draws of G = scale Z1 Z2^T (uses columns each, scale making E ||G||_F^2 the law's `grad_f2`): the executed
    quintic's <G, O(G)> and ||O(G)||_F^2, G's singular values and norm, and the same step normalised at sqrt(E ||G||_F^2)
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
def draws(case) -> Draws:
    uses, rows, cols = case
    expected = math.sqrt(gradient_law(*case).grad_f2())
    scale = expected / math.sqrt(rows * cols * uses)
    gen = torch.Generator().manual_seed(sum(case))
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


def gain_error(case, gain: float, gains: np.ndarray) -> tuple[float, float]:
    """The relative gap of ``gain`` to the draws' mean, and its band."""
    return gain / gains.mean() - 1.0, tolerance(case, gains.std(ddof=1) / math.sqrt(len(gains)) / gains.mean())


def fro_error(case, fro: float, squares: np.ndarray) -> tuple[float, float]:
    """The same for the size sqrt(E ||O(G)||_F^2) (a square root halves the relative error)."""
    return fro / math.sqrt(squares.mean()) - 1.0, tolerance(
        case, 0.5 * squares.std(ddof=1) / math.sqrt(len(squares)) / squares.mean())


@pytest.mark.parametrize("case", GRID)
def test_muons_gain_and_size_match_the_executed_quintic(case):
    """`muon_spectrum_response` against the mean of <G, O(G)> and sqrt(E ||O(G)||_F^2) through the shipped
    `orthogonalise` (default steps and eps), normalised by each draw's own norm."""
    response = SC.muon_spectrum_response(gradient_law(*case))
    d = draws(case)
    for error, band in (gain_error(case, response.gain, d.gain), fro_error(case, response.fro, d.square)):
        assert abs(error) <= band, (case, error, band)


@pytest.mark.parametrize("case", [(8, 1, 64), (1, 16, 16), (8, 8, 8), (8, 4, 16)])
def test_the_equivalents_own_normalisation_is_not_the_executed_one(case):
    """Planted: the same comparison with the simulation normalised at sqrt(E ||G||_F^2) lies outside the band. The
    quintic diverges on the draws whose singular value exceeds ~1.15 of it, so the fault's mean is non-finite (outside
    by definition; on bulk cases only where the draws are few enough to hit it: 2 and 4 of 10000 here): the comparison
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
    value is ||G||_F, not sqrt(xi) (-12% in gain, -17% in size, measured, against bands of 1%)."""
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


CAP_DELTAS = [None, 0.15]       # the claim's (1/500: nearly every direction counts) and one that cuts a bulk's middle


@pytest.mark.parametrize("delta", CAP_DELTAS)
@pytest.mark.parametrize("case", CAP_GRID)
def test_the_rank_cap_counts_the_executed_normalisation(case, delta, monkeypatch):
    """The law's count ((lower / lo)^2) against E #{(s_j / (||G||_F + eps))^2 >= delta^2} over the draws, each over its
    own norm, and the executed size inside [lower, upper]: the upper end (the claim's) up to the standard errors, the
    lower end (the equivalent's estimate of it) up to the standard errors and RANK_CAP_COUNT_BUDGET."""
    delta = cap_delta(monkeypatch, delta)
    lo, hi = (float(MUON_RANK_CAP.value(k)) for k in ("lo", "hi"))
    lower, upper = SC.muon_rank_cap_range(gradient_law(*case))
    d = draws(case)
    counts = executed_count(d, delta, d.norm)
    error = counts.std(ddof=1) / math.sqrt(DRAWS)
    law_count = (lower / lo) ** 2
    band = Z * error + RANK_CAP_COUNT_BUDGET * counts.mean()
    assert abs(law_count - counts.mean()) <= band, (case, law_count, counts.mean())
    size = math.sqrt(d.square.mean())
    size_error = 0.5 * d.square.std(ddof=1) / math.sqrt(DRAWS) / size
    assert size >= lower * (1 - RANK_CAP_COUNT_BUDGET) - Z * size_error
    assert size <= upper + Z * size_error
    assert upper == pytest.approx(hi * math.sqrt(min(case)), rel=1e-6)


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
GAMMA_BAND = 0.05       # declared: relative, a little above the worst measured Gamma moment-match gap (2.8%)
PROFILES = {"moderate": [0.5] * 6 + [2.0] * 2, "strong": [0.2] * 3 + [3.4]}      # rows' relative variances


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
    """The rank-one law's E xi^(1/2) (`SpectralLaw.sum` at power 1/2 of 1), whether it is matched, and whether the law's
    step context states `ISOLATED_VALUE`."""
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
    reading is close to the simulated E xi^(1/2) (within GAMMA_BAND) but not equal to it (the gap is resolved: moderate
    rows -0.4%, strong -2.8%, measured)."""
    law, matched, stated = rank_one_reading(PROFILES[name], 16)
    draw, error = norm_root_draws(PROFILES[name], 16)
    assert matched and stated
    assert Z * error < abs(law / draw - 1.0) <= GAMMA_BAND


def test_the_gamma_reading_check_fails_for_the_flat_reading_of_nonflat_rows():
    """Planted: a flat-rows law (a chi^2, exact) against the strongly non-flat draws is farther than the Gamma match."""
    flat, _, _ = rank_one_reading([1.0] * 4, 16)
    law, _, _ = rank_one_reading(PROFILES["strong"], 16)
    draw, _ = norm_root_draws(PROFILES["strong"], 16)
    assert abs(flat / draw - 1.0) > abs(law / draw - 1.0) + GAMMA_BAND / 10
