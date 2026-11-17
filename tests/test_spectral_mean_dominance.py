"""`validate.spectral_mean_dominance` reads `sde.SPECTRAL_MEAN_DOMINATED_RESPONSE` on the filtered momentum's mean
spectrum. On the shipped Muon MLP (its groups, executed momentum filter and orthogonaliser) with planted minibatch
gradients: a strong full-rank mean confirms (the shipped quintic), a zero mean refutes with the noise-dominant reading,
a rank-1 mean with heavy noise is decided as `orthogonalised_mean` predicts at the planted spectrum, and parameters
stating the noise-side premise get a regime and no margin; constant gradients are unmeasured, and regime-only
parameters it cannot read are reported without blocking the decision. Its noise bounds cover at their stated rate under
a spiked law (where the iid chi^2 band does not); the decision's false-confirm rate at a boundary null is within its
error rate under an iid and a spiked law while a collapsed band exceeds it there, and the rule fires either side."""
import dataclasses
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import Mono, TrainingScale, derive_for
from tensor_engine.calculus import MUON, Chain, Orthogonal
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.orthogonalised_mean import Regime, bbp_threshold, expected_step, filtered_state
from tensor_engine.sde import SPECTRAL_MEAN_DOMINATED_RESPONSE, _filter_constant
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import (ERROR_RATE, FORCE_SHARE, REGIME_TOLERANCE, ShippedModel, _decision,
                                    _family, _noise_bounds, _spectral_band, spectral_mean_dominance)
from tests.derivation_grid import GRAPHS, MLP_BASE

pytestmark = pytest.mark.torch_threads(1)

POLAR = Chain(Orthogonal(orthogonaliser="exact_polar"), "polar muon")
ISO_HORIZON = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                            mean_noise_ratio=100)
BATCHES = 4096
MATRICES = {"W_in", "W_h1", "W_out"}


def _threshold(filt, rows: int, cols: int) -> float:
    """The per-step mean singular value whose filtered state meets the BBP threshold, at unit per-entry noise."""
    return bbp_threshold(rows, cols, math.sqrt(filt.power_sum(2))) / filt.dc_gain


def _mean(levels: np.ndarray, rows: int, cols: int, filt, generator: torch.Generator) -> torch.Tensor:
    """A (rows, cols) mean of singular values ``levels`` times `_threshold` on random singular vectors."""
    rank = min(rows, cols)
    u, v = (torch.linalg.qr(torch.randn(size, size, generator=generator, dtype=torch.float64)).Q[:, :rank]
            for size in (rows, cols))
    return u @ torch.diag(torch.from_numpy(levels * _threshold(filt, rows, cols))) @ v.T


@dataclass(frozen=True)
class _Planted(ShippedModel):
    """The shipped model with every group's minibatch gradients replaced by draws of a mean plus N(0, ``noise``^2)
    entries: on each matrix `_mean` of ``levels(rank)``, zero elsewhere."""
    levels: Callable = None
    noise: float = 1.0

    def minibatch_gradients(self, seed: int, batches: int, eps: float):
        groups, gradients = super().minibatch_gradients(seed, 2, eps)
        generator = torch.Generator().manual_seed(900 + seed)
        drawn = {}
        for group in groups:
            shape = gradients[group["name"]].shape[1:]
            mean = (_mean(self.levels(min(shape)), *shape, group["transform"].momentum_filter(group["betas"]),
                          generator) if len(shape) == 2 else torch.zeros(shape, dtype=torch.float64))
            drawn[group["name"]] = mean + self.noise * torch.randn(batches, *shape, generator=generator,
                                                                   dtype=torch.float64)
        return groups, drawn


def _model(optimizer, levels: Callable, training: TrainingScale = ISO_HORIZON, noise: float = 1.0) -> _Planted:
    d = derive_for(GRAPHS["mlp2_relu"](), optimizer)
    return _Planted(d, optimizer, MLP_BASE, inputs_are_data=True, training=training, levels=levels, noise=noise)


def _predicted(levels: np.ndarray, rows: int, cols: int, orthogonaliser: Orthogonaliser):
    """The theory at the planted spectrum: its dominant force share and each direction's regime."""
    filt = Orthogonal(orthogonaliser=orthogonaliser).momentum_filter(DEFAULT_BETAS)
    step = expected_step(filtered_state(filt, 1.0, 1, levels * _threshold(filt, rows, cols), rows, cols),
                         orthogonaliser)
    regimes = step.regimes(REGIME_TOLERANCE)
    theta = step.spectrum.theta
    return float(theta[[r is Regime.MEAN_DOMINANT for r in regimes]].sum() / theta.sum()), regimes


def test_the_stated_assumption_is_the_one_the_check_reads():
    model = _model(MUON, np.ones)
    assert {name for name, stated in model.assumes().items() if SPECTRAL_MEAN_DOMINATED_RESPONSE in stated} == MATRICES
    assert spectral_mean_dominance.checks == (SPECTRAL_MEAN_DOMINATED_RESPONSE.name,)
    assert SPECTRAL_MEAN_DOMINATED_RESPONSE.check == spectral_mean_dominance.__name__


def test_a_strong_full_rank_mean_confirms():
    """Every singular value 10 times the filtered threshold under the exact polar factor: the theory puts all of them
    in the dominant regime, and the check confirms every matrix, its crossover below the base B/D. The quintic's value
    there sits near q(t), but |q'| over the band its singular values reach is not small (P125 (9.6)): the theory puts
    none of its directions in the regime. The biases, read for their regime only, have no singular-value map: reported
    unread, not blocking the decision."""
    assert _predicted(np.full(8, 10.0), 16, 8, Orthogonaliser.EXACT_POLAR)[0] >= FORCE_SHARE
    assert _predicted(np.full(8, 10.0), 16, 8, Orthogonaliser.NEWTON_SCHULZ)[0] == 0
    found = spectral_mean_dominance(_model(POLAR, lambda rank: np.full(rank, 10.0)), seeds=1, batches=BATCHES)
    assert set(found.margins) == MATRICES and found.confirmed
    assert all(r.regime is Regime.MEAN_DOMINANT and r.searched and r.crossover < 1
               for rs in found.regimes.values() for r in rs)
    assert set(found.assumed) == MATRICES and 0 < found.family <= ERROR_RATE
    assert found.unread and all("no singular-value map" in why for why in found.unread.values())


def test_constant_gradients_are_unmeasured_not_a_crash():
    """A strong mean without minibatch spread has no readable noise: every matrix unmeasured with its reason."""
    found = spectral_mean_dominance(_model(POLAR, np.ones, noise=0.0), seeds=1, batches=64)
    assert not found.margins and set(found.unmeasured) == MATRICES and not found.confirmed
    assert all("do not vary" in why for why in found.unmeasured.values())


def test_a_zero_mean_refutes_with_the_noise_dominant_reading():
    """No force: every matrix refuted, its force read noise-dominant, dominance reached only above the base B/D."""
    found = spectral_mean_dominance(_model(POLAR, np.zeros), seeds=2, batches=BATCHES)
    assert set(found.refuted) == MATRICES and all(len(m) == 2 for m in found.margins.values())
    assert all(r.regime is Regime.NOISE_DOMINANT and r.crossover > 1 for rs in found.regimes.values() for r in rs)


def test_a_rank_one_mean_with_heavy_noise_is_decided_as_the_theory_predicts():
    """One singular value at 1.5 times the threshold, its per-entry RMS ratio far below 1: the check refutes where
    `orthogonalised_mean` puts the planted spectrum's share below `FORCE_SHARE`, and reads the regime the theory gives
    its force-carrying direction."""
    def levels(rank):
        return np.r_[1.5, np.zeros(rank - 1)]
    predictions = {rank: _predicted(levels(rank), 16, rank, Orthogonaliser.EXACT_POLAR) for rank in (8, 16)}
    assert all(share < FORCE_SHARE for share, _ in predictions.values())
    found = spectral_mean_dominance(_model(POLAR, levels), seeds=1, batches=BATCHES)
    assert set(found.refuted) == MATRICES
    for name, readings in found.regimes.items():
        rank = 8 if name == "W_out" else 16
        assert all(r.regime is predictions[rank][1][0] for r in readings)


def test_noise_side_parameters_get_a_regime_and_no_margin():
    """Under a noise-dominated training scale the matrices' fixed-memory readout is read on its noise, not under this
    premise: the check gives them no margin and reads their regime, noise-dominant at a zero mean."""
    d = derive_for(GRAPHS["mlp2_relu"](), POLAR)
    factor = max(_filter_constant(POLAR.rule_data_for(r.param, r.geometry), DEFAULT_BETAS)[1]
                 for r in d.params.values() if r.mu is not None)
    training = dataclasses.replace(TrainingScale.weak_force(), mean_noise_ratio=1 / (2 * factor))
    model = _model(POLAR, np.zeros, training)
    assert not any(SPECTRAL_MEAN_DOMINATED_RESPONSE in stated for stated in model.assumes().values())
    found = spectral_mean_dominance(model, seeds=1, batches=BATCHES)
    assert not found.margins and not found.unmeasured and set(found.regimes) == MATRICES
    assert all(r.regime is Regime.NOISE_DOMINANT for rs in found.regimes.values() for r in rs)


ROWS, COLS = 16, 8


def _noise_factor(law: str) -> torch.Tensor:
    """L with vec noise = L w: the identity, or two spikes of variance ~ 0.25 entries each over a floor 0.5."""
    entries = ROWS * COLS
    if law == "iid":
        return torch.eye(entries, dtype=torch.float64)
    spikes = 0.5 * torch.randn(entries, 2, generator=torch.Generator().manual_seed(5), dtype=torch.float64)
    return torch.linalg.cholesky(spikes @ spikes.T + 0.5 * torch.eye(entries, dtype=torch.float64))


def _draws(factor: torch.Tensor, batches: int, generator: torch.Generator) -> torch.Tensor:
    return (torch.randn(batches, ROWS * COLS, generator=generator, dtype=torch.float64) @ factor.T).view(
        batches, ROWS, COLS)


def _limit(trials: int) -> float:
    """`ERROR_RATE` of ``trials`` plus three binomial standard deviations."""
    return ERROR_RATE * trials + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) * trials)


def test_the_noise_bounds_cover_at_their_rate_under_a_spiked_law():
    """Under the spiked law the three bounds (||Sigma||_op, ||G-bar - G||_op, tr Sigma) fail jointly in at most
    `ERROR_RATE` of the trials; the iid chi^2 band on (K - 1) n m degrees of freedom misses tr Sigma far more often."""
    factor, trials, batches = _noise_factor("spiked"), 500, spectral_mean_dominance.__kwdefaults__["batches"]
    sigma = factor @ factor.T
    trace, top = sigma.trace().item(), torch.linalg.eigvalsh(sigma)[-1].item()
    generator = torch.Generator().manual_seed(3)
    dof = (batches - 1) * ROWS * COLS
    failed = iid_missed = 0
    for _ in range(trials):
        bounds = _noise_bounds(_draws(factor, batches, generator), ERROR_RATE)
        failed += (bounds.top < top or bounds.trace > trace
                   or torch.linalg.matrix_norm(bounds.mean, 2).item() > bounds.error)
        total = bounds.estimate * (batches - 1)
        iid_missed += not (total / stats.chi2.isf(ERROR_RATE / 2, dof) <= trace
                           <= total / stats.chi2.ppf(ERROR_RATE / 2, dof))
    assert failed <= _limit(trials) < iid_missed


def _decisions(law: str, weak: float, trials: int, strong: float = 10.0, noise_bounds=None) -> list:
    """`_decision` on ``trials`` draws of a (ROWS, COLS) matrix's default number of minibatch gradients under ``law``
    at the polar Muon's filter, its mean with four singular values ``strong`` and four ``weak`` times the threshold at
    the law's mean variance, at the level `ERROR_RATE` of one unit."""
    filt = Orthogonal(orthogonaliser="exact_polar").momentum_filter(DEFAULT_BETAS)
    batches = spectral_mean_dominance.__kwdefaults__["batches"]
    generator = torch.Generator().manual_seed(11)
    factor = _noise_factor(law)
    mean = factor.square().sum().div(ROWS * COLS).sqrt() * _mean(np.r_[np.full(4, strong), np.full(4, weak)], ROWS,
                                                                  COLS, filt, generator)
    return [_decision(_spectral_band(mean + _draws(factor, batches, generator), filt, Orthogonaliser.EXACT_POLAR,
                                     ERROR_RATE, noise_bounds)) for _ in range(trials)]


def _collapsed(member: torch.Tensor, level: float):
    """A broken band: no mean error, the noise at its point estimate on both ends."""
    bounds = _noise_bounds(member, level)
    return bounds._replace(top=bounds.estimate / (ROWS * COLS), error=0.0, trace=bounds.estimate)


@pytest.mark.parametrize("law", ["iid", "spiked"])
def test_the_decision_holds_its_error_rate_at_the_boundary(law):
    """The weak directions carry just over 1 - `FORCE_SHARE` of the force at the iid equivalent of the law's mean
    variance, outside the dominant regime by the theory (a spiked law dominates less, by `IID_EQUIVALENT`): the
    premise fails at the boundary. The check confirms it in at most `ERROR_RATE` of the trials, up to the binomial's
    sampling error, while the collapsed band (the point estimate read as exact) confirms it beyond that rate there."""
    weak = 10.0 * (1 - FORCE_SHARE) / FORCE_SHARE * 1.001
    share, regimes = _predicted(np.r_[np.full(4, 10.0), np.full(4, weak)], ROWS, COLS, Orthogonaliser.EXACT_POLAR)
    assert FORCE_SHARE - 1e-3 < share < FORCE_SHARE and all(r is not Regime.MEAN_DOMINANT for r in regimes[4:])
    trials = 60
    confirmed = {name: sum(regime is Regime.MEAN_DOMINANT for _, regime in
                           _decisions(law, weak, trials, noise_bounds=bounds))
                 for name, bounds in (("band", None), ("collapsed", _collapsed))}
    assert confirmed["band"] <= _limit(trials) < confirmed["collapsed"]


def test_the_decision_fires_either_side_of_the_boundary():
    """The same rule confirms every trial with the weak directions removed and refutes every trial with all eight at
    half the threshold."""
    assert all(regime is Regime.MEAN_DOMINANT for _, regime in _decisions("iid", 0.0, trials=10))
    assert all(margin < 1 for margin, _ in _decisions("iid", 0.5, trials=10, strong=0.5))


def test_the_crossover_is_searched_only_for_a_monotone_map():
    """The bisection reads the dominant share as monotone along the family: true for the polar factor (its phi_k
    increase with theta_k), not for the quintic, whose share is not searched (None, ``searched`` False)."""
    point = filtered_state(Orthogonal().momentum_filter(DEFAULT_BETAS), 1.0, 1, np.full(8, 2.0), 16, 8)
    share, crossover, searched, _ = _family(point, Orthogonaliser.NEWTON_SCHULZ)
    assert crossover is None and not searched
    assert _family(point, Orthogonaliser.EXACT_POLAR)[2]
