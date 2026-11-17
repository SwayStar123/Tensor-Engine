"""`validate.spectral_mean_dominance` reads `sde.SPECTRAL_MEAN_DOMINATED_RESPONSE` on the filtered momentum's mean
spectrum. On the shipped Muon MLP (its groups, executed momentum filter and orthogonaliser) with planted minibatch
gradients: a strong full-rank mean confirms (the shipped quintic), a zero mean refutes with the noise-dominant reading,
a rank-1 mean with heavy noise is decided as `orthogonalised_mean` predicts at the planted spectrum, and parameters
stating the noise-side premise get a regime and no margin. The decision's false-confirm rate at the boundary is within
its error rate, and it fires either side of it."""
import dataclasses
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pytest
import torch

from tensor_engine import Mono, TrainingScale, derive_for
from tensor_engine.calculus import MUON, Chain, Orthogonal
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.orthogonalised_mean import Regime, bbp_threshold, expected_step, filtered_state
from tensor_engine.sde import SPECTRAL_MEAN_DOMINATED_RESPONSE, _filter_constant
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import (ERROR_RATE, FORCE_SHARE, REGIME_TOLERANCE, ShippedModel, _decision,
                                    _spectral_band, spectral_mean_dominance)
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
    """The shipped model with every group's minibatch gradients replaced by draws of a mean plus N(0, 1) entries: on
    each matrix `_mean` of ``levels(rank)``, zero elsewhere."""
    levels: Callable = None

    def minibatch_gradients(self, seed: int, batches: int, eps: float):
        groups, gradients = super().minibatch_gradients(seed, 2, eps)
        generator = torch.Generator().manual_seed(900 + seed)
        drawn = {}
        for group in groups:
            shape = gradients[group["name"]].shape[1:]
            mean = (_mean(self.levels(min(shape)), *shape, group["transform"].momentum_filter(group["betas"]),
                          generator) if len(shape) == 2 else torch.zeros(shape, dtype=torch.float64))
            drawn[group["name"]] = mean + torch.randn(batches, *shape, generator=generator, dtype=torch.float64)
        return groups, drawn


def _model(optimizer, levels: Callable, training: TrainingScale = ISO_HORIZON) -> _Planted:
    d = derive_for(GRAPHS["mlp2_relu"](), optimizer)
    return _Planted(d, optimizer, MLP_BASE, inputs_are_data=True, training=training, levels=levels)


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
    """Every singular value 10 times the filtered threshold under the shipped quintic: the theory puts all of them in
    the dominant regime, and the check confirms every matrix, its crossover below the base B/D."""
    assert _predicted(np.full(8, 10.0), 16, 8, Orthogonaliser.NEWTON_SCHULZ)[0] >= FORCE_SHARE
    found = spectral_mean_dominance(_model(MUON, lambda rank: np.full(rank, 10.0)), seeds=1, batches=BATCHES)
    assert set(found.margins) == MATRICES and found.confirmed
    assert all(r.regime is Regime.MEAN_DOMINANT and r.crossover < 1 for rs in found.regimes.values() for r in rs)
    assert set(found.assumed) == MATRICES and 0 < found.family <= ERROR_RATE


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


def _decisions(weak: float, trials: int, strong: float = 10.0) -> list:
    """`_decision` on ``trials`` draws of a (ROWS, COLS) matrix's default number of minibatch gradients at the polar
    Muon's filter, its mean with four singular values ``strong`` and four ``weak`` times the threshold, at the level
    `ERROR_RATE` of one unit."""
    filt = Orthogonal(orthogonaliser="exact_polar").momentum_filter(DEFAULT_BETAS)
    batches = spectral_mean_dominance.__kwdefaults__["batches"]
    generator = torch.Generator().manual_seed(11)
    mean = _mean(np.r_[np.full(4, strong), np.full(4, weak)], ROWS, COLS, filt, generator)
    return [_decision(_spectral_band(mean + torch.randn(batches, ROWS, COLS, generator=generator, dtype=torch.float64),
                                     filt, Orthogonaliser.EXACT_POLAR, ERROR_RATE)) for _ in range(trials)]


def test_the_decision_holds_its_error_rate_at_the_boundary():
    """The weak directions carry just over 1 - `FORCE_SHARE` of the force, outside the dominant regime by the theory:
    the premise fails at the boundary, and the check confirms it in at most `ERROR_RATE` of the trials, up to the
    binomial's sampling error."""
    weak = 10.0 * (1 - FORCE_SHARE) / FORCE_SHARE * 1.001
    share, regimes = _predicted(np.r_[np.full(4, 10.0), np.full(4, weak)], ROWS, COLS, Orthogonaliser.EXACT_POLAR)
    assert FORCE_SHARE - 1e-3 < share < FORCE_SHARE and all(r is not Regime.MEAN_DOMINANT for r in regimes[4:])
    decisions = _decisions(weak, trials=200)
    limit = ERROR_RATE * len(decisions) + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) * len(decisions))
    assert sum(regime is Regime.MEAN_DOMINANT for _, regime in decisions) <= limit


def test_the_decision_fires_either_side_of_the_boundary():
    """The same rule confirms every trial with the weak directions removed and refutes every trial with all eight at
    half the threshold."""
    assert all(regime is Regime.MEAN_DOMINANT for _, regime in _decisions(0.0, trials=10))
    assert all(margin < 1 for margin, _ in _decisions(0.5, trials=10, strong=0.5))
