"""`validate.mean_dominance` reads `sde.FIXED_MEAN_DOMINATED_RESPONSE`'s per-entry dominance on the filtered momentum
state: a model whose gradients have a strong mean confirms, a zero or tiny mean refutes, an entry that is dominated only
in RMS refutes, a short run is undecided, and the decision rule is calibrated at its error rate on synthetic gradients."""
import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import Mono, TrainingScale, derive_for
from tensor_engine.calculus import Chain, Elementwise, Orthogonal
from tensor_engine.model_zoo import models as M
from tensor_engine.sde import FIXED_MEAN_DOMINATED_RESPONSE
from tensor_engine.validate import (ERROR_RATE, ShippedModel, _dominance_margin, _filtered_dominance, _non_gaussian,
                                    mean_dominance)
from tests.derivation_grid import MLP_BASE

pytestmark = pytest.mark.torch_threads(1)

FIXED_ADAM = Chain(Elementwise(memory_class="fixed"), "adam")
ISO_HORIZON = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                            mean_noise_ratio=100)
BATCHES = 1024      # (a z)^2 draws separate a zero mean from the dominance threshold 1 at the EMA's amplification a


@dataclass(frozen=True)
class _Drawn(ShippedModel):
    """The shipped model with every group's minibatch gradients replaced by draws of ``mean`` + ``noise`` N(0, 1)
    (``mean``: a function of the gradient's shape, the entries' common mean at each)."""
    mean: float = 0.0
    noise: float = 1.0

    def minibatch_gradients(self, seed: int, batches: int, eps: float):
        groups, gradients = super().minibatch_gradients(seed, 2, eps)
        generator = torch.Generator().manual_seed(700 + seed)
        return groups, {name: None if g is None else self.mean + self.noise * torch.randn(
            (batches, *g.shape[1:]), generator=generator, dtype=g.dtype) for name, g in gradients.items()}


def _model(mean: float, noise: float = 1.0) -> _Drawn:
    d = derive_for(M.mlp(2), FIXED_ADAM)
    return _Drawn(d, FIXED_ADAM, MLP_BASE, inputs_are_data=True, training=ISO_HORIZON, mean=mean, noise=noise)


def test_the_stated_assumption_is_the_one_the_check_reads():
    model = _model(1.0)
    assert all(FIXED_MEAN_DOMINATED_RESPONSE in stated for stated in model.assumes().values())
    assert mean_dominance.checks == (FIXED_MEAN_DOMINATED_RESPONSE.name,)


def test_a_strong_mean_confirms():
    """Mean 2 sigma: the filtered ratio is 2 times the EMA's amplification, far above 1 in every entry."""
    found = mean_dominance(_model(2.0), batches=BATCHES)
    assert set(found.margins) == set(_model(2.0).assumes()) and found.confirmed
    assert all(len(margins) == 3 and min(margins) >= 1 for margins in found.margins.values())


@pytest.mark.parametrize("mean", [0.0, 0.01])
def test_a_zero_or_tiny_mean_refutes(mean):
    found = mean_dominance(_model(mean), batches=BATCHES)
    assert set(found.refuted) == set(_model(mean).assumes())
    assert all(margin < 1 for margins in found.margins.values() for margin in margins)


def test_gradients_without_spread_are_unmeasured_not_confirmed():
    """A nonzero mean with no minibatch spread has no readable noise: every parameter is unmeasured with its reason,
    never confirmed with an infinite margin."""
    found = mean_dominance(_model(1e-9, noise=0.0))
    assert not found.margins and not found.confirmed
    assert set(found.unmeasured) == set(_model(1e-9).assumes())
    assert all("do not vary" in why for why in found.unmeasured.values())


@pytest.mark.parametrize("p", [0.1, 0.03, 0.01, 0.003])
def test_sparse_batches_do_not_confirm_a_marginal_entry(p):
    """One entry's filtered ratio is 0.5 (the assumption false) under sparse noise (+-1/sqrt(p) with probability p,
    unit variance), the other 255 dominated at 20 (breakit2 `dominance_sparse.py`): over 400 trials the decision chain
    (no spread or a Grubbs rejection: unmeasured; else `_dominance_margin`) confirms at most the error rate."""
    rng = np.random.default_rng(8)
    filter_ = Orthogonal(momentum=0.5).momentum_filter((0.5, 0.0))
    critical, confirms = float(stats.norm.isf(ERROR_RATE / 256)), 0
    for _ in range(400):
        drawn = rng.standard_normal((32, 256)) + 20 / filter_.amplification
        drawn[:, 0] = 0.5 / filter_.amplification + rng.choice([-1, 1], 32) * (rng.random(32) < p) / math.sqrt(p)
        drawn = torch.from_numpy(drawn)
        if (drawn.std(0) == 0).any() or _non_gaussian(drawn) is not None:
            continue
        margin = _dominance_margin(*_filtered_dominance(drawn, filter_), critical)
        confirms += margin is not None and margin >= 1
    assert confirms / 400 <= ERROR_RATE


def test_gaussian_batches_are_rarely_refused():
    """Gaussian batches pass the Grubbs test at about its level: 1 - 1e-3 per group."""
    rng = np.random.default_rng(9)
    refused = sum(_non_gaussian(torch.from_numpy(rng.standard_normal((32, 256)))) is not None for _ in range(2000))
    assert refused <= 10


def test_dominance_in_rms_alone_refutes():
    """The first entry of each parameter has no mean while the rest have mean 2 sigma: the confirming model above with
    one entry removed from its mean, whose RMS ratio is barely changed, is refuted."""
    @dataclass(frozen=True)
    class Holed(_Drawn):
        def minibatch_gradients(self, seed, batches, eps):
            groups, gradients = super().minibatch_gradients(seed, batches, eps)
            for g in gradients.values():
                g.flatten(1)[:, 0] -= self.mean
            return groups, gradients
    d = derive_for(M.mlp(2), FIXED_ADAM)
    model = Holed(d, FIXED_ADAM, MLP_BASE, inputs_are_data=True, training=ISO_HORIZON, mean=2.0)
    found = mean_dominance(model, batches=BATCHES)
    assert set(found.refuted) == set(model.assumes()) and not found.confirmed


def test_a_short_run_is_undecided_not_refuted():
    """Mean 2 sigma on 8 draws: no entry is significantly above or below the threshold, so no margin is given."""
    found = mean_dominance(_model(2.0), batches=8, seeds=1)
    assert not found.margins and not found.refuted and not found.confirmed
    assert found.unmeasured and all("undecided" in why for why in found.unmeasured.values())


def test_a_check_without_a_stated_assumption_covers_nothing():
    assert not mean_dominance(dataclasses.replace(_model(2.0), training=None)).margins


def _decisions(true_ratio: float, *, entries: int = 32, trials: int = 1000, batches: int = BATCHES) -> list:
    """The decision on ``trials`` synthetic parameters of ``entries`` entries, each entry's gradients N(mean, 1) at the
    mean giving the filtered state ``true_ratio``, at the critical z of `ERROR_RATE` over the entries."""
    filter_ = Elementwise(memory_class="fixed").momentum_filter((0.9, 0.99))
    amplification = filter_.dc_gain / math.sqrt(filter_.power_sum(2))
    critical = float(stats.norm.isf(ERROR_RATE / entries))
    drawn = true_ratio / amplification + torch.randn(trials, batches, entries, dtype=torch.float64,
                                                     generator=torch.Generator().manual_seed(1))
    return [_dominance_margin(*_filtered_dominance(g, filter_), critical) for g in drawn]


def test_the_decision_rule_holds_its_error_rate_at_the_threshold():
    """Every entry's true filtered ratio exactly 1 (the boundary): confirming (all lower bounds >= 1) and refuting
    (some upper bound < 1) each happen at most at `ERROR_RATE` over the entries, up to the binomial's sampling error."""
    decisions = _decisions(1.0)
    limit = ERROR_RATE * len(decisions) + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) * len(decisions))
    assert sum(d is not None and d >= 1 for d in decisions) <= limit
    assert sum(d is not None and d < 1 for d in decisions) <= limit


def test_the_decision_rule_fires_either_side_of_the_threshold():
    """The same rule decides every trial well off the boundary: confirmed at true ratio 2, refuted at 0.6."""
    assert all(d is not None and d >= 1 for d in _decisions(2.0, trials=100))
    assert all(d is not None and d < 1 for d in _decisions(0.6, trials=100))
