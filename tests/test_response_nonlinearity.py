"""`validate.response_nonlinearity` reads the √(B/D) rule's (b) initial-SNR nonlinearity and (c) self-induced SNR at each
layer's own law: on the shipped MLP under Muon it reports kappa(e) d, the window rho s_10 and a decided (b); a planted
rank-one mean gradient reads the rank-one kappa; a layer past `response_correction.COST_BOUND` completes in bounded
time."""
import math
import time
from dataclasses import dataclass

import pytest
import torch

from tensor_engine import Mono, TrainingScale, derive_for
from tensor_engine.calculus import MUON
from tensor_engine.cubic_response import cubic_response
from tensor_engine.response_correction import COST_BOUND
from tensor_engine.validate import ShippedModel, response_nonlinearity
from tests.derivation_grid import GRAPHS, MLP_BASE

pytestmark = pytest.mark.torch_threads(1)

# noise-dominated at the 0.95 arm's ranges (`test_response_correction`): the schedule attaches (a)-(c)
TRAINING = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 4), ("tokens", 8192, 32768)),
                         mean_noise_ratio=0.025 * math.sqrt(8192))


@dataclass(frozen=True)
class _Planted(ShippedModel):
    """The shipped model with W_h1's minibatch gradients replaced by ``mean`` + ``noise`` N(0, 1) entries."""
    mean: torch.Tensor | None = None
    noise: float = 0.01

    def minibatch_gradients(self, seed: int, batches: int, eps: float):
        groups, gradients = super().minibatch_gradients(seed, batches, eps)
        drawn = gradients["W_h1__0"]
        noise = torch.randn(drawn.shape, generator=torch.Generator().manual_seed(900 + seed), dtype=drawn.dtype)
        return groups, gradients | {"W_h1__0": self.mean.view(drawn.shape[1:]) + self.noise * noise}


def _model(hidden: int = 16, mean: torch.Tensor | None = None) -> ShippedModel:
    d = derive_for(GRAPHS["mlp2_relu"](), MUON)
    base = MLP_BASE | {"hidden": hidden}
    if mean is None:
        return ShippedModel(d, MUON, base, inputs_are_data=True, training=TRAINING)
    return _Planted(d, MUON, base, inputs_are_data=True, training=TRAINING, mean=mean)


def test_the_shipped_mlp_reads_kappa_the_window_and_a_decided_condition():
    """Each Muon matrix of the MLP states (b) and is read at its own mean gradient: tau(e) in [1/h, 1], kappa(e) d and
    the window rho s_10 finite and positive, (b) decided (its margin theta / |Delta_1|) on its seed."""
    found = response_nonlinearity(_model(), seeds=1)
    assert set(found.responses) == set(found.margins) == {"W_in", "W_h1", "W_out"} and not found.unmeasured
    for name, (response,) in found.responses.items():
        assert 1 / 16 <= response.tau <= 1 and response.kappa_d > 0 and 0 < response.window < 1
        assert response.ratio > 0 and response.nonlinearity == (found.margins[name][0] >= 1)


def test_a_rank_one_mean_gradient_reads_the_rank_one_kappa():
    """W_h1 = 3 u v^T + 0.01 noise on 8 x 8: tau(e) about 1, kappa(e) the rank-one kappa at 8 x 8, 0.0423
    (`test_cubic_response`), within its standard error and its slope's share of 1 - tau."""
    generator = torch.Generator().manual_seed(0)
    u, v = (torch.randn(8, generator=generator, dtype=torch.float64) for _ in range(2))
    mean = 3 * torch.outer(u / u.norm(), v / v.norm())
    (response,) = response_nonlinearity(_model(8, mean), seeds=1).responses["W_h1"]
    cubic = cubic_response(MUON.transform.singular_value_rules().singular_value_map, 8, 8)
    assert response.tau > 0.999
    assert abs(response.kappa - 0.0423268) <= 4 * cubic.kappa_se(1.0) + abs(cubic.beta) * (1 - response.tau)
    assert math.isclose(response.kappa_d, response.kappa * 64)


def test_a_layer_past_the_cost_bound_completes_in_bounded_time():
    """At hidden 256 (W_h1 256 x 256, past `COST_BOUND` entries: (b) unevaluated at derivation time) the check reads
    kappa(e) at the layer's shape within 120 s at 500 cubic draws."""
    assert 256 * 256 > COST_BOUND
    start = time.perf_counter()
    found = response_nonlinearity(_model(256), seeds=1, samples=500)
    assert time.perf_counter() - start < 120
    (response,) = found.responses["W_h1"]
    assert response.kappa_d > 0 and "W_h1" in found.margins
