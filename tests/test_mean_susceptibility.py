"""`validate.mean_susceptibility` checks the positive mean susceptibility premises (`Monotonicity.premise`) at the base
shape: it confirms Muon's on a small MLP, reports what it cannot execute, and its estimator (`susceptibility`) fires on
the findings' 2x2 counterexample law and matches the exact isotropic j within its standard error."""
import math

import pytest
import torch

from tensor_engine import TrainingScale, derive_for
from tensor_engine.calculus import Orthogonal
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import ShippedModel, executed_step, mean_susceptibility, susceptibility
from tests.derivation_grid import GRAPHS, MLP_BASE, OPTIMIZERS

pytestmark = pytest.mark.torch_threads(1)

EPS0 = 1e-5         # eps relative to the noise's Frobenius RMS: the findings' negative case (2026-10-31)


def _shipped(optimizer: str, training=TrainingScale.weak_force()) -> ShippedModel:
    d = derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer])
    return ShippedModel(d, OPTIMIZERS[optimizer], MLP_BASE, inputs_are_data=True, training=training)


def _muon_step(shape, eps: float):
    """The executed Muon step of one ``shape`` matrix, as the model check builds it."""
    w = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    optimizer = EngineOptimizer([{"params": [w], "transform": Orthogonal(), "betas": DEFAULT_BETAS, "eps": eps,
                                  "lr": 1.0}])
    return executed_step(optimizer, optimizer.param_groups[0], w.detach())


def test_muon_premise_holds_on_a_small_mlp():
    """Every Muon matrix states the Newton-Schulz premise under the weak force, and every probe reads it positive."""
    found = mean_susceptibility(_shipped("muon"))
    assert set(found.margins) == {"W_in", "W_h1", "W_out"}
    assert found.confirmed
    assert all(len(margins) == 3 for margins in found.margins.values())
    assert all(s.q > 0 and s.z > 3 for smallest in found.smallest.values() for s in smallest)


def test_unexecuted_steps_are_unmeasured_with_their_reason():
    """HyperP's sphere matrix under Muon is read on its tangent space; the one under Adam (a running second moment the
    first step does not hold) is unmeasured, so the reading is not confirmed. Without a training scale no premise is
    stated and nothing is covered."""
    found = mean_susceptibility(_shipped("hyperp"), seeds=1)
    assert set(found.margins) == {"W_h1"} and min(found.margins["W_h1"]) >= 1
    assert "second moment" in found.unmeasured["W_out"]
    assert not found.confirmed
    assert not mean_susceptibility(_shipped("muon", training=None)).margins


def test_estimator_fires_on_the_counterexample_law():
    """Sigma = vec(I) vec(I)^T / 2 + delta I on 2x2 at small delta and eps: the traceless symmetric direction's q is
    significantly negative (findings 2026-10-31); the isotropic law at the same relative eps reads it positive."""
    probe = {"traceless symmetric": torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)}
    identity = torch.eye(2, dtype=torch.float64).reshape(4, 1) / math.sqrt(2)
    laws = {"counterexample": torch.cat([identity, 1e-3 * torch.eye(4, dtype=torch.float64)], 1),   # delta = 1e-6
            "isotropic": torch.eye(4, dtype=torch.float64)}
    (counterexample,), (isotropic,) = (
        susceptibility(_muon_step((2, 2), EPS0 * factor.norm().item()), factor, probe, draws=20000,
                       generator=torch.Generator().manual_seed(0)) for factor in laws.values())
    assert counterexample.z < -3
    assert isotropic.z > 3


def test_estimator_is_calibrated_against_the_isotropic_null():
    """Under Sigma = I on 3x4, J = jI with j = E<S(G), G> / (mn) (Stein): over 200 independent random-direction
    estimates, (q - j) / SE has mean 0 and standard deviation 1 within their sampling error."""
    m, n = 3, 4
    factor = torch.eye(m * n, dtype=torch.float64)
    step = _muon_step((m, n), EPS0 * factor.norm().item())
    g = torch.randn(200000, m, n, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    stein = (torch.func.vmap(step)(g) * g).sum((1, 2)) / (m * n) * factor.norm().item()
    j, j_se = stein.mean().item(), stein.std().item() / math.sqrt(len(stein))
    standardised = []
    for replicate in range(200):
        generator = torch.Generator().manual_seed(100 + replicate)
        probe = {"random": torch.randn(m, n, generator=generator, dtype=torch.float64)}
        (found,) = susceptibility(step, factor, probe, draws=200, generator=generator)
        assert j_se < 0.02 * found.se
        standardised.append((found.q - j) / found.se)
    standardised = torch.tensor(standardised)
    assert abs(standardised.mean().item()) < 3 / math.sqrt(200)
    assert abs(standardised.std().item() - 1) < 3 / math.sqrt(2 * 200)
