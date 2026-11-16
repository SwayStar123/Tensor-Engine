"""`validate.mean_susceptibility` checks the positive mean susceptibility premises (`Monotonicity.premise`) at the base
shape: it confirms Muon's on a small MLP, reports what it cannot execute, refutes a law whose J is indefinite only along
its least direction, does not refute the isotropic law, and its estimator (`susceptibility`) fires on the findings' 2x2
counterexample law and matches the exact isotropic j within its standard error."""
import dataclasses
import math
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from tensor_engine import TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Orthogonal
from tensor_engine.frontend import trace
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import (FULL_SUSCEPTIBILITY, SUBSPACE, ShippedModel, UserModule, _basis, _tangent, executed_step,
                                    mean_susceptibility, susceptibility)
from tests.derivation_grid import GRAPHS, MLP_BASE, OPTIMIZERS

pytestmark = pytest.mark.torch_threads(1)

EPS0 = 1e-5         # eps relative to the noise's Frobenius RMS: the findings' negative case (2026-10-31)


def _shipped(optimizer: str, training=TrainingScale.weak_force()) -> ShippedModel:
    d = derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer])
    return ShippedModel(d, OPTIMIZERS[optimizer], MLP_BASE, inputs_are_data=True, training=training)


@dataclass(frozen=True)
class _Drawn(ShippedModel):
    """The shipped model with group ``group``'s minibatch gradients replaced by draws of vec G = factor w, w ~ N(0, I)
    (``antithetic``: the second half the first's negatives, so their mean is zero up to rounding)."""
    group: str = ""
    factor: torch.Tensor | None = None
    antithetic: bool = False

    def minibatch_gradients(self, seed: int, batches: int, eps: float):
        groups, gradients = super().minibatch_gradients(seed, batches, eps)
        drawn = gradients[self.group]
        w = torch.randn(batches // 2 if self.antithetic else batches, self.factor.shape[1], dtype=drawn.dtype,
                        generator=torch.Generator().manual_seed(500 + seed))
        w = torch.cat([w, -w]) if self.antithetic else w
        return groups, gradients | {self.group: (w @ self.factor.T.to(drawn.dtype)).view(drawn.shape)}


def _drawn(hidden: int, factor: torch.Tensor, antithetic: bool = False) -> _Drawn:
    """Muon on the MLP of width ``hidden``, its hidden matrix W_h1 drawn from ``factor``'s law."""
    return _Drawn(derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS["muon"]), OPTIMIZERS["muon"],
                  MLP_BASE | {"hidden": hidden}, inputs_are_data=True, training=TrainingScale.weak_force(),
                  group="W_h1__0", factor=factor, antithetic=antithetic)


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


class _MLP(nn.Module):
    """`derivation_grid`'s two-hidden-layer ReLU MLP without biases, as a user's module."""
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.mid = nn.Linear(width, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.mid(torch.relu(self.up(x)))))


def _user(optimizer: str) -> UserModule:
    """The module traced with the frontend, its example the user's own sampler of inputs."""
    def example(model):
        return (torch.randn(8, 16),)
    traced = trace(_MLP, example, (16, 32), {"x": "BF"}, scale_bases={"batch": 8.0, "tokens": 8.0})
    d = derive_for(traced.graph, OPTIMIZERS[optimizer])
    rules = parameterize(d, OPTIMIZERS[optimizer], training=TrainingScale.weak_force())
    return UserModule(_MLP, example, traced, d, rules, OPTIMIZERS[optimizer], inputs_are_data=True)


def test_a_traced_module_reads_the_premise_from_its_own_batches():
    """The user-module path draws minibatch gradients from the module's own example sampler, in the groups of its
    optimizer, and reads Muon's premise decided and confirmed on every matrix, as the shipped MLP's reading does."""
    user, shipped = mean_susceptibility(_user("muon")), mean_susceptibility(_shipped("muon"))
    assert set(user.margins) == {"up.weight", "mid.weight", "down.weight"} and not user.unmeasured
    assert user.confirmed and shipped.confirmed
    assert {len(m) for m in user.margins.values()} == {len(m) for m in shipped.margins.values()} == {3}
    assert all(s.q > 0 and s.z > 3 for smallest in user.smallest.values() for s in smallest)


def test_a_traced_module_without_an_optimizer_or_declared_data_is_unmeasured_with_its_reason():
    module = _user("muon")
    assert "no optimizer" in mean_susceptibility(dataclasses.replace(module, optimizer=None)).unmeasured["up.weight"]
    undeclared = mean_susceptibility(dataclasses.replace(module, inputs_are_data=False))
    assert "not declared" in undeclared.unmeasured["up.weight"] and not undeclared.margins


def test_unexecuted_steps_are_unmeasured_with_their_reason():
    """HyperP's sphere matrix under Muon is read on its tangent space; the one under Adam (a running second moment the
    first step does not hold) is unmeasured, so the reading is not confirmed. Without a training scale no premise is
    stated and nothing is covered."""
    found = mean_susceptibility(_shipped("hyperp"), seeds=1)
    assert set(found.margins) == {"W_h1"} and min(found.margins["W_h1"]) >= 1
    assert "second moment" in found.unmeasured["W_out"]
    assert not found.confirmed
    assert not mean_susceptibility(_shipped("muon", training=None)).margins


def test_a_law_indefinite_along_its_least_direction_is_refuted():
    """Sigma = a a^T / 2 + 1e-6 I on 8x8, a = vec(P) / |P| for a Gaussian P: sym(J) has eigenvalues near -22, which
    force, principal and random probes miss (their q are positive); the least probes, selected on pilot draws and read
    on fresh ones, find a significantly negative q on every seed."""
    p = torch.randn(64, 1, generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    factor = torch.cat([p / p.norm() / math.sqrt(2), 1e-3 * torch.eye(64, dtype=torch.float64)], 1)
    found = mean_susceptibility(_drawn(8, factor))
    assert "W_h1" in found.refuted and all(margin <= -1 for margin in found.margins["W_h1"])
    assert all(s.probe.startswith("least") and s.q < 0 for s in found.smallest["W_h1"])
    without = mean_susceptibility(_drawn(8, factor), least=0)
    assert "W_h1" not in without.refuted and all(s.q > 0 for s in without.smallest["W_h1"])


def test_least_probes_search_the_whole_tangent_space_or_a_subspace_holding_the_probes():
    """`_basis` is orthonormal; up to `FULL_SUSCEPTIBILITY` entries it spans the whole space (on a sphere: every
    direction normal to the weight), above it `SUBSPACE` directions whose span holds the probes."""
    generator = torch.Generator().manual_seed(0)
    small, large = torch.randn(4, 8, dtype=torch.float64), torch.randn(32, 16, dtype=torch.float64)
    assert large.numel() > FULL_SUSCEPTIBILITY
    sphere = {"per": "matrix", "side": "in"}
    full = _basis(small, {}, lambda h: h, generator)
    tangent = _basis(small, {}, lambda h: _tangent(h, small, sphere), generator)
    probes = {"a": torch.randn(32, 16, dtype=torch.float64), "b": torch.randn(32, 16, dtype=torch.float64)}
    sub = _basis(large, probes, lambda h: h, generator)
    for basis, rank in ((full, 32), (tangent, 31), (sub, SUBSPACE)):
        assert basis.shape[1] == rank
        assert torch.allclose(basis.T @ basis, torch.eye(rank, dtype=torch.float64), atol=1e-12)
    assert (tangent.T @ small.flatten()).abs().max() < 1e-12
    for h in probes.values():
        assert torch.allclose(sub @ (sub.T @ h.flatten()), h.flatten(), atol=1e-10)


def test_isotropic_law_is_not_refuted_and_a_zero_force_is_dropped():
    """Under isotropic antithetic draws on 2x2 (J = jI, j > 0; the mean gradient zero up to rounding) the force probe
    is dropped with its reason and no probe is significantly negative: W_h1 is not refuted (heavy-tailed quotients
    may leave it undecided, then unmeasured or partial). Matrices whose gradients do not vary are unmeasured, not NaN."""
    found = mean_susceptibility(_drawn(2, torch.eye(4, dtype=torch.float64), antithetic=True))
    assert "probe force" in found.dropped["W_h1"]
    assert len(found.smallest["W_h1"]) == 3 and all(s.probe != "force" for s in found.smallest["W_h1"])
    assert not found.refuted
    assert "W_h1" in found.margins or "undecided" in found.unmeasured["W_h1"]
    assert all(math.isfinite(m) for margins in found.margins.values() for m in margins)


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
