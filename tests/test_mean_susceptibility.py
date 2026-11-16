"""`validate.mean_susceptibility` checks the positive mean susceptibility premises (`Monotonicity.premise`) at the base
shape: it confirms Muon's and HyperP's (its Adam edge read with the second moment held) on a small MLP and on a
traced user module, refutes laws whose J is indefinite only along a few directions at every size (Muon and the Adam
edge), reports a search that does not cover the space as partial, does not refute the isotropic law, and its estimator
(`susceptibility`) fires on the findings' 2x2 counterexample law and matches the exact isotropic j within its standard
error."""
import dataclasses
import math
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from tensor_engine import TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Orthogonal
from tensor_engine.sde import _filter_constant
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.frontend import trace
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import (RITZ_TOL, ShippedModel, UserModule, _ritz, _searched, _space, executed_step,
                                    mean_susceptibility, susceptibility)
from tests.derivation_grid import GRAPHS, MLP_BASE, OPTIMIZERS

pytestmark = pytest.mark.torch_threads(1)

EPS0 = 1e-5         # eps relative to the noise's Frobenius RMS: the findings' negative case (2026-10-31)


def _noise_side(d, optimizer) -> TrainingScale:
    """The weak force with every stepped parameter's filtered state noise dominated at `DEFAULT_BETAS`, where the
    premise is stated: A/sigma 1/2 over the largest filter factor (`sde._filter_constant`)."""
    factor = max(_filter_constant(optimizer.rule_data_for(r.param, r.geometry), DEFAULT_BETAS)[1]
                 for r in d.params.values() if r.mu is not None)
    return dataclasses.replace(TrainingScale.weak_force(), mean_noise_ratio=1 / (2 * factor))


def _shipped(optimizer: str, noise_side: bool = True) -> ShippedModel:
    d = derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer])
    return ShippedModel(d, OPTIMIZERS[optimizer], MLP_BASE, inputs_are_data=True,
                        training=_noise_side(d, OPTIMIZERS[optimizer]) if noise_side else None)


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


def _drawn(hidden: int, factor: torch.Tensor, antithetic: bool = False, optimizer: str = "muon",
           group: str = "W_h1__0") -> _Drawn:
    """``optimizer`` on the MLP of width ``hidden``, its matrix ``group`` drawn from ``factor``'s law."""
    d = derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer])
    return _Drawn(d, OPTIMIZERS[optimizer], MLP_BASE | {"hidden": hidden}, inputs_are_data=True,
                  training=_noise_side(d, OPTIMIZERS[optimizer]), group=group, factor=factor, antithetic=antithetic)


def _ray_law(direction: torch.Tensor, delta: float) -> torch.Tensor:
    """The factor of Sigma = a a^T / 2 + delta^2 I, a = vec ``direction`` / |direction|."""
    a = direction.reshape(-1, 1) / direction.norm()
    return torch.cat([a / math.sqrt(2), delta * torch.eye(len(a), dtype=a.dtype)], 1)


def _gaussian(entries: int, seed: int = 3) -> torch.Tensor:
    return torch.randn(entries, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _muon_step(factor: torch.Tensor, shape):
    """The executed Muon step of one ``shape`` matrix at eps `EPS0` relative to ``factor``'s law, as the check builds
    it."""
    w = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    optimizer = EngineOptimizer([{"params": [w], "transform": Orthogonal(), "betas": DEFAULT_BETAS,
                                  "eps": EPS0 * factor.norm().item(), "lr": 1.0}])
    return executed_step(optimizer, optimizer.param_groups[0], w.detach(), factor)


def test_muon_premise_holds_on_a_small_mlp():
    """Every Muon matrix states the Newton-Schulz premise under the weak force, noise dominated after its filter;
    each search converges with a positive pilot estimate and every probe reads it positive."""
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
    rules = parameterize(d, OPTIMIZERS[optimizer], training=_noise_side(d, OPTIMIZERS[optimizer]),
                         base_betas=DEFAULT_BETAS)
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


def test_hyperp_reads_its_sphere_steps_with_adams_second_moment_held():
    """HyperP's sphere matrices are read on their tangent spaces: the Muon one from a fresh state, the Adam edge with
    its second moment held at the law's (stated as an approximation), and both confirmed. Without a training scale no
    premise is stated and nothing is covered."""
    found = mean_susceptibility(_shipped("hyperp"))
    assert set(found.margins) == {"W_h1", "W_out"} and found.confirmed
    assert set(found.approximated) == {"W_out"} and "second moment held" in found.approximated["W_out"]
    assert not mean_susceptibility(_shipped("muon", noise_side=False)).margins


def test_the_adam_edge_holds_the_laws_second_moment():
    """The Adam edge's executed step on a held state is g / (sqrt(diag Sigma) + eps) onto the sphere's radius: the
    second moment at the law's, the momentum the gradient."""
    model = _shipped("hyperp")
    groups, _ = model.minibatch_gradients(0, 4, 1e-8)
    optimizer = EngineOptimizer(groups)
    group = next(g for g in optimizer.param_groups if g["name"] == "W_out__0")
    weight = group["params"][0].detach()
    factor = torch.randn(weight.numel(), 6, generator=torch.Generator().manual_seed(1), dtype=weight.dtype)
    g = torch.randn(weight.shape, generator=torch.Generator().manual_seed(2), dtype=weight.dtype)
    adam = g / (factor.square().sum(1).sqrt().view(weight.shape) + group["eps"])
    expected = adam * optimizer._norms(weight, group["per"], group["side"]) / optimizer._norms(adam, group["per"],
                                                                                               group["side"])
    assert torch.allclose(executed_step(optimizer, group, weight, factor)(g), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("hidden, settings", [(8, {}), (24, {}),
                                              (128, {"seeds": 1, "pilot": 20, "draws": 300, "iterations": 64})])
def test_a_law_indefinite_along_a_few_directions_is_refuted_at_every_size(hidden, settings):
    """Sigma = a a^T / 2 + 1e-6 I on W_h1 (hidden x hidden), a a Gaussian direction: sym(J) has eigenvalues near -20
    on a few directions, which force, principal and random probes miss; the ray and Krylov probes, selected on the
    executed step and on pilot draws and read on fresh ones, find a significantly negative q on every seed. Partial
    besides: at 128 the budget leaves directions unchecked, below it the pilot estimate's least Ritz value is negative."""
    found = mean_susceptibility(_drawn(hidden, _ray_law(_gaussian(hidden * hidden), 1e-3)), **settings)
    assert "W_h1" in found.refuted and all(margin <= -1 for margin in found.margins["W_h1"])
    assert all(s.probe.startswith(("ray", "least")) and s.q < 0 for s in found.smallest["W_h1"])
    assert ("unchecked" if hidden == 128 else "least Ritz value") in found.partial["W_h1"]


def test_probes_off_the_least_directions_miss_it_and_the_pilot_says_so():
    """On the 8x8 bad law without ray or Krylov probes, every probe read is positive, but the search's pilot estimate
    has a negative least Ritz value: the reading is partial, not confirmed."""
    found = mean_susceptibility(_drawn(8, _ray_law(_gaussian(64), 1e-3)), least=0)
    assert "W_h1" not in found.refuted and all(s.q > 0 for s in found.smallest["W_h1"])
    assert "least Ritz value" in found.partial["W_h1"] and "not positive" in found.partial["W_h1"]
    assert not found.confirmed


def test_a_search_short_of_the_space_is_partial_with_its_unchecked_directions():
    """A Krylov budget of 8 directions on the 16x16 W_h1 leaves 248 of its 256 directions unchecked: partial, not
    confirmed, though every probe reads positive."""
    found = mean_susceptibility(_shipped("muon"), seeds=1, iterations=8)
    assert "unchecked: 248 of 256 directions" in found.partial["W_h1"]
    assert not found.refuted and not found.confirmed


def test_the_adam_edge_is_refuted_on_a_log_spread_ray():
    """Sigma = a a^T / 2 + 1e-10 I on HyperP's 8x16 Adam edge, |a_i| spread over three decades: the second moment's
    anisotropy against the normalisation's projection makes sym(J) indefinite, refuted on every seed."""
    signs = _gaussian(128).sign()
    found = mean_susceptibility(_drawn(16, _ray_law(signs * torch.logspace(0, -3, 128, dtype=torch.float64), 1e-5),
                                       optimizer="hyperp", group="W_out__0"))
    assert "W_out" in found.refuted and all(margin <= -1 for margin in found.margins["W_out"])


def test_ritz_search_finds_the_least_eigenpair_or_says_it_did_not():
    """On a symmetric matrix with a known spectrum, `_ritz` converges to its least eigenpair within the tolerance over
    the whole space, and a budget too small to converge says so."""
    generator = torch.Generator().manual_seed(0)
    spectrum = torch.cat([torch.tensor([-3.0, -1.0], dtype=torch.float64), torch.linspace(1, 50, 198,
                                                                                        dtype=torch.float64)])
    q = torch.linalg.qr(torch.randn(200, 200, generator=generator, dtype=torch.float64)).Q
    matrix = q @ torch.diag(spectrum) @ q.T
    start = torch.randn(2, 200, generator=generator, dtype=torch.float64)
    found = _ritz(lambda rows: rows @ matrix, start, lambda rows: rows, 200, 2)
    assert found.converged and found.residual <= RITZ_TOL * 50
    assert torch.allclose(found.values[:2], spectrum[:2], atol=RITZ_TOL * 50)
    assert abs(found.vectors[0] @ q[:, 0]) > 1 - 1e-3
    assert not _ritz(lambda rows: rows @ matrix, start, lambda rows: rows, 4, 2).converged


def test_a_step_autograd_does_not_differentiate_is_unmeasured():
    """A step whose norm autograd does not see (g / |g| with |g| detached): autograd's least Ritz value is off its
    finite difference, so the search refuses it."""
    factor = torch.eye(12, dtype=torch.float64)
    member = torch.randn(8, 3, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    project, dim = _space(member[0], {"sphere": False})
    with pytest.raises(UnsupportedMeasurementError, match="autograd does not differentiate"):
        _searched(lambda g: g / g.norm().detach(), factor, {"probe": member[0]}, member, project, dim, principal=1,
                  least=1, pilot=50, iterations=12, generator=torch.Generator().manual_seed(1))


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
        susceptibility(_muon_step(factor, (2, 2)), factor, probe, draws=20000, generator=torch.Generator().manual_seed(0))
        for factor in laws.values())
    assert counterexample.z < -3
    assert isotropic.z > 3


def test_estimator_is_calibrated_against_the_isotropic_null():
    """Under Sigma = I on 3x4, J = jI with j = E<S(G), G> / (mn) (Stein): over 200 independent random-direction
    estimates, (q - j) / SE has mean 0 and standard deviation 1 within their sampling error."""
    m, n = 3, 4
    factor = torch.eye(m * n, dtype=torch.float64)
    step = _muon_step(factor, (m, n))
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
