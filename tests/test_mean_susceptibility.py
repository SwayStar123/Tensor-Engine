"""`validate.mean_susceptibility` checks the positive mean susceptibility premises (`Monotonicity.premise`) at the base
shape: it confirms Muon's and HyperP's (its Adam edge read with the second moment held) on a small MLP and on a
traced user module, reads each step at its stationary filtered state, refutes laws whose J is indefinite only along a
few directions at every size (Muon and the Adam edge), a rank-2 law only its ray averages catch and the quaternion
subspace, reports a search that does not cover the space, a law of participation ratio at most 3 and a damping in the
non-monotone window as partial, does not refute the isotropic law, and its estimator (`susceptibility`) fires on the
findings' 2x2 counterexample law and matches the exact isotropic j within its standard error."""
import dataclasses
import math
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from tensor_engine import TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Orthogonal
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.frontend import trace
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import (DAMPING_WINDOW, DOMINANT, RITZ_TOL, ShippedModel, UserModule, _ritz, _searched,
                                    _space, executed_step, mean_susceptibility, susceptibility)
from tests.derivation_grid import GRAPHS, MLP_BASE, OPTIMIZERS

pytestmark = pytest.mark.torch_threads(1)

EPS0 = 1e-5         # eps relative to the noise's Frobenius RMS: the findings' negative case (2026-10-31)


def _shipped(optimizer: str, training=TrainingScale.weak_force()) -> ShippedModel:
    d = derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer])
    return ShippedModel(d, OPTIMIZERS[optimizer], MLP_BASE, inputs_are_data=True, training=training)


@dataclass(frozen=True)
class _Drawn(ShippedModel):
    """The shipped model with group ``group``'s minibatch gradients replaced by draws of vec G = [factor, delta I] w,
    w ~ N(0, I), so Sigma = factor factor^T + delta^2 I (``antithetic``: the second half the first's negatives, so
    their mean is zero up to rounding)."""
    group: str = ""
    factor: torch.Tensor | None = None
    delta: float = 0.0
    antithetic: bool = False

    def minibatch_gradients(self, seed: int, batches: int, eps: float):
        groups, gradients = super().minibatch_gradients(seed, batches, eps)
        drawn = gradients[self.group]
        rank, entries = self.factor.shape[1], self.factor.shape[0] if self.delta else 0
        w = torch.randn(batches // 2 if self.antithetic else batches, rank + entries, dtype=drawn.dtype,
                        generator=torch.Generator().manual_seed(500 + seed))
        w = torch.cat([w, -w]) if self.antithetic else w
        g = w[:, :rank] @ self.factor.T.to(drawn.dtype) + (self.delta * w[:, rank:] if self.delta else 0)
        return groups, gradients | {self.group: g.view(drawn.shape)}


def _drawn(hidden: int, factor: torch.Tensor, delta: float = 0.0, antithetic: bool = False, optimizer: str = "muon",
           group: str = "W_h1__0") -> _Drawn:
    """``optimizer`` on the MLP of width ``hidden``, its matrix ``group`` drawn from ``factor``'s law + delta^2 I."""
    return _Drawn(derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer]), OPTIMIZERS[optimizer],
                  MLP_BASE | {"hidden": hidden}, inputs_are_data=True, training=TrainingScale.weak_force(),
                  group=group, factor=factor, delta=delta, antithetic=antithetic)


def _ray_law(direction: torch.Tensor) -> torch.Tensor:
    """The factor a / sqrt(2) of Sigma's ray part a a^T / 2, a = vec ``direction`` / |direction|."""
    return direction.reshape(-1, 1) / (direction.norm() * math.sqrt(2))


def _gaussian(entries: int, seed: int = 3) -> torch.Tensor:
    return torch.randn(entries, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _muon_step(factor: torch.Tensor, shape):
    """The executed Muon step of one ``shape`` matrix at eps `EPS0` times ``factor``'s law's RMS, as the check builds
    it."""
    w = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    optimizer = EngineOptimizer([{"params": [w], "transform": Orthogonal(), "betas": DEFAULT_BETAS,
                                  "eps": EPS0 * factor.norm().item(), "lr": 1.0}])
    return executed_step(optimizer, optimizer.param_groups[0], w.detach(), factor)


def test_muon_premise_holds_on_a_small_mlp():
    """Every Muon matrix states the Newton-Schulz premise under the weak force; each search converges with a positive
    pilot estimate and every probe reads it positive. Its laws are spread (participation ratios above 3) and barely
    damped (eps_0 below the window)."""
    found = mean_susceptibility(_shipped("muon"))
    assert set(found.margins) == {"W_in", "W_h1", "W_out"}
    assert found.confirmed
    assert all(ratio > DOMINANT for ratios in found.participation.values() for ratio in ratios)
    assert all(eps0 < DAMPING_WINDOW[0] for eps0s in found.damping.values() for eps0 in eps0s)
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


def test_hyperp_reads_its_sphere_steps_with_adams_second_moment_held():
    """HyperP's sphere matrices are read on their tangent spaces: the Muon one at its stationary state, the Adam edge
    with its second moment held at the law's (stated as an approximation), and both confirmed. Without a training
    scale no premise is stated and nothing is covered."""
    found = mean_susceptibility(_shipped("hyperp"))
    assert set(found.margins) == {"W_h1", "W_out"} and found.confirmed
    assert "second moment held" in found.approximated["W_out"]
    assert "second moment held" not in found.approximated.get("W_h1", "")
    assert not mean_susceptibility(_shipped("muon", training=None)).margins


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


@pytest.mark.parametrize("hidden, settings", [
    (8, {}), (24, {}), (128, {"seeds": 1, "pilot": 50, "draws": 300, "iterations": 64, "rays": 1})])
def test_a_law_indefinite_along_a_few_directions_is_refuted_at_every_size(hidden, settings):
    """Sigma = a a^T / 2 + 1e-6 I on W_h1 (hidden x hidden), a a Gaussian direction: sym(J) has eigenvalues near -20
    on a few directions, which force, principal and random probes miss; the ray-average and Krylov probes, selected
    on the executed step and on pilot draws and read on fresh ones, find a significantly negative q on every seed.
    Partial besides (participation ratio near 1): at 128 the budget leaves directions unchecked (its rank-1 ray only,
    for time; there the Krylov probes find it, the ray's delta -> 0 limit being far off at delta^2 = 1e-6 over 16384
    entries), below it the pilot estimate's least Ritz value is negative."""
    found = mean_susceptibility(_drawn(hidden, _ray_law(_gaussian(hidden * hidden)), 1e-3), **settings)
    assert "W_h1" in found.refuted and all(margin <= -1 for margin in found.margins["W_h1"])
    assert all(s.probe.startswith(("ray", "least")) and s.q < 0 for s in found.smallest["W_h1"])
    assert ("unchecked" if hidden == 128 else "least Ritz value") in found.partial["W_h1"]


def test_muon_is_read_at_its_stationary_filtered_state():
    """The executed Muon step is read at the stationary filter's law: Newton-Schulz of sigma G, sigma^2 the momentum
    filter's sum h^2 (Nesterov at 0.95: sigma = 3.49), not the fresh state's first tap h_0 = 1.95 (P82, refereed,
    Thm 13)."""
    model = _shipped("muon")
    groups, _ = model.minibatch_gradients(0, 4, 1e-8)
    optimizer = EngineOptimizer(groups)
    group = next(g for g in optimizer.param_groups if g["name"] == "W_h1__0")
    weight = group["params"][0].detach()
    stationary = group["transform"].momentum_filter(group["betas"])
    sigma = math.sqrt(stationary.power_sum(2))
    assert not math.isclose(sigma, stationary(0), rel_tol=0.1)
    g = torch.randn(weight.shape, generator=torch.Generator().manual_seed(2), dtype=weight.dtype)
    expected = group["transform"].orthogonaliser(sigma * g, eps=group["eps"])
    factor = torch.eye(weight.numel(), dtype=weight.dtype)
    assert torch.allclose(executed_step(optimizer, group, weight, factor)(g), expected, rtol=1e-12, atol=1e-15)


def _rank_two(hidden: int, seed: int) -> torch.Tensor:
    """A Gaussian (hidden^2) x 2 factor F, Sigma's part F F^T (`referee/p82/check_rank2.py`)."""
    f = torch.randn(hidden * hidden, 2, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return f / math.sqrt(2)


def test_a_rank_two_law_is_refuted_by_its_ray_average_and_missed_by_single_rays():
    """A random rank-2 law + 1e-6 I on the 4x4 W_h1: J on the plane's normal space is E[1/chi_2] times the circle's
    ray average, negative (P82, refereed, N1). With a pilot of 8 draws (too few for the Krylov search to find it),
    the rank-2 ray average's least directions (read, and starting that search) refute it on every seed; with the
    single rays only (rays=1) it is not refuted."""
    law = _drawn(4, _rank_two(4, 1), 1e-3)
    averaged, single = (mean_susceptibility(law, pilot=8, rays=rays) for rays in (2, 1))
    assert "W_h1" in averaged.refuted and all(margin <= -1 for margin in averaged.margins["W_h1"])
    assert any(s.probe.startswith("rays 2.") for s in averaged.smallest["W_h1"])
    assert "W_h1" not in single.refuted and not single.confirmed


def _quaternion() -> torch.Tensor:
    """An orthonormal factor of Pi_L on 4x4, the projector onto the left multiplications by quaternions (every nonzero
    one a scaled orthogonal matrix)."""
    def left(a, b, c, d):
        return torch.tensor([[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]], dtype=torch.float64)
    return torch.stack([left(*unit).flatten() / 2 for unit in torch.eye(4, dtype=torch.float64).tolist()], 1)


def test_the_quaternion_subspace_is_refuted():
    """Sigma = Pi_L + 1e-3 I on the 4x4 W_h1 (kappa = 1001): equal singular values where q'(1/2) < 0 make J
    indefinite (P82, refereed, N3); refuted on every seed, though the law's participation ratio is above 3."""
    found = mean_susceptibility(_drawn(4, _quaternion(), math.sqrt(1e-3)))
    assert "W_h1" in found.refuted and all(margin <= -1 for margin in found.margins["W_h1"])
    assert all(ratio > DOMINANT for ratio in found.participation["W_h1"])


def test_a_law_of_participation_ratio_at_most_three_never_confirms():
    """The identity line + 1e-4 I on the 16x16 W_h1 (participation ratio near 1) reads positive on every probe and
    seed, still partial for its rank, so not confirmed."""
    line = torch.eye(16, dtype=torch.float64).reshape(-1, 1) / 4
    found = mean_susceptibility(_drawn(16, line, 1e-2))
    assert all(ratio <= DOMINANT for ratio in found.participation["W_h1"])
    assert all(margin >= 1 for margin in found.margins["W_h1"]) and not found.refuted
    assert "participation ratio" in found.partial["W_h1"] and not found.confirmed


def test_a_damping_in_the_non_monotone_window_never_confirms():
    """At eps = 7 on an isotropic 4x4 W_h1 law (RMS about 4, the stationary state's sigma 3.49) eps_0 is about 0.5,
    inside the window where J's sign is not monotone in eps (P82, refereed, N2): W_h1 is partial, the other matrices'
    much smaller laws put their eps_0 above it."""
    found = mean_susceptibility(_drawn(4, torch.eye(16, dtype=torch.float64)), seeds=1, eps=7.0)
    assert all(DAMPING_WINDOW[0] <= eps0 <= DAMPING_WINDOW[1] for eps0 in found.damping["W_h1"])
    assert "eps_0" in {**found.partial, **found.unmeasured}["W_h1"] and not found.confirmed
    assert all(eps0 > DAMPING_WINDOW[1] for name in ("W_in", "W_out") for eps0 in found.damping[name])


def test_probes_off_the_least_directions_miss_it_and_the_pilot_says_so():
    """On the 8x8 bad law without ray or Krylov probes, every probe read is positive, but the search's pilot estimate
    has a negative least Ritz value: the reading is partial, not confirmed."""
    found = mean_susceptibility(_drawn(8, _ray_law(_gaussian(64)), 1e-3), least=0)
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
    found = mean_susceptibility(_drawn(16, _ray_law(signs * torch.logspace(0, -3, 128, dtype=torch.float64)), 1e-5,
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
        _searched(lambda g: g / g.norm().detach(), factor, {"probe": member[0]}, member, project, dim, rays=1,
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
