"""`validate.mean_susceptibility` checks the positive mean susceptibility premises (`Monotonicity.premise`) at the base
shape under the law fitted to the minibatch gradients (`_fitted`, recovering a planted spiked law): it confirms Muon's
and HyperP's (its Adam edge read with the second moment held) on a small MLP and on a traced user module, reads each
step at its stationary filtered state with P93's one-SVD operator (equal to autograd through the executed step),
confirms by proof above the singular-value map's universal damping, refutes laws whose J is indefinite only along a
few directions at every size (Muon and the Adam edge), rank-2 laws (sampled and ray-read) and the quaternion subspace,
reports rank and damping flags without gating on them and a search that does not cover the space as partial, does not
refute the isotropic law, and its estimator (`susceptibility`) fires on the corrected 2x2 counterexample (the
traceless symmetric plane) and on P91's independent-entry and separable counterexamples (slow) and matches the exact
isotropic j within its standard error. Its per-entry check (`per_entry`) certifies the isotropic 64 x 64 law, refutes
the 64 x 64 cross law (slow; a cheaper run reads it negative undecided), reads the separable profile at 64 x 64
positive, decides a declared law and reports one on estimated factors."""
import dataclasses
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest
import torch
from scipy import integrate, stats
from torch import nn

from tensor_engine import TrainingScale, derive_for, parameterize
from tensor_engine.calculus import Elementwise, Orthogonal
from tensor_engine.sde import _filter_constant
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.filter_transforms import Corrected
from tensor_engine.frontend import trace
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import (ERROR_RATE, RITZ_TOL, Kronecker, Law, ShippedModel, UserModule, _fitted,
                                    _kronecker, _operator, _paired, _rejected, _ritz, _searched, _space, _state_noise,
                                    _symmetric, _unit_margin, _variance_band, executed_step, mean_susceptibility,
                                    per_entry, susceptibility)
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
    d = derive_for(GRAPHS["mlp2_relu"](), OPTIMIZERS[optimizer])
    return _Drawn(d, OPTIMIZERS[optimizer], MLP_BASE | {"hidden": hidden}, inputs_are_data=True,
                  training=_noise_side(d, OPTIMIZERS[optimizer]), group=group, factor=factor, delta=delta,
                  antithetic=antithetic)


def _ray_law(direction: torch.Tensor) -> torch.Tensor:
    """The factor a / sqrt(2) of Sigma's ray part a a^T / 2, a = vec ``direction`` / |direction|."""
    return direction.reshape(-1, 1) / (direction.norm() * math.sqrt(2))


def _gaussian(entries: int, seed: int = 3) -> torch.Tensor:
    return torch.randn(entries, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _muon_step(factor: torch.Tensor, shape, eps0: float = EPS0):
    """The executed Muon step of one ``shape`` matrix at eps ``eps0`` times ``factor``'s law's RMS, as the check builds
    it, and its group."""
    w = torch.nn.Parameter(torch.randn(*shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0)))
    optimizer = EngineOptimizer([{"params": [w], "transform": Orthogonal(), "betas": DEFAULT_BETAS,
                                  "eps": eps0 * factor.norm().item(), "lr": 1.0}])
    group = optimizer.param_groups[0]
    return executed_step(optimizer, group, w.detach(), Law(factor)), group


def test_muon_premise_holds_on_a_small_mlp():
    """Every Muon matrix states the Newton-Schulz premise under the weak force, noise dominated after its filter;
    under its fitted law each search converges with a positive least value and every probe reads it positive. The
    fitted laws' participation ratios, the executed eps_0 and the numerical least eigenvalues (positive; their halves,
    the error) are reported."""
    found = mean_susceptibility(_shipped("muon"))
    assert set(found.margins) == {"W_in", "W_h1", "W_out"}
    assert found.confirmed and not found.proved
    assert all(len(margins) == 3 for margins in found.margins.values())
    assert all(s.q > 0 and s.z > 3 for smallest in found.smallest.values() for s in smallest)
    assert {len(found.participation[name]) for name in found.margins} == {len(found.damping[name]) for name in
                                                                          found.margins} == {3}
    assert all(len(found.spectra[name]) == 3 and all(s.least > 0 for s in found.spectra[name])
               for name in found.margins)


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
    """HyperP's sphere matrices are read on their tangent spaces by autograd (a sphere-normalised step is not its
    transform's singular-value map): the Muon one at its stationary state, the Adam edge with its second moment held
    at the fitted law's (stated as an approximation), and both confirmed. Without a training scale no premise is
    stated and nothing is covered."""
    found = mean_susceptibility(_shipped("hyperp"))
    assert set(found.margins) == {"W_h1", "W_out"} and found.confirmed
    assert set(found.approximated) == {"W_out"} and "second moment held" in found.approximated["W_out"]
    assert not mean_susceptibility(_shipped("muon", noise_side=False)).margins


def test_the_adam_edge_holds_the_laws_second_moment():
    """The Adam edge's executed step on a held state is g / (sqrt(diag Sigma) + eps) onto the sphere's radius: the
    second moment at the law's (spikes and floor), the momentum the gradient."""
    model = _shipped("hyperp")
    groups, _ = model.minibatch_gradients(0, 4, 1e-8)
    optimizer = EngineOptimizer(groups)
    group = next(g for g in optimizer.param_groups if g["name"] == "W_out__0")
    weight = group["params"][0].detach()
    law = Law(torch.randn(weight.numel(), 6, generator=torch.Generator().manual_seed(1), dtype=weight.dtype), 0.3)
    second = law.spikes.square().sum(1) + law.floor
    g = torch.randn(weight.shape, generator=torch.Generator().manual_seed(2), dtype=weight.dtype)
    adam = g / (second.sqrt().view(weight.shape) + group["eps"])
    expected = adam * optimizer._norms(weight, group["per"], group["side"]) / optimizer._norms(adam, group["per"],
                                                                                               group["side"])
    assert torch.allclose(executed_step(optimizer, group, weight, law)(g), expected, rtol=1e-10, atol=0)


def test_the_held_second_moment_from_diag_sigma_is_the_column_construction():
    """The Adam edge's held state built in one step from sqrt(diag Sigma) gives the same executed step as the running
    mean over the law's entries + k columns it replaces (one `_direction` per column)."""
    model = _shipped("hyperp")
    groups, _ = model.minibatch_gradients(0, 4, 1e-8)
    optimizer = EngineOptimizer(groups)
    group = next(g for g in optimizer.param_groups if g["name"] == "W_out__0")
    weight, rest = group["params"][0].detach(), group["betas"][2:]
    law = Law(torch.randn(weight.numel(), 6, generator=torch.Generator().manual_seed(1), dtype=weight.dtype), 0.3)
    held = {"t": 0, "radius": optimizer._norms(weight, group["per"], group["side"])}
    columns, count = law.columns()
    for i, column in enumerate(columns, 1):
        held["t"] = i
        optimizer._direction(group | {"betas": (0.0, 1 - 1 / i, *rest)}, held,
                             math.sqrt(count) * column.view(weight.shape), weight)
    sigma = _state_noise(group, (0.0, 1.0, *rest))[0]
    g = torch.randn(weight.shape, generator=torch.Generator().manual_seed(2), dtype=weight.dtype)
    held["t"] += 1
    columned = optimizer._direction(group | {"betas": (0.0, 1.0, *rest)}, held, sigma * g, weight)
    assert torch.allclose(executed_step(optimizer, group, weight, law)(g), columned, rtol=1e-10, atol=0)


def test_the_fitted_law_recovers_a_planted_spiked_law():
    """32 batches of Sigma = F F^T + lambda I on 16 x 16 (F three spikes far above the noise edge, lambda = 0.01): on
    six draws the fit finds k = 3, their directions (the spiked model's overlap 1 - gamma lambda / l at the least,
    0.98), and a per-entry floor averaging lambda (n - k) / n over the entries off them (the spikes take k of the n
    sample dimensions) within four of its standard errors, and reads it by sampling, not by rays."""
    for seed in range(6):
        generator = torch.Generator().manual_seed(seed)
        directions = torch.linalg.qr(torch.randn(256, 3, generator=generator, dtype=torch.float64)).Q
        spikes, floor, n = directions * torch.tensor([3.0, 2.0, 1.5], dtype=torch.float64), 0.01, 31
        draws = (torch.randn(32, 3, generator=generator, dtype=torch.float64) @ spikes.T
                 + math.sqrt(floor) * torch.randn(32, 256, generator=generator, dtype=torch.float64))
        law = _fitted((draws - draws.mean(0)).T / math.sqrt(n), n)
        assert law.spikes.shape[1] == 3 and not law.ray
        assert abs(law.residual.mean() * 256 / 253 / (floor * (n - 3) / n) - 1) <= 4 * math.sqrt(2 / ((n - 3) * 253))
        assert torch.linalg.svdvals(law.basis.T @ directions).min() > 0.95    # spiked model: 0.98 at 1.5


def test_the_one_svd_operator_is_the_executed_steps_derivative():
    """P93's one-SVD operator for the declared singular-value map equals autograd's sym DS through the executed Muon
    step (Newton-Schulz of the stationary state) at tall, wide and square shapes and damped and undamped eps."""
    for shape, eps0 in (((5, 3), 1e-7), ((3, 5), 0.5), ((6, 6), 1e-3), ((4, 7), 2.0), ((16, 16), 1e-8)):
        step, group = _muon_step(torch.eye(shape[0] * shape[1], dtype=torch.float64), shape, eps0)
        operator, rules = _operator(group, step)
        assert rules is group["transform"].orthogonaliser.rules
        generator = torch.Generator().manual_seed(1)
        points, rows = (torch.randn(count, *shape, generator=generator, dtype=torch.float64) for count in (5, 3))
        autograd = _paired(_symmetric(step), points, rows)
        assert torch.allclose(operator(points)(rows), autograd, rtol=0, atol=1e-11 * autograd.abs().max())


def test_the_universal_damping_is_the_singular_value_maps():
    """The quintic's declared universal damping 301 bounds P92 (9.7)'s threshold (sqrt K0 + sqrt(K0 + 4 sqrt K0)) / 2
    for its map's K0 = sup |q'(t) - A| / (A t^2) on (0, 1], A = q'(0), read on a grid (complex-step q'), with
    |q'| <= A there ((9.2)); the polar factor declares none."""
    f = Orthogonaliser.NEWTON_SCHULZ.rules.singular_value_map
    t = np.linspace(1e-4, 1, 200001)
    slope = np.imag(f(t + 1e-30j)) / 1e-30
    a = np.imag(f(np.array(1e-30j))) / 1e-30
    k0 = (np.abs(slope - a) / (a * t * t)).max()
    assert k0 < 90000 and np.abs(slope).max() <= a * (1 + 1e-12)
    threshold = (math.sqrt(k0) + math.sqrt(k0 + 4 * math.sqrt(k0))) / 2
    assert threshold <= Orthogonaliser.NEWTON_SCHULZ.rules.universal_damping
    assert Orthogonaliser.EXACT_POLAR.rules.universal_damping is None


def test_a_damping_above_the_universal_floor_is_confirmed_by_proof_without_sampling():
    """At eps = 1e4 every Muon matrix's executed eps_0 is far above 301: confirmed by P92 (9.8) on a lower confidence
    bound of eps_0 (margin that bound / 301, below the point estimate's), no probe read and no spectrum sampled. At an
    eps putting W_h1's point estimate at 330, its lower bound falls below 301: it is sampled, not proved."""
    found = mean_susceptibility(_shipped("muon"), seeds=1, eps=1e4)
    assert found.confirmed and set(found.proved) == set(found.margins) == {"W_in", "W_h1", "W_out"}
    assert not found.smallest and not found.spectra and "lower confidence bound" in found.proved["W_h1"]
    assert all(1 <= margin < min(eps0) / 301 for margin, eps0 in
               ((found.margins[name][0], found.damping[name]) for name in found.margins))
    near = mean_susceptibility(_shipped("muon"), seeds=1, eps=1e4 * 330 / found.damping["W_h1"][0])
    assert 320 < near.damping["W_h1"][0] < 340 and "W_h1" not in near.proved and "W_h1" in near.spectra


@pytest.mark.parametrize("hidden, settings", [(8, {}), (24, {}), (128, {"seeds": 1, "draws": 300, "iterations": 64})])
def test_a_law_indefinite_along_a_few_directions_is_refuted_at_every_size(hidden, settings):
    """Sigma = a a^T / 2 + 1e-6 I on W_h1 (hidden x hidden), a a Gaussian direction: sym(J) has eigenvalues near -20
    on a few directions, which force, principal and random probes miss; the Lanczos probes on the fitted law (one
    spike over the floor), read on fresh draws, find a significantly negative q on every seed, the numerical least
    value negative (its halves, heavy-tailed near rank 1, may straddle zero). At 128 the budget leaves directions
    unchecked: partial besides."""
    found = mean_susceptibility(_drawn(hidden, _ray_law(_gaussian(hidden * hidden)), 1e-3), **settings)
    assert "W_h1" in found.refuted and all(margin <= -1 for margin in found.margins["W_h1"])
    assert all(s.probe.startswith("least") and s.q < 0 for s in found.smallest["W_h1"])
    assert all(s.least < 0 and s.law.startswith("1 spikes") for s in found.spectra["W_h1"])
    assert hidden != 128 or "unchecked" in found.partial["W_h1"]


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
    law = Law(torch.eye(weight.numel(), dtype=weight.dtype))
    assert torch.allclose(executed_step(optimizer, group, weight, law)(g), expected, rtol=1e-12, atol=1e-15)


def _rank_two(hidden: int, seed: int) -> torch.Tensor:
    """A Gaussian (hidden^2) x 2 factor F, Sigma's part F F^T (`referee/p82/check_rank2.py`)."""
    f = torch.randn(hidden * hidden, 2, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return f / math.sqrt(2)


@pytest.mark.parametrize("delta, ray", [(1e-3, False), (1e-5, True)])
def test_a_rank_two_law_is_refuted(delta, ray):
    """A random rank-2 law + delta^2 I on the 4x4 W_h1 (P82, refereed, N1: J on the plane's normal space tends to
    E[1/chi_2] times the circle's ray average, negative): its fit finds the two spikes, read by sampling at a floor
    rms 1e-3 of theirs and by the ray estimator at 1e-5 (below `RAY_FLOOR`), the numerical least value negative on
    every seed either way (its halves, heavy-tailed, may straddle zero). Ray-read, every decided seed refutes; sampled, the fresh draws' pathwise
    quotients are heavy-tailed (infinite variance in the rank-2 limit, P93 (16)), so a seed may read positive or
    undecided, and one refutes."""
    found = mean_susceptibility(_drawn(4, _rank_two(4, 1), delta))
    assert "W_h1" in found.refuted and (not ray or all(margin <= -1 for margin in found.margins["W_h1"]))
    assert all(s.law.startswith("ray rank 2" if ray else "2 spikes") and s.least < 0 for s in found.spectra["W_h1"])


def _quaternion() -> torch.Tensor:
    """An orthonormal factor of Pi_L on 4x4, the projector onto the left multiplications by quaternions (every nonzero
    one a scaled orthogonal matrix)."""
    def left(a, b, c, d):
        return torch.tensor([[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]], dtype=torch.float64)
    return torch.stack([left(*unit).flatten() / 2 for unit in torch.eye(4, dtype=torch.float64).tolist()], 1)


def test_the_quaternion_subspace_is_refuted():
    """Sigma = Pi_L + 1e-3 I on the 4x4 W_h1 (kappa = 1001): equal singular values where q'(1/2) < 0 make J
    indefinite (P82, refereed, N3); refuted on every seed, its numerical least value negative on both halves."""
    found = mean_susceptibility(_drawn(4, _quaternion(), math.sqrt(1e-3)))
    assert "W_h1" in found.refuted and all(margin <= -1 for margin in found.margins["W_h1"])
    assert all(max(s.halves) < 0 for s in found.spectra["W_h1"])


def test_rank_and_damping_flags_are_reported_not_gates():
    """The identity line + 1e-4 I on the 16x16 W_h1 has participation ratio near 1, and eps = 7 on an isotropic 4x4
    W_h1 puts its executed eps_0 near 0.5: both reported (`participation`, `damping`), neither a reason for partial;
    each is decided on its probes alone."""
    line = torch.eye(16, dtype=torch.float64).reshape(-1, 1) / 4
    rank = mean_susceptibility(_drawn(16, line, 1e-2))
    assert all(ratio < 3 for ratio in rank.participation["W_h1"])
    assert "W_h1" in rank.margins and "participation" not in rank.partial.get("W_h1", "")
    damped = mean_susceptibility(_drawn(4, torch.eye(16, dtype=torch.float64)), seeds=1, eps=7.0)
    assert all(0.1 < eps0 < 2 for eps0 in damped.damping["W_h1"])
    assert damped.damping_risk == {"W_h1": damped.damping["W_h1"]} and not rank.damping_risk
    edges = dataclasses.replace(damped, damping={"W_h1": (0.0999, 0.1, 1.0, 2.0, 2.0001)})
    assert edges.damping_risk == {"W_h1": (0.1, 1.0, 2.0)}
    assert "eps_0" not in {**damped.partial, **damped.unmeasured}.get("W_h1", "")


def test_probes_off_the_least_directions_miss_it_and_the_pilot_says_so():
    """On the 8x8 bad law without Lanczos probes (least = 0), every probe read is positive, but the pilot average's
    least Ritz value is negative: the reading is partial, not confirmed."""
    found = mean_susceptibility(_drawn(8, _ray_law(_gaussian(64)), 1e-3), least=0)
    assert "W_h1" not in found.refuted and all(s.q > 0 for s in found.smallest["W_h1"])
    why = {**found.partial, **found.unmeasured}["W_h1"]
    assert "least Ritz value" in why and "not positive" in why
    assert not found.confirmed


def test_a_search_short_of_the_space_is_partial_with_its_unchecked_directions():
    """A Lanczos budget of 8 directions on the 16x16 W_h1 leaves 248 of its 256 directions unchecked: partial, not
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
    """A step whose norm autograd does not see (g / |g| with |g| detached): the operator's least Ritz value is off its
    finite difference, so the search refuses it."""
    member = torch.randn(8, 3, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    project, dim = _space(member[0], {"sphere": False})
    step = lambda g: g / g.norm().detach()
    with pytest.raises(UnsupportedMeasurementError, match="does not differentiate"):
        _searched(step, lambda points: lambda rows: _paired(_symmetric(step), points, rows),
                  Law(torch.eye(12, dtype=torch.float64)), {"probe": member[0]}, (3, 4), project, dim, least=1,
                  pilot=50, iterations=12, generator=torch.Generator().manual_seed(1))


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


def _two_by_two(plane: torch.Tensor) -> Law:
    """Sigma = P / 2 + delta I on 2x2 at condition number 1000 (delta = 1 / 1998), P the projector onto the span of
    ``plane``'s orthonormal columns (vec, row-major): spectrum {1/2 + delta, 1/2 + delta, delta, delta}."""
    return Law(plane / math.sqrt(2), 1 / 1998)


def test_estimator_fires_on_the_two_by_two_counterexample():
    """P82 Thm 9's law, corrected (round-2 Muon referee): half the projector onto the traceless symmetric matrices plus
    delta on the rest, condition number 1000, has sym J negative off the plane (-0.145 rms): the antisymmetric
    direction reads significantly negative. The row-one plane at the same spectrum reads every direction positive, and
    the misstated law vec(I) vec(I)^T / 2 + delta I none significantly negative (+1.08 at its least)."""
    probes = {"identity": torch.eye(2), "antisymmetric": torch.tensor([[0.0, 1.0], [-1.0, 0.0]]),
              "diagonal": torch.diag(torch.tensor([1.0, -1.0])), "off-diagonal": torch.tensor([[0.0, 1.0], [1.0, 0.0]])}
    probes = {k: h.double() for k, h in probes.items()}
    planes = {"traceless symmetric": torch.stack([probes["diagonal"], probes["off-diagonal"]]),
              "row one": torch.stack([torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.tensor([[0.0, 1.0], [0.0, 0.0]])]),
              "identity": torch.eye(2)[None]}
    found = {}
    for name, plane in planes.items():
        law = _two_by_two(plane.double().flatten(1).T / plane.double().flatten(1).norm(dim=1))
        step = _muon_step(torch.ones(1, 1, dtype=torch.float64) * law.rms, (2, 2))[0]
        found[name] = {s.probe: s for s in susceptibility(step, law, probes, draws=200000,
                                                          generator=torch.Generator().manual_seed(0))}
    assert found["traceless symmetric"]["antisymmetric"].z < -3
    assert all(s.z > 3 for s in found["row one"].values())
    assert all(s.z > -3 for s in found["identity"].values())


def test_estimator_is_calibrated_against_the_isotropic_null():
    """Under Sigma = I on 3x4, J = jI with j = E<S(G), G> / (mn) (Stein): over 200 independent random-direction
    estimates, (q - j) / SE has mean 0 and standard deviation 1 within their sampling error."""
    m, n = 3, 4
    factor = torch.eye(m * n, dtype=torch.float64)
    step = _muon_step(factor, (m, n))[0]
    g = torch.randn(200000, m, n, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    stein = (torch.func.vmap(step)(g) * g).sum((1, 2)) / (m * n) * factor.norm().item()
    j, j_se = stein.mean().item(), stein.std().item() / math.sqrt(len(stein))
    standardised = []
    for replicate in range(200):
        generator = torch.Generator().manual_seed(100 + replicate)
        probe = {"random": torch.randn(m, n, generator=generator, dtype=torch.float64)}
        (found,) = susceptibility(step, Law(factor), probe, draws=200, generator=generator)
        assert j_se < 0.02 * found.se
        standardised.append((found.q - j) / found.se)
    standardised = torch.tensor(standardised)
    assert abs(standardised.mean().item()) < 3 / math.sqrt(200)
    assert abs(standardised.std().item() - 1) < 3 / math.sqrt(2 * 200)


class _Entrywise(NamedTuple):
    """An independent-entry law, G_ij ~ N(0, sd_ij^2), with `Law`'s draws and rms."""
    sd: torch.Tensor

    @property
    def rms(self) -> float:
        return self.sd.square().sum().sqrt().item()

    def draws(self, count, shape, generator):
        noise = torch.randn(count, *shape, generator=generator, dtype=self.sd.dtype) * self.sd
        return noise[:, None], torch.ones(1, dtype=self.sd.dtype)


def _corner(sd: torch.Tensor, draws: int):
    """The executed Muon step's susceptibility along E_00 under the independent-entry law ``sd``."""
    corner = torch.zeros(sd.shape, dtype=sd.dtype)
    corner[0, 0] = 1
    law = _Entrywise(sd)
    step = _muon_step(torch.ones(1, 1, dtype=sd.dtype) * law.rms, sd.shape)[0]
    return susceptibility(step, law, {"corner": corner}, draws=draws, generator=torch.Generator().manual_seed(0))[0]


def test_the_independent_entry_counterexample_reads_negative():
    """P91 (32), refereed: on the 513 x 513 array with unit-variance arms in row and column 0 (the rest 1e-24),
    j_00 = -0.0023 (-0.074 rms): the estimator through the executed step reads it significantly negative. The
    check's own probes are not shown to find E_00 at this size (about 4 minutes for this probe alone on one CPU)."""
    sd = torch.full((513, 513), 1e-12, dtype=torch.float64)
    sd[0, 1:], sd[1:, 0] = 1.0, 1.0
    found = _corner(sd, 200)
    assert found.z < -4 and -0.1 < found.q < -0.05


def test_the_separable_counterexample_reads_negative():
    """The referee's separable law V = a c^T at d = 700 (701 x 701, kappa = 0.0376, condition number 26.3 per side):
    j_00 = -0.132 +- 0.025 by the referee's script at N = 400 (-0.06 at d = 500, positive at d <= 300); the estimator
    reads it below zero beyond 3 SE (about 10 minutes on one CPU)."""
    d, kappa = 700, 0.0376
    a = torch.cat([torch.tensor([kappa]), torch.full((d,), 1 / d)]).double()
    c = torch.cat([torch.tensor([1.0]), torch.full((d,), 1 / (kappa * d))]).double()
    assert _corner(torch.outer(a, c).sqrt(), 400).z < -3


def _per_entry(sd: torch.Tensor, draws: int):
    """`per_entry` of the executed Muon step under the independent-entry law ``sd``."""
    law = Kronecker(sd)
    step, group = _muon_step(torch.ones(1, 1, dtype=sd.dtype) * law.rms, sd.shape)
    bound = group["transform"].singular_value_rules().operator_bound
    return per_entry(step, bound, law, draws=draws, generator=torch.Generator().manual_seed(0))


def _cross(n: int, u: float = 0.2, v: float = 0.27, corner: float = 1e-4) -> torch.Tensor:
    """The referee's independent-entry cross law (`cross_law.py`): row-0 arm of total variance u, column-0 arm v,
    corner variance ``corner``, the bulk the rest; its corner j_00 rms is -1.20 at 64 x 64."""
    variance = torch.full((n, n), (1 - u - v) / (n - 1) ** 2, dtype=torch.float64)
    variance[0, 1:], variance[1:, 0], variance[0, 0] = u / (n - 1), v / (n - 1), corner
    return variance.sqrt()


def test_the_per_entry_check_certifies_the_isotropic_law():
    """Isotropic 64 x 64: every j_ij certified positive at 10^4 draws (least about +5.4 rms), not at 10^3."""
    certified, short = _per_entry(torch.ones(64, 64, dtype=torch.float64), 10000), _per_entry(
        torch.ones(64, 64, dtype=torch.float64), 1000)
    assert certified.margin >= 1 and 4.5 < certified.least < 6.5 and not certified.estimated
    assert -1 < short.margin < 1


def test_the_per_entry_check_reads_the_cross_law_negative():
    """The 64 x 64 cross law at 4000 draws: its least entry is the corner, negative (about -1.2 rms), undecided."""
    found = _per_entry(_cross(64), 4000)
    assert found.entry == (0, 0) and found.least < -0.8 and -1 < found.margin < 1


def test_the_per_entry_check_refutes_the_cross_law():
    """The 64 x 64 cross law at 10^5 draws: refuted (the corner's upper bound below zero; about 90 s on one CPU)."""
    found = _per_entry(_cross(64), 100000)
    assert found.entry == (0, 0) and found.margin <= -1


def test_the_separable_profile_reads_positive_at_64():
    """P91's separable profile (kappa = 0.0376: rows (kappa, 1/d, ...), columns (1, 1/(kappa d), ...)) at 64 x 64,
    negative at 1001 x 1001, reads every entry positive, the corner least (+2.55 rms, as the referee's central
    differences), and is certified at 10^4 draws."""
    d, kappa = 63, 0.0376
    a = torch.cat([torch.tensor([kappa]), torch.full((d,), 1 / d)]).double()
    c = torch.cat([torch.tensor([1.0]), torch.full((d,), 1 / (kappa * d))]).double()
    found = _per_entry(torch.outer(a, c).sqrt(), 10000)
    assert found.entry == (0, 0) and abs(found.least - 2.55) < 0.1 and found.margin >= 1


def test_a_declared_law_is_decided_per_entry_and_estimated_factors_only_reported():
    """A declared independent-entry law on the 8 x 8 W_h1 is decided by the per-entry check (no Lanczos spectrum read
    there); on the shipped MLP, factors estimated from the batches (where they do not reject K-FAC) give a per-entry
    reading marked estimated, with no margin and its power stated, while the probes still decide. A declaration 100 times too large is rescaled to the
    batches' trace: the same reading, at the executed damping, its scale reported."""
    declared, scaled = (mean_susceptibility(_drawn(8, torch.eye(64, dtype=torch.float64)), seeds=1,
                                            kronecker={"W_h1": Kronecker(scale * torch.ones(8, 8, dtype=torch.float64))})
                        for scale in (1.0, 100.0))
    assert declared.margins["W_h1"][0] >= 1 and "W_h1" not in declared.spectra
    assert [entry.estimated for entry in declared.entrywise["W_h1"]] == [False]
    (entry,), (rescaled,) = declared.entrywise["W_h1"], scaled.entrywise["W_h1"]
    assert rescaled.entry == entry.entry and math.isclose(rescaled.scale * 100, entry.scale)
    assert math.isclose(rescaled.least, entry.least, rel_tol=1e-12) and math.isclose(rescaled.margin, entry.margin,
                                                                                   rel_tol=1e-12)
    estimated = mean_susceptibility(_shipped("muon"), seeds=1)
    assert estimated.entrywise
    assert all(e.estimated and math.isnan(e.margin) for found in estimated.entrywise.values() for e in found)
    assert all("not a certificate" in estimated.approximated[name] for name in estimated.entrywise)
    assert set(estimated.spectra) == set(estimated.margins) and estimated.confirmed


def test_one_family_wise_error_rate_covers_both_paths():
    """With W_h1 decided per entry on a declared law and the other matrices by their probes, the reading's decisions
    together spend at most `ERROR_RATE` (each unit an equal share), exactly it when every unit is read; the probe
    path's critical z is its unit's Bonferroni over its probes, so a unit's margin of 1 is its share's bound."""
    model = _drawn(8, torch.eye(64, dtype=torch.float64))
    found = mean_susceptibility(model, seeds=2, kronecker={"W_h1": Kronecker(torch.ones(8, 8, dtype=torch.float64))})
    assert found.entrywise["W_h1"] and found.smallest["W_in"] and math.isclose(found.family, ERROR_RATE)
    assert mean_susceptibility(model, seeds=1, eps=1e4).family <= ERROR_RATE


@pytest.mark.parametrize("hidden", [24, 64])
def test_a_planted_cross_law_is_refuted_on_its_per_entry_floor(hidden):
    """The cross law (row arm 0.2, column arm 0.27, corner 1e-4; truth j_00 rms -0.21 at 24 x 24, -1.20 at 64 x 64)
    planted in W_h1: the fitted law keeps the corner's low variance (an isotropic floor had lifted it tenfold and
    confirmed the law) within its per-entry band, and the check refutes on every seed, stating the law it rests on."""
    sd = _cross(hidden)
    model = _drawn(hidden, torch.diag(sd.flatten()))
    _, gradients = model.minibatch_gradients(0, 32, 1e-12)
    g = gradients["W_h1__0"].flatten(1)
    law = _fitted((g - g.mean(0)).T / math.sqrt(31), 31)
    low, high = _variance_band(31, hidden * hidden)
    assert low <= law.diagonal[0] / sd[0, 0] ** 2 <= high
    found = mean_susceptibility(model)
    assert "W_h1" in found.refuted and all(margin <= -1 for margin in found.margins["W_h1"])
    assert "independent across entries" in found.assumed["W_h1"]


def test_a_declaration_or_an_estimate_the_batches_reject_is_not_used():
    """On the 24 x 24 cross's batches an isotropic Kronecker declaration is refused (its corner variance off the
    batches' entry by entry), and the batches' nearest Kronecker product is not accepted as K-FAC."""
    model = _drawn(24, torch.diag(_cross(24).flatten()))
    found = mean_susceptibility(model, seeds=1, kronecker={"W_h1": Kronecker(torch.ones(24, 24, dtype=torch.float64))})
    assert "declared Kronecker law refused" in found.unmeasured["W_h1"] and "W_h1" not in found.margins
    _, gradients = model.minibatch_gradients(0, 32, 1e-12)
    g = gradients["W_h1__0"].flatten(1)
    assert _kronecker((g - g.mean(0)).T / math.sqrt(31), 31, (24, 24)) is None


def _levels(monkeypatch, name: str, position: int) -> list:
    """Record, per call of `validate.<name>`, its first argument and the error rate it is handed at ``position`` (None:
    its default); the call still runs."""
    import tensor_engine.validate as validate
    seen, original = [], getattr(validate, name)

    def spy(*args, **kwargs):
        seen.append((args[0], kwargs.get("error_rate", args[position] if len(args) > position else None)))
        return original(*args, **kwargs)
    monkeypatch.setattr(validate, name, spy)
    return seen


def test_the_family_wise_rate_holds_under_the_null(monkeypatch):
    """`mean_susceptibility` hands every unit ERROR_RATE / U, U its matrices times its seeds (three and three on the
    MLP: nine). At that level, a null step S(G) = <G, u>^2 u (J = 2 E<G, u> u u^T = 0, the quotients symmetric with
    nonzero spread) on its nine units of five probes each, decided by the same `_unit_margin`: over 300 replicates
    the share with any unit decided (margin outside +-1) is within ERROR_RATE plus two binomial standard errors."""
    seen = _levels(monkeypatch, "_unit_margin", 1)
    found = mean_susceptibility(_drawn(4, torch.eye(16, dtype=torch.float64)), seeds=3, pilot=8, draws=50,
                                iterations=16)
    units = 3 * len(found.participation)
    assert len(seen) == units and {level for _, level in seen} == {ERROR_RATE / units}
    assert math.isclose(found.family, ERROR_RATE)
    level = seen[0][1]
    u = torch.randn(3, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    u = u / u.norm()
    step = lambda g: (g * u).sum() ** 2 * u
    law, decided = Law(torch.eye(12, dtype=torch.float64)), 0
    for replicate in range(300):
        generator = torch.Generator().manual_seed(1000 + replicate)
        margins = [_unit_margin(susceptibility(step, law, {f"p{i}": torch.randn(3, 4, generator=generator,
                                                                                dtype=torch.float64)
                                                           for i in range(5)}, draws=200, generator=generator),
                                level)[0] for _ in range(units)]
        decided += any(not -1 < margin < 1 for margin in margins)
    assert decided / 300 <= ERROR_RATE + 2 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / 300)


def test_a_correct_declaration_is_refused_only_at_its_units_share_through_the_check(monkeypatch):
    """A correct (isotropic) declaration on an isotropic 4 x 4 W_h1 over 60 seeds: `mean_susceptibility` tests it at
    its unit's level ERROR_RATE / U (U = 180) and refuses it on none (each seed read per entry, at 200 draws
    undecided); at ERROR_RATE per unit about 3 of the 60 would be refused."""
    seen = _levels(monkeypatch, "_rejected", 3)
    found = mean_susceptibility(_drawn(4, torch.eye(16, dtype=torch.float64)), seeds=60, pilot=8, draws=50,
                                iterations=16, entries=200, kronecker={"W_h1": Kronecker(torch.ones(4, 4,
                                                                                         dtype=torch.float64))})
    assert {level for law, level in seen if not law.estimated} == {ERROR_RATE / (60 * len(found.participation))}
    assert "refused" not in found.unmeasured.get("W_h1", "") and len(found.entrywise["W_h1"]) == 60


def test_non_gaussian_batches_are_sampled_not_proved():
    """At eps = 1e5 every matrix's eps_0 is far above the universal damping, but W_h1's batches have one draw carrying
    an entry's spread: they fail the Gaussian gate the proof's trace bound needs, so W_h1 is sampled, the others
    proved."""
    @dataclass(frozen=True)
    class Spiked(_Drawn):
        def minibatch_gradients(self, seed, batches, eps):
            groups, gradients = super().minibatch_gradients(seed, batches, eps)
            gradients[self.group].flatten(1)[0, 0] += 20.0
            return groups, gradients
    base = _drawn(4, torch.eye(16, dtype=torch.float64))
    found = mean_susceptibility(Spiked(**{f.name: getattr(base, f.name) for f in dataclasses.fields(base)}), seeds=1,
                                eps=1e5, pilot=8, draws=50, iterations=16)
    assert all(eps0 > 1000 for eps0 in found.damping["W_h1"])
    assert "W_h1" not in found.proved and "W_h1" in found.spectra and {"W_in", "W_out"} <= set(found.proved)


def test_a_correct_declaration_is_refused_at_most_at_its_units_share():
    """A declaration equal to the batches' law is refused by `_rejected` at the unit's level, not at ERROR_RATE: over
    400 draws of 32 batches of an isotropic 4 x 4 law, at ERROR_RATE / 9, within that rate plus two standard errors."""
    level, refused = ERROR_RATE / 9, 0
    law = Kronecker(torch.ones(4, 4, dtype=torch.float64))
    for replicate in range(400):
        g = torch.randn(32, 16, generator=torch.Generator().manual_seed(replicate), dtype=torch.float64)
        refused += _rejected(law, (g - g.mean(0)).T / math.sqrt(31), 31, level) is not None
    assert refused / 400 <= level + 2 * math.sqrt(level * (1 - level) / 400)


def test_the_proof_bound_holds_for_two_weights():
    """`PROOF_BOUND`: the lower tail of w chi^2_n + (1 - w) chi^2_n at the one-direction quantile chi^2_n(a) is at most
    a, for w in (0, 1/2], n in 3..63 (a sample here), a in {1e-2, 1e-4}: the unproved extension, checked."""
    for n in (3, 7, 15, 31, 63):
        for a in (1e-2, 1e-4):
            c = stats.chi2.ppf(a, n)
            for w in np.linspace(0.05, 0.5, 10):
                tail = integrate.quad(lambda x: stats.chi2.cdf((c - w * x) / (1 - w), n) * stats.chi2.pdf(x, n), 0,
                                      c / w, limit=200)[0]
                assert tail <= a


def test_a_corrected_step_holds_no_moment_of_squares_of_g():
    """MARS's `Corrected` runs its inner Adam on c_t = (1 + gain) g_t - gain g_(t-1): its V holds c_t's squares, so it
    declares `moment_of_squares` False against the plain Adam's True (the held state is not built from diag Sigma)."""
    assert Elementwise().moment_of_squares and not Corrected(inner=Elementwise()).moment_of_squares
