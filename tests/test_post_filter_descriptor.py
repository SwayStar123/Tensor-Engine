"""The post-filter-normalisation descriptor follows the executed update."""
import inspect
import statistics

import pytest
import torch

import tensor_engine.calculus as calculus
from tensor_engine.calculus import (FIXED_CLOCKS, Assignment, Chain, Elementwise, Grafted, Identity, Kronecker, Manifold,
                                    Orthogonal, Rotated, Sphere, Transform, Wrapper)
from tensor_engine.dual import Dual
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.param_geometry import param_geometry
from tensor_engine.relative import Relative
from tensor_engine.update_norms import (POST_MOMENT_SHARED_DAMPING, Balanced, Clipped, PostSecondMoment, SignOrthogonal,
                                        UnitRMS)

from tensor_engine.model_zoo.models import mlp


def _execute(transform, gradient, states, step, beta):
    """Execute a shipped transform."""
    transform = calculus.with_settings(transform, momentum=beta)
    return transform.execute(gradient, states, step, (beta, 0.99), 1e-8, weight=torch.ones_like(gradient))


def _stationary_update_energy(transform, beta, normalise=False):
    torch.manual_seed(1)
    state = {}
    energies = []
    for step in range(1, 121):
        update = _execute(transform, torch.randn(2, 2, dtype=torch.double), state, step, beta)
        if normalise:
            update = update / update.norm()
        if step > 60:
            energies.append(float(update.square().mean()))
    return statistics.fmean(energies)


def _probe_normalises(transform, normalise=False):
    ratio = (_stationary_update_energy(transform, 0.9, normalise) /
             _stationary_update_energy(transform, 0.2, normalise))
    independent = 0.8 < ratio < 1.25
    assert independent or ratio < 0.2 or ratio > 2, (transform, ratio)
    return independent


def test_every_calculus_transform_and_combinator_derives_post_filter_normalisation():
    """Every calculus transform kind and descriptor composition agrees with its executed update-norm dependence."""
    transforms = [Identity(), Elementwise(), Elementwise(damped=False), Orthogonal(), Kronecker(), Rotated(),
                  Grafted(Orthogonal(), Orthogonal()),
                  Grafted(Identity(memory_clocks=FIXED_CLOCKS), Identity(memory_clocks=FIXED_CLOCKS)), UnitRMS(),
                  UnitRMS(Identity(memory_clocks=FIXED_CLOCKS), by="actual"), Balanced(), Clipped(),
                  Elementwise(moment="rows"), Elementwise(power=2, moment="factored"),
                  Dual(kind="spectral"), Relative(Identity(memory_clocks=FIXED_CLOCKS)),
                  Relative(Identity(), normalised=False),
                  PostSecondMoment(Orthogonal(), "rows"), PostSecondMoment(SignOrthogonal(form="heavy_ball")),
                  AdEMAMix(), Corrected(), Corrected(Orthogonal())]
    calculus_classes = {
        cls for _, cls in inspect.getmembers(calculus, inspect.isclass)
        if cls.__module__ == calculus.__name__ and issubclass(cls, Transform) and cls not in (Transform, Wrapper)
    }
    assert calculus_classes == {type(transform) for transform in transforms if type(transform) in calculus_classes}
    assert {type(transform) for transform in calculus.executed_transforms()} <= {type(t) for t in transforms}
    for transform in transforms:
        assert transform.normalises_after_filter is _probe_normalises(transform), transform

    graph = mlp(biases=False)
    param = graph.params["W_h1"]
    geometry = param_geometry(graph)[param.name]
    for transform in transforms:
        chain = Chain(transform)
        assert chain.normalises_after_filter(param, geometry) is _probe_normalises(transform), transform

    def assigned(transform, manifold):
        return Assignment([(lambda _param, _geometry: True, Chain(transform), manifold)], "probe")

    descriptor_cases = [
        (assigned(Identity(), None), Identity(), False),
        (assigned(Orthogonal(), None), Orthogonal(), False),
        (assigned(Identity(), Manifold(step="raw")), Identity(), False),
        (assigned(Orthogonal(), Manifold(step="raw")), Orthogonal(), False),
        (assigned(Identity(), Manifold(step="normalized")), Identity(), True),
        (Sphere(Chain(Identity()), step="raw"), Identity(), False),
        (Sphere(Chain(Identity()), step="normalized"), Identity(), True),
    ]
    assert {type(descriptor) for descriptor, _, _ in descriptor_cases} == {Assignment, Sphere}
    for descriptor, executed, normalise in descriptor_cases:
        assert descriptor.normalises_after_filter(param, geometry) is _probe_normalises(executed, normalise), descriptor


def test_graft_execute_rejects_incompatible_component_damping_exponents():
    graft = Grafted(Elementwise(), Kronecker())
    with pytest.raises(ValueError, match=r"graft adam#shampoo.*adam=graft_gradient.*shampoo=.*graft_gradient\^2"):
        graft.execute(torch.randn(2, 3), {}, 1, (0.9, 0.99), 1e-8)


@pytest.mark.parametrize("shape,scale", [((2, 3), 1e-2), ((3, 2), 1.0), ((4, 4), 1e2)])
def test_graft_execute_matches_component_formula_with_shared_damping(shape, scale):
    """The shipped graft uses each component with their common rendered damping in the stated formula."""
    torch.manual_seed(7)
    gradient = torch.randn(*shape, dtype=torch.double) * scale
    graft = Grafted(Elementwise(), Elementwise())
    eps = 3e-4 * scale
    actual = graft.execute(gradient, {}, 1, (0.8, 0.95), eps)

    norm = graft.norm.execute(gradient, {}, 1, (0.8, 0.95), eps)
    direction = graft.direction.execute(gradient, {}, 1, (0.8, 0.95), eps)
    expected = direction * (norm.norm() / direction.norm())
    torch.testing.assert_close(actual, expected)


def test_graft_execute_returns_zero_when_direction_and_requested_norm_are_zero():
    graft = Grafted(Identity(), Identity())
    actual = graft.execute(torch.zeros(2, 3), {}, 1, (0.9, 0.99), 1e-8)
    torch.testing.assert_close(actual, torch.zeros(2, 3))


def test_graft_execute_rejects_zero_direction_with_nonzero_requested_norm():
    graft = Grafted(Identity(), Identity())
    state = {"norm": {}, "direction": {}}
    graft.norm.execute(torch.ones(1, 2), state["norm"], 1, (0.9, 0.99), 1e-8)
    with pytest.raises(ValueError, match=r"graft sgd#sgd: zero direction with nonzero requested norm"):
        graft.execute(torch.zeros(1, 2), state, 2, (0.9, 0.99), 1e-8)

@pytest.mark.parametrize("transform", calculus.executed_transforms(), ids=str)
def test_declared_output_homogeneity_matches_executed_gradient_scaling(transform):
    """Every executed variant scales with its declared simultaneous moment homogeneity. One that states a damping
    shared by quantities of different degrees (`POST_MOMENT_SHARED_DAMPING`) is homogeneous only as eps vanishes against
    them: its deviation must fall with eps (1000x smaller eps: 500x smaller, or roundoff), checked at the smaller eps."""
    torch.manual_seed(9)
    gradient = torch.randn(4, 4, dtype=torch.double)
    factor = 7.0
    degree = sum(transform.output_homogeneity)
    damping_degree = 0 if transform.damping_homogeneity is None else sum(transform.damping_homogeneity)
    weight = torch.randn(4, 4, dtype=torch.double)

    def steps(eps):
        base = transform.execute(gradient, {}, 1, (0.8, 0.95), eps, weight=weight)
        scaled = transform.execute(factor * gradient, {}, 1, (0.8, 0.95), eps * factor ** damping_degree, weight=weight)
        return scaled, base * factor ** degree

    def deviation(eps):
        scaled, expected = steps(eps)
        return ((scaled - expected).abs().max() / expected.abs().max()).item()

    eps = 1e-6
    if POST_MOMENT_SHARED_DAMPING in transform.assumes:
        eps = 1e-9
        assert deviation(eps) <= max(deviation(1e-6) / 500, 1e-12), transform
    torch.testing.assert_close(*steps(eps), rtol=2e-5, atol=2e-7)
