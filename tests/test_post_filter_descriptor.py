"""The post-filter-normalisation descriptor follows the executed update."""
import inspect
import statistics

import torch

import tensor_engine.calculus as calculus
from tensor_engine.calculus import (Assignment, Chain, Elementwise, Grafted, Identity, Kronecker, Manifold,
                                    Orthogonal, Rotated, Sphere, Transform)
from tensor_engine.param_geometry import param_geometry
from tensor_engine.update_norms import Balanced, UnitRMS

from tensor_engine.model_zoo.models import mlp


def _execute(transform, gradient, states, step, beta):
    """Execute a transform, including the compositional definition of an unshipped graft."""
    transform = calculus.with_settings(transform, momentum=beta)
    if isinstance(transform, Grafted):
        norm = _execute(transform.norm, gradient, states.setdefault("norm", {}), step, beta)
        direction = _execute(transform.direction, gradient, states.setdefault("direction", {}), step, beta)
        return direction * (norm.norm() / direction.norm())
    return transform.execute(gradient, states, step, (beta, 0.99), 1e-8)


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
                  Grafted(Identity(memory_class="fixed"), Orthogonal()), UnitRMS(),
                  UnitRMS(Identity(memory_class="fixed"), by="actual"), Balanced()]
    calculus_classes = {
        cls for _, cls in inspect.getmembers(calculus, inspect.isclass)
        if cls.__module__ == calculus.__name__ and issubclass(cls, Transform) and cls is not Transform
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
        return Assignment([(lambda _: True, Chain(transform), manifold)], "probe")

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
