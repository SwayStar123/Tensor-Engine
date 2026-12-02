"""Generality audit 2, area calculus (ids GA2-O-n): the executed state and declarations the audit found wrong."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Mono, Sphere, TrainingScale, derive_for, parameterize, validate
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
from tensor_engine.calculus import (SHAMPOO2, Chain, Elementwise, Grafted, Identity, MemoryClass, Orthogonal,
                                    executed_transforms)
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import lookup_mlp, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.precision.range import stored_tensors
from tensor_engine.relative import LAMB, Relative
from tensor_engine.sde import parameter_schedules, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tests.rank_counts import with_base_counts
from tests.test_rank_reading import FEW, _expected, _graph, _matches, _muon_ends, _rank_crossovers

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon

HYBRID_ADAM = Chain(Elementwise(memory_class=MemoryClass.HYBRID))


def _w_h1_schedule(optimizer):
    return parameter_schedules(derive_for(mlp(biases=False), optimizer), optimizer, MATCHED_SCALE)["W_h1"]


def _state_tensors(state):
    for value in state.values():
        if isinstance(value, dict):
            yield from _state_tensors(value)
        elif torch.is_tensor(value):
            yield value


def _executed_state(descriptor, transform, manifold=None, grad_scale=1.0):
    """The tensors in the EngineOptimizer state after one step on a fixed gradient times ``grad_scale``; ``descriptor``
    executes ``transform`` (and ``manifold``)."""
    group = {"optimizer": descriptor, "transform": transform, "betas": (0.9, 0.99), "eps": 1e-8, "lr": 1e-3}
    if manifold is not None:
        group |= {"sphere": manifold.fixed_radius, "per": manifold.per.value, "step": manifold.step.value}
    generator = torch.Generator().manual_seed(0)
    w = torch.nn.Parameter(torch.randn(8, 8, generator=generator))
    opt = EngineOptimizer([{"params": [w], **group}])
    w.grad = grad_scale * torch.randn(8, 8, generator=generator)
    opt.step()
    return list(_state_tensors(opt.state[w]))


def _executed_second_moment(transform, manifold=None, descriptor=None):
    """Whether the executed state holds a statistic even in the gradient and set by it (a second moment): a tensor
    equal at g and -g and different from its value at g = 0. ``descriptor``: the one executing them (default the
    transform's own, `Chain`)."""
    descriptor = Chain(transform) if descriptor is None else descriptor
    kept, flipped, zero = (_executed_state(descriptor, transform, manifold, scale) for scale in (1.0, -1.0, 0.0))
    return any(torch.allclose(a, b) and not torch.allclose(a, c) for a, b, c in zip(kept, flipped, zero))


@pytest.mark.parametrize("transform", executed_transforms(), ids=lambda t: t.name)
def test_declared_second_moment_is_the_executed_state(transform):
    assert transform.keeps_second_moment == _executed_second_moment(transform)
    assert not transform.second_moment_sized or transform.keeps_second_moment


@pytest.mark.parametrize("optimizer", [Sphere(ADAM, step="raw"), Sphere(ADAM), LAMB], ids=lambda o: o.name)
def test_range_lists_the_executed_second_moment(optimizer):
    """The executed step keeps v (its state), so the stored-tensor range must list W_h1's second moment."""
    d = derive_for(mlp(biases=False), optimizer)
    r = d.params["W_h1"]
    transform, manifold = optimizer.transform_for(r.param, r.geometry), optimizer.manifold_for(r.param, r.geometry)
    assert _executed_second_moment(transform, manifold, optimizer)
    rows, _ = stored_tensors(d, optimizer)
    assert ("second moment", "W_h1") in {(t.kind.value, t.name) for t in rows}


def test_raw_sphere_adam_schedule_states_the_moving_beta_bound():
    """A raw step is the transform's own (Manifold docstring), so it rests on what unconstrained Adam's schedule does."""
    sphere = Sphere(ADAM, step="raw")
    assert MOVING_BETA_STEP_BOUND in _w_h1_schedule(ADAM).assumes
    assert MOVING_BETA_STEP_BOUND in _w_h1_schedule(sphere).assumes


def test_hybrid_adam_on_a_raw_sphere_is_scheduled_like_hybrid_adam():
    """A raw sphere keeps the inner's noise powers and memory class, so its schedule is the inner's."""
    sphere = Sphere(HYBRID_ADAM, step="raw")
    plain, raw = _w_h1_schedule(HYBRID_ADAM), _w_h1_schedule(sphere)
    assert (raw.lr, raw.one_minus_beta1, raw.one_minus_beta2) == (plain.lr, plain.one_minus_beta1,
                                                                  plain.one_minus_beta2)


def _rule_or_refused(graph, optimizer, param: str):
    """``param``'s derived (lr, eps) under ``optimizer``, or None where the derivation refuses the rank premise; any
    other error propagates."""
    try:
        rule = parameterize(derive_for(graph, optimizer), optimizer)[param]
    except (ValueError, DerivationError) as refusal:
        if "rank 'full'" not in str(refusal):
            raise
        return None
    return rule.lr, rule.eps


def test_slow_orthogonal_lag_response_is_not_the_fixed_momentum():
    """Slow memory executes the emitted beta1 (`Orthogonal._mu`), so its lag response is undetermined or not the fixed
    momentum's; the derived rank crossovers past step one are then the unknown lift's (the two-term oracle with no
    ends: an unknown crossing), where fixed memory's are its lag count's."""
    fixed, slow = Orthogonal(rank="auto"), Orthogonal(rank="auto", memory_class="slow")
    assert slow.lag_response(16, 64.0) is None or not np.allclose(slow.lag_response(16, 64.0),
                                                                  fixed.lag_response(16, 64.0))
    geometry = param_geometry(_graph(FEW))["W"]
    found = {}
    for transform, ends in ((fixed, _muon_ends), (slow, None)):
        found[transform.memory_class] = _rank_crossovers(derive_for(_graph(FEW), Chain(transform)))
        _matches(found[transform.memory_class], _expected(geometry, ends)[1])
    unknown = {key for key, (ratio, _) in found[MemoryClass.SLOW].items() if ratio is None}
    assert unknown and all(key[2] == "past step one" and found[MemoryClass.FIXED][key][0] is not None
                           for key in unknown)


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="GA2-O-4: a step normalised after a slow filter is refused by imposed fixed memory")
def test_slow_lamb_is_derived_like_slow_lion():
    """Unverified p15 theory (gpt-6-pro, task 79): a step normalised after a slow filter has lr ~ B/D, as slow Lion's."""
    lion = schedule(Elementwise(damped=False, memory_class="slow"), MATCHED_SCALE)
    lamb = schedule(Relative(Elementwise()), MATCHED_SCALE)
    assert lamb.lr == lion.lr


def _declared_counts():
    return with_base_counts(mlp(biases=False), {"in": 16, "hidden": 1024, "out": 16}, 8)


def _fixed_vocab():
    return validate.at_measurement(lookup_mlp(vocab_grows=False), {"vocab": 8, "hidden": 64, "out": 4}, {}, batch=256,
                                   seq=1)


@pytest.mark.parametrize("build, param", [
    (_declared_counts, "W_h1"),
    (_fixed_vocab, "W_h"),
])
def test_full_rank_premise_is_checked_against_the_base_counts(build, param):
    """Where base counts refute 'full', default Shampoo2 refuses it or derives the rule of the engine's read rank."""
    graph = build()
    full = _rule_or_refused(graph, SHAMPOO2, param)
    assert full is None or full == _rule_or_refused(graph, SHAMPOO2.with_settings(rank="auto"), param)


@pytest.mark.parametrize("optimizer", [Sphere(ADAM, step="raw"), Sphere(ADAM), LAMB])
def test_wrappers_keep_state_even_when_the_step_is_resized(optimizer):
    d = derive_for(mlp(biases=False), optimizer)
    r = d.params["W_h1"]
    assert optimizer.transform_for(r.param, r.geometry).keeps_second_moment == ADAM.transform.keeps_second_moment
    assert optimizer.second_moment_sized(r.param, r.geometry) == (
        optimizer.records_for(r.param, r.geometry)[0].grade == ADAM.transform.output.grade)


def test_a_graft_whose_direction_keeps_v_states_the_moving_beta_bound():
    """Grafted(Identity(), Elementwise()) steps direction * ||norm||_F / ||direction||_F, each entry's share
    m_i / (sqrt(v_i) + eps). With b1^2 >= b2 an entry whose gradient stopped keeps a share growing like
    (b1 / sqrt(b2))^k, so it takes almost all of ||norm||_F: sqrt(fan) above the entry scale. The control runs the same
    stopped entry at b1^2 < b2, where its share decays and the step stays at the entry scale: the beta condition, not
    the stopped entry, makes the spike. The direction's v sizes the entries: MOVING_BETA_STEP_BOUND is stated."""
    graft = Grafted(Identity(), Elementwise())
    assert graft.second_moment_sized
    assert MOVING_BETA_STEP_BOUND in schedule(graft, TrainingScale(Mono.of(tokens=-1))).assumes
    n = 32 * 32

    def peak(betas) -> float:
        state = {}
        for t in range(1, 202):
            g = torch.ones(32, 32, dtype=torch.float64)
            g[0, 0] = 1.0 if t == 1 else 0.0        # one entry's gradient stops after the first step
            u = graft.execute(g, state, t, betas, 1e-12)
        return (u.abs().max() / u.square().mean().sqrt()).item()     # largest entry over the entry RMS

    assert peak((0.99, 0.9)) > n ** 0.5 / 2          # b1^2 = 0.98 >= b2
    assert peak((0.9, 0.999)) < 1.01                 # b1^2 = 0.81 < b2


def test_graft_executes_both_parts_state_but_its_schedule_is_the_norms():
    graft = Grafted(Identity(), Elementwise())
    assert _executed_second_moment(graft) == _executed_second_moment(graft.direction)
    assert not _executed_second_moment(graft.norm)
    scale = MATCHED_SCALE
    grafted, norm = schedule(graft, scale), schedule(graft.norm, scale)
    assert (grafted.lr, grafted.one_minus_beta1, grafted.one_minus_beta2) == (norm.lr, norm.one_minus_beta1,
                                                                              norm.one_minus_beta2)
