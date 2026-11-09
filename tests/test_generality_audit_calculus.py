"""Generality audit 2, area calculus (ids GA2-O-n): xfail demonstrations of the must-fix findings."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Sphere, TrainingScale, derive_for, parameterize, validate
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
from tensor_engine.calculus import SHAMPOO2, Chain, Elementwise, MemoryClass, Orthogonal, lag_bounds, lag_count
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import lookup_mlp, mlp
from tensor_engine.precision.range import stored_tensors
from tensor_engine.relative import LAMB, Relative
from tensor_engine.sde import parameter_schedules, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tests.rank_counts import with_base_counts

HYBRID_ADAM = Chain(Elementwise(memory_class=MemoryClass.HYBRID))


def _w_h1_schedule(optimizer):
    return parameter_schedules(derive_for(mlp(biases=False), optimizer), optimizer, TrainingScale.weak_force())["W_h1"]


def _executed_state(optimizer, d, name):
    """The executed EngineOptimizer state of one step of ``name``'s group (transform and manifold from the descriptor)."""
    r = d.params[name]
    manifold = optimizer.manifold_for(r.param, r.geometry)
    group = {"transform": optimizer.transform_for(r.param, r.geometry), "betas": (0.9, 0.99), "eps": 1e-8, "lr": 1e-3}
    if manifold is not None:
        group |= {"sphere": manifold.fixed_radius, "per": manifold.per.value, "step": manifold.step.value}
    w = torch.nn.Parameter(torch.randn(8, 8))
    opt = EngineOptimizer([{"params": [w], **group}])
    w.grad = torch.randn(8, 8)
    opt.step()
    state = opt.state[w]
    return state.get("inner", state)


@pytest.mark.parametrize("optimizer", [Sphere(ADAM, step="raw"), Sphere(ADAM), LAMB], ids=lambda o: o.name)
def test_range_lists_the_executed_second_moment(optimizer):
    """The executed step keeps v (its state), so the stored-tensor range must list W_h1's second moment."""
    d = derive_for(mlp(biases=False), optimizer)
    assert "v" in _executed_state(optimizer, d, "W_h1")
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
    """Slow memory executes the emitted beta1 (`Orthogonal._mu`), so its lag response is undetermined or not the fixed momentum's."""
    fixed = Orthogonal(rank="auto").lag_response(16, 64.0)
    slow = Orthogonal(rank="auto", memory_class="slow").lag_response(16, 64.0)
    assert slow is None or not np.allclose(slow, fixed)


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="GA2-O-4: a step normalised after a slow filter is refused by imposed fixed memory")
def test_slow_lamb_is_derived_like_slow_lion():
    """Unverified p15 theory (gpt-6-pro, task 79): a step normalised after a slow filter has lr ~ B/D, as slow Lion's."""
    lion = schedule(Elementwise(damped=False, memory_class="slow"), TrainingScale.weak_force())
    lamb = schedule(Relative(Elementwise()), TrainingScale.weak_force())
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


def test_slow_orthogonal_lags_use_the_executed_betas():
    slow = Orthogonal(memory_class="slow")
    betas = (0.6, 0.99)
    control = Orthogonal(momentum=betas[0])
    assert np.array_equal(slow.lag_response(16, 64.0, betas), control.lag_response(16, 64.0))
    assert lag_count(slow, 64.0, betas) == lag_count(control, 64.0)
    assert lag_bounds(slow, 64.0, betas) == lag_bounds(control, 64.0)


@pytest.mark.parametrize("optimizer", [Sphere(ADAM, step="raw"), Sphere(ADAM), LAMB])
def test_wrappers_keep_state_even_when_the_step_is_resized(optimizer):
    d = derive_for(mlp(biases=False), optimizer)
    r = d.params["W_h1"]
    assert optimizer.state_moments(r.param, r.geometry) == ADAM.state_moments(r.param, r.geometry)
    assert optimizer.second_moment_sized(r.param, r.geometry) == (
        optimizer.records_for(r.param, r.geometry)[0].grade == ADAM.transform.output.grade)


def test_graft_state_is_the_union_but_size_is_the_norms():
    from tensor_engine.calculus import Grafted, Identity
    graft = Grafted(Identity(), Elementwise())
    assert graft.state_moments == graft.norm.state_moments | graft.direction.state_moments
    assert "second" in graft.state_moments
    assert graft.second_moment_sized == graft.norm.second_moment_sized
    assert graft.second_moment_bias_corrected == graft.norm.second_moment_bias_corrected
