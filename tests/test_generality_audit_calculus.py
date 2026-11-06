"""Generality audit 2, area calculus (ids GA2-O-n): xfail demonstrations of the must-fix findings."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Sphere, TrainingScale, derive_for, parameterize, validate
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
from tensor_engine.calculus import SHAMPOO2, Chain, Elementwise, MemoryClass, Orthogonal
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import lookup_mlp, mlp
from tensor_engine.precision.range import stored_tensors
from tensor_engine.relative import LAMB, Relative
from tensor_engine.sde import parameter_schedules, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tests.rank_counts import with_base_counts

HYBRID_ADAM = Chain(Elementwise(memory_class=MemoryClass.HYBRID))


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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="GA2-O-1a (rank 1, range report only): a step that executes a running second moment v is reported without "
                                       "one on a fixed-radius manifold or under a weight-relative normalisation")
@pytest.mark.parametrize("optimizer", [Sphere(ADAM, step="raw"), Sphere(ADAM), LAMB], ids=lambda o: o.name)
def test_range_lists_the_executed_second_moment(optimizer):
    """The executed step keeps v (its state), so the stored-tensor range must list W_h1's second moment."""
    d = derive_for(mlp(biases=False), optimizer)
    assert "v" in _executed_state(optimizer, d, "W_h1")
    rows, _ = stored_tensors(d, optimizer)
    assert ("second moment", "W_h1") in {(t.kind.value, t.name) for t in rows}


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="GA2-O-1b (rank 2): a raw sphere step is Adam's step, yet its schedule drops "
                                       "MOVING_BETA_STEP_BOUND")
def test_raw_sphere_adam_schedule_states_the_moving_beta_bound():
    """A raw step is the transform's own (Manifold docstring), so it rests on what unconstrained Adam's schedule does."""
    sphere = Sphere(ADAM, step="raw")
    plain = parameter_schedules(derive_for(mlp(biases=False), ADAM), ADAM, TrainingScale.weak_force())["W_h1"]
    raw = parameter_schedules(derive_for(mlp(biases=False), sphere), sphere, TrainingScale.weak_force())["W_h1"]
    assert MOVING_BETA_STEP_BOUND in plain.assumes
    assert MOVING_BETA_STEP_BOUND in raw.assumes


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="GA2-O-1c (rank 3): hybrid Adam on a raw sphere is refused as having 'no running second moment'")
def test_hybrid_adam_on_a_raw_sphere_is_scheduled_like_hybrid_adam():
    """A raw sphere keeps the inner's noise powers and memory class, so its schedule is the inner's."""
    sphere = Sphere(HYBRID_ADAM, step="raw")
    plain = parameter_schedules(derive_for(mlp(biases=False), HYBRID_ADAM), HYBRID_ADAM,
                                TrainingScale.weak_force())["W_h1"]
    raw = parameter_schedules(derive_for(mlp(biases=False), sphere), sphere, TrainingScale.weak_force())["W_h1"]
    assert (raw.lr, raw.one_minus_beta1, raw.one_minus_beta2) == (plain.lr, plain.one_minus_beta1,
                                                                  plain.one_minus_beta2)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-O-2: rank='full' is asserted, not checked against the graph's declared "
                                       "base counts (8 uses per step < width 1024)")
def test_full_rank_default_is_checked_against_declared_counts():
    """With base uses declared, R >= every fan is decidable: the engine refuses 'full' or derives the read rank's rule."""
    graph = with_base_counts(mlp(biases=False), {"in": 16, "hidden": 1024, "out": 16}, 8)
    reading = SHAMPOO2.with_settings(rank="auto")
    expected = parameterize(derive_for(graph, reading), reading)["W_h1"]
    try:
        got = parameterize(derive_for(graph, SHAMPOO2), SHAMPOO2)["W_h1"]
    except (ValueError, DerivationError) as refusal:
        if "rank 'full'" not in str(refusal):
            raise
        return
    assert (got.lr, got.eps) == (expected.lr, expected.eps)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="GA2-O-3: a slow-memory Orthogonal's lag response reads the fixed momentum "
                                       "0.95, not the beta1 it executes")
def test_slow_orthogonal_lag_response_is_not_the_fixed_momentum():
    """Only the crossover validity range (RankReading.bounds) reads this, no emitted coefficient.
    Slow memory executes the emitted beta1 (`Orthogonal._mu`), which the slow clock moves, so its per-lag response cannot be the fixed momentum's: it is either undetermined (None) or depends on the executed beta1."""
    fixed = Orthogonal(rank="auto").lag_response(16, 64.0)
    slow = Orthogonal(rank="auto", memory_class="slow").lag_response(16, 64.0)
    assert slow is None or not np.allclose(slow, fixed)


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="GA2-O-4: a step normalised after a slow filter is refused by imposed fixed memory")
def test_slow_lamb_is_derived_like_slow_lion():
    """Expected value is unverified p15 theory (gpt-6-pro, task 79), not an engine derivation: normalised after a slow
    filter (u = 0, alpha = 1) gives lr ~ B/D (p15 eq. 4.6 / 4.9), the exponent the engine derives for slow Lion."""
    lion = schedule(Elementwise(damped=False, memory_class="slow"), TrainingScale.weak_force())
    lamb = schedule(Relative(Elementwise()), TrainingScale.weak_force())
    assert lamb.lr == lion.lr


def _lr_or_refused(graph, optimizer, param: str):
    """``param``'s derived lr under ``optimizer``, or None where the derivation refuses the rank premise; any other
    error propagates."""
    try:
        return parameterize(derive_for(graph, optimizer), optimizer)[param].lr
    except (ValueError, DerivationError) as refusal:
        if "rank 'full'" not in str(refusal):
            raise
        return None


def _full_rank_honoured(graph, param: str) -> bool:
    """Only for graphs whose base counts refute 'full': default-rank Shampoo2 then either refuses the premise or
    matches the engine's own rank reading (`calculus.read_rank`, rank='auto') at those base counts."""
    full = _lr_or_refused(graph, SHAMPOO2, param)
    return full is None or full == _lr_or_refused(graph, SHAMPOO2.with_settings(rank="auto"), param)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-O-2: rank='full' states FULL_RANK_GRADIENT where the graph's own fixed input set "
                          "(vocab 8 < growing fans) caps the gradient's rank")
def test_full_rank_premise_checked_against_input_set():
    """W_h reads E[token] over a fixed vocab, so its gradient has rank <= vocab = Theta(1) at the base counts
    (`RANK_READING`'s input-set cap): the full-rank rule (lr n^-1/2) does not hold; the reading's (lr 1) does."""
    graph = validate.at_measurement(lookup_mlp(vocab_grows=False), {"vocab": 8, "hidden": 64, "out": 4}, {},
                                    batch=256, seq=1)
    assert _full_rank_honoured(graph, "W_h")
