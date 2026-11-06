"""Beta clocks: each state's memory class is its clock's gap order in the horizon K = D/B (pro answer p15 §4.1,
unverified), and `param_groups` renders each beta keeping its clock, beta' = beta^(r'/r) (claim sde_beta_clock)."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.calculus import (FIXED_CLOCKS, HORIZON_CLOCK, HYBRID_CLOCKS, SLOW_CLOCKS, Chain, Elementwise,
                                    Identity, MemoryClass, MemoryClocks)
from tensor_engine.claims import SDE_BETA_CLOCK
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import BEYOND_HORIZON_STATE, TrainingScale, Undetermined, schedule
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import DEFAULT_EPS, EngineOptimizer

RANGES = (("batch", 16, 64), ("tokens", 4096, 16384))
BASE_BETAS = (0.9, 0.99)


def _scale(**kwargs):
    return TrainingScale(Mono.of(tokens=-1), axis_ranges=RANGES, mean_noise_ratio=1, **kwargs)


# a state's gap 1 - beta ~ K^-a, read as p15's table: O(1) steps (a = 0), K^a steps (0 < a < 1), K steps (a = 1),
# longer than the run (a > 1)
@pytest.mark.parametrize("a, memory", [
    (Fraction(0), MemoryClass.FIXED), (Fraction(1, 3), MemoryClass.FAST), (Fraction(1, 2), MemoryClass.FAST),
    (Fraction(9, 10), MemoryClass.FAST), (Fraction(1), MemoryClass.SLOW), (Fraction(11, 10), MemoryClass.BEYOND),
    (Fraction(2), MemoryClass.BEYOND)], ids=str)
def test_the_memory_class_is_the_gap_order_in_the_horizon(a, memory):
    clocks = MemoryClocks(HORIZON_CLOCK * a, HORIZON_CLOCK)
    assert clocks.classes == (memory, MemoryClass.SLOW)


@pytest.mark.parametrize("clock", [Mono.of(batch=1), Mono.of(tokens=-1), Mono.of(batch=1, tokens="-1/2")], ids=str)
def test_a_clock_that_is_no_power_of_the_horizon_has_no_gap_order(clock):
    assert MemoryClocks(clock, clock).classes == (MemoryClass.OFF_HORIZON, MemoryClass.OFF_HORIZON)


def test_a_gap_growing_with_the_horizon_is_refused():
    with pytest.raises(ValueError, match="gap growing with the horizon"):
        MemoryClocks(HORIZON_CLOCK * -1, HORIZON_CLOCK)


def test_the_presets_are_pairs_of_state_classes():
    assert FIXED_CLOCKS.classes == (MemoryClass.FIXED, MemoryClass.FIXED)
    assert SLOW_CLOCKS.classes == (MemoryClass.SLOW, MemoryClass.SLOW)
    assert HYBRID_CLOCKS.classes == (MemoryClass.FIXED, MemoryClass.SLOW)


@pytest.mark.parametrize("a", [Fraction(1, 2), Fraction(2)], ids=str)
def test_a_clock_without_a_derived_limit_needs_a_declared_response(a):
    clocks = MemoryClocks(HORIZON_CLOCK * a, HORIZON_CLOCK)
    memory = clocks.classes[0]
    result = schedule(Elementwise(memory_clocks=clocks), _scale())
    assert isinstance(result.lr, Undetermined)
    assert f"first {memory.value}" in result.lr.reason and "declared response" in result.lr.reason
    declared = schedule(Elementwise(memory_clocks=clocks),
                        _scale(stationary_mean_response=Mono(), integrated_covariance=-HORIZON_CLOCK))
    assert not isinstance(declared.lr, Undetermined)
    assert (BEYOND_HORIZON_STATE in declared.assumes) == (memory is MemoryClass.BEYOND)


def _rendered(clocks, ratios):
    """The W_h1 group `param_groups` renders for an Adam with these clocks at ``ratios`` (declared response)."""
    optimizer = Chain(Elementwise(memory_clocks=clocks))
    graph = mlp(biases=False)
    training = _scale(stationary_mean_response=Mono(), integrated_covariance=-HORIZON_CLOCK)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=training)["W_h1"]
    groups = param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule}, {"width": 1, **ratios},
                          1.0, optimizer=optimizer, graph=graph, base_eps=DEFAULT_EPS, base_betas=BASE_BETAS,
                          base_weight_decay=0.0)
    return rule, groups[0]["betas"]


@pytest.mark.parametrize("a", [Fraction(1, 2), Fraction(1), Fraction(2)], ids=str)
@pytest.mark.parametrize("ratios", [{"batch": 1, "tokens": 4}, {"batch": 4, "tokens": 1}, {"batch": 2, "tokens": 32}],
                         ids=str)
def test_rendered_betas_keep_the_horizon_family(a, ratios):
    """beta_K = exp(-lam K^-a) at every K: beta_K'^(K'^a) = beta_K^(K^a) (p15 eq. 4.1), K' / K = tokens / batch."""
    rule, betas = _rendered(MemoryClocks(HORIZON_CLOCK * a, HORIZON_CLOCK), ratios)
    k = ratios["tokens"] / ratios["batch"]
    assert betas[0] ** (k ** float(a)) == pytest.approx(BASE_BETAS[0], rel=1e-12)
    assert betas[1] ** k == pytest.approx(BASE_BETAS[1], rel=1e-12)
    for beta, base, clock in zip(betas, BASE_BETAS, (rule.one_minus_beta1, rule.one_minus_beta2)):
        assert beta == SDE_BETA_CLOCK.evaluate(beta=base, factor=clock.value(ratios))


def test_rendered_betas_keep_an_examples_clock():
    """Memory kept in examples, 1 - beta ~ B: beta_B' = beta_B^(B' / B) (p15 §4.1)."""
    batch = Mono.of(batch=1)
    rule, betas = _rendered(MemoryClocks(batch, batch), {"batch": 8, "tokens": 3})
    assert (rule.one_minus_beta1, rule.one_minus_beta2) == (batch, batch)
    assert betas == tuple(pytest.approx(base ** 8, rel=1e-15) for base in BASE_BETAS)


def test_the_executed_heavy_ball_runs_the_kept_beta():
    """Shipped SGD (heavy ball m = beta m + g) on a constant gradient g for k steps moves w by
    -lr g sum_t (1 - beta^t) / (1 - beta) at the rendered beta = 0.9^(B/D ratio) (slow clock)."""
    optimizer = Chain(Identity())
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=_scale())["W_h1"]
    ratios = {"width": 1, "batch": 4, "tokens": 1}
    weight = torch.nn.Parameter(torch.zeros(3, 3, dtype=torch.float64))
    groups = param_groups({"W_h1": weight}, {"W_h1": rule}, ratios, 0.01, optimizer=optimizer, graph=graph,
                          base_betas=BASE_BETAS)
    beta = BASE_BETAS[0] ** HORIZON_CLOCK.value(ratios)
    assert groups[0]["betas"][0] == pytest.approx(beta, rel=1e-15)
    lr, steps = groups[0]["lr"], 7
    run = EngineOptimizer(groups, momentum=None)
    for _ in range(steps):
        weight.grad = torch.ones_like(weight)
        run.step()
    expected = -lr * sum((1 - beta ** t) / (1 - beta) for t in range(1, steps + 1))
    assert torch.allclose(weight.detach(), torch.full_like(weight, expected), rtol=1e-12, atol=0)
