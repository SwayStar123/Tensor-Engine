"""Beta clocks: a declared clock's gap order in the horizon K = D/B (pro answer p15 §4.1, unverified) classifies it;
the memory class stays the declared choice, and a clock outlasting the run is refused."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.calculus import Chain, Elementwise, GapOrder, Identity, MemoryClass, MemoryClocks, transform_rule_data
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import TrainingScale, Undetermined, schedule
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import EngineOptimizer

H = Mono.of(batch=1, tokens=-1)
RANGES = (("batch", 16, 64), ("tokens", 4096, 16384))
DECLARED = dict(stationary_mean_response=Mono(), integrated_covariance=-H)


def _scale(**kwargs):
    return TrainingScale(Mono.of(tokens=-1), axis_ranges=RANGES, mean_noise_ratio=1, **kwargs)


# p15's table: gap 1 - beta ~ K^-a remembers O(1) steps (a = 0), K^a (0 < a < 1), K (a = 1), longer than the run (a > 1)
@pytest.mark.parametrize("a, order", [
    (Fraction(0), GapOrder.FIXED), (Fraction(1, 3), GapOrder.FAST), (Fraction(1, 2), GapOrder.FAST),
    (Fraction(9, 10), GapOrder.FAST), (Fraction(1), GapOrder.SLOW), (Fraction(11, 10), GapOrder.BEYOND),
    (Fraction(2), GapOrder.BEYOND)], ids=str)
def test_a_clock_is_classified_by_its_gap_order_in_the_horizon(a, order):
    assert MemoryClocks(H * a, H).orders == (order, GapOrder.SLOW)


@pytest.mark.parametrize("clock", [Mono.of(batch=1), Mono.of(tokens=-1), Mono.of(batch=1, tokens="-1/2")], ids=str)
def test_a_clock_that_is_no_power_of_the_horizon_has_no_gap_order(clock):
    assert MemoryClocks(clock, clock).orders == (GapOrder.OFF_HORIZON, GapOrder.OFF_HORIZON)


def test_the_declared_class_is_reported_with_the_clocks_gap_orders():
    clocks = MemoryClocks(H / 2, H)
    result = schedule(transform_rule_data(Elementwise(), memory_class=MemoryClass.SLOW, memory_clocks=clocks),
                      _scale(**DECLARED))
    (stated,) = [item for item in result.assumes if item.name == "optimizer memory class"]
    assert "declares slow memory" in stated.statement
    assert f"first {GapOrder.FAST.value}, second {GapOrder.SLOW.value}" in stated.statement
    assert not isinstance(result.lr, Undetermined)      # a fast clock derives under a declared response


@pytest.mark.parametrize("clocks, moments", [(MemoryClocks(H * 2, H), "first"), (MemoryClocks(H, H * Fraction(3, 2)),
                                                                                  "second")], ids=str)
def test_a_clock_outlasting_the_run_is_refused_with_its_reason(clocks, moments):
    result = schedule(transform_rule_data(Elementwise(), memory_clocks=clocks), _scale(**DECLARED))
    assert isinstance(result.lr, Undetermined)
    assert f"{moments}-moment clock outlasts the run" in result.lr.reason
    assert "init and bias correction" in result.lr.reason
    assert (result.one_minus_beta1, result.one_minus_beta2) == (clocks.first, clocks.second)


def test_a_gap_growing_with_the_horizon_is_refused():
    with pytest.raises(ValueError, match="gap growing with the horizon"):
        schedule(transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(H * -1, H)), _scale(**DECLARED))


def test_an_examples_clock_moves_each_gap_by_the_batch_ratio():
    """Memory kept in examples, 1 - beta ~ B (p15 §4.1): B' = 8 B moves each gap by 8 (to first order in 1 - beta,
    claim sde_beta_clock: the exact form is beta^8)."""
    batch = Mono.of(batch=1)
    optimizer = Chain(Elementwise(), memory_clocks=MemoryClocks(batch, batch))
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=_scale(**DECLARED))["W_h1"]
    assert (rule.one_minus_beta1, rule.one_minus_beta2) == (batch, batch)
    groups = param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                          {"width": 1, "batch": 8, "tokens": 3}, 1.0, optimizer=optimizer, graph=graph,
                          base_eps=1e-8, base_betas=(0.99, 0.999), base_weight_decay=0.0)
    assert groups[0]["betas"] == pytest.approx((1 - 8 * 0.01, 1 - 8 * 0.001), rel=1e-12)


def test_the_executed_heavy_ball_runs_the_rendered_beta():
    """Shipped SGD (heavy ball m = beta m + g) on a constant gradient for k steps moves w by
    -lr sum_t (1 - beta^t) / (1 - beta) at the rendered 1 - beta = 0.1 r, r = B/D's ratio (slow clock)."""
    optimizer = Chain(Identity())
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=_scale())["W_h1"]
    ratios = {"width": 1, "batch": 4, "tokens": 1}
    weight = torch.nn.Parameter(torch.zeros(3, 3, dtype=torch.float64))
    groups = param_groups({"W_h1": weight}, {"W_h1": rule}, ratios, 0.01, optimizer=optimizer, graph=graph,
                          base_betas=(0.9, 0.99))
    beta = 1 - 0.1 * H.value(ratios)
    assert groups[0]["betas"][0] == pytest.approx(beta, rel=1e-15)
    lr, steps = groups[0]["lr"], 7
    run = EngineOptimizer(groups, momentum=None)
    for _ in range(steps):
        weight.grad = torch.ones_like(weight)
        run.step()
    expected = -lr * sum((1 - beta ** t) / (1 - beta) for t in range(1, steps + 1))
    assert torch.allclose(weight.detach(), torch.full_like(weight, expected), rtol=1e-12, atol=0)
