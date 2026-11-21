"""Beta clocks: a declared clock's gap order in the horizon K = D/B (pro answer p15 §4.1, unverified) classifies it;
the memory class stays the declared choice. A clock outlasting the run is refused only on an uncorrected running
second moment."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.calculus import (Chain, Elementwise, GapOrder, Grafted, Identity, MemoryClass, MemoryClocks,
                                    Orthogonal, gap_order, transform_rule_data)
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.route import moe_block
from tensor_engine.sde import TrainingScale, Undetermined, parameter_exposures, schedule
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import PostSecondMoment

H = Mono.of(batch=1, tokens=-1)
RANGES = (("batch", 16, 64), ("tokens", 4096, 16384))
DECLARED = dict(stationary_mean_response=Mono(), integrated_covariance=-H)


def _scale(**kwargs):
    """On the iso-horizon family: A ~ sigma B^-1/2 (B/D)^1/2."""
    return TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=RANGES, mean_noise_ratio=1, **kwargs)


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


def test_the_declared_class_is_reported_with_the_clocks_symbolic_betas():
    clocks = MemoryClocks(H / 2, H)
    result = schedule(transform_rule_data(Elementwise(), memory_class=MemoryClass.SLOW, memory_clocks=clocks),
                      _scale(**DECLARED))
    (stated,) = [item for item in result.assumes if item.name == "optimizer memory class"]
    assert "declares slow memory" in stated.statement
    assert f"first {GapOrder.FAST.value}, second {GapOrder.SLOW.value}" in stated.statement
    assert not isinstance(result.lr, Undetermined)      # a fast clock derives under a declared response


@pytest.mark.parametrize("clocks", [MemoryClocks(H * 2, H), MemoryClocks(H, H * Fraction(3, 2))], ids=str)
def test_a_clock_outlasting_the_run_derives_as_the_slow_clock_when_bias_corrected(clocks):
    """p15 Lemma 3 (unverified): a > 1 has a = 1's grade; bias correction reads the state."""
    data = transform_rule_data(Elementwise(), memory_clocks=clocks)
    assert data.second_moment_bias_corrected and not data.uncorrected_damped_moment
    result = schedule(data, _scale(**DECLARED))
    slow = schedule(transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(H, H)), _scale(**DECLARED))
    assert (result.lr, result.update) == (slow.lr, slow.update)
    assert GapOrder.BEYOND.value in next(item for item in result.assumes if item.name == "optimizer memory class").statement


def test_a_graft_reads_bias_correction_from_both_parts():
    """Sizing is the norm's, retained state both parts': a graft whose only moment is the corrected direction's derives
    like it; an uncorrected direction moment under a corrected norm is refused like the direction alone."""
    clocks = MemoryClocks(H * 2, H * 2)
    corrected = schedule(transform_rule_data(Grafted(Identity(), Elementwise()), memory_clocks=clocks),
                         _scale(**DECLARED))
    assert not isinstance(corrected.lr, Undetermined)
    direction = PostSecondMoment(inner=Orthogonal(memory_class="slow"), beta=None)
    for transform in (direction, Grafted(Elementwise(), direction)):
        result = schedule(transform_rule_data(transform, memory_clocks=clocks), _scale(**DECLARED))
        assert isinstance(result.lr, Undetermined)
        assert "uncorrected running second moment under a clock outlasting the run" in result.lr.reason


@pytest.mark.parametrize("clocks", [MemoryClocks(H * 2, H), MemoryClocks(H, H * 2)], ids=str)
def test_an_uncorrected_second_moment_under_a_clock_outlasting_the_run_is_refused(clocks):
    """AdaMuon's V runs on beta1, uncorrected: either clock beyond the horizon leaves it set by its zero init."""
    transform = PostSecondMoment(inner=Orthogonal(memory_class="slow"), beta=None)
    assert transform.second_moment_sized and transform.uncorrected_damped_moment
    result = schedule(transform_rule_data(transform, memory_clocks=clocks), _scale(**DECLARED))
    assert isinstance(result.lr, Undetermined)
    assert "uncorrected running second moment under a clock outlasting the run" in result.lr.reason
    assert (result.one_minus_beta1, result.one_minus_beta2) == (clocks.first, clocks.second)
    derived = schedule(transform_rule_data(transform, memory_clocks=MemoryClocks(H, H)), _scale(**DECLARED))
    assert not isinstance(derived.lr, Undetermined)


@pytest.mark.parametrize("clock", [H * -1, Mono.of(batch=-2, tokens=2)], ids=str)
def test_a_gap_growing_along_the_run_is_refused(clock):
    with pytest.raises(ValueError, match="a gap must not grow along the run's path"):
        gap_order(clock)
    with pytest.raises(ValueError, match="a gap must not grow along the run's path"):
        schedule(transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(clock, H)), _scale(**DECLARED))


def test_the_beta_clock_convention_is_stated_only_where_a_clock_moves():
    def kept(transform):
        return "beta clock kept" in {item.name for item in schedule(transform, _scale(**DECLARED)).assumes}
    assert kept(Elementwise())
    assert not kept(Elementwise(memory_class="fixed"))


def test_an_examples_clock_moves_each_gap_by_the_batch_ratio():
    """Memory kept in examples, 1 - beta ~ B (p15 §4.1): B' = 8 B moves each gap by 8 (the linear convention, not
    beta^8)."""
    batch = Mono.of(batch=1)
    optimizer = Chain(Elementwise(), memory_clocks=MemoryClocks(batch, batch))
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=_scale(**DECLARED))["W_h1"]
    assert (rule.one_minus_beta1, rule.one_minus_beta2) == (batch, batch)
    groups = param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                          {"width": 1, "batch": 8, "tokens": 3}, 1.0, optimizer=optimizer, graph=graph,
                          base_eps=1e-8, base_betas=(0.99, 0.999), base_weight_decay=0.0)
    assert groups[0]["betas"] == pytest.approx((1 - 8 * 0.01, 1 - 8 * 0.001), rel=1e-12)


@pytest.mark.parametrize("clocks", [MemoryClocks(Mono.of(batch=1), Mono.of(tokens=-1)), None],
                         ids=["declared", "default"])
def test_beta_clocks_read_each_parameters_data_exposure(clocks):
    graph = moe_block(shared_act=None)
    optimizer = Chain(Elementwise(), memory_clocks=clocks)
    training = _scale(**DECLARED)
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer, training=training)
    uses = d.trained_uses
    exposures = parameter_exposures(d.graph, uses)
    (route,) = [op for op in graph.ops if op.kind == "route"]
    top, members = route.attrs["top_dim"].size, route.inputs[0].dims[0].size
    assert isinstance(top, Mono) and isinstance(members, Mono)
    routed = {op.param.name for op in d.graph.ops if op.param is not None
              and op.output.name in uses and "support_over" in op.attrs}
    assert rules.keys() == exposures.keys() == graph.params.keys()
    assert routed and rules.keys() - routed

    for name, rule in rules.items():
        p = d.params[name]
        data = optimizer.rule_data_for(p.param, p.geometry)
        exposure = exposures[name]
        assert rule.exposure.scale == exposure.scale == (top - members if name in routed else Mono()), name
        expected = schedule(data, training, exposure=exposure)
        unit = schedule(data, training)
        betas = rule.one_minus_beta1, rule.one_minus_beta2
        unit_betas = unit.one_minus_beta1, unit.one_minus_beta2
        assert betas == (expected.one_minus_beta1, expected.one_minus_beta2), name
        assert unit_betas == ((clocks.first, clocks.second) if clocks else (-unit.steps, -unit.steps)), name
        for beta, clock in zip(betas, unit_betas):
            shift = exposure.scale * (clock.get("batch") + clock.get("tokens"))
            assert beta == clock + shift, name
            assert (beta != clock) == (clocks is not None and name in routed), name


def test_the_executed_heavy_ball_runs_the_rendered_beta():
    """Shipped SGD (heavy ball m = beta m + g) on a constant gradient for k steps moves w by
    -lr sum_t (1 - beta^t) / (1 - beta) at the rendered 1 - beta = 0.1 r, r = B/D's ratio (slow clock)."""
    optimizer = Chain(Identity())
    graph = mlp(biases=False)
    training = _scale(duration_exponent=Fraction(-1, 2))       # any gamma_D: param_groups renders a determined lr
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=training)["W_h1"]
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
