"""`representable second moment` stays stated beside the moving-beta bound the base betas and eps discharge on the
shipped path (`parameterize(base=)`, `sde.parameter_schedules`): an eps floor sqrt(tiny) / (1 - beta2) at the rendered
beta2 and state dtype does not discharge it (executed through the shipped Adam step)."""
import math
from collections import defaultdict
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND, REPRESENTABLE_SECOND_MOMENT
from tensor_engine.calculus import Elementwise
from tensor_engine.model_zoo.models import mlp
from tensor_engine import sde
from tensor_engine.sde import TrainingScale, clock_bound_record, equal_betas_record
from tensor_engine.torch_bridge import param_groups

ADAM_STEP = Elementwise()


def _floor(dtype, beta2: float) -> float:
    return math.sqrt(torch.finfo(dtype).tiny) / (1 - beta2)


def _run(gradients, betas, eps, dtype):
    """(the executed steps, the final second moment) of Adam on one entry."""
    state, steps = {}, []
    for t, g in enumerate(gradients, start=1):
        steps.append(ADAM_STEP.execute(torch.tensor([[g]], dtype=dtype), state, t, betas, eps).item())
    return steps, state["v"].item()


def _sup(t: int, betas) -> float:
    """The largest |m_hat| / sqrt(v_hat) at step t over every real gradient history, at constant betas (Cauchy-Schwarz,
    attained by g_s proportional to (b1 / b2)^(t - s); `adam_direction_bound` (b)'s exact S_t)."""
    b1, b2 = betas
    r = b1 * b1 / b2
    return math.sqrt((1 - b2 ** t) / (1 - b2) * (1 - b1) ** 2 / (1 - b1 ** t) ** 2 * (1 - r ** t) / (1 - r))


def test_the_rendered_floor_substitutes_for_the_premise_without_making_it_true():
    """At the rendered betas and twice the rendered floor, (1 - b2) g^2 for g = 2^-14 still underflows float16's v to
    zero: no eps makes the second moment representable. The floor only bounds that step (by m / eps) instead."""
    betas = (0.9, 0.99)
    eps = 2 * _floor(torch.float16, betas[1])
    steps, v = _run([2.0 ** -14] * 5, betas, eps, torch.float16)
    assert v == 0.0 and 0 < steps[-1] <= 2.0 ** -14 / eps


def test_above_the_rendered_floor_a_bfloat16_step_leaves_the_proved_set():
    """The floor covers underflow, not relative rounding. bfloat16 at constant betas (0.999, 0.9999) and twice the
    rendered floor: a constant gradient's executed step at t = 384 is above 1.7 times the largest step any real history
    reaches there (S_t = 1.005), so the real-arithmetic bound does not describe the executed recursion. It stays below
    the clock-uniform kappa^-1/2 = 3.16."""
    betas, t = (0.999, 0.9999), 384
    eps = 2 * _floor(torch.bfloat16, betas[1])
    executed, _ = _run([1.0] * t, betas, eps, torch.bfloat16)
    assert executed[-1] > 1.7 * _sup(t, betas) and abs(_sup(t, betas) - 1.005) < 1e-3
    assert executed[-1] < math.sqrt((1 - betas[0]) / (1 - betas[1]))


def test_the_float16_floor_overrides_attainment():
    """For float16 Adam state the floor is no fix even where it holds: sqrt(2^-14) / (1 - b2) is 0.78 at b2 = 0.99 and
    grows like 1 / (1 - b2) as the clock transfers, so a gradient of RMS 1e-2 steps by ~g / eps, under 1/50 of its
    undamped step: enforcing the floor would break `attained step magnitude`'s damping clause."""
    betas = (0.9, 0.99)
    floor = _floor(torch.float16, betas[1])
    assert abs(floor - 0.78125) < 1e-12
    damped, _ = _run([1e-2] * 200, betas, floor, torch.float16)
    undamped, _ = _run([1e-2] * 200, betas, 0.0, torch.float64)
    assert damped[-1] < undamped[-1] / 50


def test_the_shipped_path_decides_the_bound_at_the_base_and_states_representability():
    """`parameterize(base=)` reaches `parameter_schedules`: Adam's rules carry the `adam_clock_bound` record at the base,
    no stated moving-beta bound, and `representable second moment` stated; `param_groups` renders them at that base and
    refuses another. Without a base the bound stays stated."""
    graph, base = mlp(), sde.BaseHyperparameters((0.9, 0.999), 1e-8)
    d = derive_for(graph, ADAM)
    training = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    unbased = parameterize(d, ADAM, training=training)
    assert all(MOVING_BETA_STEP_BOUND in rule.assumes for rule in unbased.values() if rule.lr is not None)
    rules = parameterize(d, ADAM, training=training, base=base)
    record = clock_bound_record(base.betas, base.eps)
    stepped = {name: rule for name, rule in rules.items() if rule.lr is not None}
    assert stepped
    for rule in stepped.values():
        assert record in rule.decided
        assert REPRESENTABLE_SECOND_MOMENT in rule.assumes and MOVING_BETA_STEP_BOUND not in rule.assumes
    ratios = defaultdict(lambda: 1.0)       # every size at its base
    params = {name: torch.zeros(1, requires_grad=True) for name in stepped}
    for group in param_groups(params, stepped, ratios, 1e-3, base.eps, optimizer=ADAM, graph=graph,
                              base_betas=base.betas):
        rule = stepped[group["name"]]
        assert group["eps"] == pytest.approx(base.eps * rule.eps.value(ratios), rel=1e-12)
        assert group["betas"] == base.betas
    with pytest.raises(ValueError, match="decided at other betas or eps"):
        param_groups(params, stepped, ratios, 1e-3, base.eps, optimizer=ADAM, graph=graph, base_betas=(0.9, 0.99))


def test_a_rule_decided_at_equal_base_betas_renders_only_at_that_base():
    """Equal base betas at eps > 0 decide the bound (`adam_direction_bound` (c), an `equal_betas_record`), not drop it
    silently: `param_groups` refuses other base betas and eps 0, at which the step is 0/0 at a zero state."""
    graph, base = mlp(), sde.BaseHyperparameters((0.9, 0.9), 1e-8)
    d = derive_for(graph, ADAM)
    training = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    stepped = {name: rule for name, rule in parameterize(d, ADAM, training=training, base=base).items()
               if rule.lr is not None}
    assert stepped
    for rule in stepped.values():
        assert equal_betas_record(base.betas, base.eps) in rule.decided and MOVING_BETA_STEP_BOUND not in rule.assumes
    ratios = defaultdict(lambda: 1.0)
    params = {name: torch.zeros(1, requires_grad=True) for name in stepped}
    groups = param_groups(params, stepped, ratios, 1e-3, base.eps, optimizer=ADAM, graph=graph, base_betas=base.betas)
    assert {group["betas"] for group in groups} == {base.betas}
    for betas, eps in (((0.9, 0.999), base.eps), (base.betas, 0.0)):
        with pytest.raises(ValueError, match="decided at other betas or eps"):
            param_groups(params, stepped, ratios, 1e-3, eps, optimizer=ADAM, graph=graph, base_betas=betas)
