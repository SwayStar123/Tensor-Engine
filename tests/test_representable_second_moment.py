"""`representable second moment` stays stated beside the moving-beta bound the optimizer's base discharges: an eps
floor sqrt(tiny) / (1 - beta2) at the rendered beta2 and state dtype does not discharge it (executed counterexamples
through the shipped Adam step)."""
import math

import torch

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND, REPRESENTABLE_SECOND_MOMENT
from tensor_engine.calculus import Elementwise
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import TrainingScale, clock_bound_record

ADAM_STEP = Elementwise()


def _floor(dtype, beta2: float) -> float:
    return math.sqrt(torch.finfo(dtype).tiny) / (1 - beta2)


def _run(gradients, betas, eps, dtype):
    """(the executed steps, the final second moment) of Adam on one entry."""
    state, steps = {}, []
    for t, g in enumerate(gradients, start=1):
        steps.append(ADAM_STEP.execute(torch.tensor([[g]], dtype=dtype), state, t, betas, eps).item())
    return steps, state["v"].item()


def test_the_rendered_floor_leaves_the_second_moment_unrepresentable_in_float16():
    """At the rendered betas and twice the floor, (1 - b2) g^2 for g = 2^-14 still underflows float16 to zero: the
    premise is false at an eps the floor admits, so the floor cannot discharge it."""
    betas = (0.9, 0.99)
    _, v = _run([2.0 ** -14] * 5, betas, 2 * _floor(torch.float16, betas[1]), torch.float16)
    assert v == 0.0 and (1 - betas[1]) * 2.0 ** -28 > 0


def test_the_rendered_floor_does_not_make_the_real_bound_describe_bfloat16_steps():
    """The floor covers underflow only. bfloat16 rounds each update relative to v (2^-8): at rendered betas (0.999,
    0.9999), above the floor, a constant gradient's executed step is 2.6x the exact step, which `adam_clock_bound`'s
    real arithmetic does not see (stagnation, not underflow)."""
    betas = (0.999, 0.9999)
    eps = 2 * _floor(torch.bfloat16, betas[1])
    executed, _ = _run([1.0] * 20000, betas, eps, torch.bfloat16)
    exact, _ = _run([1.0] * 20000, betas, eps, torch.float64)
    assert max(executed) > 2.5 * max(exact) and abs(max(exact) - 1) < 1e-6


def test_the_float16_floor_overrides_attainment():
    """In float16 the floor is sqrt(2^-14) / (1 - b2): 0.78 at b2 = 0.99, growing like 1 / (1 - b2) as the clock
    transfers. A gradient of RMS 1e-2 then steps by ~g / eps, 1/80 of its undamped step: enforcing the floor breaks
    `attained step magnitude`'s damping clause, so float16 Adam state keeps the premise stated instead."""
    betas = (0.9, 0.99)
    floor = _floor(torch.float16, betas[1])
    assert abs(floor - 0.78125) < 1e-12
    damped, _ = _run([1e-2] * 200, betas, floor, torch.float16)
    undamped, _ = _run([1e-2] * 200, betas, 0.0, torch.float64)
    assert damped[-1] < undamped[-1] / 50


def test_the_shipped_path_decides_the_bound_at_the_base_and_states_representability():
    """`parameter_schedules` reads the optimizer's base: Adam's rules carry the `adam_clock_bound` record at it, no
    stated moving-beta bound, and `representable second moment` stated."""
    based = ADAM.with_base((0.9, 0.999), 1e-8)
    for optimizer in (ADAM, based):
        rules = parameterize(derive_for(mlp(), optimizer), optimizer, training=TrainingScale(Mono.of(tokens=-1)))
        record = clock_bound_record(optimizer.base.betas, optimizer.base.eps)
        for rule in rules.values():
            assert rule.base == optimizer.base and record in rule.decided
            assert REPRESENTABLE_SECOND_MOMENT in rule.assumes and MOVING_BETA_STEP_BOUND not in rule.assumes
