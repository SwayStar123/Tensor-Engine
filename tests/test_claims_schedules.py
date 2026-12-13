"""Schedule boundary checks. TimeForms compiles the claim terms; TimeProgram proves the row algebra."""
import pytest

from tensor_engine import Mono
from tensor_engine.calculus import Elementwise, Identity
from tensor_engine.sde import TrainingScale, schedule


def test_schedules_charge_the_forms_the_core_reads():
    import re
    from tensor_engine import claim_readers, claims
    from tensor_engine.claims.core import claims_computed

    program = claims.FORMAL / "TensorEngine" / "Core" / "TimeProgram.lean"
    called = {"sde_" + name for name in re.findall(r"Forms\.(\w+)", program.read_text(encoding="utf-8"))}
    with claims_computed() as used:
        schedule(Elementwise(), TrainingScale.noise_dominated(duration_exponent=0))
    assert used == called == {n for n, sites in claim_readers.readers().items() if "core.schedule" in sites}


def test_training_rules_charge_the_compiled_schedule_claims():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.model_zoo.models import mlp
    d = derive_for(mlp(), ADAM)
    rules = parameterize(d, ADAM, training=TrainingScale.noise_dominated(duration_exponent=0))
    assert "sde_filtered_noise" in rules["W_h1"].verification["lr"].uncredited


def test_moving_beta_step_bound_is_stated_when_beta2_moves_and_differs_from_beta1():
    from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
    from tensor_engine.calculus import MemoryClocks, transform_rule_data
    from tensor_engine.claims import ADAM_CLOCK_BOUND
    from tensor_engine.filter_transforms import AdEMAMix, Corrected
    scale = TrainingScale(Mono.of(tokens=-1))

    def stated(transform, **kwargs):
        return MOVING_BETA_STEP_BOUND in schedule(transform, scale, **kwargs).assumes

    def proved(transform, **kwargs):        # decided at this use (`ScheduleExponents.decided`), not stated
        found = schedule(transform, scale, **kwargs)
        return (MOVING_BETA_STEP_BOUND not in found.assumes
                and [(o.name, o.reason.split(":")[0]) for o in found.decided if o.name == MOVING_BETA_STEP_BOUND.name]
                == [(MOVING_BETA_STEP_BOUND.name, ADAM_CLOCK_BOUND.name)])

    def clocked(first, second):
        return transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(Mono.of(tokens=first),
                                                                             Mono.of(tokens=second)))

    assert stated(Elementwise())                                     # slow: both clocks scale, betas not declared equal
    assert proved(Elementwise(), betas=(0.9, 0.95), eps=1e-8)        # one clock, b2 slower: adam_clock_bound (e)
    assert stated(Elementwise(), betas=(0.9, 0.85))                  # kappa = 3/2 and no eps: outside both bounds
    assert stated(Elementwise(), betas=(0.9, 1.0))                   # b2 = 1: outside (e)
    assert stated(Elementwise(), betas=(-0.5, 0.9))                  # b1 < 0: h > 1, outside (e)
    assert stated(AdEMAMix(), betas=(0.9, 0.95))                     # not Adam's step: the slow term
    assert stated(Corrected(Elementwise()), betas=(0.9, 0.95))       # Adam on the corrected gradient
    assert stated(Elementwise(moment="rows"), betas=(0.9, 0.95))     # not Adam's per-entry step
    assert stated(clocked(-2, -1), betas=(0.9, 0.95))                # different clocks: kappa -> 0
    assert not stated(Elementwise(), betas=(0.9, 0.9), eps=1e-8)     # proved: adam_direction_bound (c)
    assert stated(Elementwise(), betas=(0.9, 0.9))                   # no eps given: 0/0 at a zero state
    assert stated(Elementwise(memory_class="hybrid"), betas=(0.9, 0.9))   # b1 fixed, b2 moving: a spike after zeros
    assert not stated(Elementwise(memory_class="fixed"), betas=(0.9, 0.95))   # b2 fixed: no moving second moment
    assert stated(clocked(-2, -1), betas=(0.9, 0.9))                 # equal base betas, different clocks
    assert not stated(clocked(-2, -2), betas=(0.9, 0.9), eps=1e-8)   # equal clocks and base betas
    assert not stated(Elementwise(damped=False))                     # no second moment
    assert not stated(Identity())                                    # no normalising second moment


def test_weight_decay_equilibrium_premise_fails_at_a_readouts_first_step():
    """The equilibrium law's premise <W_t, u_t> = 0 (`weight_decay_equilibrium`, `assumptions.DECAY_EQUILIBRIUM`)
    fails at the first SGD step of a linear readout through the shipped ops: input 1, logits (1, 0), cross-entropy at
    target 0 give the gradient g = (-q, q), q = 1 / (1 + e), and the update u = -lr g has <W, u> = lr q != 0, so the
    claim, declared exact, is conditional on it in the map."""
    import math

    import torch

    from tensor_engine import claim_readers, torch_ops
    from tensor_engine.claims import WEIGHT_DECAY_EQUILIBRIUM
    from tensor_engine.torch_model import loss_fn
    from tools import formalization_map as fm
    w = torch.tensor([[1.0], [0.0]], dtype=torch.float64, requires_grad=True)
    loss_fn([torch_ops.linear(torch.ones(1, dtype=torch.float64), w, 1, 1)], torch.tensor(0)).backward()
    g, q, lr = w.grad, 1 / (1 + math.e), 0.1
    assert torch.allclose(g, torch.tensor([[-q], [q]], dtype=torch.float64))
    assert float((w * (-lr * g)).sum()) == pytest.approx(lr * q)
    read = claim_readers.readers()[WEIGHT_DECAY_EQUILIBRIUM.name]
    assert "decay equilibrium" in fm.conditions(WEIGHT_DECAY_EQUILIBRIUM)
    assert fm.claim_category(WEIGHT_DECAY_EQUILIBRIUM, "Schedules", read, total=frozenset()) == fm.CONDITIONAL
    assert fm.claim_bridge(WEIGHT_DECAY_EQUILIBRIUM, "Schedules", read, set(), total=frozenset()) == (
        fm.CONDITIONAL, False)
