"""Schedule boundary checks. TimeForms compiles the claim terms; TimeProgram proves the row algebra."""
import re

import pytest

from tensor_engine.calculus import Elementwise
from tensor_engine.sde import TrainingScale, schedule


def test_schedules_charge_the_forms_the_core_reads():
    from tensor_engine import claim_readers
    from tensor_engine.claims.core import claims_computed
    from tensor_engine.claims import FORMAL
    from tensor_engine.claims.schedules import PROGRAM_FORMS

    called = {c.name for c in PROGRAM_FORMS}
    core = FORMAL / "TensorEngine" / "Core"
    program = {f"sde_{name}" for module in ("TimeProgram.lean", "TimeProgramApi.lean")
               for name in re.findall(r"\bForms\.(\w+)", (core / module).read_text(encoding="utf-8"))}
    assert program == called        # a form the program drops loses its reading
    with claims_computed() as used:
        schedule(Elementwise(), TrainingScale.noise_dominated(duration_exponent=0))
    assert used == called == {n for n, sites in claim_readers.readers().items() if "core.schedule" in sites}


def test_training_rules_charge_the_compiled_schedule_claims():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.model_zoo.models import mlp
    d = derive_for(mlp(), ADAM)
    rules = parameterize(d, ADAM, training=TrainingScale.noise_dominated(duration_exponent=0))
    assert "sde_filtered_noise" in rules["W_h1"].verification["lr"].uncredited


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
