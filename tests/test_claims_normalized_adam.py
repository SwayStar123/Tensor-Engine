"""Engine link and finite-dimensional checks for the structured normalised-stream claims."""
from dataclasses import replace
from fractions import Fraction

import torch

from experiments import normalized_stream_depth as experiment
from tensor_engine.claims.normalized_adam import NORMALIZED_ADAM_RATES


def test_rate_claim_is_read_by_the_derived_rule_check(monkeypatch):
    experiment._derive("alpha_half")
    constants = tuple((name, Fraction(-2) if name == "half_step_lr" else value)
                      for name, value in NORMALIZED_ADAM_RATES.constants)
    monkeypatch.setattr(experiment, "NORMALIZED_ADAM_RATES",
                        replace(NORMALIZED_ADAM_RATES, constants=constants))
    try:
        experiment._derive("alpha_half")
    except AssertionError as error:
        assert error.args[0][0] == "step"
    else:
        raise AssertionError("changing the generated rate claim did not break the engine link")


def test_skew_orthogonal_formula_is_an_isometry():
    r = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    for s in (0.01, 0.25, 0.75):
        rho = ((1 - s) ** 2 + s ** 2) ** 0.5
        q = ((1 - s) * torch.eye(2, dtype=torch.float64) + s * r) / rho
        assert torch.allclose(q.T @ q, torch.eye(2, dtype=torch.float64), rtol=0, atol=2e-16)
