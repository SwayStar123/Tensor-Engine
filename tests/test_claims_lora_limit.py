"""The formal claim drives the shipped prescribed-update and onset computations."""
from dataclasses import replace
from fractions import Fraction

import torch

from tensor_engine.claims import FIXED_RANK_ZERO_INIT
from tensor_engine.provenance import first_steps, prescribed_sign_step_output
from .tp_models import lora_block


def test_prescribed_sign_update_including_zero_downstream_coordinates():
    u = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    g = torch.tensor([-4.0, 0.0, 5.0], dtype=torch.float64)
    eta = 0.25
    b1 = -eta * torch.sign(g[:, None] * u[None, :])
    expected = -eta * torch.sign(g) * u.abs().sum()
    assert torch.equal(b1 @ u, expected)
    assert prescribed_sign_step_output(u.tolist(), g.tolist(), eta) == expected.tolist()
    assert torch.equal(torch.zeros_like(b1).T @ g, torch.zeros_like(u))


def test_lora_orders_are_read_from_the_claim(monkeypatch):
    assert first_steps(lora_block())["update"] == {"B": 1, "A": 2}
    changed = replace(FIXED_RANK_ZERO_INIT,
                      constants=(("first_step", Fraction(2)), ("blocked_step", Fraction(5)),
                                 ("sign", Fraction(-1))))
    monkeypatch.setattr("tensor_engine.claims.FIXED_RANK_ZERO_INIT", changed)
    assert first_steps(lora_block())["update"] == {"B": 2}
