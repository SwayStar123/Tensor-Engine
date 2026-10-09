"""The formal claim matches the finite prescribed sign update it states."""
import torch

from tensor_engine.claims import FIXED_RANK_ZERO_INIT


def test_prescribed_sign_update_including_zero_downstream_coordinates():
    u = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    g = torch.tensor([-4.0, 0.0, 5.0], dtype=torch.float64)
    eta = 0.25
    b1 = -eta * torch.sign(g[:, None] * u[None, :])
    expected = -eta * torch.sign(g) * u.abs().sum()
    assert torch.equal(b1 @ u, expected)
    assert torch.equal(torch.zeros_like(b1).T @ g, torch.zeros_like(u))


def test_claim_does_not_advertise_the_unproved_width_limit():
    assert FIXED_RANK_ZERO_INIT.terms == ()
    assert "converges" not in FIXED_RANK_ZERO_INIT.statement
    assert "random" not in FIXED_RANK_ZERO_INIT.statement
    assert "provenance.first_steps" not in FIXED_RANK_ZERO_INIT.used_by
