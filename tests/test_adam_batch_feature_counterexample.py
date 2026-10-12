import pytest
import torch


DTYPE = torch.float64
INPUTS = torch.tensor(
    ((1, 1), (-1, -1), (2, 2), (-2, -2), (1, -1), (-1, 1)), dtype=DTYPE
)
TARGETS = torch.tensor((1, -1, -0.5, 0.5, 1, -1), dtype=DTYPE)


def _activation(name, x):
    if name == "relu":
        return torch.relu(x)
    if name == "gelu":
        return x * torch.special.ndtr(x)
    if name == "silu":
        return torch.nn.functional.silu(x)
    raise ValueError(name)


@pytest.mark.parametrize("activation", ("relu", "gelu", "silu"))
def test_six_input_population_gradient_is_orthogonal_to_tested_input(activation):
    for row in ((0.3, -0.7), (1.1, 0.4), (-0.2, -0.9)):
        u = torch.tensor(row, dtype=DTYPE, requires_grad=True)
        target_part = -(TARGETS * _activation(activation, INPUTS @ u)).mean()
        (gradient,) = torch.autograd.grad(target_part, u)

        torch.testing.assert_close(
            gradient,
            torch.tensor((-1 / 6, 1 / 6), dtype=DTYPE),
            rtol=0,
            atol=1e-12,
        )
