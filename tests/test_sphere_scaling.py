"""`EngineOptimizer`'s sphere scaling (`torch_optim._onto`) on executed steps: a zero or tiny norm and half-precision
storage neither produce NaN nor leave the iterate off its radius (the old `clamp_min(1e-12)` underflows to 0 in
float16 and rescales norms below 1e-12 by the wrong factor)."""
import math

import pytest
import torch

from tensor_engine import SGD
from tensor_engine.torch_optim import EngineOptimizer, _onto
from tensor_engine import ADAM


def _step(w: torch.Tensor, grad: torch.Tensor, per: str, step: str) -> torch.Tensor:
    """One SGD step at lr 1 on a sphere of ``w``'s radius (per matrix or per row): the parameter after it."""
    p = torch.nn.Parameter(w.clone())
    engine = EngineOptimizer([{"optimizer": ADAM, "params": [p], "lr": 1.0, "betas": (0.0, 0.99), "transform": SGD.transform,
                               "sphere": True, "per": per, "step": step}])
    p.grad = grad.clone()
    engine.step()
    return p.detach()


@pytest.mark.parametrize("step", ("raw", "normalized"))
def test_a_zero_float16_norm_stays_finite_and_unchanged(step):
    """A per-row sphere with a zero row, zero gradient: in float16 1e-12 is 0, so the old clamp divided 0 by 0."""
    w = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float16)
    assert torch.equal(_step(w, torch.zeros_like(w), "row", step), w)


@pytest.mark.parametrize("per", ("matrix", "row"))
def test_a_radius_below_the_old_clamp_is_kept(per):
    """W = r u u^T at r = 1e-14 and a raw step -e W: the retraction restores W (within the norm's rounding); the
    old clamp scaled it by r / 1e-12 = 1/100."""
    n, radius, e = 64, 1e-14, 1e-6
    u = torch.ones(n, dtype=torch.float64) / math.sqrt(n)
    w = radius * torch.outer(u, u)
    after = _step(w, e * w, per, "raw")
    assert torch.linalg.matrix_norm(after - w) <= n * n * torch.finfo(w.dtype).eps * torch.linalg.matrix_norm(w)


@pytest.mark.parametrize("dtype, large, small", ((torch.float16, 7, -20), (torch.bfloat16, 127, -132),
                                               (torch.float32, 127, -148), (torch.float64, 1023, -1073)))
def test_scaling_is_exact_across_the_storage_range(dtype, large, small):
    """Power-of-two radius / norm ratios whose quotient overflows the dtype give their exact representable result."""
    vector = torch.tensor([2.0**large, 2.0**small], dtype=dtype)
    radius = torch.tensor(2.0**large, dtype=dtype)
    assert torch.equal(_onto(vector, radius, radius), vector)
    vector = torch.tensor([2.0**small, 2.0**(small - 1), 0.0], dtype=dtype)
    norm = torch.tensor(2.0**(small + 1), dtype=dtype)
    assert torch.equal(_onto(vector, radius, norm), torch.tensor([2.0**(large - 1), 2.0**(large - 2), 0.0], dtype=dtype))
