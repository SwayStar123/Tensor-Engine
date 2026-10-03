"""ScaledProdigy reduces to the reference Prodigy when every group scale is 1."""
import sys
from pathlib import Path

import pytest
import torch

from experiments.prodigy import ScaledProdigy

REF = Path(__file__).resolve().parent.parent / "references" / "prodigy"


def reference_prodigy():
    """The reference `Prodigy`: the installed `prodigyopt` package (the dev extra), else the clone in references/."""
    try:
        from prodigyopt import Prodigy
        return Prodigy
    except ImportError:
        pass
    if not REF.exists():
        pytest.fail("reference Prodigy not found: `pip install prodigyopt` (in the dev extra) or clone it into "
                    "references/prodigy; deselect this test with -m 'not reference'")
    sys.path.insert(0, str(REF))
    try:
        from prodigyopt import Prodigy
    finally:
        sys.path.remove(str(REF))
    return Prodigy


def _model(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.Tanh(), torch.nn.Linear(32, 4))


def _train(model, opt, steps=30):
    torch.manual_seed(1)
    x, y = torch.randn(64, 8), torch.randn(64, 4)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.mse_loss(model(x), y).backward()
        opt.step()
    return [p.detach().clone() for p in model.parameters()]


@pytest.mark.reference
def test_matches_reference_prodigy_with_unit_scales():
    Prodigy = reference_prodigy()
    a, b = _model(0), _model(0)
    ref = _train(a, Prodigy(a.parameters()))
    ours = _train(b, ScaledProdigy(b.parameters()))
    for p, q in zip(ref, ours):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-7)


def test_group_scale_multiplies_steps():
    """In engine coordinates a group with scale rho takes rho-times-larger steps (same d)."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(10))
    v = torch.nn.Parameter(w.detach().clone())
    opt = ScaledProdigy([{"params": [w], "scale": 1.0}, {"params": [v], "scale": 4.0}], eps=0.0)
    w0, v0 = w.detach().clone(), v.detach().clone()
    for _ in range(3):
        opt.zero_grad()
        (w.pow(2).sum() + v.pow(2).sum()).backward()
        opt.step()
    assert torch.allclose((v - v0).abs().sum(), 4 * (w - w0).abs().sum(), rtol=0.2)
