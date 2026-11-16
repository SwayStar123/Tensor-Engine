"""Area KappaKernel: the claims in tensor_engine/claims/kappa_kernel.py, on the shipped `tp.kernel` code path.

`kernel_batch_contractions` and `softmax_hessian_lipschitz` are about b = w sum fdot^T H fdot with H = diag p - p p^T at
each held-out row and w = 1 / (B T): `tp.kernel._curvature` computes exactly that form, inside the claim's Hessian bounds.
"""
from __future__ import annotations

import numpy as np
import pytest

from tensor_engine.tp.kernel import _curvature, _Probe
from tensor_engine.tp.law import Num


@pytest.mark.parametrize("seed", range(3))
def test_curvature_is_the_claims_held_out_mean_of_the_hessian_form(seed):
    rng = np.random.default_rng(seed)
    step, held, positions, classes = 3, 2, 4, 5
    logits = rng.normal(size=(step + held, positions, classes)) * 2
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    fdot = rng.normal(size=(held, positions, classes))
    probe = _Probe(recursion=None, key=None, axes=None, p=p, residual=None, step=step)
    b = float(_curvature(probe, Num.of(fdot)).v)
    forms = [f @ (np.diag(q) - np.outer(q, q)) @ f
             for f, q in zip(fdot.reshape(-1, classes), p[step:].reshape(-1, classes))]
    assert b == pytest.approx(np.mean(forms), rel=1e-12)
    assert 0 <= min(forms) and max(f - 0.5 * v @ v for f, v in zip(forms, fdot.reshape(-1, classes))) <= 0
