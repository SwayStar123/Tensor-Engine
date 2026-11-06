"""Area SinkhornSensitivity: the claim in tensor_engine/claims/sinkhorn_sensitivity.py.

(a) names and Lean templates;
(b) the claim's explicit parts, numerically on the executed `torch_ops.sinkhorn` (float64): the log-sensitivity and
    column-sum value bounds with the constants of `Constants.lean` (`constants`), and p19's closed form at uniform
    logits (not proved in Lean: checked here only against autograd);
(c) the sinkhorn primitive's copy-defect assumptions read the claim.
The existential C of the column-sum sensitivity has no explicit value, so that conjunct is not checked numerically.
"""
from __future__ import annotations

import math

import pytest
import torch

from tensor_engine import Graph, claims
from tensor_engine.claims.sinkhorn_sensitivity import (AREA, CLAIMS, SINKHORN_COLUMN_SENSITIVITY, constants)
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.torch_ops import sinkhorn
from tests.patching import patch_claim, without_facts

DT = torch.float64
CASES = [(1e-6, 20)] + [(0.3, k) for k in (1, 2, 5, 20)]
# float64 autograd at the shipped eps = 1e-6 loses about u n K / eps relative accuracy on these derivatives (1.3e-9 at
# n = 4, K = 20, against an exact-rational evaluation of the closed form), so p19's form is compared there at K = 1
# and at larger K for eps = 1e-3 and 0.3
P19_CASES = [(1e-6, 1)] + [(eps, k) for eps in (1e-3, 0.3) for k in (1, 2, 5, 20)]


def _jvp(fn, z, e):
    return torch.func.jvp(fn, (z,), (e,))


def _sample(n, H, seed):
    g = torch.Generator().manual_seed(seed)
    z = (torch.rand(n, n, generator=g, dtype=DT) * 2 - 1) * H
    e = torch.rand(n, n, generator=g, dtype=DT) * 2 - 1
    return z, e


# ----- (a) names and templates ---------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "SinkhornSensitivity"
    assert [c.name for c in CLAIMS] == ["sinkhorn_column_sensitivity"]
    assert list(SINKHORN_COLUMN_SENSITIVITY.facts) == ["column_sum_sensitivity"]


def test_lean_template_fills_and_names_the_executed_op():
    text = SINKHORN_COLUMN_SENSITIVITY.lean()
    assert "{" not in SINKHORN_COLUMN_SENSITIVITY._fill(SINKHORN_COLUMN_SENSITIVITY.lean_identity)
    assert "def sinkhorn_column_sensitivity_identity : Prop" in text
    assert "def sinkhorn_column_sensitivity_column_sum_sensitivity : Prop" in text
    assert "Ops.sinkhorn K ε" in text and "SinkhornSensitivity.sinkGap" in text
    assert text.count("(") == text.count(")")


# ----- (b) the explicit parts ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 4, 16])
@pytest.mark.parametrize("H", [1.0, 2.0])
@pytest.mark.parametrize("eps,K", CASES)
def test_column_sum_value_and_log_sensitivity_bounds(n, H, eps, K):
    c = constants(eps, H)
    for seed in range(3):
        z, e = _sample(n, H, seed)
        columns = sinkhorn(z, K, eps).sum(-2)
        if K >= 2:
            bound = eps * c.D / (c.floor + eps) * c.q ** (K - 2)
            assert (columns - (1 - eps)).abs().max().item() <= bound
        _, dlog = _jvp(lambda x: sinkhorn(x, K, eps).log(), z, e)
        assert dlog.abs().max().item() <= 2 + 8 / c.gap


def test_constants_follow_constants_lean():
    c = constants(0.25, 1.0)
    assert math.isclose(c.R, math.exp(2)) and math.isclose(c.tau, (c.R - 1) / (c.R + 1))
    assert math.isclose(c.D, 2 + max(-math.log(0.75), math.log(1 + 0.25 * c.R)))
    assert math.isclose(c.floor, 0.75 * math.exp(-c.D)) and math.isclose(c.q, 1 - c.gap)


def _p19_uniform_column_derivative(n, eps, K, e):
    """p19 Proposition UniformLogitCounterexample (unverified in Lean): Dc_K[E]_j = (e_j / r) b_(2K-1)
    prod_(a<K) eps / (b_(2a) + eps) at Z = 0, E_ij = e_j with sum e_j = 0."""
    r = 1 + n * eps
    b = [r]
    for _ in range(2 * K):
        b.append(b[-1] / (b[-1] + eps))
    factor = b[2 * K - 1] * math.prod(eps / (b[2 * a] + eps) for a in range(K)) / r
    return e * factor


@pytest.mark.parametrize("n", [2, 4, 16])
@pytest.mark.parametrize("eps,K", P19_CASES)
def test_p19_closed_form_of_the_uniform_logit_column_derivative_matches_autograd(n, eps, K):
    g = torch.Generator().manual_seed(n)
    e = torch.rand(n, generator=g, dtype=DT) * 2 - 1
    e = e - e.mean()
    z = torch.zeros(n, n, dtype=DT)
    _, d = _jvp(lambda x: sinkhorn(x, K, eps).sum(-2), z, e.expand(n, n).contiguous())
    torch.testing.assert_close(d, _p19_uniform_column_derivative(n, eps, K, e), rtol=1e-9, atol=0)
    assert d.abs().max().item() > 0
    assert (d.abs() <= eps * e.abs()).all()


# ----- (c) the rules read the claim ----------------------------------------------------------------------------------

def test_copy_defect_assumptions_cite_the_claim_and_follow_it(monkeypatch):
    g = Graph()
    n = g.dim("n")
    op = g.sinkhorn(g.input("z", (n, n), encoding="dense"), n, n, "B", eps=1e-6, iters=7).producer
    stated = lambda: {s.name for s in Sinkhorn().stated(op)}      # noqa: E731
    assert "fixed Sinkhorn iteration count" not in stated()
    patch_claim(monkeypatch, claims, "SINKHORN_COLUMN_SENSITIVITY", without_facts(
        SINKHORN_COLUMN_SENSITIVITY, "column_sum_sensitivity"))
    assert "fixed Sinkhorn iteration count" in stated()
