"""Area SinkhornSensitivity: the claim in tensor_engine/claims/sinkhorn_sensitivity.py.

(a) names and Lean templates;
(b) the claim's explicit parts, numerically on the executed `torch_ops.sinkhorn` (float64): the log-sensitivity,
    column-sum value and column-sum sensitivity bounds (with the explicit constants `sinkC1` and `sinkC1Bar`), the
    uniform-in-eps inequalities of `Uniform.lean` on the constants, and p19's closed form at uniform logits (p19's
    own unproved formula, checked only against autograd; not part of the claim);
(c) the sinkhorn primitive's copy-defect assumptions read the claim.
"""
from __future__ import annotations

import inspect
import math
from typing import NamedTuple

import pytest
import torch

from tensor_engine import Graph, claims
from tensor_engine.claims.sinkhorn_sensitivity import AREA, CLAIMS, SINKHORN_COLUMN_SENSITIVITY
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.torch_ops import sinkhorn
from tests.patching import patch_claim, without_facts

DT = torch.float64
# small H, where the value and log-sensitivity bounds are within a factor 10-30 of the measured values (K >= 20 puts
# the value bound below float64 rounding)
CASES = [(eps, k) for eps in (1e-6, 0.1, 0.3) for k in (1, 2, 5)]
SHIPPED = tuple(inspect.signature(Sinkhorn.sinkhorn).parameters[k].default for k in ("eps", "iters"))
HS = [0.25, 0.5]
# float64 autograd at eps = 1e-6 loses about u n K / eps accuracy: p19's form is compared there at K = 1 only
P19_CASES = [(1e-6, 1)] + [(eps, k) for eps in (1e-3, 0.3) for k in (1, 2, 5, 20)]


# ----- hand mirrors of `Constants.lean` (checked only through the bounds below) --------------------------------------

class Constants(NamedTuple):
    """`Constants.lean`'s R, tau, D, floor, gap, q for logit bound H and eps."""
    R: float
    tau: float
    D: float
    floor: float
    gap: float
    q: float


def constants(eps: float, H: float) -> Constants:
    R = math.exp(2 * H)
    tau = (R - 1) / (R + 1)
    D = math.log(R) + max(-math.log(1 - eps), math.log(1 + eps * R))
    floor = (1 - eps) * math.exp(-D)
    gap = (floor / (floor + eps)) ** 2 * (1 - tau)
    return Constants(R, tau, D, floor, gap, 1 - gap)


def _second_derivative_constants(gap: float) -> tuple[float, float, float]:
    """sinkSecondSpan, sinkSecondForce, sinkV for a gap (`Constants.lean`; the bars use the gap lower bound)."""
    span = 4 + 8 / gap
    force = 2 + span ** 2 / 4
    return span, force, 4 * force / gap


def column_prefactor(eps: float, H: float) -> float:
    """`sinkC1 eps H` of `Constants.lean`: |d/ds column sum| <= eps C1 (1 - gap(eps, H + 1) / 2)^(K - 1)."""
    c, wide = constants(eps, H), constants(eps, H + 1)
    _, force, V = _second_derivative_constants(wide.gap)
    M = V + 2 * force
    return max(2 * c.R, (2 * wide.D + M / 2) / ((c.floor + eps) * (1 - wide.gap / 2)))


def uniform_rate(H: float) -> float:
    """rho = 1 - 1 / (sinkR (H + 1) + 1)^5 of `UniformMain.lean` and the claim."""
    return 1 - 1 / (math.exp(2 * (H + 1)) + 1) ** 5


def uniform_prefactor(H: float) -> float:
    """`sinkC1Bar H` of `Constants.lean`, the eps <= 1/2 constant independent of n and K."""
    R, wide = math.exp(2 * H), math.exp(2 * (H + 1))
    _, force, V = _second_derivative_constants(2 / (wide + 1) ** 5)
    return max(2 * R, (2 * math.log(wide * (wide + 2)) + (V + 2 * force) / 2) * (4 * R * (R + 2)))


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
@pytest.mark.parametrize("H", HS)
@pytest.mark.parametrize("eps,K", [(eps, k) for eps, k in CASES if k >= 2])
def test_column_sum_value_bound(n, H, eps, K):
    c = constants(eps, H)
    for seed in range(3):
        z, _ = _sample(n, H, seed)
        columns = sinkhorn(z, K, eps).sum(-2)
        assert (columns - (1 - eps)).abs().max().item() <= eps * c.D / (c.floor + eps) * c.q ** (K - 2)


@pytest.mark.parametrize("n", [2, 4, 16])
@pytest.mark.parametrize("H", HS)
@pytest.mark.parametrize("eps,K", CASES + [SHIPPED])
def test_log_sensitivity_bound(n, H, eps, K):
    """S3 is K-uniform and measurable at the shipped (eps, K) too."""
    c = constants(eps, H)
    for seed in range(3):
        z, e = _sample(n, H, seed)
        _, dlog = _jvp(lambda x: sinkhorn(x, K, eps).log(), z, e)
        assert dlog.abs().max().item() <= 2 + 8 / c.gap


@pytest.mark.parametrize("n", [2, 4, 16])
@pytest.mark.parametrize("H", HS)
@pytest.mark.parametrize("eps,K", CASES)
def test_column_sum_sensitivity_bounds_with_explicit_constants(n, H, eps, K):
    """A consistency check: the explicit S5b constants are inherently loose (measured / bound at most 2e-7 over these
    cases: sinkC1 carries the squared inverse gap), so only a gross error fails it."""
    wide = constants(eps, H + 1)
    bound = eps * column_prefactor(eps, H) * (1 - wide.gap / 2) ** (K - 1)
    uniform = eps * uniform_prefactor(H) * uniform_rate(H) ** (K - 1)
    for seed in range(3):
        z, e = _sample(n, H, seed)
        _, d = _jvp(lambda x: sinkhorn(x, K, eps).sum(-2), z, e)
        size = d.abs().max().item()
        assert size <= bound
        assert size <= uniform


def test_value_and_log_sensitivity_bounds_are_tight_within_two_orders():
    """Teeth: at small H the measured column-sum defect and log-derivative reach 1/100 of their bounds, the latter
    also at the shipped (eps, K)."""
    z, e = _sample(16, 0.25, 0)
    c = constants(0.3, 0.25)
    defect = (sinkhorn(z, 2, 0.3).sum(-2) - 0.7).abs().max().item()
    assert defect >= 0.01 * 0.3 * c.D / (c.floor + 0.3)
    for eps, K in ((1e-6, 1), SHIPPED):
        c = constants(eps, 0.25)
        _, dlog = _jvp(lambda x: sinkhorn(x, K, eps).log(), z, e)
        assert dlog.abs().max().item() >= 0.01 * (2 + 8 / c.gap)


@pytest.mark.parametrize("H", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("eps", [1e-6, 1e-3, 0.1, 0.25, 0.5])
def test_uniform_inequalities_of_the_constants(eps, H):
    c = constants(eps, H)
    assert c.gap >= 2 / (c.R + 1) ** 5
    assert c.floor >= 1 / (2 * c.R * (c.R + 2))
    assert column_prefactor(eps, H) <= uniform_prefactor(H)
    assert 1 - constants(eps, H + 1).gap / 2 <= uniform_rate(H)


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
    """Checks p19's unproved closed form against autograd; it is not a conjunct of the claim."""
    g = torch.Generator().manual_seed(n)
    e = torch.rand(n, generator=g, dtype=DT) * 2 - 1
    e = e - e.mean()
    z = torch.zeros(n, n, dtype=DT)
    _, d = _jvp(lambda x: sinkhorn(x, K, eps).sum(-2), z, e.expand(n, n).contiguous())
    torch.testing.assert_close(d, _p19_uniform_column_derivative(n, eps, K, e), rtol=1e-9, atol=0)
    assert d.abs().max().item() > 0


# ----- (c) the rules read the claim ----------------------------------------------------------------------------------

def test_copy_defect_assumptions_follow_the_claim(monkeypatch):
    g = Graph()
    n = g.dim("n")
    op = g.sinkhorn(g.input("z", (n, n), encoding="dense"), n, n, "B", eps=1e-6, iters=7).producer
    assert not {s.name for s in Sinkhorn().stated(op) if "iteration" in s.name}
    patch_claim(monkeypatch, claims, "SINKHORN_COLUMN_SENSITIVITY", without_facts(
        SINKHORN_COLUMN_SENSITIVITY, "column_sum_sensitivity"))
    with pytest.raises(DerivationError, match="column-sum sensitivity"):
        Sinkhorn().stated(op)
