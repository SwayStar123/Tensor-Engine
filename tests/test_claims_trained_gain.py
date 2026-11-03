"""Area TrainedStack, learned norm gains (tensor_engine/claims/trained_stack.py, `prenorm_gain_*`; T1 part C continued).

Numerical validation (float64, CPU) of what the new Lean theorems state:
  * the engine's evaluation of the gain graph (`prenorm_mlp_stack(gain=True, final_gain=True)`) has the same forward scale and the
    same TOTAL change exponent at every tensor as the gain-free graph (the exponents `PreNorm.vals` / `valsHalf` the Lean theorems
    bound the absorbed model by), and its gains' own change is depth^0 (alpha = 1) / depth^-1/2 (alpha = 1/2), the final gain's 1:
    the learning-rate hypotheses of `PNGainAdam`;
  * the absorption identity A (g * u) = (A diag g) u, exact, and the gain of the absorbed layer
    ms(k W0 diag(d) v) <= k^2 ||W0||^2 (n/m) max|d|^2 ms v (`gains_absorb`);
  * the executed stack with learned gains trained by Adam: the stream change is Theta(1)
    (tests/test_claims_trained_stack.py);
  * the engine's gain-graph evaluation dominates, per tensor and channel, the gain-free one the theorems bound the
    absorbed network by, strictly only at the gain's own change (0 in the absorbed network).
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
import torch

from tensor_engine import MUON, Assumptions, Mono
from tensor_engine.solve import derive_for
from tensor_engine.model_zoo import models as M
from tests.prenorm_scaffolding import ADAM, ALPHAS
from tests.rulecheck_differential_shared import final_values

D = torch.float64


def test_claims_registered():
    from tensor_engine.claims import trained_stack
    names = {c.name for c in trained_stack.CLAIMS}
    assert {"prenorm_gain_adam_trained_alpha_one", "prenorm_gain_adam_trained_alpha_half_sym",
            "prenorm_gain_muon_trained", "prenorm_gain_trained_nonvacuous"} <= names
    for c in trained_stack.CLAIMS:
        assert c.lean_identity.strip() and c.statement.strip(), c.name
        if c.name.startswith("prenorm_gain"):
            assert "absorb" in c.lean_identity and "PNGainAdam" in c.lean_identity or c.name.endswith("nonvacuous"), c.name


@functools.lru_cache(maxsize=None)
def _derive(alpha: str, gain: bool):
    scale, iio = ALPHAS[alpha]
    d = derive_for(M.prenorm_mlp_stack(scale, gain=gain, final_gain=gain), ADAM, Assumptions(), init_independent_of=iio)
    assert d.issues == []
    return d


@pytest.mark.parametrize("alpha, ln_own", [("1", "1"), ("1/2", "L^(-1/2)")])
def test_gain_graph_has_the_same_forward_and_total_change_exponents(alpha, ln_own):
    """Every tensor of the stack has the same forward scale and total change in the gain graph as in the gain-free graph: the
    exponents `PreNorm.vals` (alpha = 1) / `valsHalf` bound the absorbed model by. The gain's OWN change (the norm's shared
    channel in the engine) is Theta(1) at alpha = 1 and depth^-1/2 at alpha = 1/2, the final norm's gain Theta(1): the
    learning-rate hypotheses of `PNGainAdam` (blocks' gains N^uS, squared)."""
    base, gained = _derive(alpha, False), _derive(alpha, True)
    for name in base.forward:
        assert str(gained.forward[name]) == str(base.forward[name]), name
        assert str(gained.delta[name]) == str(base.delta[name]), name
    assert str(gained.own["ln"]) == ln_own and str(gained.own["ln_f"]) == "1"


# (tensor, channel: 0 forward, 1 shared, 2 local, 3 prop) where the gain graph reads a change the absorbed network lacks
_GAIN_ONLY = {("ln", 1), ("W_a", 2), ("act", 2), ("ln_f", 1), ("W_out", 2)}


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
@pytest.mark.parametrize("alpha", ALPHAS)
def test_gain_graph_dominates_the_bounded_exponents(alpha, optimizer):
    """The gain theorems bound the absorbed network's tensor i, channel c by vs[i][c], the gain-free Adam evaluation
    (`PreNorm.vals` / `valsHalf`, tied to `final_values` by `sweep_builtin prenorm_stack_adam` / `_half_adam`; None:
    the theorem proves 0). The engine's gain-graph evaluation (Muon: matrices Muon, gains Adam) is at least that at
    every entry and axis, so the theorems certify its numbers as upper bounds for the absorbed network; it is larger
    exactly at `_GAIN_ONLY`, where the absorbed channel is 0 and the gain network's own channel is not bounded."""
    scale, iio = ALPHAS[alpha]
    bounded = final_values(M.prenorm_mlp_stack(scale), ADAM, Assumptions(), iio)
    gained = final_values(M.prenorm_mlp_stack(scale, gain=True, final_gain=True), optimizer, Assumptions(), iio)
    assert list(gained) == list(bounded)
    larger = set()
    for name, row in bounded.items():
        for c, (e, g) in enumerate(zip(row, gained[name], strict=True)):
            assert e is None or g is not None and all(g.get(a) >= e.get(a) for a in e.axes | g.axes), (name, c, e, g)
            if g != e:
                larger.add((name, c))
    assert larger == _GAIN_ONLY


def test_gain_absorption_identity_and_gain():
    """A (g * u) = (A diag g) u exactly (the layer that reads the normed tensor absorbs the gain), and the absorbed layer's gain:
    ms(k W0 (d * v)) <= k^2 ||W0||_op^2 (n_in/m_out) max|d|^2 ms(v) for the entry bound |d_j| <= c (`gains_absorb`)."""
    gen = torch.Generator().manual_seed(0)
    for m, n in ((64, 32), (32, 64), (128, 128)):
        W0 = torch.randn(m, n, generator=gen, dtype=D) / np.sqrt(n)
        u = torch.randn(n, generator=gen, dtype=D)
        g = 1 + 0.3 * torch.randn(n, generator=gen, dtype=D)
        assert torch.allclose(W0 @ (g * u), (W0 * g) @ u, atol=1e-12)
        d = 0.5 * torch.randn(n, generator=gen, dtype=D)
        c = float(d.abs().max())
        op2 = float(torch.linalg.matrix_norm(W0, ord=2) ** 2)
        k = 0.7
        for _ in range(20):
            v = torch.randn(n, generator=gen, dtype=D)
            lhs = float(((k * W0 @ (d * v)) ** 2).mean())
            rhs = k ** 2 * op2 * (n / m) * c ** 2 * float((v ** 2).mean())
            assert lhs <= rhs * (1 + 1e-12)
