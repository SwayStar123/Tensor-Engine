"""Area RouteFlips: the claims in tensor_engine/claims/route_flips.py, on the shipped `torch_ops.route` (exp scores,
normalised, float64, so it is the restricted softmax gate over the selection).

(a) Lean templates;
(b) `route_change_split`: the exact split of a step's change on the executed route, and the boundary jump at a tie;
(c) `route_flip`: its exponent reading and scaling template, its terms upper readings, the unnormalised flip identity,
    and the crossing bound on the executed selection.
The bounds themselves are proved in Lean (`Proofs/RouteFlips`).
"""
from __future__ import annotations

import random
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, torch_ops
from tensor_engine.claims import attainment
from tensor_engine.claims.route_flips import CLAIMS, ROUTE_CHANGE_SPLIT, ROUTE_FLIP, ROUTE_FLIP_RMS

DT = torch.float64


def routed(s, F, members):
    """The executed route on exp s, normalised, with the selection forced to `members`."""
    index = torch.tensor(sorted(members), dtype=torch.long)
    return torch_ops.route(torch.exp(s), F, len(members), normalize=True, index=index)


def top(s, k):
    return sorted(s.topk(k).indices.tolist())


def norm(x):
    return float(torch.linalg.vector_norm(x))


def case(seed, n=7, d=4, k=3, step=0.8):
    g = torch.Generator().manual_seed(seed)
    s, u = torch.randn(n, generator=g, dtype=DT), step * torch.randn(n, generator=g, dtype=DT)
    F = torch.randn(n, d, generator=g, dtype=DT)
    F2 = F + 0.3 * torch.randn(n, d, generator=g, dtype=DT)
    return s, u, F, F2, k


# ----- (a) Lean templates -------------------------------------------------------------------------------------------

def test_lean_templates_fill_and_name_the_executed_op():
    for claim in CLAIMS:
        assert "{c" not in claim._fill(claim.lean_identity)
        assert f"def {claim.name}_identity : Prop" in claim.lean()
    assert "WithLp.toLp 2 (Ops.route (fun e => Real.exp (s e)) v k true scale none)" in ROUTE_CHANGE_SPLIT.lean()
    assert "RouteFlips.TopK k (Ops.routeSel" in ROUTE_CHANGE_SPLIT.lean()
    assert "WithLp.toLp 2 (Ops.route (fun e => Real.exp (s' ω e)) (v' ω) k true scale none)" in ROUTE_FLIP_RMS.lean()


# ----- (b) the change split -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(20))
def test_change_splits_exactly_and_the_executed_route_selects_the_top_k(seed):
    s, u, F, F2, k = case(seed)
    old = torch_ops.route(torch.exp(s), F, k, normalize=True)
    new = torch_ops.route(torch.exp(s + u), F2, k, normalize=True)
    A, B = top(s, k), top(s + u, k)
    assert torch.allclose(old, routed(s, F, A), rtol=1e-14, atol=1e-15)       # the executed selection is top-k of s
    smooth, flip = routed(s + u, F2, A) - old, routed(s + u, F2, B) - routed(s + u, F2, A)
    assert torch.allclose(smooth + flip, new - old, rtol=1e-12, atol=1e-13)
    assert (A == B) == (norm(flip) == 0.0)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("k", [1, 2, 4])
def test_boundary_jump_and_weight_bounds(seed, k):
    g = torch.Generator().manual_seed(seed)
    n, d, z = 8, 3, 0.4
    common, a, b = list(range(k - 1)), k - 1, k
    s = z - torch.randn(n, generator=g, dtype=DT).abs() - 0.05
    s[common] = torch.randn(len(common), generator=g, dtype=DT).abs() + z + 0.05  # common scores above z
    s[a] = s[b] = z                                                        # the tie at the cutoff
    F = torch.randn(n, d, generator=g, dtype=DT)
    jump = routed(s, F, common + [b]) - routed(s, F, common + [a])
    ez = torch.exp(torch.tensor(z, dtype=DT))
    w = float(ez / (torch.exp(s[common]).sum() + ez))
    assert torch.allclose(jump, w * (F[b] - F[a]), rtol=1e-12, atol=1e-14)
    assert 0 < w <= 1 / k + 1e-15
    B0 = float(s[common].max() - z) if common else 0.0
    assert w >= float(torch.exp(torch.tensor(-B0, dtype=DT))) / k * (1 - 1e-14)
    executed = torch_ops.route(torch.exp(s), F, k, normalize=True)
    branch_a, branch_b = routed(s, F, common + [a]), routed(s, F, common + [b])
    assert not torch.allclose(branch_a, branch_b, rtol=1e-12, atol=1e-14)
    # torch leaves the tie's order unspecified: the executed route takes one branch
    assert any(torch.allclose(executed, branch, rtol=1e-12, atol=1e-14) for branch in (branch_a, branch_b))




# ----- (c) route_flip ------------------------------------------------------------------------------------------------

def test_route_flip_reading_and_scaling_template():
    jump, score = Mono.of(v=Fraction(1, 3)), Mono.of(width=Fraction(-1, 2))
    assert ROUTE_FLIP.exponent(jump=jump, excess=-score) == [jump - score / 2]
    assert "{c" not in ROUTE_FLIP._fill(ROUTE_FLIP.lean_scaling)
    assert all(f"{{c0_{name}}}" in ROUTE_FLIP.lean_scaling for name, _ in ROUTE_FLIP.terms[0])
    assert "Ops.routeSel (fun e => Real.exp (t e)) k none" in ROUTE_FLIP.lean()


def test_flip_terms_are_upper_readings_until_the_gram_hypothesis_is_checked():
    """route_flip_rms bounds the jump below only under its Gram hypothesis, which the engine does not check (and which
    one value feature cannot meet): the flip terms are upper_only, and the solver's
    desiderata rest on none of them (`Claim.unattained`). Their readings are upper_only whatever their role (the margin
    exponent scales it): unlisted, as an unattained claim's (`attainment.Table`)."""
    from tensor_engine.claims.positivity import ATTAINS
    assert "Gram hypothesis" in ROUTE_FLIP.unattained
    assert not any(key[2] == ROUTE_FLIP.name for key in ATTAINS)
    table = attainment.attains_table()
    for role in ("1/2*dx2+factor+x0+x1-1/2*x2", "dx2+factor+x0+x1-x2", "factor+x1"):
        key = attainment.Key("route", "delta", ROUTE_FLIP.name, 0, role)
        assert table.defaulted(key) and table[key] == ("upper_only", ROUTE_FLIP.unattained)
    assert ("route", "delta", ROUTE_CHANGE_SPLIT.name, 0, "factor+x1") not in table      # a claim with no default


def test_unnormalised_flip_is_the_swapped_members_and_a_flip_crosses_the_cutoff_ties():
    rng, g, flips = random.Random(3), torch.Generator().manual_seed(3), 0
    for _ in range(200):
        n, dim = rng.randint(2, 6), rng.randint(1, 4)
        s = torch.tensor([rng.gauss(0, 1) for _ in range(n)], dtype=DT)
        u = torch.tensor([rng.gauss(0, 0.5) for _ in range(n)], dtype=DT)
        F = torch.randn(n, dim, generator=g, dtype=DT)
        k = rng.randint(1, n - 1)
        A, B = top(s, k), top(s + u, k)
        w = torch.exp(s + u)
        held = torch_ops.route(w, F, k, normalize=False, index=torch.tensor(A))
        J = torch_ops.route(w, F, k, normalize=False) - held
        wF = w[:, None] * F
        swapped = wF[[e for e in B if e not in A]].sum(0) - wF[[e for e in A if e not in B]].sum(0)
        assert torch.allclose(J, swapped, rtol=1e-12, atol=1e-13)
        # the sup-norm distance to the cutoff ties is half the gap between the k-th and (k+1)-th scores
        ranked = s.sort(descending=True).values
        if A != B:
            flips += 1
            assert float(ranked[k - 1] - ranked[k]) / 2 <= float(u.abs().max())
    assert 0 < flips < 200
