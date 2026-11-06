"""Area RouteFlips: the claims in tensor_engine/claims/route_flips.py, on the shipped `torch_ops.route` (exp scores,
normalised, float64, so it is the restricted softmax gate over the selection).

(a) names, Lean templates and prose;
(b) `route_change_split`: the exact split of a step's change, the held-part bound, the flip-part bound with its tight
    case, the boundary jump and weight bounds, and the single-swap formula;
(c) `route_flip_probability`: the flip event as a pair condition and its margin consequence;
(d) `route_flip_rms`: on a token sample, the flip RMS is exactly sqrt(flip fraction x mean conditional energy);
(e) `route_flip`: its exponent reading and scaling template, the unnormalised flip identity, and the crossing bound on
    the executed selection.
"""
from __future__ import annotations

import random
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, torch_ops
from tensor_engine.claims.route_flips import (AREA, CLAIMS, ROUTE_CHANGE_SPLIT, ROUTE_FLIP, ROUTE_FLIP_PROBABILITY,
                                              ROUTE_FLIP_RMS)

DT = torch.float64


def routed(s, F, members):
    """The executed route on exp s, normalised, with the selection forced to `members`."""
    index = torch.tensor(sorted(members), dtype=torch.long)
    return torch_ops.route(torch.exp(s), F, len(members), normalize=True, index=index)


def top(s, k):
    return sorted(s.topk(k).indices.tolist())


def gate(s, members):
    w = torch.exp(s[members])
    return w / w.sum()


def norm(x):
    return float(torch.linalg.vector_norm(x))


def diameter(F):
    return max(norm(a - b) for a in F for b in F)


def case(seed, n=7, d=4, k=3, step=0.8):
    g = torch.Generator().manual_seed(seed)
    s, u = torch.randn(n, generator=g, dtype=DT), step * torch.randn(n, generator=g, dtype=DT)
    F = torch.randn(n, d, generator=g, dtype=DT)
    F2 = F + 0.3 * torch.randn(n, d, generator=g, dtype=DT)
    return s, u, F, F2, k


# ----- (a) names, templates, prose -----------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "RouteFlips"
    assert [c.name for c in CLAIMS] == ["route_change_split", "route_flip_rms", "route_flip_probability", "route_flip"]
    assert all(not c.terms and not c.facts for c in CLAIMS if c is not ROUTE_FLIP)


def test_lean_templates_fill_and_name_the_executed_op():
    for claim in CLAIMS:
        assert "{c" not in claim._fill(claim.lean_identity)
        assert f"def {claim.name}_identity : Prop" in claim.lean()
        assert claim.lean().count("(") == claim.lean().count(")")
    assert "Ops.route (fun e => Real.exp (s e)) v k true scale none c" in ROUTE_CHANGE_SPLIT.lean()
    assert "RouteFlips.TopK k (Ops.routeSel" in ROUTE_CHANGE_SPLIT.lean()




# ----- (b) the change split -------------------------------------------------------------------------------------------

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


def test_held_part_bound():
    flips = 0
    for seed in range(40):
        s, u, F, F2, k = case(seed)
        A = top(s, k)
        flips += A != top(s + u, k)
        smooth = routed(s + u, F2, A) - routed(s, F, A)
        delta, D = max(norm(a - b) for a, b in zip(F2, F)), diameter(F)
        assert norm(smooth) <= delta + D / 4 * float(u[A].max() - u[A].min()) + 1e-12
    assert flips > 0                                                         # the bound was checked across flips


def test_flip_part_is_at_most_diameter_times_entering_gate_mass():
    flips = 0
    for seed in range(60):
        s, u, F, F2, k = case(seed, step=1.5)
        A, B = top(s, k), top(s + u, k)
        flips += A != B
        s2 = s + u
        flip = routed(s2, F2, B) - routed(s2, F2, A)
        mass = float(gate(s2, B)[[i for i, e in enumerate(B) if e not in A]].sum())
        D = diameter(F2)
        assert norm(flip) <= D * mass + 1e-12
        assert norm(flip) <= (0.0 if A == B else D) + 1e-12
    assert 0 < flips < 60


def test_flip_bound_is_tight_for_two_experts_top_one():
    s2 = torch.tensor([0.0, 1.0], dtype=DT)
    F2 = torch.tensor([[1.0, 2.0], [-2.0, 6.0]], dtype=DT)
    flip = routed(s2, F2, [1]) - routed(s2, F2, [0])
    assert norm(flip) == pytest.approx(diameter(F2) * 1.0, rel=1e-14)
    assert torch.allclose(flip, F2[1] - F2[0], rtol=1e-14)               # k = 1: the full expert difference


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


@pytest.mark.parametrize("seed", range(20))
def test_single_swap_formula(seed):
    g = torch.Generator().manual_seed(seed)
    s, F = torch.randn(9, generator=g, dtype=DT), torch.randn(9, 4, generator=g, dtype=DT)
    C, a, b = [0, 1, 2], 5, 7
    Z = torch.exp(s[C]).sum()
    Fbar = (torch.exp(s[C])[:, None] * F[C]).sum(0) / Z

    def weight(x):
        return torch.exp(s[x]) / (Z + torch.exp(s[x]))
    want = weight(b) * (F[b] - Fbar) - weight(a) * (F[a] - Fbar)
    assert torch.allclose(routed(s, F, C + [b]) - routed(s, F, C + [a]), want, rtol=1e-12, atol=1e-14)


# ----- (c) the flip event and its margin ------------------------------------------------------------------------------

def test_flip_iff_a_pair_crosses_and_the_gap_is_below_twice_the_update():
    flips = 0
    for seed in range(100):
        s, u, _, _, k = case(seed, step=1.0)
        A, B = top(s, k), top(s + u, k)
        out = [j for j in range(len(s)) if j not in A]
        crossing = any(float(s[i] - s[j]) < float(u[j] - u[i]) for i in A for j in out)
        assert (A != B) == crossing
        M = float(u.abs().max())
        if A != B:
            flips += 1
            assert min(float(s[i] - s[j]) for i in A for j in out) < 2 * M   # the cutoff gap G
        assert all(float(u[j] - u[i]) <= 2 * M for i in range(len(s)) for j in range(len(s)))
    assert 0 < flips < 100


# ----- (d) the flip RMS on a token sample -----------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_flip_rms_sample_identity(seed):
    g = torch.Generator().manual_seed(seed)
    T, n, d, k = 4000, 8, 5, 3
    s = torch.randn(T, n, generator=g, dtype=DT)
    s2 = s + 0.15 * torch.randn(T, n, generator=g, dtype=DT)
    F2 = torch.randn(T, n, d, generator=g, dtype=DT)
    old_idx, new_idx = s.topk(k, -1).indices.sort(-1).values, s2.topk(k, -1).indices.sort(-1).values
    j = (torch_ops.route(torch.exp(s2), F2, k, normalize=True, index=new_idx)
         - torch_ops.route(torch.exp(s2), F2, k, normalize=True, index=old_idx))
    size = torch.linalg.vector_norm(j, dim=-1)
    flip = (old_idx != new_idx).any(-1)
    assert 0 < int(flip.sum()) < T
    assert torch.all(size[~flip] == 0) and torch.all(size[flip] > 0)
    p_hat = float(flip.double().mean())
    energy = float((size[flip] ** 2).mean())                                 # conditional jump energy
    rms = float((size ** 2).mean().sqrt())
    assert rms == pytest.approx((p_hat * energy) ** 0.5, rel=1e-12)
    lo, hi = float(size[flip].min()), float(size[flip].max())                # token bounds
    assert lo * p_hat ** 0.5 <= rms * (1 + 1e-12) and rms <= hi * p_hat ** 0.5 * (1 + 1e-12)


# ----- (e) route_flip ------------------------------------------------------------------------------------------------

def test_route_flip_reading_and_scaling_template():
    jump, score = Mono.of(v=Fraction(1, 3)), Mono.of(width=Fraction(-1, 2))
    assert ROUTE_FLIP.exponent(jump=jump, excess=-score) == [jump - score / 2]
    assert "{c" not in ROUTE_FLIP._fill(ROUTE_FLIP.lean_scaling)
    assert all(f"{{c0_{name}}}" in ROUTE_FLIP.lean_scaling for name, _ in ROUTE_FLIP.terms[0])
    assert "Ops.routeSel (fun e => Real.exp (t e)) k none" in ROUTE_FLIP.lean()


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
