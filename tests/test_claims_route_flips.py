"""Area RouteFlips: the claims in tensor_engine/claims/route_flips.py, on the shipped `torch_ops.route` (exp scores,
normalised, float64, so it is the restricted softmax gate over the selection).

(a) Lean templates;
(b) `route_change_split`: the exact split of a step's change, the held-part bound, the flip-part bound with its tight
    case, the boundary jump and weight bounds, and the single-swap formula;
(c) `route_flip_probability`: the flip event as a pair condition and its margin consequence;
(d) `route_flip_rms`: per flip token, the executed route's vector flip part within the scale^2 Gram/span bracket, which
    is vacuous with one feature; the batch RMS within the bracket times sqrt(flip fraction);
(e) `route_flip`: its exponent reading and scaling template, its terms upper readings, the unnormalised flip identity,
    and the crossing bound on the executed selection;
(f) `route_two_scale`: the executed selection of a + delta (b + R) is the lexicographic winner of (a, b) once the
    margins clear the stated thresholds.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, torch_ops
from tensor_engine.claims import attainment
from tensor_engine.claims.route_flips import AREA, CLAIMS, ROUTE_CHANGE_SPLIT, ROUTE_FLIP, ROUTE_FLIP_RMS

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


# ----- (a) Lean templates -------------------------------------------------------------------------------------------

def test_lean_templates_fill_and_name_the_executed_op():
    for claim in CLAIMS:
        assert "{c" not in claim._fill(claim.lean_identity)
        assert f"def {claim.name}_identity : Prop" in claim.lean()
    assert "WithLp.toLp 2 (Ops.route (fun e => Real.exp (s e)) v k true scale none)" in ROUTE_CHANGE_SPLIT.lean()
    assert "RouteFlips.TopK k (Ops.routeSel" in ROUTE_CHANGE_SPLIT.lean()
    assert "WithLp.toLp 2 (Ops.route (fun e => Real.exp (s' ω e)) (v' ω) k true scale none)" in ROUTE_FLIP_RMS.lean()


def test_area_and_claim_names():
    assert AREA == "RouteFlips"
    assert [c.name for c in CLAIMS] == ["route_change_split", "convex_combination_diameter", "route_flip_rms",
                                       "route_flip_probability", "route_flip", "route_two_scale"]
    assert all(not c.terms for c in CLAIMS if c is not ROUTE_FLIP)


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


# ----- (c) the flip event and its margin ----------------------------------------------------------------------------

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


# ----- (d) the flip RMS on a token sample ---------------------------------------------------------------------------

def zero_sum_basis(m):
    """Orthonormal columns spanning the zero-sum vectors of R^m."""
    q = torch.linalg.qr(torch.cat([torch.ones(m, 1, dtype=DT), torch.eye(m, dtype=DT)[:, :m - 1]], 1)).Q
    return q[:, 1:]


@pytest.mark.parametrize("seed", range(5))
def test_flip_part_within_gram_span_bracket_and_batch_rms(seed):
    g = torch.Generator().manual_seed(seed)
    T, n, d, k, scale = 2000, 8, 8, 3, -0.75
    s = torch.randn(T, n, generator=g, dtype=DT)
    s2 = s + 0.15 * torch.randn(T, n, generator=g, dtype=DT)
    F2 = torch.randn(T, n, d, generator=g, dtype=DT)
    size, lower, upper = torch.zeros(T, dtype=DT), [], []
    for t in range(T):
        A, B = top(s[t], k), top(s2[t], k)
        executed = torch_ops.route(torch.exp(s2[t]), F2[t], k, normalize=True, scale=scale)
        size[t] = norm(executed - scale * routed(s2[t], F2[t], A))         # J: the old selection held
        if A == B:
            continue
        U = sorted(set(A) | set(B))
        Q = zero_sum_basis(len(U))
        lam, Lam = torch.linalg.eigvalsh(Q.T @ F2[t, U] @ F2[t, U].T @ Q)[[0, -1]].tolist()
        assert len(U) >= 3 and torch.linalg.eigvalsh(Q.T @ F2[t, U, :1] @ F2[t, U, :1].T @ Q)[0] < 1e-12  # one feature
        B0 = float(s2[t, U].max() - s2[t, U].min())
        c = scale ** 2 * 2 * lam * math.exp(-2 * B0) / k ** 2
        assert lam > 0                                                       # the lower bracket is not vacuous
        assert c * (1 - 1e-12) <= float(size[t]) ** 2 <= scale ** 2 * 2 * Lam * (1 + 1e-12)
        lower.append(c ** 0.5)
        upper.append((scale ** 2 * 2 * Lam) ** 0.5)
    flips = len(lower)
    assert 0 < flips < T
    frac, rms = flips / T, float((size ** 2).mean().sqrt())
    assert min(lower) * frac ** 0.5 <= rms <= max(upper) * frac ** 0.5


# ----- (e) route_flip ------------------------------------------------------------------------------------------------

def test_route_flip_reading_and_scaling_template():
    jump, score = Mono.of(v=Fraction(1, 3)), Mono.of(width=Fraction(-1, 2))
    assert ROUTE_FLIP.exponent(jump=jump, excess=-score) == [jump - score / 2]
    assert "{c" not in ROUTE_FLIP._fill(ROUTE_FLIP.lean_scaling)
    assert all(f"{{c0_{name}}}" in ROUTE_FLIP.lean_scaling for name, _ in ROUTE_FLIP.terms[0])
    assert "Ops.routeSel (fun e => Real.exp (t e)) k none" in ROUTE_FLIP.lean()


def test_flip_terms_are_upper_readings_until_the_gram_hypothesis_is_checked():
    """route_flip_rms bounds the jump below only under its Gram hypothesis, which the engine does not check (and which
    one value feature cannot meet: see the bracket test above): the flip terms are upper_only, and the solver's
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


# ----- (f) route_two_scale ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(20))
def test_two_scale_selection_is_the_lexicographic_winner(seed):
    g = torch.Generator().manual_seed(seed)
    n, k, delta, B, u = 9, 4, 0.05, 1.0, 0.05
    a = torch.randint(0, 3, (n,), generator=g).to(DT)                      # coarse ties
    b = (torch.randperm(n, generator=g).to(DT) / (n - 1) - 0.5) * 2 * B    # distinct fine field in [-B, B]
    R = u * (2 * torch.rand(n, generator=g, dtype=DT) - 1)
    order = sorted(range(n), key=lambda e: (-a[e].item(), -b[e].item()))
    S = sorted(order[:k])
    gaps = [(a[e] - a[f]).item() for e in S for f in range(n) if f not in S and a[e] > a[f]]
    fine = [(b[e] - b[f]).item() for e in S for f in range(n) if f not in S and a[e] == a[f]]
    assert min(gaps, default=math.inf) > 2 * delta * (B + u) and min(fine, default=math.inf) > 2 * u
    s = a + delta * (b + R)
    assert top(s, k) == S
    assert torch.allclose(torch_ops.route(torch.exp(s), torch.eye(n, dtype=DT), k, normalize=True),
                          routed(s, torch.eye(n, dtype=DT), S), rtol=1e-14, atol=1e-15)
