"""Calculus claims (`tensor_engine/claims/calculus.py`): the transforms' entry and eps exponents come from them,
and the claims hold for the code torch executes.

(a) tests pass today: the claim's exponent reading equals what each transform computes, and the exact identities
    hold numerically for the executed optimizer code (`torch_optim`), CPU float64.
(b) tests marked ``# needs rule integration`` fail until `tensor_engine/calculus.py` reads its exponents from the
    claims (changing a claim's coefficient must change the transform's output)."""
import dataclasses
import itertools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, calculus
from tensor_engine.assumptions import Structure
from tensor_engine.exponents import Envelope, mono_min
from tensor_engine.calculus import Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated
from tensor_engine.claims import (ADAM_DAMPING, ADAM_STEP_BOUND, AREAS, DUAL_STEP, FLAT_SINGULAR_VALUE, GRAFT_NORM,
                                  GRAM_EIGENVALUE, KRONECKER_DAMPING, KRONECKER_RANK_ONE, KRONECKER_SINGULAR_MAP,
                                  MAX_NORM_STEP, NEWTON_SCHULZ_BAND, ORTHOGONAL_DAMPING, RANK_ONE_FROBENIUS,
                                  ROTATED_DAMPING, ROTATED_RANK_ONE, SGD_MOMENTUM, SIGN_STEP, SPECTRAL_ENTRY_SCALE)
from tensor_engine import dual, max_norm
from tensor_engine.dual import Dual
from tensor_engine.max_norm import bound
from tensor_engine.unit_ball import UnitBall
from tests.patching import patch_claim, without_facts

F = Fraction
ONE = Mono()
N = Mono.of(width=1)
GRADS = (ONE, Mono.of(width=-1), Mono.of(width=F(-1, 2), depth=-1), Mono.of(gradient=1))
FANS = ((ONE, N), (N, N), (N, ONE), (Mono.of(width=1, depth=F(1, 2)), Mono.of(width=F(1, 2))))
CALCULUS = AREAS["Calculus"]


def _with_terms(claim, terms):
    return dataclasses.replace(claim, terms=terms)


def _coefs(claim, **overrides):
    """The claim's single term with some coefficients replaced."""
    term = dict(claim.terms[0])
    term.update({k: F(v) for k, v in overrides.items()})
    return (tuple(term.items()),)


def _scalar(claim, **inputs):
    (out,) = claim.exponent(**inputs)
    return out


def test_every_claim_of_the_area_is_covered_here():
    names = {c.name for c in CALCULUS.CLAIMS}
    assert names == {"rank_one_frobenius", "spectral_entry_scale", "dual_step", "max_norm_step", "tangent_duality",
                     "flat_singular_value", "gram_eigenvalue",
                     "kronecker_rank_one", "kronecker_singular_map", "adam_step_bound", "shampoo_step_bound", "sign_step", "sgd_momentum",
                     "adam_damping", "orthogonal_damping", "kronecker_damping", "graft_norm", "rotated_rank_one",
                     "rotated_damping"}


# ---------------------------------------------------------------- (a) the claims' readings equal the transforms'

def test_normalising_transforms_have_gradient_degree_zero_and_sgd_one():
    """The entry's coefficient on the gradient exponent is the update's homogeneity degree (`noise_powers` e)."""
    assert ADAM_STEP_BOUND.coef(0, "grad") == 0 and SIGN_STEP.coef(0, "grad") == 0
    assert SGD_MOMENTUM.coef(0, "grad") == 1
    assert ADAM_DAMPING.coef(0, "grad") == 1                                   # eps sits next to sqrt(v): degree 1


@pytest.mark.parametrize("g", GRADS)
def test_identity_and_elementwise_entries(g):
    assert Identity().entry(g, N, N) == _scalar(SGD_MOMENTUM, grad=g) == g
    assert Elementwise().entry(g, N, N) == _scalar(ADAM_STEP_BOUND, grad=g) == ONE
    assert Elementwise(damped=False).entry(g, N, N) == _scalar(SIGN_STEP, grad=g) == ONE
    assert Elementwise().eps(g, N, N) == _scalar(ADAM_DAMPING, grad=g) == g
    assert Elementwise(power=2).eps(g, N, N) == _scalar(ADAM_DAMPING, grad=g) * 2     # eps1 added to g^2
    assert Elementwise(power=2, moment="factored").eps(g, N, N) == _scalar(ADAM_DAMPING, grad=g) * 2   # Adafactor
    assert Elementwise(moment="block").eps(g, N, N) == _scalar(ADAM_DAMPING, grad=g)                   # Adam-mini
    assert Elementwise(moment="factored").entry(g, N, N) == _scalar(ADAM_STEP_BOUND, grad=g) == ONE
    assert Elementwise(damped=False).eps(g, N, N) is None


@pytest.mark.parametrize("g,fans", list(itertools.product(GRADS, FANS)))
def test_orthogonal_entries_and_eps(g, fans):
    fi, fo = fans
    frob = _scalar(RANK_ONE_FROBENIUS, entry=g, fan_in=fi, fan_out=fo)
    assert frob == g + (fi + fo) / 2
    assert Orthogonal().eps(g, fi, fo) == _scalar(ORTHOGONAL_DAMPING, frob=frob) == frob
    assert Orthogonal().entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=fi.min(fo), fan_in=fi,
                                                    fan_out=fo) == -fi.max(fo) / 2        # flat over r = min
    assert Orthogonal(rank="one").entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=ONE, fan_in=fi,
                                                              fan_out=fo) == -(fi + fo) / 2


@pytest.mark.parametrize("g,fans", list(itertools.product(GRADS, FANS)))
def test_kronecker_entries_and_eps(g, fans):
    fi, fo = fans
    frob = _scalar(RANK_ONE_FROBENIUS, entry=g, fan_in=fi, fan_out=fo)
    sing = _scalar(FLAT_SINGULAR_VALUE, frob=frob, rank=fi.min(fo))
    for e_left, e_right in ((F(1, 4), F(1, 4)), (F(1, 2), F(1, 2)), (F(1, 4), F(1, 2))):
        e = e_left + e_right
        one = Kronecker(e_left, e_right, rank="one")
        lam = _scalar(GRAM_EIGENVALUE, sing=frob)
        assert lam == g * 2 + fi + fo
        assert one._lam(g, fi, fo) == lam
        assert one.eps(g, fi, fo) == _scalar(KRONECKER_DAMPING, lam=lam) == lam
        assert one.entry(g, fi, fo) == _scalar(KRONECKER_RANK_ONE, entry=g, lam_power=lam * e) == g - lam * e
        full = Kronecker(e_left, e_right, rank="full")
        lam_full = _scalar(GRAM_EIGENVALUE, sing=sing)
        assert full._lam(g, fi, fo) == lam_full
        mapped = _scalar(KRONECKER_SINGULAR_MAP, sing=sing, lam_power=lam_full * e)
        assert mapped == sing * (1 - 2 * e)
        assert full.entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=mapped, rank=fi.min(fo), fan_in=fi,
                                                fan_out=fo)


RANKS = (ONE, Mono.of(width=F(1, 2)), Mono.of(width=2), Mono.of(depth=1))
BLOCKS = (None, (Mono.of(width=F(1, 2)), ONE))


@pytest.mark.parametrize("g,fans,rank,block", list(itertools.product(GRADS, FANS, RANKS, BLOCKS)))
def test_counted_rank_paths_read_their_claims(g, fans, rank, block):
    """A rank R (a Mono) spreads ||G||_F over r = min(R, b_in, b_out) singular values (`flat_singular_value`): Shampoo
    maps each to s^(1 - 2e) (`kronecker_singular_map`), two-sided SOAP to 1 (U V^T), eps tracks lambda = s^2 and s."""
    fi, fo = fans
    b_in, b_out = (fi, fo) if block is None else block
    r = b_in.min(b_out).min(rank)
    sing = _scalar(FLAT_SINGULAR_VALUE, frob=_scalar(RANK_ONE_FROBENIUS, entry=g, fan_in=b_in, fan_out=b_out), rank=r)
    lam = _scalar(GRAM_EIGENVALUE, sing=sing)
    for e_left, e_right in ((F(1, 4), F(1, 4)), (F(1, 2), F(1, 2)), (F(1, 4), F(1, 2))):
        shampoo = Kronecker(e_left, e_right, block=block, rank=rank)
        mapped = _scalar(KRONECKER_SINGULAR_MAP, sing=sing, lam_power=lam * (e_left + e_right))
        assert shampoo.eps(g, fi, fo) == _scalar(KRONECKER_DAMPING, lam=lam)
        assert shampoo.entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=mapped, rank=r, fan_in=b_in, fan_out=b_out)
    soap = Rotated(True, True, block=block, rank=rank)
    assert soap.eps(g, fi, fo) == sing
    assert soap.entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=r, fan_in=b_in, fan_out=b_out)


@pytest.mark.parametrize("g,fans,block", list(itertools.product(GRADS, FANS, BLOCKS)))
def test_counted_rank_one_is_the_rank_one_path(g, fans, block):
    """A rank ONE reads "one" for Shampoo and two-sided SOAP: the rank-one entry, eps, structure and assumptions. At
    R = ONE `test_counted_rank_paths_read_their_claims` checks those rank-one claims (`kronecker_rank_one`,
    `rotated_damping`) against the general path (`flat_singular_value` over r = 1, `spectral_entry_scale`)."""
    fi, fo = fans

    def read(t):
        return t.entry(g, fi, fo), t.eps(g, fi, fo), t.structure, t.assumes

    for e_left, e_right in ((F(1, 4), F(1, 4)), (F(1, 2), F(1, 2)), (F(1, 4), F(1, 2))):
        general, one = (Kronecker(e_left, e_right, block=block, rank=rank) for rank in (ONE, "one"))
        assert general.rank == "one" and read(general) == read(one)
    general, one = (Rotated(True, True, block=block, rank=rank) for rank in (ONE, "one"))
    assert general.rank == "one" and read(general) == read(one)


@pytest.mark.parametrize("g,fans", list(itertools.product(GRADS, FANS)))
def test_rotated_and_grafted_entries_and_eps(g, fans):
    fi, fo = fans
    assert Rotated(True, True, rank="one").entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=ONE,
                                                                       fan_in=fi, fan_out=fo)
    assert Rotated(True, True, rank="full").entry(g, fi, fo) == Orthogonal().entry(g, fi, fo)
    for norm, direction in ((Elementwise(), Kronecker()), (Identity(), Orthogonal()), (Elementwise(), Rotated()),
                            (Elementwise(), Orthogonal())):
        graft = Grafted(norm, direction)
        assert graft.entry(g, fi, fo) == _scalar(GRAFT_NORM, norm_entry=norm.entry(g, fi, fo))
        norm_eps = norm.eps(g, fi, fo)
        direction_eps = direction.eps(g, fi, fo)
        if norm_eps is None or direction_eps is None:
            assert graft.eps(g, fi, fo) == (norm_eps if norm_eps is not None else direction_eps)
        else:       # one eps: the smaller damped quantity's on every ray (`SHARED_DAMPING`)
            assert graft.eps(g, fi, fo) == mono_min((norm_eps, direction_eps))
    graft = Grafted(Elementwise(), Elementwise())
    assert graft.eps(g, fi, fo) == Elementwise().eps(g, fi, fo)


# ---------------------------------------------------------------- (a) the claims hold for the executed code

def _seq(seed, steps, shape=(4, 5), scales=(1e-3, 1.0, 1e3)):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=gen, dtype=torch.float64) * scales[t % len(scales)] for t in range(steps)]


def test_executed_adam_step_obeys_the_bound():
    """`adam_step_bound`: |u_t| <= (1-b1)/(1-b1^t) sqrt((1-b2^t)/(1-b2)) sum_k (b1/sqrt b2)^k for the executed step,
    whatever the gradient scale (the sequence jumps over six orders of magnitude)."""
    from tensor_engine.calculus import transform_named
    for b1, b2 in ((0.9, 0.99), (0.9, 0.999), (0.0, 0.95), (0.95, 0.9025)):
        state = {}
        for t, g in enumerate(_seq(0, 40), start=1):
            u = transform_named("adam").execute(g, state, t, (b1, b2), 1e-8)
            bound = ((1 - b1) / (1 - b1 ** t) * math.sqrt((1 - b2 ** t) / (1 - b2))
                     * sum((b1 / math.sqrt(b2)) ** k for k in range(t)))
            assert u.abs().max().item() <= bound * (1 + 1e-9), (b1, b2, t)
    # t = 1 is tight: the step is g / (|g| + eps), entries ~ +-1
    u = transform_named("adam").execute(_seq(1, 1)[0], {}, 1, (0.9, 0.99), 0.0)
    assert torch.allclose(u.abs(), torch.ones_like(u))


def test_executed_adam_and_lion_are_scale_free():
    """Degree-0 homogeneity (`adam_step_bound` scaling, `sign_step`): scaling every gradient by c and eps by c
    leaves the executed Adam step unchanged; Lion's sign step needs no eps."""
    from tensor_engine.calculus import transform_named
    c = 7.5
    for kind in ("adam", "lion"):
        s1, s2 = {}, {}
        for t, g in enumerate(_seq(2, 12), start=1):
            u1 = transform_named(kind).execute(g, s1, t, (0.9, 0.99), 1e-3)
            u2 = transform_named(kind).execute(c * g, s2, t, (0.9, 0.99), 1e-3 * c)
            assert torch.allclose(u1, u2, rtol=1e-9, atol=1e-12), kind


def test_executed_sign_entries_are_unit():
    from tensor_engine.calculus import transform_named
    state = {}
    for t, g in enumerate(_seq(3, 8), start=1):
        u = transform_named("lion").execute(g, state, t, (0.9, 0.99), 1e-8)
        assert set(u.abs().unique().tolist()) <= {0.0, 1.0}
        assert (u.abs() == 1).all()


def test_executed_sgd_momentum_is_linear_in_the_gradient():
    """`sgd_momentum`: m_t = sum_j b^(t-1-j) g_j, degree 1."""
    from tensor_engine.calculus import transform_named
    b, c, gs = 0.9, 3.0, _seq(4, 10)
    state, state_c = {}, {}
    for t, g in enumerate(gs, start=1):
        u = transform_named("sgd").execute(g, state, t, (b, 0.99), 0.0)
        uc = transform_named("sgd").execute(c * g, state_c, t, (b, 0.99), 0.0)
        assert torch.allclose(uc, c * u, rtol=1e-12)
    expected = sum(b ** (len(gs) - 1 - j) * g for j, g in enumerate(gs))
    assert torch.allclose(u, expected, rtol=1e-10)


def _semi_orthogonal(rows, cols, seed):
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(rows, cols, generator=gen, dtype=torch.float64))
    return q


def test_spectral_frobenius_identity_and_gram_eigenvalue():
    """`spectral_entry_scale`, `flat_singular_value`, `gram_eigenvalue` on random semi-orthogonal factors."""
    m, n, r = 9, 6, 4
    U, V = _semi_orthogonal(m, r, 5), _semi_orthogonal(n, r, 6)
    sigma = torch.tensor([3.0, 2.0, 0.5, 0.1], dtype=torch.float64)
    Q = U @ torch.diag(sigma) @ V.T
    assert math.isclose(Q.pow(2).sum().item(), sigma.pow(2).sum().item(), rel_tol=1e-12)
    flat = U @ V.T                                        # Muon's output: singular values 1, ||Q||_F^2 = r
    assert math.isclose(flat.pow(2).sum().item(), r, rel_tol=1e-12)
    s = 0.37
    assert math.isclose(math.sqrt((U @ (s * V.T)).pow(2).sum().item() / r), s, rel_tol=1e-12)
    assert torch.allclose(Q @ Q.T @ U, U @ torch.diag(sigma ** 2))
    assert torch.allclose(Q.T @ Q @ V, V @ torch.diag(sigma ** 2))


def test_rank_one_frobenius_and_executed_orthogonalise_normalisation():
    """`rank_one_frobenius`; `orthogonal_damping`: the executed Muon normalisation G / (||G||_F + eps) is invariant
    under (G, eps) -> (c G, c eps), and so is the whole `orthogonalise` (Newton-Schulz acts on that input)."""
    from tensor_engine.torch_optim import orthogonalise
    gen = torch.Generator().manual_seed(7)
    a, b = torch.randn(8, generator=gen, dtype=torch.float64), torch.randn(5, generator=gen, dtype=torch.float64)
    G = torch.outer(a, b)
    assert math.isclose(G.pow(2).sum().item(), a.pow(2).sum().item() * b.pow(2).sum().item(), rel_tol=1e-12)
    g = torch.randn(6, 9, generator=gen, dtype=torch.float64)
    for c in (0.01, 3.0, 1e4):
        assert torch.allclose(orthogonalise(c * g, eps=c * 1e-3), orthogonalise(g, eps=1e-3), rtol=1e-9, atol=1e-12)
        assert torch.allclose(c * g / (c * g).norm(), g / g.norm())
        assert math.isclose((c * g).norm().item(), c * g.norm().item(), rel_tol=1e-12)    # degree 1


def test_executed_shampoo_root_on_a_rank_one_gradient():
    """`kronecker_rank_one`: the executed damped inverse roots (`calculus.Kronecker.inverse_root`) give
    L^-eL G R^-eR = (lambda + eps)^-(eL + eR) G with lambda = ||G||_F^2 for rank-one G."""
    gen = torch.Generator().manual_seed(8)
    a, b = torch.randn(7, generator=gen, dtype=torch.float64), torch.randn(5, generator=gen, dtype=torch.float64)
    G = torch.outer(a, b)
    lam = G.pow(2).sum().item()
    for eps in (1e-6, 0.3, 5.0):
        for e_left, e_right in ((0.25, 0.25), (0.5, 0.5), (0.25, 0.5)):     # the executed roots' float powers
            Q = Kronecker.inverse_root(G @ G.T, e_left, eps) @ G @ Kronecker.inverse_root(G.T @ G, e_right, eps)
            assert torch.allclose(Q, (lam + eps) ** -(e_left + e_right) * G, rtol=1e-8), (eps, e_left, e_right)
            # damping must track lambda (degree 2): (c G, c^2 eps) gives c^(1 - 2e) Q
            c = 3.0
            Qc = (Kronecker.inverse_root((c * G) @ (c * G).T, e_left, c * c * eps) @ (c * G)
                  @ Kronecker.inverse_root((c * G).T @ (c * G), e_right, c * c * eps))
            assert torch.allclose(Qc, c ** (1 - 2 * (e_left + e_right)) * Q, rtol=1e-8)


def _frame(vec, seed):
    """An orthogonal matrix whose leading column is vec / |vec| (the leading eigenvector of a rank-one Gram)."""
    gen = torch.Generator().manual_seed(seed)
    cols = torch.cat([vec[:, None], torch.randn(len(vec), len(vec) - 1, generator=gen, dtype=torch.float64)], 1)
    q, _ = torch.linalg.qr(cols)
    return q * torch.sign(q[:, 0] @ vec)


def test_soap_rank_one_rotation_model():
    """`rotated_rank_one`: with eigenbases whose leading vectors are a/|a| and b/|b|, the rotated gradient is one
    entry |a||b|, its sign is that entry 1, and rotating back gives the unit rank-one (a/|a|)(b/|b|)^T."""
    gen = torch.Generator().manual_seed(9)
    a, b = torch.randn(6, generator=gen, dtype=torch.float64), torch.randn(4, generator=gen, dtype=torch.float64)
    QL, QR = _frame(a, 1), _frame(b, 2)
    rotated = QL.T @ torch.outer(a, b) @ QR
    expected = torch.zeros(6, 4, dtype=torch.float64)
    expected[0, 0] = a.norm() * b.norm()
    assert torch.allclose(rotated, expected, atol=1e-9)
    signs = torch.sign(torch.where(rotated.abs() > 1e-9, rotated, torch.zeros_like(rotated)))
    assert torch.equal(signs, (expected != 0).double())          # the single entry 1, zeros elsewhere
    assert torch.allclose(QL @ signs @ QR.T, torch.outer(a / a.norm(), b / b.norm()), atol=1e-9)


def test_rotated_rank_one_reads_its_proved_fact(monkeypatch):
    """The rank-one two-sided step's aligned structure is `rotated_rank_one`'s own-eigenbasis fact: without it the rule
    falls back to the sign structure."""
    rank_one, full = Rotated(True, True, rank="one"), Rotated(True, True, rank="full")
    assert rank_one.structure is Structure.ALIGNED
    fact = "own_eigenbasis_sign_step_is_unit_rank_one"
    patch_claim(monkeypatch, calculus, "ROTATED_RANK_ONE",
                without_facts(ROTATED_RANK_ONE, fact))
    assert rank_one.structure is Structure.SIGN
    assert full.structure is Structure.FLAT                          # the full-rank reading is not this claim's


def test_blocked_rotated_rank_one_is_not_read_as_the_unit_rank_one_step(monkeypatch):
    """The fact is about unblocked two-sided rotation: blocked SOAP on its own eigenbases keeps the general (sign)
    reading even though the fact is present."""
    blocked = Rotated(True, True, block=(Mono.of(width=F(1, 2)), ONE), rank="one")
    assert "own_eigenbasis_sign_step_is_unit_rank_one" in ROTATED_RANK_ONE.facts
    assert blocked.structure is Structure.SIGN
    assert Rotated(True, True, rank="one").structure is Structure.ALIGNED


def test_grafting_keeps_the_norm_of_the_first_transform():
    """`graft_norm`: ||(||A||_F / ||B||_F) B||_F = ||A||_F."""
    gen = torch.Generator().manual_seed(10)
    A, B = (torch.randn(5, 7, generator=gen, dtype=torch.float64) for _ in range(2))
    assert math.isclose((A.norm() / B.norm() * B).norm().item(), A.norm().item(), rel_tol=1e-12)


@pytest.mark.parametrize("g,fans", list(itertools.product(GRADS, FANS)))
def test_dual_entries_and_eps(g, fans):
    """A spectral block's entry is `spectral_entry_scale` at `dual_step`'s singular values; a column (fan-in 1) has
    unit entries, a row (fan-out 1) entries 1 / fan_in, the sign unit entries and no damping."""
    fi, fo = fans
    sing = _scalar(DUAL_STEP, fan_in=fi, fan_out=fo)
    assert sing == (fo - fi) / 2
    spectral = Dual(kind="spectral", fan_in=fi, fan_out=fo)
    assert spectral.entry(g, ONE, ONE) == _scalar(SPECTRAL_ENTRY_SCALE, sing=sing, rank=fi.min(fo), fan_in=fi, fan_out=fo)
    assert spectral.eps(g, ONE, ONE) == _scalar(RANK_ONE_FROBENIUS, entry=g, fan_in=fi, fan_out=fo)
    assert Dual(kind="columns", fan_in=ONE, fan_out=fo).entry(g, ONE, ONE) == ONE
    assert Dual(kind="rows", fan_in=fi, fan_out=ONE).entry(g, ONE, ONE) == -fi
    sign = Dual(kind="sign", fan_in=ONE, fan_out=ONE)
    assert sign.entry(g, ONE, ONE) == ONE and sign.eps(g, ONE, ONE) is None


@pytest.mark.parametrize("shape", [(7, 3), (3, 7), (4, 4)])
def test_tangent_duality_holds_for_the_executed_projection_and_balls(shape):
    """`tangent_duality` on the executed code (`tangent.normal`, `UnitBall`), at a W off the manifold: each executed
    normal part N has the claim's form, W S (tall Stiefel) or S W (wide) with S symmetric ((a), (e)), diag(c) W (per-row
    sphere, (c)), W diag(c) (per-column) or c W (Frobenius) ((e)); what it leaves of A is tangent ((b), (d), (e)), so N
    drops out of the pairing with it (<N, A> = 0, (i)'s premise); every point of each executed ball pairs with X at
    most the dual value <X, lmo(X)> ((g), (h); the matrix ball is `dual_step`'s)."""
    from tensor_engine.tangent import normal
    generator = torch.Generator().manual_seed(5)
    w, a, g = (torch.randn(*shape, generator=generator, dtype=torch.float64) for _ in range(3))

    def check(n, form, tangency):
        torch.testing.assert_close(n, form, rtol=0, atol=1e-12)
        assert tangency(a - n).abs().max() < 1e-12
        assert math.isclose(((g - n) * (a - n)).sum().item(), (g * (a - n)).sum().item(), rel_tol=1e-12)

    n = normal(w, "stiefel", "matrix", "in")(a)
    if shape[0] >= shape[1]:
        s = torch.linalg.lstsq(w, n).solution
        check(n, w @ s, lambda t: w.T @ t + t.T @ w)
    else:
        s = torch.linalg.lstsq(w.T, n.T).solution.T
        check(n, s @ w, lambda t: w @ t.T + t @ w.T)
    torch.testing.assert_close(s, s.T, rtol=0, atol=1e-12)
    n = normal(w, None, "row", "in")(a)
    check(n, w * ((n * w).sum(1, keepdim=True) / (w * w).sum(1, keepdim=True)), lambda t: (w * t).sum(1))
    n = normal(w, None, "row", "out")(a)
    check(n, w * ((n * w).sum(0, keepdim=True) / (w * w).sum(0, keepdim=True)), lambda t: (w * t).sum(0))
    n = normal(w, None, "matrix", "in")(a)
    check(n, w * ((n * w).sum() / (w * w).sum()), lambda t: (w * t).sum())
    for ball in (UnitBall("matrix", (0.5, -0.5)), UnitBall("columns", (0.5, 0.0)), UnitBall("rows", (0.0, -0.5)),
                 UnitBall("entries")):
        dual = (g * ball.lmo(g)).sum().item()
        assert math.isclose(ball.norm(ball.lmo(g)), 1.0, rel_tol=1e-12)
        for _ in range(20):
            b = ball.project(3 * torch.randn(*shape, generator=generator, dtype=torch.float64))
            assert ball.norm(b) <= 1 + 1e-12 and (g * b).sum().item() <= dual * (1 + 1e-12)


def test_executed_dual_singular_values_are_the_claims():
    """`dual_step`'s singular values sqrt(m / n): the executed spectral step's within Newton-Schulz's band (a 12 x 20
    Gaussian's spectrum is far from 0), a column's and a row's exactly."""
    torch.manual_seed(4)
    g = torch.randn(12, 20, dtype=torch.float64)
    singular = torch.linalg.svdvals(Dual(kind="spectral").execute(g, {}, 1, (0.9, 0.99), 1e-12)) / math.sqrt(12 / 20)
    assert singular.min() > 0.68 and singular.max() < 1.21
    column = Dual(kind="columns").execute(g[:, :1], {}, 1, (0.9, 0.99), 1e-12)
    row = Dual(kind="rows").execute(g[:1], {}, 1, (0.9, 0.99), 1e-12)
    assert math.isclose(torch.linalg.svdvals(column).item(), math.sqrt(12), rel_tol=1e-9)
    assert math.isclose(torch.linalg.svdvals(row).item(), math.sqrt(1 / 20), rel_tol=1e-9)


@pytest.mark.parametrize("ball", [UnitBall("rows", (0.0, -0.5)), UnitBall("columns", (0.5, 0.0))],
                         ids=["rows", "columns"])
def test_the_damped_line_step_is_the_claimed_approximate_maximiser(ball):
    """`max_norm_step` (h) on the executed `UnitBall.lmo` with eps: in the ball and <X, L> >= (1 - gamma) ||X||_*,
    gamma = eps / (mu + eps), mu the smallest nonzero line norm (a zero line in X); equal when every nonzero line has
    norm mu, so gamma is not loose."""
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(6, 5, generator=generator, dtype=torch.float64)
    x.select(ball.axis ^ 1, 0).zero_()          # one zero line
    eps = 0.3
    for x in (x, x / x.norm(dim=ball.axis, keepdim=True).clamp_min(1e-300) * 0.7):
        lines = x.norm(dim=ball.axis)
        mu = lines[lines > 0].min().item()
        step = ball.lmo(x, eps)
        assert ball.norm(step) <= 1 + 1e-12
        value, bound = (x * step).sum().item(), (1 - eps / (mu + eps)) * ball.dual(x).item()
        assert value >= bound * (1 - 1e-12)
        assert math.isclose(value, bound, rel_tol=1e-12) == bool(torch.allclose(lines[lines > 0], lines.max()))


# the four forms of a use norm on a (rows, cols) view, unit scales; lines: 0 columns, 1 rows
_OP, _COLUMN, _ROW, _ENTRY = UnitBall("matrix"), UnitBall("columns"), UnitBall("rows"), UnitBall("entries")


@pytest.mark.parametrize("rows,cols", FANS)
def test_use_norm_bounds_are_the_claims_square_roots_of_counts(rows, cols):
    """`max_norm.bound` on exponents: the bounds that need no count are the scales' ratio (1); the rest are
    `max_norm_step`'s reading of one count: a line's length, the number of lines, or rows x cols."""
    def root(size):
        return _scalar(MAX_NORM_STEP, size=size)
    view = (rows, cols)
    assert bound(_ENTRY, _OP, view, view) == bound(_COLUMN, _OP, view, view) == bound(_ROW, _ROW, view, view) == ONE
    assert bound(_COLUMN, _ENTRY, view, view) == bound(_COLUMN, _ROW, view, view) == root(rows) == rows / 2
    assert bound(_ROW, _COLUMN, view, view) == root(cols)
    assert bound(_OP, _COLUMN, view, view) == root(cols) and bound(_OP, _ROW, view, view) == root(rows)
    assert bound(_OP, _ENTRY, view, view) == root(rows + cols)


# ---------------------------------------------------------------- (b) the transforms compute from the claims

def _patch(monkeypatch, name, claim, **coefs):
    patch_claim(monkeypatch, calculus, name, _with_terms(claim, _coefs(claim, **coefs)))


# needs rule integration
def test_identity_and_elementwise_entries_come_from_their_claims(monkeypatch):
    g = Mono.of(width=-1)
    _patch(monkeypatch, "SGD_MOMENTUM", SGD_MOMENTUM, grad=2)
    assert Identity().entry(g, N, N) == g * 2
    _patch(monkeypatch, "ADAM_STEP_BOUND", ADAM_STEP_BOUND, grad=1)
    assert Elementwise().entry(g, N, N) == g == Elementwise(power=2, moment="factored").entry(g, N, N)
    assert Elementwise(damped=False).entry(g, N, N) == ONE          # the sign claim is separate
    _patch(monkeypatch, "SIGN_STEP", SIGN_STEP, grad=1)
    assert Elementwise(damped=False).entry(g, N, N) == g
    _patch(monkeypatch, "ADAM_DAMPING", ADAM_DAMPING, grad=3)
    assert Elementwise().eps(g, N, N) == g * 3
    assert Elementwise(power=2).eps(g, N, N) == g * 6
    assert Elementwise(power=2, moment="factored").eps(g, N, N) == g * 6


def test_dual_comes_from_its_claim(monkeypatch):
    fi, fo = N, Mono.of(width=F(1, 2))
    patch_claim(monkeypatch, dual, "DUAL_STEP", _with_terms(DUAL_STEP, _coefs(DUAL_STEP, fan_out=1, fan_in=0)))
    assert Dual(kind="spectral", fan_in=fi, fan_out=fo).entry(ONE, ONE, ONE) == fo + (fi.min(fo) - fi - fo) / 2


def test_use_norm_bounds_come_from_their_claim(monkeypatch):
    rows, cols = N, Mono.of(width=F(1, 2))
    patch_claim(monkeypatch, max_norm, "MAX_NORM_STEP", _with_terms(MAX_NORM_STEP, _coefs(MAX_NORM_STEP, size=1)))
    view = (rows, cols)
    assert bound(_COLUMN, _ENTRY, view, view) == rows and bound(_OP, _ENTRY, view, view) == rows + cols


# needs rule integration
def test_orthogonal_comes_from_its_claims(monkeypatch):
    g, fi, fo = Mono.of(width=-1), N, Mono.of(width=F(1, 2))
    _patch(monkeypatch, "SPECTRAL_ENTRY_SCALE", SPECTRAL_ENTRY_SCALE, sing=1, rank=1, fan_in=F(-1, 2), fan_out=F(-1, 2))
    assert Orthogonal().entry(g, fi, fo) == fi.min(fo) - (fi + fo) / 2
    assert Orthogonal(rank="one").entry(g, fi, fo) == -(fi + fo) / 2        # r = 1: the rank coefficient is moot
    monkeypatch.undo()
    _patch(monkeypatch, "RANK_ONE_FROBENIUS", RANK_ONE_FROBENIUS, fan_in=1)
    assert Orthogonal().eps(g, fi, fo) == g + fi + fo / 2
    _patch(monkeypatch, "ORTHOGONAL_DAMPING", ORTHOGONAL_DAMPING, frob=2)
    assert Orthogonal().eps(g, fi, fo) == (g + fi + fo / 2) * 2


# needs rule integration
def test_kronecker_comes_from_its_claims(monkeypatch):
    g, fi, fo = Mono.of(width=-1), N, Mono.of(width=F(1, 2))
    shampoo, full = Kronecker("1/4", "1/4", rank="one"), Kronecker("1/4", "1/4", rank="full")
    lam = g * 2 + fi + fo
    _patch(monkeypatch, "KRONECKER_RANK_ONE", KRONECKER_RANK_ONE, entry=1, lam_power=-2)
    assert shampoo.entry(g, fi, fo) == g - lam
    monkeypatch.undo()
    _patch(monkeypatch, "GRAM_EIGENVALUE", GRAM_EIGENVALUE, sing=3)
    assert shampoo.eps(g, fi, fo) == (g + (fi + fo) / 2) * 3
    monkeypatch.undo()
    _patch(monkeypatch, "KRONECKER_DAMPING", KRONECKER_DAMPING, lam=2)
    assert shampoo.eps(g, fi, fo) == lam * 2
    monkeypatch.undo()
    sing = g + (fi + fo) / 2 - fi.min(fo) / 2
    _patch(monkeypatch, "KRONECKER_SINGULAR_MAP", KRONECKER_SINGULAR_MAP, lam_power=-2)
    mapped = sing - sing * 2          # lam_power = e * lambda = (1/2)(2 sing) = sing, now with coefficient -2
    assert full.entry(g, fi, fo) == mapped + (fi.min(fo) - fi - fo) / 2


# needs rule integration
def test_rotated_and_grafted_come_from_their_claims(monkeypatch):
    g, fi, fo = Mono.of(width=-1), N, Mono.of(width=F(1, 2))
    _patch(monkeypatch, "SPECTRAL_ENTRY_SCALE", SPECTRAL_ENTRY_SCALE, sing=1, rank=1, fan_in=-1, fan_out=-1)
    assert Rotated(True, True, rank="full").entry(g, fi, fo) == fi.min(fo) - fi - fo
    monkeypatch.undo()
    _patch(monkeypatch, "GRAFT_NORM", GRAFT_NORM, norm_entry=2)
    graft = Grafted(Elementwise(), Orthogonal())
    assert graft.entry(g, fi, fo) == ONE                                 # Adam's entries are exponent 0 (times 2)
    graft = Grafted(Identity(), Orthogonal())
    assert graft.entry(g, fi, fo) == g * 2
    assert graft.eps(g, fi, fo) == Orthogonal().eps(g, fi, fo)


# ---------------------------------------------------------------- SOAP's damping (`rotated_damping`)

ROTATIONS = (Rotated(True, True, rank="one"), Rotated(True, False, rank="one"), Rotated(False, True, rank="one"),
             Rotated(True, True, rank="one", spread=(F(3, 4), F(1, 5))),
             Rotated(True, False, rank="one", spread=F(1, 2)),
             Rotated(True, True, block=(Mono.of(width=F(1, 2)), ONE), rank="one"))


def _sides(t, fi, fo):
    """The fans each rotated side collects (spread s: fan^(1-s); an unrotated side: 1)."""
    b_in, b_out = (fi, fo) if t.block is None else t.block
    s_left, s_right = t._spreads
    return dict(rotated_out=b_out * (1 - s_left) if t.left else ONE,
                rotated_in=b_in * (1 - s_right) if t.right else ONE)


@pytest.mark.parametrize("g,fans", list(itertools.product(GRADS, FANS)))
def test_rotated_eps_is_the_rotated_damping_reading(g, fans):
    """`Rotated.eps` (rank one, any sides / spread / block) is the claim's reading: g + rotated_out/2 + rotated_in/2;
    `Rotated.entry` is minus the collected norm (grad = 1): two-sided at spread 0, the unit rank-one step's entries
    (`rotated_rank_one`, the r = 1, sing = 1 case of `spectral_entry_scale`)."""
    fi, fo = fans
    for t in ROTATIONS:
        assert t.eps(g, fi, fo) == _scalar(ROTATED_DAMPING, grad=g, **_sides(t, fi, fo)), t
        assert t.entry(g, fi, fo) == -_scalar(ROTATED_DAMPING, grad=ONE, **_sides(t, fi, fo)), t
    unit = _scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=ONE, fan_in=fi, fan_out=fo)
    assert Rotated(True, True, rank="one").entry(g, fi, fo) == unit


def test_executed_soap_first_step_damping():
    """`rotated_damping`, two-sided: the executed SOAP step (`Transform.execute`, t = 1) on G = a b^T is
    (|a||b| / (|a||b| + eps)) (a/|a|)(b/|b|)^T: eps is compared with ||G||_F; scaling G and eps by c changes nothing."""
    from tensor_engine.calculus import transform_named
    gen = torch.Generator().manual_seed(11)
    a, b = torch.randn(6, generator=gen, dtype=torch.float64), torch.randn(4, generator=gen, dtype=torch.float64)
    G = torch.outer(a, b)
    frob = (a.norm() * b.norm()).item()
    unit = torch.outer(a / a.norm(), b / b.norm())
    for eps in (1e-3 * frob, 0.5 * frob, frob, 10 * frob):
        u = transform_named("soap").execute(G, {}, 1, (0.9, 0.99), eps)
        assert torch.allclose(u, frob / (frob + eps) * unit, rtol=1e-9, atol=1e-12), eps
        c = 37.0
        uc = transform_named("soap").execute(c * G, {}, 1, (0.9, 0.99), c * eps)
        assert torch.allclose(uc, u, rtol=1e-9, atol=1e-12), eps


def _adam_bound(b1, b2, t):
    return ((1 - b1) / (1 - b1 ** t) * math.sqrt((1 - b2 ** t) / (1 - b2))
            * sum((b1 / math.sqrt(b2)) ** k if b2 else float(k == 0) for k in range(t)))


@pytest.mark.parametrize("b1, b2", [(0.9, 0.99), (0.0, 0.5), (0.5, 0.1), (0.0, 0.0)])
def test_executed_soap_before_its_first_refresh_is_adam_in_the_fixed_rotated_slots(b1, b2):
    """`rotated_damping`'s fixed-basis conjunct: over the steps before the first refresh the executed `Rotated` step is
    QL (m_hat_rot / (sqrt(v_hat) + eps)) QR^T with m the EMA of G in the original coordinates, v the EMA of the
    squared rotated gradients and fixed bases, and ||S||_F^2 <= m n B^2."""
    gen = torch.Generator().manual_seed(21)
    rows, cols, every, eps = 5, 3, 6, 0.3
    soap, state = dataclasses.replace(calculus.SOAP.transform, every=every), {}
    mom, second = torch.zeros(rows, cols, dtype=torch.float64), torch.zeros(rows, cols, dtype=torch.float64)
    for t in range(1, every + 1):
        g = torch.randn(rows, cols, generator=gen, dtype=torch.float64)
        step = soap.execute(g, state, t, (b1, b2), eps)
        ql, qr = state["QL"], state["QR"]
        mom = b1 * mom + (1 - b1) * g
        second = b2 * second + (1 - b2) * (ql.T @ g @ qr) ** 2
        slots = (ql.T @ mom @ qr) / (1 - b1 ** t) / ((second / (1 - b2 ** t)).sqrt() + eps)
        assert torch.allclose(step, ql @ slots @ qr.T, rtol=1e-9, atol=1e-12), t
        assert step.square().sum() <= rows * cols * _adam_bound(b1, b2, t) ** 2 * (1 + 1e-9), t


@pytest.mark.parametrize("b2", [0.9, 0.0])
def test_executed_soap_without_momentum_across_refreshes_is_the_conjuncts_model_and_bounded(b2):
    """`rotated_damping`'s b1 = 0 conjunct: each step is QL_t (R_t / (sqrt(v_hat) + eps)) QR_t^T with R_t the gradient in
    that step's own bases and v the EMA of those squares, so ||S||_F^2 <= m n (1 - b2^t) / (1 - b2); a gradient that
    follows a long silence nearly attains it."""
    gen = torch.Generator().manual_seed(22)
    rows, cols, eps = 5, 3, 1e-6
    soap, state = dataclasses.replace(calculus.SOAP.transform, every=3), {}
    second = torch.zeros(rows, cols, dtype=torch.float64)
    worst = 0.0
    for t in range(1, 25):
        g = torch.randn(rows, cols, generator=gen, dtype=torch.float64) * (0.0 if t % 7 else 1e3)
        step = soap.execute(g, state, t, (0.0, b2), eps)
        ql, qr = state["QL"], state["QR"]
        rotated = ql.T @ g @ qr
        second = b2 * second + (1 - b2) * rotated ** 2
        slots = rotated / ((second / (1 - b2 ** t)).sqrt() + eps)
        assert torch.allclose(step, ql @ slots @ qr.T, rtol=1e-8, atol=1e-10), t
        bound = rows * cols * (1 - b2 ** t) / (1 - b2)
        assert step.square().sum() <= bound * (1 + 1e-9), t
        worst = max(worst, float(step.square().sum()) / bound)
    assert worst > 0.5


def test_executed_soap_with_momentum_is_unbounded_past_a_refresh_that_crosses_eigenvalues():
    """`STABLE_EIGENBASES`' witness: a spike in one direction, then another after a refresh swaps the slots, leaves an
    older lag over a second moment of ~eps (b1 > 0); the bound B of the unrefreshed steps is far exceeded."""
    gradients = [torch.diag(torch.tensor(d, dtype=torch.float64)) for d in ([1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0])]
    soap, state = dataclasses.replace(calculus.SOAP.transform, every=2), {}
    b1, b2 = 0.9, 0.99
    norms = [soap.execute(g, state, t, (b1, b2), 1e-3).square().sum().item() for t, g in enumerate(gradients, 1)]
    within = [n <= 4 * _adam_bound(b1, b2, t) ** 2 for t, n in enumerate(norms[:2], 1)]
    assert all(within) and norms[2] > 1e3 * 4 * _adam_bound(b1, b2, 3) ** 2


def _shampoo(every):
    return dataclasses.replace(calculus.SHAMPOO.transform, every=every)


def _diagonal_pair():
    return [torch.diag(torch.tensor(d, dtype=torch.float64)) for d in ([1.0, 0.0], [0.0, 1.0], [0.0, 0.0])]


def test_executed_shampoo_without_second_moment_memory_is_unbounded_with_momentum():
    """`shampoo_step_bound`'s refusal side: at b2 = 0 < b1 the statistics hold only the current gradient while the
    momentum holds the previous direction, which meets eps^-(e_left + e_right) (~4e3 at eps = 1e-8); b2 > 0 or b1 = 0
    keeps it within the bound."""
    peaks = {}
    for betas in ((0.9, 0.0), (0.9, 0.99), (0.0, 0.0)):
        state, peak = {}, 0.0
        for t, g in enumerate(_diagonal_pair(), 1):
            peak = max(peak, _shampoo(1).execute(g, state, t, betas, 1e-8).abs().max().item())
        peaks[betas] = peak
    assert peaks[(0.9, 0.0)] > 1e3 and peaks[(0.9, 0.99)] < 1 and peaks[(0.0, 0.0)] <= 1 + 1e-9
    with pytest.raises(ValueError, match="shampoo_step_bound"):
        calculus.check_betas(calculus.SHAMPOO.transform, (0.9, 0.0), "W")


@pytest.mark.parametrize("b1, b2", [(0.9, 0.99), (0.9, 0.5), (0.0, 0.5), (0.5, 0.1), (0.0, 0.0)])
def test_executed_shampoo_with_fresh_roots_is_within_adams_constant(b1, b2):
    """`shampoo_step_bound` on general (non-commuting) gradients: the step's operator norm is at most B."""
    gen = torch.Generator().manual_seed(31)
    rows, cols, worst = 4, 3, 0.0
    for trial in range(10):
        state = {}
        for t in range(1, 9):
            g = torch.randn(rows, cols, generator=gen, dtype=torch.float64) * 10.0 ** torch.randint(-4, 3, (rows, cols), generator=gen)
            g = g * (0.0 if trial % 3 == 0 and t % 2 == 0 else 1.0)
            step = _shampoo(1).execute(g, state, t, (b1, b2), 1e-6)
            worst = max(worst, torch.linalg.matrix_norm(step, 2).item() / _adam_bound(b1, b2, t))
    assert 0.9 < worst <= 1 + 1e-6


@pytest.mark.parametrize("rows, cols, b1, b2", [(3, 3, 0.9, 0.99), (5, 3, 0.9, 0.99), (2, 4, 0.9, 0.99), (4, 4, 0.0, 0.0),
                                                 (3, 5, 0.5, 0.1)])
def test_executed_shampoo_on_commuting_gradients_is_adam_with_eps_inside_the_root(rows, cols, b1, b2):
    """`shampoo_step_bound`'s Lean model: gradients U diag(d_t) V^T in a common basis give the step
    U diag(m^ / sqrt(v^ + eps)) V^T (the bias corrections and eps inside the root as in the claim)."""
    gen = torch.Generator().manual_seed(41)
    rank, eps = min(rows, cols), 1e-3
    u = torch.linalg.qr(torch.randn(rows, rows, generator=gen, dtype=torch.float64))[0][:, :rank]
    v = torch.linalg.qr(torch.randn(cols, cols, generator=gen, dtype=torch.float64))[0][:, :rank]
    mom = second = torch.zeros(rank, dtype=torch.float64)
    state = {}
    for t in range(1, 8):
        d = torch.randn(rank, generator=gen, dtype=torch.float64)
        step = _shampoo(1).execute(u @ torch.diag(d) @ v.T, state, t, (b1, b2), eps)
        mom, second = b1 * mom + (1 - b1) * d, b2 * second + (1 - b2) * d ** 2
        slots = (mom / (1 - b1 ** t)) / (second / (1 - b2 ** t) + eps).sqrt()
        assert torch.allclose(step, u @ torch.diag(slots) @ v.T, rtol=1e-8, atol=1e-10), t


def test_executed_shampoo_with_a_stale_in_span_root_is_unbounded_too():
    """The stale root's eigenvalues, not only its span: every gradient diagonal in one basis, the second direction inside
    the span (eigenvalue 1e-6 >> eps), yet the cached root over-weights it by 1e6."""
    state, peak = {}, 0.0
    for t, d in enumerate(([1.0, 1e-3],) + ([0.0, 1.0],) * 5, 1):
        g = torch.diag(torch.tensor(d, dtype=torch.float64))
        peak = max(peak, _shampoo(10).execute(g, state, t, (0.9, 0.99), 1e-8).abs().max().item())
    assert peak > 1e2


def test_executed_shampoo_with_a_stale_root_is_unbounded_at_default_betas():
    """`EIGENBASIS_DIAGONAL_GRADIENT`'s stale-root clause: a root computed before the gradient it multiplies (`every` > 1)
    leaves the step unbounded at the default betas."""
    state, peak = {}, 0.0
    for t, g in enumerate(_diagonal_pair() + _diagonal_pair(), 1):
        peak = max(peak, _shampoo(10).execute(g, state, t, (0.9, 0.99), 1e-8).abs().max().item())
    assert peak > 1e3


def test_one_sided_soap_damping_formula():
    """`rotated_damping`, one-sided (left only; not executed anywhere, so a check of the stated formula): the
    rotated gradient QL^T G is the single row |a| b and the step's entry is (a_i/|a|) |a| b_j / (|a||b_j| + eps)."""
    gen = torch.Generator().manual_seed(12)
    a, b = torch.randn(6, generator=gen, dtype=torch.float64), torch.randn(4, generator=gen, dtype=torch.float64)
    QL = _frame(a, 3)
    rotated = QL.T @ torch.outer(a, b)
    assert torch.allclose(rotated[0], a.norm() * b, atol=1e-12) and torch.allclose(rotated[1:], torch.zeros(5, 4, dtype=torch.float64),
                                                                                    atol=1e-12)
    for eps in (1e-3, 0.7, 5.0):
        step = QL @ (rotated / (rotated.square().sqrt() + eps))
        expected = torch.outer(a / a.norm(), a.norm() * b / (a.norm() * b.abs() + eps))
        assert torch.allclose(step, expected, atol=1e-12), eps


# needs rule integration
def test_rotated_eps_comes_from_its_claim(monkeypatch):
    g, fi, fo = Mono.of(width=-1), N, Mono.of(width=F(1, 2))
    changed = _with_terms(ROTATED_DAMPING, _coefs(ROTATED_DAMPING, rotated_out=1, rotated_in=F(1, 4)))
    patch_claim(monkeypatch, calculus, "ROTATED_DAMPING", changed)
    assert Rotated(True, True, rank="one").eps(g, fi, fo) == g + fo + fi / 4
    assert Rotated(True, True, rank="one").entry(g, fi, fo) == -(fo + fi / 4)
    assert Rotated(True, False, rank="one").eps(g, fi, fo) == g + fo
    assert Rotated(True, False, rank="one").entry(g, fi, fo) == -fo
    assert Rotated(False, True, rank="one", spread=F(1, 2)).eps(g, fi, fo) == g + fi / 8



# ----- Muon's rank: r = min(R, fan_in, fan_out), R the orthogonalised gradient's rank (`spectral_entry_scale`) ---------

# needs rule integration
@pytest.mark.parametrize("g,fans", list(itertools.product(GRADS, FANS)))
def test_orthogonal_rank_cap(g, fans):
    """R = 1 is the rank-one entry, R >= the fans the full one, in between the claim at rank R; R on an axis of its own
    (unordered with the fans) gives the min of the two readings, an Envelope."""
    fi, fo = fans
    assert Orthogonal(rank=ONE).entry(g, fi, fo) == Orthogonal(rank="one").entry(g, fi, fo)
    assert Orthogonal(rank=fi.max(fo) * 2).entry(g, fi, fo) == Orthogonal().entry(g, fi, fo)
    half = fi.min(fo) / 2
    assert Orthogonal(rank=half).entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=half, fan_in=fi,
                                                              fan_out=fo)
    own = Mono.of(positions=1)
    entry = Orthogonal(rank=own).entry(g, fi, fo)
    if fi.min(fo) == ONE:
        assert entry == Orthogonal(rank="one").entry(g, fi, fo)
    else:
        assert isinstance(entry, Envelope) and entry.kind == "min"
        assert set(entry.terms) == {_scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=r, fan_in=fi, fan_out=fo)
                                    for r in (own, fi.min(fo))}


# needs rule integration
def test_orthogonal_rank_cap_cancels_in_the_lr():
    """Muon's lr is the same in every rank regime: the stored update and the entries both scale with min(R, n), so the
    derived envelope of mu minus the entry's envelope is one power law (R on its own axis, positions)."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.model_zoo.models import mlp
    rules_by_rank = {}
    for rank in ("full", "one", Mono.of(positions=1)):
        opt = calculus.Chain(Orthogonal(rank=rank), "muon")
        d = derive_for(mlp(2), opt)
        rules_by_rank[str(rank)] = {name: r.lr for name, r in parameterize(d, opt).items()}
    assert rules_by_rank["full"] == rules_by_rank["one"] == rules_by_rank["positions"]



def test_orthogonal_rank_cap_leaves_gradients_and_eps_unchanged():
    """The rank cap R changes only the stored update size: gradient scales (also on coupled directions, where the solver
    evaluates the graph along sampled rays and must map R with it) and every eps / lr / wd are the same for R on its
    own axis as for the default."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.model_zoo.models import mlp
    out = {}
    for rank in ("full", Mono.of(positions=1)):
        opt = calculus.Chain(Orthogonal(rank=rank), "muon")
        d = derive_for(mlp(2), opt)
        rules = parameterize(d, opt)
        out[str(rank)] = ({n: r.grad for n, r in d.params.items()}, {n: (r.lr, r.eps, r.weight_decay)
                                                                          for n, r in rules.items()})
    assert out["full"] == out["positions"]


@pytest.mark.parametrize("rank", [Mono.of(width=-1), Mono.of(positions=1, width="-1/2"), "half"])
def test_orthogonal_rank_is_validated(rank):
    with pytest.raises(ValueError):
        Orthogonal(rank=rank)


# ---------------------------------------------------------------- round 3: Newton-Schulz band, SOAP's spread

def _quintic(t, k):
    for _ in range(k):
        t = 3.4445 * t - 4.7750 * t ** 3 + 2.0315 * t ** 5
    return t


def test_executed_newton_schulz_orbit_and_band():
    """`spectral_entry_scale` (second part, constants lo, hi, g read from the claim): the executed `orthogonalise` maps
    normalised singular values t by the quintic's k-th iterate with min(g^k t, lo) <= p^k(t) <= min(3.4445^k t, hi);
    with g^k t_min >= lo every t in [t_min, 1] is in the band; ||O||_F^2 lies between lo^2 #{in band} and
    hi^2 #{s != 0}; a flat spectrum is in the band at 5 steps up to r = delta^-2 (delta of `newton_schulz_band`)."""
    from tensor_engine.torch_optim import orthogonalise
    band_lo, band_hi, growth = (float(SPECTRAL_ENTRY_SCALE.value(k)) for k in ("lo", "hi", "growth"))
    assert all(SPECTRAL_ENTRY_SCALE.value(k) == NEWTON_SCHULZ_BAND.value(k) for k in ("lo", "hi", "growth"))
    m, n, r = 40, 30, 30
    U, V = _semi_orthogonal(m, r, 21), _semi_orthogonal(n, r, 22)
    s = torch.logspace(-6, 0, r, dtype=torch.float64)
    s[0] = 0.0                                                # a zero singular value stays zero
    g = U @ torch.diag(s) @ V.T
    for k in range(1, 8):
        for eps in (0.0, 1e-7):
            O = orthogonalise(g, steps=k, eps=eps)
            out = torch.diag(U.T @ O @ V)                     # O = U diag(p^k(t)) V^T
            assert torch.allclose(U @ torch.diag(out) @ V.T, O, atol=1e-12)
            t = s / (s.norm() + eps)
            assert torch.allclose(out, _quintic(t, k), atol=1e-12)
            lo = torch.minimum(growth ** k * t, torch.full_like(t, band_lo))
            hi = torch.minimum(3.4445 ** k * t, torch.full_like(t, band_hi))
            assert torch.all(out >= lo - 1e-12) and torch.all(out <= hi + 1e-12)
            tmin = band_lo / growth ** k
            band = t >= tmin
            assert band.any() and not band.all()
            assert torch.all(out[band] >= band_lo - 1e-12) and torch.all(out[band] <= band_hi + 1e-12)
            frob = O.pow(2).sum().item()
            in_band = int(((s > 0) & (s >= tmin * (s.norm() + eps))).sum())
            assert band_lo ** 2 * in_band <= frob * (1 + 1e-12)
            assert frob <= band_hi ** 2 * int((s != 0).sum()) * (1 + 1e-12)
    # flat spectrum of rank r: t = r^-1/2, in the band after five steps for r <= delta^-2 (proved threshold)
    r_max = int(NEWTON_SCHULZ_BAND.value("delta") ** -2)
    assert growth ** 5 * r_max ** -0.5 >= band_lo
    for rank in (10 ** 3, 10 ** 5, r_max, 10 ** 7):
        out = _quintic(rank ** -0.5, 5)
        assert out <= 3.4445 ** 5 * rank ** -0.5 + 1e-12
        if rank <= r_max:
            assert band_lo <= out <= band_hi
    assert _quintic(1e-7 ** 0.5, 5) < 0.2                     # r = 1e7: far below 1 (exponent -rank/2 at fixed k)


def test_one_large_singular_value_does_not_make_the_update_polar_like():
    from tensor_engine.newton_schulz import (NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, newton_schulz_polynomial,
                                             spectrum_status)
    gain = NEWTON_SCHULZ[0] ** NEWTON_SCHULZ_STEPS
    linear_crossover = gain ** -1
    tail = linear_crossover / 100
    normalised = torch.full((32,), tail, dtype=torch.float64)
    normalised[0] = math.sqrt(1 - 31 * tail ** 2)
    assert normalised.max() > linear_crossover
    mapped = torch.tensor([newton_schulz_polynomial(float(t)) for t in normalised])
    assert 17 / 25 <= mapped[0] <= 121 / 100
    assert torch.all(mapped[1:] < 0.02)
    assert mapped.square().sum() < 2
    status = spectrum_status(normalised.numpy())
    assert not status.polar_like
    assert status.mapped_fraction == pytest.approx(1 / 32)


def test_marchenko_pastur_knee_and_nesterov_effective_sample_range():
    import numpy as np
    from tensor_engine.newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, orthogonalise, spectrum_status
    a, k = NEWTON_SCHULZ[0], NEWTON_SCHULZ_STEPS
    knee = a ** (2 * k)
    below, above = knee / 100, knee * 100
    q = 0.5
    lo, hi = (1 - math.sqrt(q)) ** 2, (1 + math.sqrt(q)) ** 2
    theta = np.linspace(0, math.pi, 10001)
    lam = lo + (hi - lo) * (1 - np.cos(theta)) / 2
    density = np.sqrt((hi - lam) * (lam - lo)) / (2 * math.pi * q * lam)
    weights = density * (hi - lo) * np.sin(theta) / 2
    below_status = spectrum_status(np.sqrt(lam / below), weights)
    above_status = spectrum_status(np.sqrt(lam / above), weights)
    assert below_status.mapped_fraction > 0.99
    assert below_status.effective_rank_fraction > 0.85
    assert above_status.mapped_fraction < 0.01
    assert below_status.effective_rank_fraction > above_status.effective_rank_fraction + 0.15

    mu, length, width = 0.95, 32, 64
    token_weights = torch.tensor(Orthogonal(momentum=mu).momentum_filter(None)(np.arange(length)), dtype=torch.float64)
    effective_per_batch = token_weights.square().sum().square() / token_weights.pow(4).sum()
    generator = torch.Generator().manual_seed(7)

    def mapped_status(batch):
        w = token_weights.repeat(batch)
        left = torch.randn(batch * length, width, generator=generator, dtype=torch.float64)
        right = torch.randn(batch * length, width, generator=generator, dtype=torch.float64)
        gradient = left.T @ (w[:, None] * right)
        singular = torch.linalg.svdvals(gradient)
        status = spectrum_status((singular / singular.square().sum().sqrt()).numpy())
        mapped = orthogonalise(gradient)
        mapped_singular = torch.linalg.svdvals(mapped)
        effective = mapped_singular.square().sum().square() / mapped_singular.pow(4).sum() / width
        return status, float(effective)

    (token_limited, token_effective), (well_sampled, sampled_effective) = mapped_status(1), mapped_status(16)
    assert effective_per_batch < width < 16 * effective_per_batch
    assert token_limited.mapped_fraction <= 0.55
    assert token_effective < 0.55
    assert well_sampled.mapped_fraction > 0.9
    assert sampled_effective > 0.8


def test_executed_soap_first_step_counts_rotated_entries():
    """`rotated_rank_one` (1): the executed SOAP step at t = 1 (`Rotated.execute`, its own
    eigenbases) has ||S||_F^2 = sum Phi(R)^2 <= #{R != 0}, R = QL^T G QR. For a rank-r G with distinct nonzero singular
    values these bases are paired singular bases, so R has r nonzero entries and ||S||_F^2 -> r as eps -> 0 (the rule's
    'spread' identity n_eff = fan_out^s_L fan_in^s_R gives s_L fan_out + s_R fan_in = log_N r). A flat spectrum
    (repeated singular value) lets `eigh` pick QL and QR independently inside the eigenspace: up to r^2 entries."""
    from tensor_engine.calculus import transform_named
    gen = torch.Generator().manual_seed(23)
    m, n = 7, 5
    for r in (1, 2, 3, 5):
        G = torch.randn(m, r, generator=gen, dtype=torch.float64) @ torch.randn(r, n, generator=gen, dtype=torch.float64)
        for eps in (1e-9, 1e-2, 1.0):
            state = {}
            S = transform_named("soap").execute(G, state, 1, (0.9, 0.99), eps)
            QL, QR = state["QL"], state["QR"]
            R = QL.T @ G @ QR
            phi = R / (R.abs() + eps)
            assert math.isclose(S.pow(2).sum().item(), phi.pow(2).sum().item(), rel_tol=1e-9, abs_tol=1e-12)
            assert math.isclose(R.pow(2).sum().item(), G.pow(2).sum().item(), rel_tol=1e-12)
            assert S.pow(2).sum().item() <= int((R.abs() > 1e-10).sum()) + 1e-6
        S = transform_named("soap").execute(G, {}, 1, (0.9, 0.99), 1e-9)
        assert abs(S.pow(2).sum().item() - r) < 1e-4
    # flat spectrum of rank r: G = U V^T, a repeated singular value; between r and r^2 rotated entries
    many, flat_eps = 0, 1e-9
    for r in (2, 3, 4):
        U, V = _semi_orthogonal(m, r, 30 + r), _semi_orthogonal(n, r, 40 + r)
        G = U @ V.T
        state = {}
        S = transform_named("soap").execute(G, state, 1, (0.9, 0.99), flat_eps)
        R = state["QL"].T @ G @ state["QR"]
        magnitude = R.abs()
        counted = magnitude > 1e-6
        count = int(counted.sum())
        assert r <= count <= r * r
        # Phi(R)^2 = (|R| / (|R| + eps))^2 lies within 2 eps / |R| of 1, and below min(1, (|R| / eps)^2) on the uncounted ones;
        # the rotated product S = QL Phi QR^T adds float64 round-off of (m + n) ulps per squared entry
        truncation = (2 * flat_eps / magnitude[counted]).sum() + ((magnitude[~counted] / flat_eps) ** 2).clamp(max=1.0).sum()
        roundoff = 2 * (m + n) * count * torch.finfo(torch.float64).eps
        assert abs(S.pow(2).sum().item() - count) <= truncation.item() + roundoff
        many = max(many, count - r)
    assert many > 0                                           # unpaired bases occur: more than r entries


def test_rank_one_sign_step_in_any_bases_and_one_sided():
    """`rotated_rank_one` (2), (3): a rank-one G in ANY orthogonal bases rotates to x y^T and its sign step is the
    rank-one (QL sign x)(QR sign y)^T with ||S||_F^2 = #{x != 0} #{y != 0}, acting on b as (QL sign x) ||y||_1;
    one-sided with the eigenbasis it is (a/|a|) sign(b)^T with ||S||_F^2 = #{b != 0}."""
    gen = torch.Generator().manual_seed(24)
    m, n = 6, 5
    a, b = torch.randn(m, generator=gen, dtype=torch.float64), torch.randn(n, generator=gen, dtype=torch.float64)
    G = torch.outer(a, b)
    QL, QR = _semi_orthogonal(m, m, 25), _semi_orthogonal(n, n, 26)        # generic (stale) bases
    x, y = QL.T @ a, QR.T @ b
    R = QL.T @ G @ QR
    assert torch.allclose(R, torch.outer(x, y), atol=1e-12)
    S = QL @ torch.sign(R) @ QR.T
    assert torch.allclose(S, torch.outer(QL @ torch.sign(x), QR @ torch.sign(y)), atol=1e-12)
    assert math.isclose(S.pow(2).sum().item(), m * n, rel_tol=1e-12)    # generic bases: dense, spread (1, 1)
    assert torch.allclose(S @ b, (QL @ torch.sign(x)) * y.abs().sum(), atol=1e-12)

    def sign_clean(M):
        return torch.sign(torch.where(M.abs() > 1e-12, M, torch.zeros_like(M)))

    # a basis containing a's direction on the left: x = |a| e_0, so the count is 1 * n
    QL0 = _frame(a, 27)
    S0 = QL0 @ sign_clean(QL0.T @ G @ QR) @ QR.T
    assert math.isclose(S0.pow(2).sum().item(), n, rel_tol=1e-9)
    # one-sided (no right rotation)
    S1 = QL0 @ sign_clean(QL0.T @ G)
    assert torch.allclose(S1, torch.outer(a / a.norm(), torch.sign(b)), atol=1e-12)
    assert math.isclose(S1.pow(2).sum().item(), n, rel_tol=1e-12)


def test_executed_adam_two_sided_regimes():
    """`adam_step_bound` (round 3) on the executed Adam (`Elementwise.execute`): the general bound is at
    most (1 - b1) / ((1 - b1/sqrt b2) sqrt(1 - b2)) at every step when b1^2 < b2; a constant gradient gives
    g / (|g| + eps) at every step; same-sign gradients in [g_min, g_max] give steps in
    [g_min / (g_max + eps), g_max / (g_min + eps)]."""
    from tensor_engine.calculus import transform_named
    for b1, b2 in ((0.9, 0.99), (0.9, 0.999), (0.0, 0.95), (0.5, 0.3)):
        assert b1 ** 2 < b2
        limit = (1 - b1) / ((1 - b1 / math.sqrt(b2)) * math.sqrt(1 - b2))
        for t in range(1, 200):
            bound = ((1 - b1) / (1 - b1 ** t) * math.sqrt((1 - b2 ** t) / (1 - b2))
                     * sum((b1 / math.sqrt(b2)) ** k for k in range(t)))
            assert bound <= limit * (1 + 1e-12)
    gen = torch.Generator().manual_seed(32)
    g = torch.randn(4, 5, generator=gen, dtype=torch.float64)
    for eps in (0.0, 1e-3, 0.5):
        state = {}
        for t in range(1, 30):
            u = transform_named("adam").execute(g, state, t, (0.9, 0.999), eps)
            assert torch.allclose(u, g / (g.abs() + eps), rtol=1e-9, atol=1e-12)
    gmin, gmax, eps = 0.5, 2.0, 0.1
    state = {}
    for t in range(1, 60):
        gt = gmin + (gmax - gmin) * torch.rand(4, 5, generator=gen, dtype=torch.float64)
        u = transform_named("adam").execute(gt, state, t, (0.9, 0.999), eps)
        assert torch.all(u >= gmin / (gmax + eps) - 1e-12) and torch.all(u <= gmax / (gmin + eps) + 1e-12)


# ----- ADAM_DAMPING's executed-op conjuncts (Ops.adamUpdate) on the shipped Elementwise -----------------------------

def _moments(grads, betas):
    """Per step: the shipped Elementwise's bias-corrected (m_hat, sqrt v_hat) over the rows of grads."""
    transform, state = Elementwise(), {}
    return [tuple(x.clone() for x in transform.moments(g.clone(), state, betas, 0.0)) for g in grads]


def _update(grads, betas, eps):
    """Execute the shipped elementwise Adam transform over one gradient history."""
    transform, state = Elementwise(), {}
    return torch.stack([transform.execute(g.clone(), state, t, betas, eps) for t, g in enumerate(grads, 1)])


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("c", [1e-3, 0.37, 1.0, 40.0])
def test_scaling_gradients_is_dividing_eps(seed, c):
    gen = torch.Generator().manual_seed(seed)
    grads = torch.randn(12, 7, generator=gen, dtype=torch.float64)
    betas, eps = (0.9, 0.95), 0.2
    scaled = _update(c * grads, betas, eps)
    divided = _update(grads, betas, eps / c)
    assert torch.allclose(scaled, divided, rtol=1e-12, atol=1e-14)
    # lr and eps scaled with the gradient: the raw step eta * update is exactly c times the unscaled one
    eta = 0.3
    assert torch.allclose(eta * c * _update(c * grads, betas, eps * c), c * eta * _update(grads, betas, eps),
                          rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("c", [1e-3, 0.05, 1.0])
def test_fixed_eps_update_is_linear_up_to_the_quadratic_remainder(seed, c):
    gen = torch.Generator().manual_seed(100 + seed)
    grads = torch.randn(10, 6, generator=gen, dtype=torch.float64)
    betas, eps = (0.9, 0.99), 0.5
    for update, (m_hat, root) in zip(_update(c * grads, betas, eps), _moments(grads, betas)):
        bound = (c / eps) ** 2 * m_hat.abs() * root
        assert ((update - c / eps * m_hat).abs() <= bound * (1 + 1e-12) + 1e-15).all()
