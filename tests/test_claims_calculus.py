"""Calculus claims (`tensor_engine/claims/calculus.py`): the transforms' entry and eps exponents come from them,
and the claims hold for the code torch executes.

(a) tests pass today: the claim's exponent reading equals what each transform computes, and the exact identities
    hold numerically for the executed optimizer code (`torch_optim`, `torch_precond`), CPU float64.
(b) tests marked ``# needs rule integration`` fail until `tensor_engine/calculus.py` reads its exponents from the
    claims (changing a claim's coefficient must change the transform's output)."""
import itertools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono, calculus
from tensor_engine.calculus import Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated
from tensor_engine.claims import (ADAM_DAMPING, ADAM_STEP_BOUND, AREAS, FLAT_SINGULAR_VALUE, GRAFT_NORM,
                                  GRAM_EIGENVALUE, KRONECKER_DAMPING, KRONECKER_RANK_ONE, KRONECKER_SINGULAR_MAP,
                                  ORTHOGONAL_DAMPING, RANK_ONE_FROBENIUS, ROTATED_RANK_ONE, SGD_MOMENTUM, SIGN_STEP,
                                  SPECTRAL_ENTRY_SCALE)

F = Fraction
ONE = Mono()
N = Mono.of(width=1)
GRADS = (ONE, Mono.of(width=-1), Mono.of(width=F(-1, 2), depth=-1), Mono.of(gradient=1))
FANS = ((ONE, N), (N, N), (N, ONE), (Mono.of(width=1, depth=F(1, 2)), Mono.of(width=F(1, 2))))
CALCULUS = AREAS["Calculus"]


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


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
    assert names == {"rank_one_frobenius", "spectral_entry_scale", "flat_singular_value", "gram_eigenvalue",
                     "kronecker_rank_one", "kronecker_singular_map", "adam_step_bound", "sign_step", "sgd_momentum",
                     "adam_damping", "orthogonal_damping", "kronecker_damping", "graft_norm", "rotated_rank_one"}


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
    assert Elementwise(power=2).eps(g, N, N) == _scalar(ADAM_DAMPING, grad=g) * 2     # Adafactor: eps1 added to v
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
    for e_left, e_right in ((0.25, 0.25), (0.5, 0.5), (0.25, 0.5)):
        e = e_left + e_right
        one = Kronecker(e_left, e_right)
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


@pytest.mark.parametrize("g,fans", list(itertools.product(GRADS, FANS)))
def test_rotated_and_grafted_entries_and_eps(g, fans):
    fi, fo = fans
    assert Rotated(True, True).entry(g, fi, fo) == _scalar(SPECTRAL_ENTRY_SCALE, sing=ONE, rank=ONE, fan_in=fi,
                                                           fan_out=fo)
    assert Rotated(True, True, rank="full").entry(g, fi, fo) == Orthogonal().entry(g, fi, fo)
    for norm, direction in ((Elementwise(), Kronecker()), (Identity(), Orthogonal()), (Elementwise(), Rotated())):
        graft = Grafted(norm, direction)
        assert graft.entry(g, fi, fo) == _scalar(GRAFT_NORM, norm_entry=norm.entry(g, fi, fo))
        frob = _scalar(RANK_ONE_FROBENIUS, entry=direction.entry(g, fi, fo), fan_in=fi, fan_out=fo)
        assert graft.eps(g, fi, fo) == _scalar(ORTHOGONAL_DAMPING, frob=frob)


# ---------------------------------------------------------------- (a) the claims hold for the executed code

def _seq(seed, steps, shape=(4, 5), scales=(1e-3, 1.0, 1e3)):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=gen, dtype=torch.float64) * scales[t % len(scales)] for t in range(steps)]


def test_executed_adam_step_obeys_the_bound():
    """`adam_step_bound`: |u_t| <= (1-b1)/(1-b1^t) sqrt((1-b2^t)/(1-b2)) sum_k (b1/sqrt b2)^k for the executed step,
    whatever the gradient scale (the sequence jumps over six orders of magnitude)."""
    from tensor_engine.torch_precond import chain_direction
    for b1, b2 in ((0.9, 0.99), (0.9, 0.999), (0.0, 0.95), (0.95, 0.9025)):
        state = {}
        for t, g in enumerate(_seq(0, 40), start=1):
            u = chain_direction("adam", g, state, t, (b1, b2), 1e-8)
            bound = ((1 - b1) / (1 - b1 ** t) * math.sqrt((1 - b2 ** t) / (1 - b2))
                     * sum((b1 / math.sqrt(b2)) ** k for k in range(t)))
            assert u.abs().max().item() <= bound * (1 + 1e-9), (b1, b2, t)
    # t = 1 is tight: the step is g / (|g| + eps), entries ~ +-1
    u = chain_direction("adam", _seq(1, 1)[0], {}, 1, (0.9, 0.99), 0.0)
    assert torch.allclose(u.abs(), torch.ones_like(u))


def test_executed_adam_and_lion_are_scale_free():
    """Degree-0 homogeneity (`adam_step_bound` scaling, `sign_step`): scaling every gradient by c and eps by c
    leaves the executed Adam step unchanged; Lion's sign step needs no eps."""
    from tensor_engine.torch_precond import chain_direction
    c = 7.5
    for kind in ("adam", "lion"):
        s1, s2 = {}, {}
        for t, g in enumerate(_seq(2, 12), start=1):
            u1 = chain_direction(kind, g, s1, t, (0.9, 0.99), 1e-3)
            u2 = chain_direction(kind, c * g, s2, t, (0.9, 0.99), 1e-3 * c)
            assert torch.allclose(u1, u2, rtol=1e-9, atol=1e-12), kind


def test_executed_sign_entries_are_unit():
    from tensor_engine.torch_precond import chain_direction
    state = {}
    for t, g in enumerate(_seq(3, 8), start=1):
        u = chain_direction("lion", g, state, t, (0.9, 0.99), 1e-8)
        assert set(u.abs().unique().tolist()) <= {0.0, 1.0}
        assert (u.abs() == 1).all()


def test_executed_sgd_momentum_is_linear_in_the_gradient():
    """`sgd_momentum`: m_t = sum_j b^(t-1-j) g_j, degree 1."""
    from tensor_engine.torch_precond import chain_direction
    b, c, gs = 0.9, 3.0, _seq(4, 10)
    state, state_c = {}, {}
    for t, g in enumerate(gs, start=1):
        u = chain_direction("sgd", g, state, t, (b, 0.99), 0.0)
        uc = chain_direction("sgd", c * g, state_c, t, (b, 0.99), 0.0)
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
    """`kronecker_rank_one`: the executed damped inverse roots (`torch_precond._inverse_root`) give
    L^-eL G R^-eR = (lambda + eps)^-(eL + eR) G with lambda = ||G||_F^2 for rank-one G."""
    from tensor_engine.torch_precond import _inverse_root
    gen = torch.Generator().manual_seed(8)
    a, b = torch.randn(7, generator=gen, dtype=torch.float64), torch.randn(5, generator=gen, dtype=torch.float64)
    G = torch.outer(a, b)
    lam = G.pow(2).sum().item()
    for eps in (1e-6, 0.3, 5.0):
        for e_left, e_right in ((0.25, 0.25), (0.5, 0.5), (0.25, 0.5)):
            Q = _inverse_root(G @ G.T, e_left, eps) @ G @ _inverse_root(G.T @ G, e_right, eps)
            assert torch.allclose(Q, (lam + eps) ** -(e_left + e_right) * G, rtol=1e-8), (eps, e_left, e_right)
            # damping must track lambda (degree 2): (c G, c^2 eps) gives c^(1 - 2e) Q
            c = 3.0
            Qc = (_inverse_root((c * G) @ (c * G).T, e_left, c * c * eps) @ (c * G)
                  @ _inverse_root((c * G).T @ (c * G), e_right, c * c * eps))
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


def test_grafting_keeps_the_norm_of_the_first_transform():
    """`graft_norm`: ||(||A||_F / ||B||_F) B||_F = ||A||_F."""
    gen = torch.Generator().manual_seed(10)
    A, B = (torch.randn(5, 7, generator=gen, dtype=torch.float64) for _ in range(2))
    assert math.isclose((A.norm() / B.norm() * B).norm().item(), A.norm().item(), rel_tol=1e-12)


# ---------------------------------------------------------------- (b) the transforms compute from the claims

def _patch(monkeypatch, name, claim, **coefs):
    monkeypatch.setattr(calculus, name, _with_terms(claim, _coefs(claim, **coefs)))


# needs rule integration
def test_identity_and_elementwise_entries_come_from_their_claims(monkeypatch):
    g = Mono.of(width=-1)
    _patch(monkeypatch, "SGD_MOMENTUM", SGD_MOMENTUM, grad=2)
    assert Identity().entry(g, N, N) == g * 2
    _patch(monkeypatch, "ADAM_STEP_BOUND", ADAM_STEP_BOUND, grad=1)
    assert Elementwise().entry(g, N, N) == g
    assert Elementwise(damped=False).entry(g, N, N) == ONE          # the sign claim is separate
    _patch(monkeypatch, "SIGN_STEP", SIGN_STEP, grad=1)
    assert Elementwise(damped=False).entry(g, N, N) == g
    _patch(monkeypatch, "ADAM_DAMPING", ADAM_DAMPING, grad=3)
    assert Elementwise().eps(g, N, N) == g * 3
    assert Elementwise(power=2).eps(g, N, N) == g * 6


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
    shampoo, full = Kronecker(0.25, 0.25), Kronecker(0.25, 0.25, rank="full")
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
    assert Rotated(True, True).entry(g, fi, fo) == -(fi + fo)           # r = 1 (ROTATED_RANK_ONE reading)
    assert Rotated(True, True, rank="full").entry(g, fi, fo) == fi.min(fo) - fi - fo
    monkeypatch.undo()
    _patch(monkeypatch, "GRAFT_NORM", GRAFT_NORM, norm_entry=2)
    graft = Grafted(Elementwise(), Orthogonal())
    assert graft.entry(g, fi, fo) == ONE                                 # Adam's entries are exponent 0 (times 2)
    graft = Grafted(Identity(), Orthogonal())
    assert graft.entry(g, fi, fo) == g * 2
    monkeypatch.undo()
    _patch(monkeypatch, "ORTHOGONAL_DAMPING", ORTHOGONAL_DAMPING, frob=2)
    assert graft.eps(g, fi, fo) == (Orthogonal().entry(g, fi, fo) + (fi + fo) / 2) * 2
