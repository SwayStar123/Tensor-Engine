"""Area Pairing (tensor_engine/claims/pairing.py): each executed optimizer transform pairs positively with the gradient at
its first step, so the first step always decreases the loss to first order; with momentum, later steps need not.

The claims are lower bounds for the nondegeneracy workstream; none has an exponent reading and no rule reads them
(nothing to route, so there are no ``# needs rule integration`` tests). The tests check the exact identities on the
code torch executes (`Transform.execute`, `torch_ops.linear` + autograd), CPU float64.
"""
import itertools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (ADAM_FIRST_STEP_PAIRING, AREAS, BATCH_GRADIENT_IID, FIRST_STEP_DESCENT,
                                  GRAFTED_PAIRING, KRONECKER_PAIRING, MOMENTUM_LATE_STEP_NO_PAIRING,
                                  NEWTON_SCHULZ_BAND, ORTHOGONAL_PAIRING, ROTATED_PAIRING, SGD_PAIRING,
                                  SIGN_PAIRING, ZERO_GRADIENT_FIXED_POINT)
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.calculus import Chain, Kronecker, transform_named, with_settings
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.calculus import executed_transforms

DT = torch.float64
PAIRING = AREAS["Pairing"]
BETAS = (0.9, 0.99)


def _randn(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=DT)


def _inner(a, b) -> float:
    return (a * b).sum().item()


def _step1(kind, g, eps=1e-3, *, weight=None, **kw):
    return transform_named(kind, **kw).execute(g, {}, 1, BETAS, eps, weight=weight)


def test_every_claim_of_the_area_is_covered_here():
    assert {c.name for c in PAIRING.CLAIMS} == {
        "first_step_descent", "sgd_pairing", "gain_sgd_step", "sign_pairing", "adam_first_step_pairing",
        "momentum_late_step_no_pairing", "orthogonal_pairing", "kronecker_pairing", "rotated_pairing",
        "grafted_pairing", "zero_gradient_fixed_point", "batch_gradient_iid",
        "sphere_step_pairing", "sphere_step_no_pairing"}


def test_no_exponent_readings_and_shared_band_constants():
    """Lower bounds, not rules: no terms. Muon's band constants are NEWTON_SCHULZ_BAND's (single source)."""
    assert all(c.terms == () and c.lean_scaling is None for c in PAIRING.CLAIMS)
    assert ORTHOGONAL_PAIRING.value("lo") == NEWTON_SCHULZ_BAND.value("lo")
    assert ORTHOGONAL_PAIRING.value("delta") == NEWTON_SCHULZ_BAND.value("delta")


# ------------------------------------------------------------------------------------------ one linear op

def test_first_step_descent_on_the_executed_linear_op():
    """`first_step_descent`: autograd's weight gradient is G = k sum_q delta_q x_q^T; the output change under
    W - eta D is exactly -eta linear(D); d/d eta L(W - eta D) at 0 equals -<G, D>, and for every executed transform
    at step 1 that is negative (descent)."""
    P, m, n, k = 7, 5, 6, 0.37
    x, W = _randn(P, n, seed=1), _randn(m, n, seed=2)
    c = _randn(P, m, seed=3)

    def loss(w):
        return (torch.tanh(torch_ops.linear(x, w, 1, 1, factor=k)) * c).sum()

    Wg = W.clone().requires_grad_(True)
    y = torch_ops.linear(x, Wg, 1, 1, factor=k)
    y.retain_grad()
    out = (torch.tanh(y) * c).sum()
    out.backward()
    G, delta = Wg.grad, y.grad
    assert torch.allclose(G, k * delta.T @ x, rtol=1e-12)
    D = _randn(m, n, seed=4)
    eta = 0.3
    assert torch.allclose(torch_ops.linear(x, W - eta * D, 1, 1, factor=k),
                          torch_ops.linear(x, W, 1, 1, factor=k) - eta * torch_ops.linear(x, D, 1, 1, factor=k))
    assert math.isclose(_inner(delta, torch_ops.linear(x, D, 1, 1, factor=k)), _inner(G, D), rel_tol=1e-12)
    h = 1e-6
    for kind in tuple(t.name for t in executed_transforms()):
        D = _step1(kind, G, weight=W)
        slope = (loss(W - h * D) - loss(W + h * D)).item() / (2 * h)       # d/d eta L(W - eta D)
        assert math.isclose(slope, -_inner(G, D), rel_tol=1e-6), kind
        assert _inner(G, D) > 0, kind


# ------------------------------------------------------------------------------------------ per transform

def test_sgd_pairing():
    G = [_randn(4, 6, seed=s) for s in range(5)]
    u = transform_named("sgd").execute(G[0], {}, 1, (0.9, 0.99), 0.0)
    assert math.isclose(_inner(G[0], u), G[0].pow(2).sum().item(), rel_tol=1e-14)
    state = {}
    for t, g in enumerate(G, start=1):                                        # b = 0: every step
        u = transform_named("sgd").execute(g, state, t, (0.0, 0.99), 0.0)
        assert math.isclose(_inner(g, u), g.pow(2).sum().item(), rel_tol=1e-14)


def test_gain_sgd_step_on_the_executed_norm():
    """`gain_sgd_step`: autograd's gradient of the executed norm's gain w = k g is k delta x_hat, an SGD step changes the
    output by exactly -eta k^2 delta x_hat^2, and with delta independent of x_hat (a product of empirical laws)
    E[change^2] = eta^2 k^4 E delta^2 E x_hat^4 >= eta^2 k^4 E delta^2 (E x_hat^2)^2."""
    n, k, eta = 8, 0.7, 0.3
    x, g, c = _randn(n, seed=1), 1 + 0.1 * _randn(n, seed=2), _randn(n, seed=3)
    gv = g.clone().requires_grad_(True)
    y = torch_ops.norm(x, (-1,), k * gv)
    y.retain_grad()
    (torch.tanh(y) * c).sum().backward()
    delta, x_hat = y.grad, torch_ops.norm(x, (-1,))
    assert torch.allclose(gv.grad, k * delta * x_hat, rtol=1e-12)
    change = torch_ops.norm(x, (-1,), k * (g - eta * gv.grad)) - torch_ops.norm(x, (-1,), k * g)
    assert torch.allclose(change, -eta * k ** 2 * delta * x_hat ** 2, rtol=1e-10, atol=1e-14)
    deltas, x_hats = _randn(200, seed=4), torch_ops.norm(_randn(300, n, seed=5), (-1,))[:, 0]
    second = (eta * k ** 2 * deltas[:, None] * x_hats[None, :] ** 2).pow(2).mean().item()
    assert math.isclose(second, eta ** 2 * k ** 4 * deltas.pow(2).mean().item() * x_hats.pow(4).mean().item(),
                        rel_tol=1e-12)
    assert second >= eta ** 2 * k ** 4 * deltas.pow(2).mean().item() * x_hats.pow(2).mean().item() ** 2


def test_sign_pairing():
    """Lion step 1 (and every step with b1 = 0) pairs as ||G||_1 >= ||G||_F."""
    G = _randn(5, 7, seed=6)
    G[0, 0] = 0.0
    u = _step1("lion", G)
    assert math.isclose(_inner(G, u), G.abs().sum().item(), rel_tol=1e-14)
    assert G.abs().sum() >= G.norm()
    state = {}
    for t in range(1, 6):
        g = _randn(5, 7, seed=10 + t)
        u = transform_named("lion").execute(g, state, t, (0.0, 0.99), 0.0)
        assert math.isclose(_inner(g, u), g.abs().sum().item(), rel_tol=1e-14)


@pytest.mark.parametrize("eps", [0.0, 1e-3, 0.5, 3.0])
def test_adam_first_step_pairing(eps):
    G = _randn(6, 5, seed=7)
    if eps > 0:                                    # zero entries: charged nothing (eps = 0 would give torch 0/0 = NaN)
        G[1, :3] = 0.0
    u = _step1("adam", G, eps=eps)
    assert torch.allclose(u, G / (G.abs() + eps), rtol=1e-12)
    pair = _inner(G, u)
    assert pair > 0
    nnz, l1 = (G != 0).sum().item(), G.abs().sum().item()
    assert pair >= l1 ** 2 / (l1 + nnz * eps) * (1 - 1e-12)                  # Cauchy-Schwarz over the nonzero entries
    assert l1 ** 2 / (l1 + nnz * eps) >= l1 - nnz * eps                     # dominates the subtraction bound
    small = G * 1e-3 * eps                                                   # every |g| < eps: l1 - nnz eps < 0
    if eps > 0:
        s1, n1 = small.abs().sum().item(), (small != 0).sum().item()
        assert s1 - n1 * eps < 0 < s1 ** 2 / (s1 + n1 * eps) * (1 - 1e-12) <= _inner(small, _step1("adam", small, eps=eps))
    big = (G.abs() >= eps) & (G != 0)
    assert (u.abs()[big] >= 0.5 - 1e-12).all()
    assert ((G * u)[big] >= G.abs()[big] / 2 - 1e-12).all()


def test_adam_without_momentum_pairs_at_every_step():
    """b1 = 0: every step pairs entrywise, whatever the past second moments."""
    state = {}
    for t in range(1, 30):
        g = _randn(4, 4, seed=20 + t) * (1e3 if t % 7 == 0 else 1.0)
        u = transform_named("adam").execute(g, state, t, (0.0, 0.99), 1e-8)
        assert ((g * u) > 0).all(), t


def test_executed_muon_pairing_band():
    """`orthogonal_pairing`: the executed Newton-Schulz pairs strictly positively; with every singular value above
    delta (||s|| + eps) it pairs at least lo ||G||_* (lo, delta from `newton_schulz_band`); the exact polar factor
    pairs as the nuclear norm >= ||G||_F."""
    lo, delta = float(ORTHOGONAL_PAIRING.value("lo")), float(ORTHOGONAL_PAIRING.value("delta"))
    for (m, n), seed in itertools.product(((6, 9), (9, 6), (8, 8)), range(3)):
        G = _randn(m, n, seed=30 + seed)
        U, s, Vh = torch.linalg.svd(G, full_matrices=False)
        nuclear = s.sum().item()
        assert math.isclose(_inner(G, U @ Vh), nuclear, rel_tol=1e-12)
        assert nuclear >= G.norm().item()
        eps = 1e-7
        assert (s >= delta * (s.norm() + eps)).all()                          # the band hypothesis holds here
        pair = _inner(G, orthogonalise(G, eps=eps))
        assert pair >= lo * nuclear
    # ill-conditioned and low-rank G: outside the band hypothesis, still strictly positive
    a, b = _randn(7, 3, seed=40), _randn(3, 5, seed=41)
    for G in (a @ b, a @ torch.diag(torch.tensor([1.0, 1e-4, 1e-8], dtype=DT)) @ b, torch.outer(a[:, 0], b[0])):
        assert _inner(G, orthogonalise(G, eps=1e-7)) > 0
    # Muon's executed step 1 (Nesterov input (1 + mu) G)
    G = _randn(6, 9, seed=42)
    assert _inner(G, _step1("muon", G, eps=1e-7)) > 0


def _clamped_root(stat, e, eps):
    """cfc(x -> max(x + eps, eps)^-e) of a symmetric matrix, by eigendecomposition (the claim's form)."""
    vals, vecs = torch.linalg.eigh(stat)
    return (vecs * torch.clamp(vals + eps, min=eps).pow(-e)) @ vecs.T


def test_executed_shampoo_pairing():
    """`kronecker_pairing`: `_inverse_root` is the clamped damped root cfc; Shampoo's executed step 1 is
    P_L G P_R with positive-definite P's, so it pairs strictly positively (full-rank and rank-deficient G)."""
    a, b = _randn(6, 2, seed=50), _randn(2, 4, seed=51)
    for G in (_randn(6, 4, seed=52), a @ b, torch.outer(a[:, 0], b[0])):
        for e_left, e_right, eps in ((0.25, 0.25, 1e-3), (0.5, 0.5, 0.1), (0.25, 0.5, 2.0)):
            PL, PR = _clamped_root(G @ G.T, e_left, eps), _clamped_root(G.T @ G, e_right, eps)
            assert torch.allclose(Kronecker.inverse_root(G @ G.T, e_left, eps), PL, rtol=1e-9, atol=1e-12)
            assert (torch.linalg.eigvalsh(PL) > 0).all() and (torch.linalg.eigvalsh(PR) > 0).all()
            u = _step1("shampoo", G, eps=eps, e_left=Fraction(e_left), e_right=Fraction(e_right))
            assert torch.allclose(u, PL @ G @ PR, rtol=1e-8, atol=1e-12)
            assert _inner(G, u) > 0


def test_executed_soap_pairing():
    """`rotated_pairing`: the executed SOAP step 1 pairs as sum R^2 / (|R| + eps) for its own (eigh) bases,
    which is >= ||G||_F - m n eps and > 0."""
    a, b = _randn(6, 2, seed=60), _randn(2, 5, seed=61)
    for G, eps in itertools.product((_randn(6, 5, seed=62), a @ b), (1e-6, 0.1, 1.0)):
        state = {}
        u = transform_named("soap").execute(G, state, 1, BETAS, eps)
        QL, QR = state["QL"], state["QR"]
        R = QL.T @ G @ QR
        expected = (R.pow(2) / (R.abs() + eps)).sum().item()
        assert math.isclose(_inner(G, u), expected, rel_tol=1e-9)
        assert _inner(G, u) >= G.norm().item() - G.numel() * eps - 1e-9
        assert _inner(G, u) > 0


def test_grafted_pairing():
    G, A, B = (_randn(4, 5, seed=70 + i) for i in range(3))
    for eps in (0.0, 0.3):
        c = A.norm() / (B.norm() + eps)
        assert math.isclose(_inner(G, c * B), c.item() * _inner(G, B), rel_tol=1e-12)
        assert (_inner(G, c * B) > 0) == (_inner(G, B) > 0)
        assert (_inner(G, -c * B) > 0) == (_inner(G, -B) > 0)


# ------------------------------------------------------------------------------------------ the limits

def _late_step_hypotheses(transform) -> bool:
    """The claim's filter hypotheses: positive weights now and one step back, the zero-state run the filter's own."""
    h = transform.momentum_filter(BETAS)
    return h(0) > 0 and h(1) > 0 and transform.zero_state_term(BETAS) is None


MOMENTUM = tuple(t for t in (with_settings(t, momentum=0.95) for t in executed_transforms()) if _late_step_hypotheses(t))


@pytest.mark.parametrize("transform", MOMENTUM, ids=lambda t: t.name)
def test_momentum_late_step_does_not_pair(transform):
    """`momentum_late_step_no_pairing` (risk R5) executed on every transform whose filter meets its hypotheses (strict
    pairing is each step's own claim): g_0 = G, g_1 = -c G with c = h1 / (2 h0) read from the transform's
    `momentum_filter` (so the filter's weights are those of the executed step input, e.g. Nesterov's 1 + mu and mu^2)
    moves the second step against the current gradient."""
    G, weight = _randn(5, 4, seed=80), _randn(5, 4, seed=81)
    h = transform.momentum_filter(BETAS)
    c = h(1) / (2 * h(0))
    state = {}
    transform.execute(G, state, 1, BETAS, 1e-8, weight=weight)
    assert _inner(-c * G, transform.execute(-c * G, state, 2, BETAS, 1e-8, weight=weight)) < 0


def test_zero_gradient_is_a_fixed_point_of_every_executor():
    """`zero_gradient_fixed_point`: every executed direction is 0 at zero state and zero gradient (eps > 0); with
    eps = 0 torch's 0/0 gives NaN for Adam / Muon / SOAP (every executed config has eps > 0)."""
    g = torch.zeros(4, 3, dtype=DT)
    weight = _randn(4, 3, seed=5)
    for kind in tuple(t.name for t in executed_transforms()):
        state = {}
        for t in range(1, 4):
            u = transform_named(kind).execute(g, state, t, BETAS, 1e-8, weight=weight)
            assert torch.equal(u, torch.zeros_like(u)), kind
    assert torch.isnan(_step1("adam", g, eps=0.0, weight=weight)).all()
    assert torch.isnan(orthogonalise(g, eps=0.0)).all()


def _zero_layers_backward(W1, W2, t):
    """One backward pass of y = W2 relu(W1 x) at W1 = W2 = 0: asserts the zero gradients, upstream gradient included."""
    xin = _randn(8, 5, seed=90).requires_grad_(True)
    y = torch_ops.linear(torch.relu(torch_ops.linear(xin, W1, 1, 1, factor=0.5)), W2, 1, 1, factor=2.0)
    ((y - _randn(8, 3, seed=91)) ** 2).sum().backward()
    assert torch.equal(W1.grad, torch.zeros_like(W1)) and torch.equal(W2.grad, torch.zeros_like(W2)), t
    assert torch.equal(xin.grad, torch.zeros_like(xin)), t


@pytest.mark.parametrize("kind", [k for k in tuple(t.name for t in executed_transforms()) if not transform_named(k).weight_relative])
def test_two_zero_layers_never_train(kind):
    """The deadlock: y = W2 relu(W1 x) with W1 = W2 = 0, no biases: autograd's gradients are exactly zero, so no
    executor ever moves them (with weight decay too), and the gradient passed upstream is zero."""
    W1 = torch.zeros(6, 5, dtype=DT, requires_grad=True)
    W2 = torch.zeros(3, 6, dtype=DT, requires_grad=True)
    states = ({}, {})
    for t in range(1, 5):
        _zero_layers_backward(W1, W2, t)
        with torch.no_grad():
            for W, state in zip((W1, W2), states):
                u = transform_named(kind).execute(W.grad, state, t, BETAS, 1e-8, weight=W)
                W.sub_(0.1 * (u + 0.01 * W))
                W.grad = None
        assert torch.equal(W1, torch.zeros_like(W1)) and torch.equal(W2, torch.zeros_like(W2))


@pytest.mark.parametrize("kind", [k for k in tuple(t.name for t in executed_transforms()) if transform_named(k).weight_relative])
def test_weight_relative_kinds_refuse_the_two_zero_layers(kind):
    """The same deadlock for a weight-relative step: its size is relative to the weight, so a zero weight at the
    first step is refused instead of silently staying at zero."""
    W1 = torch.zeros(6, 5, dtype=DT, requires_grad=True)
    W2 = torch.zeros(3, 6, dtype=DT, requires_grad=True)
    _zero_layers_backward(W1, W2, 1)
    for W in (W1, W2):
        with pytest.raises(UnsupportedMeasurementError, match="zero weight at its first step"):
            transform_named(kind).execute(W.grad, {}, 1, BETAS, 1e-8, weight=W)


def test_batch_gradient_iid_exact_on_a_finite_law():
    """`batch_gradient_iid`: E||sum_p delta_p x_p^T||_F^2 = P sum s + P (P - 1) sum mu^2, computed exactly over the
    product of a finite law (P iid samples, each uniform over K atoms)."""
    K, P, m, n = 3, 3, 2, 4
    deltas, xs = _randn(K, m, seed=95) + 0.3, _randn(K, n, seed=96) - 0.2
    prods = torch.einsum("ki,kj->kij", deltas, xs)                            # atom k: delta_k x_k^T
    mu, s = prods.mean(0), prods.pow(2).mean(0)
    total = 0.0
    for atoms in itertools.product(range(K), repeat=P):
        total += prods[list(atoms)].sum(0).pow(2).sum().item()
    lhs = total / K ** P
    rhs = P * s.sum().item() + P * (P - 1) * mu.pow(2).sum().item()
    assert math.isclose(lhs, rhs, rel_tol=1e-12)
    assert math.isclose(s.sum().item(), (deltas.pow(2).sum(1) * xs.pow(2).sum(1)).mean().item(), rel_tol=1e-12)


# ------------------------------------------------------------------------------------------ sphere steps

def _tangent(G, W, per):
    """P_T G per sphere: the whole matrix (per = "matrix") or each row (per = "row")."""
    if per == "row":
        return G - (G * W).sum(1, keepdim=True) / W.pow(2).sum(1, keepdim=True) * W
    return G - (G * W).sum() / W.pow(2).sum() * W


def _sphere_dL(direction, per, step, W0, G, lr=1e-6):
    """The real EngineOptimizer (sphere=True) on the linear loss <G, W>: (observed change, -lr <P_T G, u>)."""
    from tensor_engine.torch_optim import EngineOptimizer
    W = torch.nn.Parameter(W0.clone())
    opt = EngineOptimizer([{"optimizer": Chain(transform_named(direction)), "betas": (0.9, 0.99), "params": [W], "lr": lr, "direction": direction, "sphere": True,
                            "per": per,
                            "step": step, "out_ndim": 1, "eps": 1e-12}])
    u = transform_named(direction, momentum=opt.defaults["momentum"]).execute(G, {}, 1, opt.param_groups[0]["betas"], 1e-12)
    if step == "normalized":
        norms = W0.norm(dim=1, keepdim=True) if per == "row" else W0.norm()
        u = u * norms / (u.norm(dim=1, keepdim=True) if per == "row" else u.norm())
    W.grad = G.clone()
    before = _inner(G, W.detach())
    opt.step()
    return _inner(G, W.detach()) - before, -lr * _inner(_tangent(G, W0, per), u)


@pytest.mark.parametrize("direction", ["sgd", "adam", "lion", "muon"])
@pytest.mark.parametrize("per,step", [("row", "raw"), ("matrix", "normalized"), ("matrix", "raw")])
def test_sphere_step_first_order_change_is_the_tangent_pairing(direction, per, step):
    """`sphere_step_pairing`: the executed step + retraction changes the loss by -lr <P_T G, u> to first order."""
    W0, G = _randn(4, 6, seed=100), _randn(4, 6, seed=101)
    observed, predicted = _sphere_dL(direction, per, step, W0, G)
    assert math.isclose(observed, predicted, rel_tol=1e-4), (observed, predicted)
    if direction == "sgd" and step == "raw":                  # u = G: <P_T G, G> = ||P_T G||^2 > 0, descent
        assert predicted < 0


@pytest.mark.parametrize("direction,per,step", [("adam", "row", "raw"), ("adam", "matrix", "normalized"),
                                                ("lion", "row", "raw"), ("muon", "matrix", "normalized")])
def test_sphere_step_no_pairing_counterexample(direction, per, step):
    """`sphere_step_no_pairing`: W = diag(1, 1/2), G = diag(1, 1/10) (row form: (1, 1/2), (1, 1/10)): sign / Adam /
    Lion / Muon steps ASCEND on the sphere, SGD descends; P_T G = diag(4/25, -8/25)."""
    if per == "row":
        W0, G = torch.tensor([[1.0, 0.5]], dtype=DT), torch.tensor([[1.0, 0.1]], dtype=DT)
    else:
        W0, G = torch.diag(torch.tensor([1.0, 0.5], dtype=DT)), torch.diag(torch.tensor([1.0, 0.1], dtype=DT))
        assert torch.allclose(_tangent(G, W0, per), torch.diag(torch.tensor([4 / 25, -8 / 25], dtype=DT)))
    observed, predicted = _sphere_dL(direction, per, step, W0, G)
    assert observed > 0 and predicted > 0, (observed, predicted)
    observed_sgd, _ = _sphere_dL("sgd", per, step, W0, G)
    assert observed_sgd < 0
