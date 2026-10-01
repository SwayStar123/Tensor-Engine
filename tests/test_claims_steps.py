"""Area Steps: one SGD step on a two-layer net (tensor_engine/claims/steps.py).

(a) the exact identities checked numerically against torch (autograd of the executed `torch_ops.linear`, float64):
    the one-step output change (`sgd_step_two_layer`), the W W^T dy moments (`transpose_reuse_action`), the
    correlation that breaks independence after one step (`sgd_step_correlation`), the sign of a rank-one gradient
    (`sign_rank_one_action`);
(b) the claims' exponent readings equal what the current rules compute (`rules.propagation_gain`, `update_gains`);
(c) changing a claim's coefficient changes the rule (rules.propagation_gain reads ``rules.TRANSPOSE_REUSE_ACTION``
    and ``rules.LINEAR_INIT_FORWARD``).
"""
from fractions import Fraction

import math

import pytest
import torch

from tensor_engine import Mono, rules, torch_ops
from tensor_engine.claims import (ALIGNED_UPDATE_ACTION, LINEAR_BACKWARD_RANDOM, LINEAR_INIT_FORWARD,
                                  SGD_STEP_CORRELATION, SGD_STEP_TWO_LAYER, SIGN_RANK_ONE_ACTION,
                                  SIGN_UPDATE_COHERENCE, TRANSPOSE_REUSE_ACTION)
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.graph import Graph
from tests.models import transformer

F = Fraction
DT = torch.float64


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


def _lin(x, w, k, transpose=False):
    return torch_ops.linear(x, w, 1, 1, factor=k, transpose=transpose)


# ----- (a) sgd_step_two_layer: the exact one-step change, against torch autograd -----------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sgd_step_two_layer_matches_autograd(seed):
    g = torch.Generator().manual_seed(seed)
    n, m, p = 7, 11, 5
    k1, k2, eta1, eta2 = 0.7, 1.3, 0.05, 0.11
    W1 = torch.randn(m, n, generator=g, dtype=DT, requires_grad=True)
    W2 = torch.randn(p, m, generator=g, dtype=DT, requires_grad=True)
    x = torch.randn(n, generator=g, dtype=DT)
    dy = torch.randn(p, generator=g, dtype=DT)
    h = _lin(x, W1, k1)
    y = _lin(h, W2, k2)
    (y * dy).sum().backward()            # dL/dy = dy
    # the gradients are the claimed rank-one VJPs (the HasDerivAt parts)
    u = _lin(dy, W2.detach(), k2, transpose=True)
    assert torch.allclose(W2.grad, torch.outer(dy, h.detach()) * k2, rtol=1e-12, atol=1e-12)
    assert torch.allclose(W1.grad, torch.outer(u, x) * k1, rtol=1e-12, atol=1e-12)
    with torch.no_grad():
        W1n, W2n = W1 - eta1 * W1.grad, W2 - eta2 * W2.grad
        y_new = _lin(_lin(x, W1n, k1), W2n, k2)
        h, y = h.detach(), y.detach()
        xx, hh, dyy = (x * x).sum(), (h * h).sum(), (dy * y).sum()
        claimed = (y - eta2 * (k2 ** 2 * hh * dy) - eta1 * (k1 ** 2 * xx * _lin(u, W2, k2))
                   + eta1 * eta2 * (k1 ** 2 * k2 ** 2 * xx * dyy * dy))
        assert torch.allclose(y_new, claimed, rtol=1e-12, atol=1e-12)
        assert torch.allclose((h * u).sum(), dyy, rtol=1e-12)       # <h, u> = <dy, y>
        # the first-order pieces are aligned update actions on the layer's own input (`aligned_update_action`)
        assert torch.allclose(_lin(h, W2.grad, k2), k2 ** 2 * hh * dy, rtol=1e-12)
        assert torch.allclose(_lin(x, W1.grad, k1), k1 ** 2 * xx * u, rtol=1e-12)


# ----- (a) transpose_reuse_action: E z, E |z|^2 and the contrast with an independent input ---------------

def test_transpose_reuse_moments_monte_carlo():
    """Gaussian W (mu4 = 3 s^4): E[z_i] = k^2 m s^2 dy_i and sum_i E[z_i^2] = k^4 m (m + p + 1) s^4 |dy|^2,
    against an input with the same second moments but independent of W: k^4 s^4 m p |dy|^2."""
    g = torch.Generator().manual_seed(0)
    p, m, k, s, draws = 3, 6, 0.8, 0.5, 200_000
    dy = torch.tensor([1.0, -2.0, 0.5], dtype=DT)
    W = torch.randn(draws, p, m, generator=g, dtype=DT) * s
    dx = torch.einsum("bpm,p->bm", W, dy) * k                    # linearT k W dy
    z = torch.einsum("bpm,bm->bp", W, dx) * k                    # linear k W dx
    dy2 = (dy * dy).sum()
    mean_claim = k ** 2 * m * s ** 2 * dy
    se = z.std(0) / math.sqrt(draws)
    assert ((z.mean(0) - mean_claim).abs() < 5 * se).all()
    second = (z * z).sum(1)
    second_claim = k ** 4 * m * ((m + p - 2) * s ** 4 + 3 * s ** 4) * dy2
    assert abs(second.mean() - second_claim) < 5 * second.std() / math.sqrt(draws)
    assert abs((dx * dx).mean(0) - k ** 2 * s ** 2 * dy2).max() < 0.02 * k ** 2 * s ** 2 * dy2
    X = torch.randn(draws, m, generator=g, dtype=DT) * (k * s * dy2.sqrt())   # independent, same second moments
    zi = torch.einsum("bpm,bm->bp", W, X) * k
    indep = (zi * zi).sum(1)
    assert abs(indep.mean() - k ** 4 * s ** 4 * m * p * dy2) < 5 * indep.std() / math.sqrt(draws)


def test_transpose_reuse_scaling_in_fan_in():
    """|W W^T dy| grows like m^2 / p + m in mean square (coherent: linear in m s^2 per coordinate), the CLT
    reading of an independent input only like m (`linear_init_forward`). Fixed p, s = 1, m = 64 .. 4096."""
    g = torch.Generator().manual_seed(1)
    p, reps = 16, 8
    dy = torch.randn(p, generator=g, dtype=DT)
    dy2 = (dy * dy).sum()
    ratios = []
    for m in [64, 256, 1024, 4096]:
        W = torch.randn(reps, p, m, generator=g, dtype=DT)
        z = torch.einsum("bpm,bqm,q->bp", W, W, dy)
        ms = (z * z).sum(1).mean()
        exact = m * (m + p + 1) * dy2                           # the claim with mu4 = 3 (Gaussian), k = s = 1
        assert abs(ms / exact - 1) < 0.15
        # the mean part: E z = m dy (coherent), relative error of the sample mean shrinks like sqrt(p / m)
        assert ((z.mean(0) / m - dy).norm() / dy.norm()) < 2 * math.sqrt(p / m) + 0.05
        ratios.append(ms / (m * p * dy2))                       # actual / CLT prediction for an independent input
    # the excess over the CLT prediction grows linearly in m (ratio ~ (m + p + 1) / p)
    for r, m in zip(ratios, [64, 256, 1024, 4096]):
        assert abs(r / ((m + p + 1) / p) - 1) < 0.15


# ----- (a) sgd_step_correlation: after one step W2 and layer 1's output are correlated ------------------

def test_sgd_step_correlation_monte_carlo():
    g = torch.Generator().manual_seed(2)
    n, m, p, draws = 4, 5, 3, 400_000
    k1, k2, eta1, s = 0.9, 1.1, 0.3, 0.7
    W1 = torch.randn(m, n, generator=g, dtype=DT)
    x = torch.randn(n, generator=g, dtype=DT)
    dy = torch.tensor([0.8, -1.2, 0.4], dtype=DT)
    W2 = torch.randn(draws, p, m, generator=g, dtype=DT) * s
    u = torch.einsum("bpm,p->bm", W2, dy) * k2                   # linearT k2 W2 dy
    G1 = torch.einsum("bm,n->bmn", u, x) * k1
    h_new = torch.einsum("bmn,n->bm", W1 - eta1 * G1, x) * k1
    xx = (x * x).sum()
    for i in range(p):
        prod = W2[:, i, :] * h_new                                 # W2_ij h'_j, all j
        claim = -(eta1 * k1 ** 2 * k2 * xx * s ** 2 * dy[i])
        assert ((prod.mean(0) - claim).abs() < 5 * prod.std(0) / math.sqrt(draws)).all()
        assert abs(claim) > 10 * (prod.std(0) / math.sqrt(draws)).max()   # clearly nonzero: not independent
    y2 = torch.einsum("bpm,bm->bp", W2, h_new) * k2
    claim = -(eta1 * k1 ** 2 * k2 ** 2 * xx * m * s ** 2 * dy)
    assert ((y2.mean(0) - claim).abs() < 5 * y2.std(0) / math.sqrt(draws)).all()


# ----- (a) sign_rank_one_action ----------------------------------------------------------------------------

def test_sign_rank_one_action():
    g = torch.Generator().manual_seed(3)
    a = torch.randn(6, generator=g, dtype=DT)
    b = torch.randn(9, generator=g, dtype=DT)
    b[2] = 0.0
    x = torch.randn(9, generator=g, dtype=DT)
    G = torch.outer(a, b)
    S = torch.sign(G)
    assert torch.equal(S, torch.outer(torch.sign(a), torch.sign(b)))
    k = 0.6
    assert torch.allclose(_lin(x, S, k), k * torch.sign(a) * (torch.sign(b) * x).sum(), rtol=1e-12)
    assert torch.allclose(_lin(b, S, k), k * torch.sign(a) * b.abs().sum(), rtol=1e-12)
    # Adam's first bias-corrected step (eps = 0) is sign(G) where G != 0
    b1, b2 = 0.9, 0.999
    m_hat, v_hat = (1 - b1) * G / (1 - b1), (1 - b2) * G * G / (1 - b2)
    nz = G != 0
    assert torch.allclose((m_hat / v_hat.sqrt())[nz], S[nz], rtol=1e-12)


# ----- (b) the exponent readings equal what the rules compute ------------------------------------------

FANS = [Mono.of(width=1), Mono.of(width=2), Mono.of(width=1, heads=1), Mono.of(width="1/2", depth=1), ONE,
        Mono.of(width=1, experts=-1)]


@pytest.mark.parametrize("fi", FANS)
@pytest.mark.parametrize("fo", FANS)
def test_transpose_reuse_claim_matches_propagation_gain(fi, fo):
    claimed = mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=ONE, fan_in=fi, fan_out=fo, dx=ONE, factor=ONE))
    assert rules.propagation_gain(fi, fo, rules.Assumptions()) == claimed               # 'spectral'
    # the CLT term alone is the 'independent' reading, = the init lemma's fan_in coefficient
    (clt,) = TRANSPOSE_REUSE_ACTION.exponent(sigma=ONE, fan_in=fi, fan_out=fo, dx=ONE, factor=ONE)[1:]
    assert rules.propagation_gain(fi, fo, rules.Assumptions(delta_propagation="independent")) == clt
    assert clt == fi * LINEAR_INIT_FORWARD.coef(0, "fan_in")
    # with the full reading (sigma, dx, factor)
    sigma, dx, k = Mono.of(width=F(-1, 2)), Mono.of(depth=F(-1, 3)), Mono.of(width=-1)
    full = mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=sigma, fan_in=fi, fan_out=fo, dx=dx, factor=k))
    assert full == sigma + rules.propagation_gain(fi, fo, rules.Assumptions()) + dx + k


def test_transpose_reuse_mean_is_the_coherent_term():
    """Backward through W (CLT over fan_out, `linear_backward_random`) then W acting on that change: the first
    (coherent) term gives 2 sigma + fan_in + dy + 2 factor, the exponent of the exact mean E z_i = k^2 m s^2 dy_i
    (an LLN sum over fan_in, the aligned gain fan_in of `aligned_update_action`)."""
    sigma, dy, k = Mono.of(width=F(-1, 2)), Mono.of(depth=F(1, 4)), Mono.of(depth=-1)
    for fi in FANS:
        for fo in FANS:
            (dx,) = LINEAR_BACKWARD_RANDOM.exponent(sigma=sigma, fan_out=fo, g=dy, factor=k)
            coherent = TRANSPOSE_REUSE_ACTION.exponent(sigma=sigma, fan_in=fi, fan_out=fo, dx=dx, factor=k)[0]
            assert coherent == sigma * 2 + fi * ALIGNED_UPDATE_ACTION.coef(0, "fan_in") + dy + k * 2


def test_spectral_gain_is_operator_norm_formula():
    """max(fi - fo/2, fi/2) = max(fi, fo)/2 + (fi - fo)/2 componentwise (the rule's docstring formula)."""
    for fi in FANS:
        for fo in FANS:
            claimed = mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=ONE, fan_in=fi, fan_out=fo, dx=ONE,
                                                               factor=ONE))
            assert claimed == fi.max(fo) / 2 + (fi - fo) / 2


def test_delta_rule_random_part_uses_spectral_gain():
    """rules.delta (linear, "local" channel): the random init part of W acting on an input change."""
    class Ctx:
        assumptions = rules.Assumptions()
        channel = "local"

        def factor(self, op):
            return Mono.of(width=-1)

        def emit(self, *args):
            pass

        def require_le(self, *args):
            pass

    sigma, x, dx = Mono.of(width=F(-1, 2)), ONE, Mono.of(width=F(-1, 3))
    for op in [o for o in transformer(n_layers=1).ops if o.kind == "linear"]:
        fi, fo = Graph.fans(op)
        got = rules.delta(op, [x], [dx], rules.ParamScales(sigma, None), Ctx())
        claimed = mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=sigma, fan_in=fi, fan_out=fo, dx=dx,
                                                           factor=Mono.of(width=-1)))
        assert got == [claimed], op.output.name


@pytest.mark.parametrize("fi", [f for f in FANS if all(e >= 0 for _, e in f.powers)])
def test_sign_rank_one_is_the_coherent_limit(fi):
    """One position (P_eff = 1): the sign update's gain is fan_in, = the aligned gain (for a fan_in that grows
    along every axis; with a shrinking axis the rule keeps the CLT term fan_in/2 as a second envelope piece)."""
    (claimed,) = SIGN_RANK_ONE_ACTION.exponent(fan_in=fi, x=ONE)
    assert rules.update_gains(fi, fi, "sign", ONE) == [claimed]
    assert rules.update_gains(fi, fi, "aligned") == [claimed]
    assert rules._prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=fi, positions=ONE)) == [claimed]


def test_deterministic_claims_have_no_reading():
    assert SGD_STEP_TWO_LAYER.terms == () and SGD_STEP_CORRELATION.terms == ()


# ----- (c) the rule takes its exponents from the claim ------------------------------------------------

def test_propagation_gain_uses_its_claim(monkeypatch):
    n, m = Mono.of(width=2), Mono.of(width=1)
    assert rules.propagation_gain(n, m, rules.Assumptions()) == n - m / 2
    changed = _with_terms(TRANSPOSE_REUSE_ACTION, (
        (("sigma", F(1)), ("fan_in", F(1)), ("fan_out", F(-1, 4)), ("dx", F(1)), ("factor", F(1))),
        (("sigma", F(1)), ("fan_in", F(1, 2)), ("dx", F(1)), ("factor", F(1)))))
    monkeypatch.setattr(rules, "TRANSPOSE_REUSE_ACTION", changed, raising=False)
    assert rules.propagation_gain(n, m, rules.Assumptions()) == n - m / 4


def test_independent_propagation_uses_init_claim(monkeypatch):
    n = Mono.of(width=2)
    changed = _with_terms(LINEAR_INIT_FORWARD, ((("sigma", F(1)), ("fan_in", F(1, 3)), ("x", F(1)),
                                                 ("factor", F(1))),))
    monkeypatch.setattr(rules, "LINEAR_INIT_FORWARD", changed)
    assert rules.propagation_gain(n, n, rules.Assumptions(delta_propagation="independent")) == n / 3
