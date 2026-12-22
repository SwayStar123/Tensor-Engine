"""Area Steps: one SGD step on a two-layer net (tensor_engine/claims/steps.py).

(a) the exact identities checked numerically against torch (autograd of the executed `torch_ops.linear`, float64):
    the one-step output change (`sgd_step_two_layer`), the W W^T dy moments (`transpose_reuse_action`), the
    correlation that breaks independence after one step (`sgd_step_correlation`), the sign of a rank-one gradient
    (`sign_rank_one_action`);
(b) the claims' exponent readings equal what the current rules compute (`rules.propagation_gain`, `update_gains`);
(c) changing a claim's coefficient changes the rule (rules.propagation_gain reads ``rules.PROPAGATION_SPLIT``
    and ``rules.LINEAR_INIT_FORWARD``);
(d) round 3: which input changes attain the spectral gain (`transpose_reuse_mixed`: backprop part + independent part,
    exact moments) and the gain bound for an input change with any dependence on W (`transpose_reuse_upper`).
"""
import dataclasses
from fractions import Fraction

import math

import pytest
import torch

from tensor_engine import Mono, Propagation, rules, torch_ops
from tensor_engine.claims import (ALIGNED_UPDATE_ACTION, LINEAR_BACKWARD_RANDOM, LINEAR_INIT_FORWARD,
                                  PROPAGATION_SPLIT, PROPAGATION_ZDOT, SGD_STEP_CORRELATION, SGD_STEP_TWO_LAYER,
                                  SIGN_RANK_ONE_ACTION, SIGN_UPDATE_COHERENCE, TRANSPOSE_REUSE_ACTION)
from tensor_engine.exponents import ONE, mono_max
from tensor_engine.model_zoo.models import transformer
from tests import bands
from tests.patching import patch_claim

F = Fraction
DT = torch.float64


def _with_terms(claim, terms):
    return dataclasses.replace(claim, terms=terms)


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
    tests = p + 1 + m + 1                                        # the banded asserts below
    band = torch.tensor([bands.mean(z[:, i].numpy(), tests) for i in range(p)], dtype=DT)
    assert ((z.mean(0) - mean_claim).abs() < band).all()
    second = (z * z).sum(1)
    second_claim = k ** 4 * m * ((m + p - 2) * s ** 4 + 3 * s ** 4) * dy2
    assert abs(second.mean() - second_claim) < bands.mean(second.numpy(), tests)
    dx_claim = k ** 2 * s ** 2 * dy2                             # each dx coordinate is Gaussian
    assert abs((dx * dx).mean(0) - dx_claim).max() < dx_claim * bands.second_moment_rel(draws, 3, tests)
    X = torch.randn(draws, m, generator=g, dtype=DT) * (k * s * dy2.sqrt())   # independent, same second moments
    zi = torch.einsum("bpm,bm->bp", W, X) * k
    indep = (zi * zi).sum(1)
    assert abs(indep.mean() - k ** 4 * s ** 4 * m * p * dy2) < bands.mean(indep.numpy(), tests)


def test_transpose_reuse_scaling_in_fan_in():
    """|W W^T dy| grows like m^2 / p + m in mean square (coherent: linear in m s^2 per coordinate), the CLT
    reading of an independent input only like m (`linear_init_forward`). Fixed p, s = 1, m = 64 .. 4096."""
    g = torch.Generator().manual_seed(1)
    p, reps = 16, 64
    dy = torch.randn(p, generator=g, dtype=DT)
    dy2 = (dy * dy).sum()
    ratios, bands_rel = [], []
    sizes = [64, 256, 1024, 4096]
    for m in sizes:
        W = torch.randn(reps, p, m, generator=g, dtype=DT)
        z = torch.einsum("bpm,bqm,q->bp", W, W, dy)
        ms = (z * z).sum(1).mean()
        exact = m * (m + p + 1) * dy2                           # the claim with mu4 = 3 (Gaussian), k = s = 1
        # the independent draws are the reps; the ratio below is the same statistic, so it shares the band
        bands_rel.append(bands.mean_rel((z * z).sum(1).numpy(), exact, tests=len(sizes)))
        assert abs(ms / exact - 1) < bands_rel[-1]
        # the mean part: E z = m dy (coherent), relative error of the sample mean shrinks like sqrt(p / m)
        assert ((z.mean(0) / m - dy).norm() / dy.norm()) < 2 * math.sqrt(p / m) + 0.05
        ratios.append(ms / (m * p * dy2))                       # actual / CLT prediction for an independent input
    # the excess over the CLT prediction grows linearly in m (ratio ~ (m + p + 1) / p)
    for r, m, band in zip(ratios, sizes, bands_rel):
        assert abs(r / ((m + p + 1) / p) - 1) < band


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
    # the whole change built (share 0): the attained reading of `transpose_reuse_action`, the operator-norm bound
    assert rules.propagation_gain(fi, fo, ONE) == claimed
    # nothing built: the CLT term alone, = the init lemma's fan_in coefficient
    (clt,) = TRANSPOSE_REUSE_ACTION.exponent(sigma=ONE, fan_in=fi, fan_out=fo, dx=ONE, factor=ONE)[1:]
    assert rules.propagation_gain(fi, fo, None) == clt
    assert clt == fi * LINEAR_INIT_FORWARD.coef(0, "fan_in")
    # with the full reading (sigma, dx, factor)
    sigma, dx, k = Mono.of(width=F(-1, 2)), Mono.of(depth=F(-1, 3)), Mono.of(width=-1)
    full = mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=sigma, fan_in=fi, fan_out=fo, dx=dx, factor=k))
    assert full == sigma + rules.propagation_gain(fi, fo, ONE) + dx + k


@pytest.mark.parametrize("fi", FANS)
@pytest.mark.parametrize("fo", FANS)
@pytest.mark.parametrize("share", [ONE, Mono.of(width="-1/4"), Mono.of(depth="-1"), Mono.of(width="-2", depth="-1/2")])
def test_split_is_max_of_clt_gain_on_the_change_and_coherent_gain_on_the_built_part(fi, fo, share):
    """exponent(W dx) = max(CLT gain + |dx|, coherent gain + |built part|), the built part of size dx + share."""
    sigma, dx, k = Mono.of(width=F(-1, 2)), Mono.of(depth=F(-1, 3)), Mono.of(width=-1)
    built = dx + share
    expected = sigma + k + mono_max([fi / 2 + dx, fi - fo / 2 + built])
    got = sigma + rules.propagation_gain(fi, fo, share) + dx + k
    assert got == expected
    # the split's two terms are the claim's, in order: coherent (built part), CLT (the change)
    assert PROPAGATION_SPLIT.exponent(sigma=sigma, fan_in=fi, fan_out=fo, dx=dx, factor=k, share=share) == [
        sigma + fi - fo / 2 + dx + k + share, sigma + fi / 2 + dx + k]
    # a built part no larger than the change can only lower the gain, to the CLT term at the least
    assert (fi * LINEAR_INIT_FORWARD.coef(0, "fan_in")).le(rules.propagation_gain(fi, fo, share))
    assert rules.propagation_gain(fi, fo, share).le(rules.propagation_gain(fi, fo, ONE))


def test_propagation_refuses_a_built_part_larger_than_the_change():
    width, depth = Mono.of(width=1), Mono.of(depth=1)
    with pytest.raises(ValueError, match="default.*width=1"):
        Propagation(default=width)  # fixed fan-in, widening fan-out would miss the built part's CLT term
    with pytest.raises(ValueError, match="read.*depth=.*width="):
        Propagation((("read", width.min(depth)),))  # zero on both axes, positive on a joint ray
    clean = Propagation((("read", -width.max(depth)),), default=-width)
    assert clean.share("read") == -width.max(depth) and clean.share("other") == -width


def test_without_the_core_a_monomial_share_is_checked_and_an_envelope_refused(monkeypatch):
    from tensor_engine import core
    width, depth = Mono.of(width=1), Mono.of(depth=1)
    monkeypatch.setattr(core, "_LIB", None)
    assert Propagation(default=Mono()).share("x") == Mono() and Propagation(default=-width).share("x") == -width
    with pytest.raises(ValueError, match="cannot verify"):
        Propagation(default=width)
    with pytest.raises(ValueError, match="cannot verify"):
        Propagation((("read", -width.max(depth)),))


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

        def regime(self, *args):
            pass

    sigma, x, dx = Mono.of(width=F(-1, 2)), ONE, Mono.of(width=F(-1, 3))
    for op in [o for o in transformer(n_layers=1).ops if o.kind == "linear"]:
        fi, fo = read_fans(op)
        got = rules.delta(op, [x], [dx], rules.ParamScales(sigma, None), Ctx())
        claimed = mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=sigma, fan_in=fi, fan_out=fo, dx=dx,
                                                           factor=Mono.of(width=-1)))
        assert got == [claimed], op.output.name
        # a derived share of the change built through W^T lowers the coherent term (`Assumptions.propagation`)
        share = Mono.of(width="-1")
        Ctx.assumptions = rules.Assumptions(propagation=Propagation(((op.output.name, share),)))
        got = rules.delta(op, [x], [dx], rules.ParamScales(sigma, None), Ctx())
        assert got == [sigma + Mono.of(width=-1) + dx + rules.propagation_gain(fi, fo, share)], op.output.name
        Ctx.assumptions = rules.Assumptions()


@pytest.mark.parametrize("fi", [f for f in FANS if all(e >= 0 for _, e in f.powers)])
def test_sign_rank_one_is_the_coherent_limit(fi):
    """At one position and nonshrinking fan-in, the sign and aligned rules give the same claimed gain."""
    (claimed,) = SIGN_RANK_ONE_ACTION.exponent(fan_in=fi, x=ONE)
    (aligned,) = ALIGNED_UPDATE_ACTION.exponent(update=ONE, fan_in=fi, x=ONE)
    assert claimed == aligned
    assert rules.update_gains(fi, fi, "sign", ONE) == [claimed]
    assert rules.update_gains(fi, fi, "aligned") == [claimed]
    assert rules._prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=fi, positions=ONE)) == [claimed]


def test_deterministic_claims_have_no_reading():
    assert SGD_STEP_TWO_LAYER.terms == () and SGD_STEP_CORRELATION.terms == ()


# ----- (c) the rule takes its exponents from the claim ------------------------------------------------

def test_propagation_gain_uses_its_claim(monkeypatch):
    n, m = Mono.of(width=2), Mono.of(width=1)
    assert rules.propagation_gain(n, m, ONE) == n - m / 2
    assert rules.propagation_gain(n, n, Mono.of(width="-1/2")) == n / 2
    changed = _with_terms(PROPAGATION_SPLIT, (
        (("sigma", F(1)), ("fan_in", F(1)), ("fan_out", F(-1, 4)), ("dx", F(1)), ("factor", F(1)), ("share", F(1))),
        (("sigma", F(1)), ("fan_in", F(3, 5)), ("dx", F(1)), ("factor", F(1)))))
    patch_claim(monkeypatch, rules, "PROPAGATION_SPLIT", changed)
    assert rules.propagation_gain(n, m, ONE) == n - m / 4
    assert rules.propagation_gain(n, m, Mono.of(width="-1/2")) == n - m / 4 - Mono.of(width="1/2")
    # the CLT term of a share is the split's term 1, not linear_init_forward's
    assert rules.propagation_gain(n, n, Mono.of(width="-1/2")) == n * F(3, 5)


def test_propagation_gain_reads_the_split_and_not_its_fixed_ratio_special_case():
    """`propagation_zdot` is the fixed-ratio limit case of the split's coherent term (the same term object), read by
    no rule: at a fixed ratio it never exceeds the CLT term, so it never decides the rule's max."""
    from tensor_engine.claim_readers import readers
    read = readers()
    assert "rules.propagation_gain" in read[PROPAGATION_SPLIT.name]
    assert PROPAGATION_ZDOT.name not in read
    assert PROPAGATION_ZDOT.terms == (PROPAGATION_SPLIT.terms[0],)
    for fi in FANS:
        for share in (ONE, Mono.of(width="-1/4"), Mono.of(depth="-1")):
            (coherent,) = PROPAGATION_ZDOT.exponent(sigma=ONE, fan_in=fi, fan_out=fi, dx=ONE, factor=ONE, share=share)
            assert mono_max([coherent, fi / 2]) == fi / 2 == rules.propagation_gain(fi, fi, share)


def test_independent_propagation_uses_init_claim(monkeypatch):
    n = Mono.of(width=2)
    changed = _with_terms(LINEAR_INIT_FORWARD, ((("sigma", F(1)), ("fan_in", F(1, 3)), ("x", F(1)),
                                                 ("factor", F(1))),))
    patch_claim(monkeypatch, rules, "LINEAR_INIT_FORWARD", changed)
    assert rules.propagation_gain(n, n, None) == n / 3


# ----- round 3: which input changes attain the spectral gain; the bound for every input change --------------

from tensor_engine.claims import TRANSPOSE_REUSE_MIXED, TRANSPOSE_REUSE_UPPER  # noqa: E402


def test_transpose_reuse_mixed_monte_carlo():
    """`transpose_reuse_mixed`: dx = W^T v k + e with e independent of W (correlated coordinates, mean zero):
    sum_j E dx_j^2 = k^2 s^2 m |v|^2 + E|e|^2 and sum_i E z_i^2 = k^4 m (m + p + 1) s^4 |v|^2 + k^2 s^2 p E|e|^2
    (Gaussian W: mu4 = 3 s^4), no cross terms."""
    assert TRANSPOSE_REUSE_MIXED.terms == ()
    g = torch.Generator().manual_seed(20)
    p, m, k, s, draws = 3, 6, 0.8, 0.5, 400_000
    v = torch.tensor([1.0, -2.0, 0.5], dtype=DT)
    mix = torch.randn(m, m, generator=g, dtype=DT) * 0.4                     # correlated coordinates of e
    W = torch.randn(draws, p, m, generator=g, dtype=DT) * s
    e = torch.randn(draws, m, generator=g, dtype=DT) @ mix.T
    dx = torch.einsum("bpm,p->bm", W, v) * k + e                             # linearT k W v + e
    z = torch.einsum("bpm,bm->bp", W, dx) * k                                # linear k W dx
    e2 = (mix * mix).sum().item()                                            # E |e|^2
    v2 = (v * v).sum().item()
    in_claim = k ** 2 * s ** 2 * m * v2 + e2
    out_claim = k ** 4 * m * ((m + p - 2) * s ** 4 + 3 * s ** 4) * v2 + k ** 2 * s ** 2 * p * e2
    din, dout = (dx * dx).sum(1), (z * z).sum(1)
    assert abs(din.mean() - in_claim) < bands.mean(din.numpy(), tests=2)
    assert abs(dout.mean() - out_claim) < bands.mean(dout.numpy(), tests=2)


@pytest.mark.parametrize("rho", [1.0, 0.5, 0.0])
def test_transpose_reuse_mixed_gain_interpolates(rho):
    """The squared RMS gain is rho (m^2/p + m + (mu4/s^4 - 2) m/p) + (1 - rho) m (k = s = 1): the spectral value at
    rho = 1, the independent (CLT) value m at rho = 0."""
    m, p, mu4 = 40, 4, 3.0
    v2 = 1.0
    back = m * v2                                                        # k^2 s^2 m |v|^2
    e2 = back * (1 - rho) / rho if rho > 0 else 1.0
    if rho == 0:
        back, v2 = 0.0, 0.0
    din = back + e2
    dout = m * ((m + p - 2) + mu4) * v2 + p * e2
    gain2 = (dout / p) / (din / m)
    assert gain2 == pytest.approx(rho * (m * m / p + m + (mu4 - 2) * m / p) + (1 - rho) * m)


def test_gram_frobenius_bound_deterministic():
    """`transpose_reuse_upper` (0): |A u|^4 <= |A^T A|_F^2 |u|^4 for every matrix and vector, including the top
    right singular vector (where |A u|^2 = |A|_op^2 |u|^2)."""
    assert TRANSPOSE_REUSE_UPPER.terms == ()
    g = torch.Generator().manual_seed(21)
    for p, m in [(3, 8), (8, 3), (5, 5), (1, 7)]:
        for _ in range(20):
            A = torch.randn(p, m, generator=g, dtype=DT)
            frob2 = ((A.T @ A) ** 2).sum()
            u_top = torch.linalg.svd(A).Vh[0]
            for u in [torch.randn(m, generator=g, dtype=DT), u_top]:
                lhs = ((torch_ops.linear(u, A, 1, 1) ** 2).sum()) ** 2
                assert lhs <= frob2 * (u * u).sum() ** 2 * (1 + 1e-12)


def test_transpose_reuse_upper_any_dependence():
    """(1) E |W^T W|_F^2 = m p ((m + p - 2) s^4 + mu4) (Gaussian: mu4 = 3 s^4); (2) the bound holds for an input change
    that depends on W in the worst way (its top right singular vector, unit norm) and for dx = W^T dy."""
    g = torch.Generator().manual_seed(22)
    p, m, k, s, draws = 2, 12, 0.9, 0.7, 100_000
    W = torch.randn(draws, p, m, generator=g, dtype=DT) * s
    frob2 = (torch.einsum("bij,bik->bjk", W, W) ** 2).sum((1, 2))
    claim = m * p * ((m + p - 2) * s ** 4 + 3 * s ** 4)
    assert abs(frob2.mean() - claim) < bands.mean(frob2.numpy())
    top = torch.linalg.svd(W).Vh[:, 0]                                      # (draws, m), unit norm, depends on W
    dy = torch.tensor([1.0, -0.5], dtype=DT)
    for dx in [top, torch.einsum("bpm,p->bm", W, dy) * k]:
        z = torch.einsum("bpm,bm->bp", W, dx) * k
        lhs = (z * z).sum(1).mean().item()
        rhs = k ** 2 * math.sqrt(claim) * math.sqrt((((dx * dx).sum(1)) ** 2).mean().item())
        assert lhs <= rhs


from tensor_engine.claims import TRANSPOSE_REUSE_SPECTRAL  # noqa: E402
from tensor_engine.primitives.linear import read_fans


# (fan_in, fan_out) width exponents: fan_out = 0 (readout), fan_in >= fan_out, fan_in < fan_out
UPPER_CASES = [(1, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 1)]


@pytest.mark.parametrize("fi, fo", UPPER_CASES)
def test_upper_bound_exponents_vs_propagation_gain(fi, fo):
    """`transpose_reuse_upper`'s reading (in expectation) is the rule's spectral gain + min(fan_in, fan_out)/4, so it
    equals it iff min = 0; `transpose_reuse_spectral`'s reading (high probability), max(2 fan_in - fan_out, fan_in)/2,
    equals it for every shape."""
    Fi, Fo = Mono.of(width=fi), Mono.of(width=fo)
    spectral = rules.propagation_gain(Fi, Fo, ONE)
    upper = Fi / 2 + (Fi + Fi.max(Fo) - Fo) / 4
    smaller = Fi + Fo - Fi.max(Fo)                                             # min(fan_in, fan_out)
    assert upper == spectral + smaller / 4
    assert (upper == spectral) == (min(fi, fo) == 0)
    tight = (Fi * F(2) - Fo).max(Fi) / 2                                       # gain^2 <= 64 k^2 (m^2/p + m)
    assert tight == spectral
    # where spectral and independent differ: only for fan_in > fan_out, by (fan_in - fan_out)/2
    independent = rules.propagation_gain(Fi, Fo, None)
    assert spectral - independent == Mono.of(width=F(max(fi - fo, 0), 2))


@pytest.mark.parametrize("p, m", [(2, 40), (40, 2), (16, 16), (1, 64)])
def test_transpose_reuse_spectral_monte_carlo(p, m):
    """`transpose_reuse_spectral` (1)-(2): for N(0, 1) entries |W u|^2 <= 64 (m + p) |u|^2 for every u (checked at the
    top singular vector, the worst input change), and the sharp constant is (sqrt m + sqrt p)^2 <= 2 (m + p)."""
    assert TRANSPOSE_REUSE_SPECTRAL.terms == ()
    g = torch.Generator().manual_seed(23)
    W = torch.randn(200, p, m, generator=g, dtype=DT)
    top = torch.linalg.matrix_norm(W, ord=2) ** 2                             # max_u |W u|^2 / |u|^2
    assert (top <= 64 * (m + p)).all()
    assert (top <= 1.5 * (math.sqrt(m) + math.sqrt(p)) ** 2).all()
    u = torch.linalg.svd(W).Vh[:, 0]                                            # depends on W
    z = torch.einsum("bpm,bm->bp", W, u) * 0.7
    gain2 = ((z * z).mean(1) / (u * u).mean(1))                                # ms(z) / ms(dx)
    assert (gain2 <= 64 * 0.7 ** 2 * (m * m / p + m)).all()
    assert 9 * math.exp(-8) < 1
