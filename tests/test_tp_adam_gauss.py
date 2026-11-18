"""`tp.adam_gauss` against the P118/P119 referees' brute force: Monte Carlo over the readout or the input coordinate,
explicit transport kernels Pi, explicit K-dimensional residuals, and executed heads through the shipped torch ops.
Statistical checks are two-sided z-tests at family-wise level `LEVEL` (Bonferroni over a test's comparisons); each
test also shows its wrong variant rejected at the same threshold."""
from __future__ import annotations

import math

import mpmath
import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import torch_ops
from tensor_engine.errors import LimitRefusal
from tensor_engine.primitives.attend import attend
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.tp import adam_gauss as ag

LEVEL = 1e-3
CSTAR = 2 * math.sqrt(2) / math.pi
F64 = torch.float64


def threshold(count: int) -> float:
    return float(stats.norm.isf(LEVEL / (2 * count)))


def zscore(samples: torch.Tensor, target) -> torch.Tensor:
    """(mean - target) / standard error over the leading axis (a constant statistic: 0 if it equals the target exactly,
    else infinite)."""
    gap = samples.mean(0) - target
    se = samples.std(0) / math.sqrt(samples.shape[0])
    return torch.where(se > 0, gap / se.clamp(min=1e-300), torch.where(gap == 0, 0.0, math.inf))


def psi(g, e):
    return torch.sign(g) if e == 0 else g / (g.abs() + e)


def exact(value: torch.Tensor) -> ag.Certified:
    return ag.Certified(value, torch.zeros_like(value))


def slope(v: torch.Tensor, e: float, chunk: int = 20_000) -> torch.Tensor:
    """L_e over many values, in chunks (its quadrature nodes are per value)."""
    return torch.cat([ag.damped_slope(part, e).value for part in v.split(chunk)])


def room(E: torch.Tensor) -> torch.Tensor:
    """Entrywise bound from a Loewner bound: |D_ij| <= sqrt(E_ii E_jj)."""
    d = E.diagonal(dim1=-2, dim2=-1).clamp(min=0).sqrt()
    return d[..., :, None] * d[..., None, :]


def mu_reference(z):
    """P119's mu by its defining integral at 30 digits."""
    mpmath.mp.dps = 30
    return mpmath.quad(lambda w: mpmath.exp(-w) * w * w / (w * w + z * z), [0, z, mpmath.inf]) if z > 0 else mpmath.mpf(1)


def mu_closed(z):
    """mu(z) = 1 - z f(z), f(z) = Ci(z) sin z - (Si(z) - pi/2) cos z, at 30 digits (pinned to `mu_reference`)."""
    mpmath.mp.dps = 30
    return 1 - z * (mpmath.ci(z) * mpmath.sin(z) - (mpmath.si(z) - mpmath.pi / 2) * mpmath.cos(z)) if z > 0 else 1


# ------------------------------------------------------------------ L_e and the determinant integral (P119 §3)

def slope_reference(v: float, e: float) -> float:
    mpmath.mp.dps = 30
    if e == 0:
        return math.sqrt(2 / math.pi / v)
    f = lambda z: 2 * mpmath.npdf(z) * e / (e + mpmath.sqrt(v) * z) ** 2
    return float(mpmath.quad(f, [0, e / math.sqrt(v), mpmath.inf]))


def test_mu_matches_its_defining_integral():
    z = torch.tensor([1e-8, 1e-3, 0.1, 1.0, 5.0, 20.0, 39.9, 40.0, 40.1, 80.0, 1e3, 1e5, 1e8], dtype=F64)
    ref = torch.tensor([float(mu_reference(float(x))) for x in z], dtype=F64)
    assert ((ag._mu(z) - ref).abs() <= ag._MU_REL * ref).all()
    assert all(abs(mu_closed(float(x)) - mu_reference(float(x))) < 1e-16 * mu_reference(float(x)) for x in z[:9])


def test_damped_slope_is_certified():
    v = torch.tensor([1e-6, 1e-2, 0.3, 1.0, 7.0, 1e4], dtype=F64)
    for e in (0.0, 0.05, 0.4, 3.0, 100.0):
        ref = torch.tensor([slope_reference(float(x), e) for x in v], dtype=F64)
        for tol in (1e-4, ag.TOL):
            got = ag.damped_slope(v, e, tol)
            assert ((got.value - ref).abs() <= got.error).all(), (e, tol)
            assert (got.error <= tol * got.value).all(), (e, tol)
    got = ag.damped_slope(v, 0.4)
    assert ((got.value - math.sqrt(2 / math.pi) / v.sqrt()).abs() > 1e3 * got.error).all()     # control: undamped
    assert ag.damped_slope(torch.tensor([0.0], dtype=F64), 0.4).value.item() == pytest.approx(1 / 0.4, rel=1e-15)


def random_case(rng, m, rank, singular):
    G = rng.standard_normal((m, m))
    C = G @ G.T / m + 0.3 * np.eye(m)
    if singular:                                  # a repeated token: two coordinates identical
        C[-1], C[:, -1] = C[0], C[:, 0]
    F = rng.standard_normal((m, rank))
    return torch.tensor(C), torch.tensor(F @ F.T / rank)


def eigen_reference(C, A):
    """R^T A R's eigenpairs (R R^T = C) computed independently in numpy: (lam, R, V, kept)."""
    lc, vc = np.linalg.eigh(C.numpy())
    root = vc * np.sqrt(np.clip(lc, 0, None))
    lam, vec = np.linalg.eigh(root.T @ A.numpy() @ root)
    return lam, root, vec, lam > len(lam) * np.finfo(float).eps * lam.max()


def weights_reference(lam, act, e, with_det=True, project=True):
    """The 1-D integrals of P119 (3.2)/(3.5) at 30 digits (mpmath on s = e^u), and mpmath's error estimates."""
    mpmath.mp.dps = 30
    g, err = np.zeros(len(lam)), np.zeros(len(lam))
    lam = [mpmath.mpf(float(x)) if a else mpmath.mpf(0) for x, a in zip(lam, act)]
    for k in range(len(lam)):
        if project and not act[k]:
            continue

        def f(u):
            s = mpmath.exp(u)
            det = mpmath.fprod((1 + 2 * s * s * x) ** -0.5 for x in lam) if with_det else 1
            return s * mu_closed(mpmath.sqrt(2) * e * s) * det / (1 + 2 * s * s * lam[k])
        value, error = mpmath.quad(f, [-60, -20, -5, 0, 5, 10, 20, 60], error=True)
        g[k], err[k] = float(value), float(error) + 1e-16 * abs(float(value))
    return g, err


def moment_reference(C, A, e, **kw):
    lam, root, vec, act = eigen_reference(C, A)
    basis = root @ vec
    g, err = weights_reference(lam, act, e, **kw)
    return torch.tensor(CSTAR * (basis * g) @ basis.T), torch.tensor(CSTAR * (basis * err) @ basis.T)


CASES = ((4, 4, 0.0, False), (5, 2, 0.0, True), (5, 2, 0.5, False), (6, 3, 2.0, True), (4, 1, 0.3, False),
         (6, 1, 0.0, True))


def test_range_moment_matches_quadrature_within_its_certificate():
    rng = np.random.default_rng(119)
    for m, rank, e, singular in CASES:
        C, A = random_case(rng, m, rank, singular)
        got = ag.range_moment(A, C, e)
        ref, ref_err = moment_reference(C, A, e)
        assert ((got.value - ref).abs() <= room(got.error) + room(ref_err)).all(), (m, rank, e)
        assert (got.error.diagonal() <= ag.TOL * got.value.diagonal()).all()


def test_range_moment_is_the_projected_gaussian_expectation():
    """P119 (3.2)/(3.5) vs Monte Carlo over x ~ N(0, C) of tr(N x_+ x_+^T) L_e(x^T A x). Controls, rejected at the same
    threshold: the determinant factor dropped, and (damped, with a null space) the unprojected x x^T."""
    rng = np.random.default_rng(3)
    gen = torch.Generator().manual_seed(3)
    draws = 200_000
    bar = threshold(len(CASES))
    for m, rank, e, singular in CASES:
        C, A = random_case(rng, m, rank, singular)
        got = ag.range_moment(A, C, e)
        _, root, vec, act = eigen_reference(C, A)
        N = torch.tensor(rng.standard_normal((m, m)))
        N = (N + N.T) / 2
        z = torch.randn(draws, m, generator=gen, dtype=F64)
        x = z @ torch.tensor(root).T
        xp = z @ torch.tensor(vec[:, act] @ vec[:, act].T @ root.T)       # x = R z along the kept range of R^T A R
        weight = slope(torch.einsum("nu,uv,nv->n", x, A, x), e)
        samples = torch.einsum("nu,uv,nv->n", xp, N, xp) * weight
        assert abs(float(zscore(samples, (N * got.value).sum()))) < bar, (m, rank, e)
        nodet, _ = moment_reference(C, A, e, with_det=False)
        assert abs(float(zscore(samples, (N * nodet).sum()))) > bar, (m, rank, e)
        if e > 0 and not act.all():
            full = torch.einsum("nu,uv,nv->n", x, N, x) * weight
            assert abs(float(zscore(full, (N * got.value).sum()))) > bar, (m, rank, e)


# ------------------------------------------------------------------ readout elimination (P118 Th 2, (3.2), (4.10))

def test_coordinate_tangent_gain_matches_readout_monte_carlo():
    """P118 Th 2 against an explicit Gaussian readout and an explicit step psi(G) per draw (training labels with a
    tie, a held label outside the observed classes). Control: Gamma read without the label tie (r_i.r_j -> diagonal),
    at sign and moderate damping (at e >> sqrt(Gamma), L_e -> 1/e no longer reads Gamma)."""
    gen = torch.Generator().manual_seed(1)
    n, K, P, NT, NH = 7, 5, 3, 4, 2
    u = lambda *shape: 0.5 + torch.rand(*shape, generator=gen, dtype=F64)
    eta, w, om = u(P), u(NT), u(NH)
    cls, held_cls = torch.tensor([0, 0, 0, 3]), torch.tensor([0, 2])
    Dt = torch.randn(NT, P, n, generator=gen, dtype=F64) * math.sqrt(n)
    Dh = torch.randn(NH, P, n, generator=gen, dtype=F64) * math.sqrt(n)
    Dh[0, 1] = 0.6 * Dt[0, 1] + 0.4 * Dh[0, 1]
    Dt[3, 2] = Dt[1, 2]
    lab = ag.labels(cls, w, K)
    S_ht = torch.einsum("apn,ipn->pai", Dh, Dt) / n ** 2
    S_tt = torch.einsum("ipn,jpn->pij", Dt, Dt) / n ** 2
    gamma = (lab.gram * S_tt).sum((1, 2))
    untied = (lab.gram.diagonal()[:, None] * torch.eye(NT, dtype=F64) * S_tt).sum((1, 2))
    held = (held_cls[:, None] == lab.classes[None, :]).to(F64)
    r = 1 / K - torch.eye(K, dtype=F64)[cls]
    rh = 1 / K - torch.eye(K, dtype=F64)[held_cls]
    bar = threshold(3)
    for e, control in ((0.0, True), (0.3 * gamma[0].sqrt().item(), True), (3 * gamma[0].sqrt().item(), False)):
        draws = []
        for _ in range(20):
            R = torch.randn(20_000, K, n, generator=gen, dtype=F64) / n
            G = torch.einsum("i,ik,dkn,ipn->dp", w, r, R, Dt)
            T = -torch.einsum("p,dkn,apn,dp->dak", eta, R, Dh, psi(G, e))
            draws.append(-torch.einsum("a,ak,dak->d", om, rh, T))
        draws = torch.cat(draws)

        def predicted(var):
            tau = ag.coordinate_tangent(S_ht, var, eta, e)
            return ag.gain(ag.Certified((tau.value @ lab.weights)[None], (tau.error @ lab.weights)[None]), held, om, K)
        got = predicted(gamma)
        assert abs(float(zscore(draws, got.value))) < bar, e
        assert got.error < 1e-6 * draws.std() / math.sqrt(len(draws))
        assert not control or abs(float(zscore(draws, predicted(untied).value))) > bar, e


def test_class_sums_at_full_vocabulary():
    """(4.10) and the gain from class sums against explicit r_i in R^K and H0 at K = 50304. Control: (4.10) without
    its -(sum_c z)^2 / K term."""
    K = 50304
    gen = torch.Generator().manual_seed(23)
    NT, NH = 40, 6
    cls = torch.cat([torch.randint(0, K, (NT // 2,), generator=gen), torch.randint(0, 4, (NT - NT // 2,), generator=gen)])
    w = 0.5 + torch.rand(NT, generator=gen, dtype=F64)
    om = 0.5 + torch.rand(NH, generator=gen, dtype=F64)
    tau = torch.randn(NH, NT, generator=gen, dtype=F64)
    pi = torch.rand(K, generator=gen, dtype=F64)
    pi /= pi.sum()
    lab = ag.labels(cls, w, K)
    z = exact((tau @ lab.weights)[None].expand(2, -1, -1))
    r = torch.full((NT, K), 1 / K, dtype=F64)
    r[torch.arange(NT), cls] -= 1
    H0r = r / K - r.sum(1, keepdim=True) / K ** 2
    brute_b = sum(om[a] * ((w * tau[a])[:, None] * (w * tau[a])[None, :] * (r @ H0r.T)).sum() for a in range(NH))
    brute_a = sum(om[a] * (w * tau[a] * (r @ (1 / K - pi))).sum() for a in range(NH))   # E_y r_y = 1/K - pi
    assert ag.curvature(z, om, K).value.item() == pytest.approx(brute_b.item(), rel=1e-12)
    held = pi[lab.classes].expand(NH, -1)
    assert ag.gain(z, held, om, K).value.item() == pytest.approx(brute_a.item(), rel=1e-12)
    assert torch.allclose(lab.gram, w[:, None] * w[None, :] * (r @ r.T), rtol=1e-12, atol=1e-15)
    plain = (om * (z.value[0] ** 2).sum(-1)).sum() / K
    assert abs(plain.item() / brute_b.item() - 1) > 1e-6


def test_curvature_ustatistic_is_unbiased():
    """P118 Th 11: the distinct-set U-statistic of heavy-tailed (t5) sets is unbiased for the square of their mean, per
    head and over two half-sets alike. Control: the plug-in square of the mean (bias tr(Sigma) / V)."""
    gen = torch.Generator().manual_seed(6)
    reps, V, NH, m, K = 40_000, 6, 2, 3, 7
    om = torch.tensor([0.7, 1.3], dtype=F64)
    mean = torch.randn(NH, m, generator=gen, dtype=F64)
    t5 = torch.distributions.StudentT(5.0)
    torch.manual_seed(6)
    z = mean + t5.sample((V, reps, NH, m)).to(F64)
    target = ag.curvature(exact(mean[None].expand(2, -1, -1)), om, K).value
    halves = torch.stack([z[: V // 2].mean(0), z[V // 2:].mean(0)])
    bar = threshold(2)
    assert abs(float(zscore(ag.curvature(exact(z), om, K).value, target))) < bar
    assert abs(float(zscore(ag.curvature(exact(halves), om, K).value, target))) < bar
    zbar = z.mean(0)
    plug = (om * ((zbar ** 2).sum(-1) - zbar.sum(-1) ** 2 / K)).sum(-1) / K
    assert abs(float(zscore(plug, target))) > bar


def test_gain_and_curvature_bounds_hold_under_perturbation():
    """The certified errors of `gain` and `curvature` bound every perturbation within the inputs' bounds (random signs
    and the corners)."""
    gen = torch.Generator().manual_seed(9)
    S, NH, m, K = 3, 4, 5, 11
    z = torch.randn(S, NH, m, generator=gen, dtype=F64)
    err = 0.1 * torch.rand(S, NH, m, generator=gen, dtype=F64)
    om = torch.rand(NH, generator=gen, dtype=F64)
    held = torch.rand(NH, m, generator=gen, dtype=F64) / m
    a, b = ag.gain(ag.Certified(z, err), held, om, K), ag.curvature(ag.Certified(z, err), om, K)
    for _ in range(2000):
        sign = torch.randint(0, 2, z.shape, generator=gen).to(F64) * 2 - 1
        frac = torch.rand(z.shape, generator=gen, dtype=F64).where(torch.rand(()) < 0.5, torch.ones(()))
        moved = exact(z + sign * frac * err)
        assert abs(ag.gain(moved, held, om, K).value - a.value) <= a.error
        assert abs(ag.curvature(moved, om, K).value - b.value) <= b.error


def test_sign_atoms_are_refused():
    with pytest.raises(LimitRefusal):
        ag.damped_slope(torch.tensor([0.0, 1.0], dtype=F64), 0.0)
    with pytest.raises(LimitRefusal):
        ag.range_moment(torch.zeros(3, 3, dtype=F64), torch.eye(3, dtype=F64), 0.0)
    assert (ag.range_moment(torch.zeros(3, 3, dtype=F64), torch.eye(3, dtype=F64), 0.5).value == 0).all()


# ------------------------------------------------------------------ sources through an explicit transport (P119 §4)

def kernel(rows: int, valid, width: int, gen) -> torch.Tensor:
    """An explicit PSD transport kernel Pi[a, s, i, t] = <K_as, K_it> over the pairs ``valid(a, s)``."""
    K = torch.randn(rows, rows, width, generator=gen, dtype=F64)
    mask = torch.tensor([[valid(a, s) for s in range(rows)] for a in range(rows)], dtype=F64)
    K = K * mask[..., None]
    return torch.einsum("asd,itd->asit", K, K)


def transport(Pi, Q):
    return torch.einsum("asit,...st->...ai", Pi, Q)


def adjoint(Pi, X):
    return torch.einsum("asit,ai->st", Pi, X)


def pair_forms(Pi, J, iso):
    """P119 (2.4): B[a, i, u, v] = iso sum_c sum_ss' Pi[a, s, i, s'] J_c[s, u] J_c[s', v], per channel (j, a, i, u, v)."""
    return iso * torch.einsum("asit,jcsu,jctv->jaiuv", Pi, J, J)


def residuals(lab: ag.Labels) -> torch.Tensor:
    """U's observed-class columns, U_ic = w_i r_ic = w_i / K - w_i [c_i = c]: tau U is what the readout reads (z = tau
    U_red equals it up to a constant over classes when every class is observed)."""
    return lab.weights.sum(1, keepdim=True) / lab.vocab - lab.weights


def test_labels_first_sign_with_a_rank_one_form():
    """P119 §3.3 / §4.1 with a rank-one Pi and two classes (rank-one A_j): the range-projected source reproduces the
    label-contracted tangent of the full damped moment within the certificates, the dropped null block's transported
    source vanishes on U exactly, and the sign source matches Monte Carlo; the per-pair tau_ai of the full moment
    diverge like log(1/e) (the control: never compute tau_ai one at a time)."""
    gen = torch.Generator().manual_seed(119)
    M, NT, K = 6, 4, 2
    train, heldout = torch.arange(NT), torch.arange(NT, M)
    F = torch.randn(M * M, 1, generator=gen, dtype=F64)
    Pi = (F @ F.T).reshape(M, M, M, M)
    J = torch.randn(1, 1, M, M, generator=gen, dtype=F64)
    G = torch.randn(M, M, generator=gen, dtype=F64)
    C = G @ G.T / M + 0.5 * torch.eye(M, dtype=F64)
    lab = ag.labels(torch.tensor([0, 1, 1, 0]), 0.5 + torch.rand(NT, generator=gen, dtype=F64), K)
    UU = torch.zeros(M, M, dtype=F64)
    UU[:NT, :NT] = lab.gram
    P = adjoint(Pi, UU)
    A = ag.variance_form(J[None], P, 1.0)[0, 0]
    B = pair_forms(Pi, J, 1.0)[0]
    lam, root, vec, act = eigen_reference(C, A)
    assert act.sum() == 1
    contract = lambda tau: tau[heldout][:, train] @ residuals(lab)
    peaks = []
    for e in (1e-2, 1e-3, 1e-4):
        full, full_err = moment_reference(C, A, e, project=False)
        tau = torch.einsum("aiuv,uv->ai", B, full)
        tau_err = torch.einsum("aiuv,uv->ai", B.abs(), room(full_err))
        got = ag.projection_source(J[None], P, C, 1.0, e)
        z, bound = certified_contraction(Pi, ag.Certified(got.value[0], got.error[0]), residuals(lab), heldout, train)
        assert ((z - contract(tau)).abs() <= bound + tau_err[heldout][:, train] @ residuals(lab).abs()).all(), e
        peaks.append(tau.abs().max().item())
    steps = np.diff(peaks)
    assert (steps > 0).all() and abs(steps[1] / steps[0] - 1) < 0.05
    null = torch.tensor(root @ vec[:, ~act])
    Q0 = J[0, 0] @ (null @ null.T) @ J[0, 0].T                 # the dropped null block's source (P119 §4.1)
    assert transport(Pi, Q0).abs().max() > 0.1
    assert contract(transport(Pi, Q0)).abs().max() < 1e-12 * transport(Pi, Q0).abs().max()
    # sign: Monte Carlo over the kept range (the null block's conditional mean is the zero above; sampled, it has no
    # finite mean under sign at rank one)
    sign = contract(transport(Pi, ag.projection_source(J[None], P, C, 1.0, 0.0).value[0]))
    z = torch.randn(1_000_000, M, generator=gen, dtype=F64)
    x = z @ torch.tensor(vec[:, act] @ vec[:, act].T @ root.T)
    form = torch.einsum("aiuv,ic->acuv", B[heldout][:, train], residuals(lab))
    samples = torch.einsum("nu,acuv,nv->nac", x, form, x) * slope(torch.einsum("nu,uv,nv->n", x, A, x), 0.0)[:, None, None]
    assert zscore(samples, sign).abs().max() < threshold(sign.numel())


TOKENS = torch.tensor([[0, 1, 2], [1, 3, 0], [2, 4, 1]])     # sequences 0, 1 train; 2 held out
BATCH, SEQ = TOKENS.shape
ROWS = BATCH * SEQ
TRAIN, HELD = torch.arange(2 * SEQ), torch.arange(2 * SEQ, ROWS)
SAME = (TOKENS.reshape(-1)[:, None] == TOKENS.reshape(-1)[None, :]).to(F64)


def causal(a, s):
    return a // SEQ == s // SEQ and s % SEQ <= a % SEQ


def attention_head(q, k, v):
    """One head through the shipped ops: q, k (B, T, d_h), v (B, T, d_v) -> o (B, T, d_v)."""
    scores = torch_ops.contract(q[:, :, None], k[:, :, None], 1, 1 / q.shape[-1])
    return attend(causal_softmax(scores), v[:, :, None])[:, :, 0]


def delta_head(decay, beta):
    def head(q, k, v):
        l2 = lambda x: torch_ops.norm(x, (-1,), eps=1e-6, kind="l2", clamp=True)
        return torch_ops.delta_rule(l2(q)[:, :, None], l2(k)[:, :, None], v[:, :, None], decay, beta)[:, :, 0]
    return head


def local_jacobians(head, q, k, v):
    """J[b] (j, c, M, M): d o_{s,c} / d a^b_{u,j} by forward-mode autograd through the head."""
    out = torch.func.jacfwd(head, argnums=(0, 1, 2))(q, k, v)
    rows = q.shape[0] * q.shape[1]
    return {b: J.reshape(rows, J.shape[2], rows, J.shape[-1]).permute(3, 1, 0, 2) for b, J in zip("qkv", out)}


def certified_contraction(Pi, source: ag.Certified, weights, held=HELD, train=TRAIN):
    """z = T(Q)[held, train] @ weights and its bound from the transported Loewner bound."""
    tau = transport(Pi, source.value)
    d = transport(Pi, source.error).diagonal().clamp(min=0).sqrt()
    return tau[held][:, train] @ weights, (d[held, None] * d[None, train]) @ weights.abs()


@pytest.mark.parametrize("kind", ["attention", "delta"])
def test_projection_source_against_explicit_pi(kind):
    """P119 (4.3)-(4.5) for every projection of an executed head: A_j against (2.5) from the per-pair forms (2.4);
    damped, z = T(Q)U against the per-pair tau_ai of the full moment (3.2), within the certificates; sign, against
    Monte Carlo of the contracted integrand. Control: Adam's source replaced by SGD's (M_A -> C) is rejected."""
    gen = torch.Generator().manual_seed(250 if kind == "attention" else 251)
    dh, dv, iso = 3, 2, 1.7
    q, k = (torch.randn(BATCH, SEQ, dh, generator=gen, dtype=F64) for _ in range(2))
    v = torch.randn(BATCH, SEQ, dv, generator=gen, dtype=F64)
    head = attention_head if kind == "attention" else delta_head(
        torch.rand(BATCH, SEQ, 1, generator=gen, dtype=F64), torch.rand(BATCH, SEQ, 1, generator=gen, dtype=F64))
    Pi = kernel(ROWS, causal, 5, gen)
    C = SAME / 1.1
    lab = ag.labels(torch.tensor([0, 2, 2, 1, 0, 3]), torch.full((len(TRAIN),), 1 / len(TRAIN), dtype=F64), 4)
    UU = torch.zeros(ROWS, ROWS, dtype=F64)
    UU[:len(TRAIN), :len(TRAIN)] = lab.gram
    P = adjoint(Pi, UU)
    x = torch.randn(400_000, ROWS, generator=gen, dtype=F64) @ ag._root(C).T
    zs, sgd_zs = [], []
    for b, J in local_jacobians(head, q, k, v).items():
        B = pair_forms(Pi, J, iso)
        A = ag.variance_form(J[None], P, iso)[0]
        assert torch.allclose(A, torch.einsum("ai,jaiuv->juv", UU, B), rtol=1e-12, atol=1e-14)
        got = ag.projection_source(J[None], P, C, iso, 0.5)
        z, bound = certified_contraction(Pi, ag.Certified(got.value[0], got.error[0]), residuals(lab))
        tau, tau_err, size = 0, 0, 0
        for j in range(J.shape[0]):
            full, full_err = moment_reference(C, A[j], 0.5, project=False)
            tau = tau + torch.einsum("aiuv,uv->ai", B[j], full)
            tau_err = tau_err + torch.einsum("aiuv,uv->ai", B[j].abs(), room(full_err))
            size = size + torch.einsum("aiuv,uv->ai", B[j].abs(), full.abs())
        # float64 linear algebra on both sides (outside both certificates): gamma_n bound over the ROWS^4-term sums
        rounding = ROWS ** 4 * torch.finfo(F64).eps * size
        slack = (tau_err + rounding)[HELD][:, TRAIN] @ residuals(lab).abs()
        assert ((z - tau[HELD][:, TRAIN] @ residuals(lab)).abs() <= bound + slack).all(), b
        signed = ag.projection_source(J[None], P, C, iso, 0.0)
        sign = certified_contraction(Pi, ag.Certified(signed.value[0], signed.error[0]), residuals(lab))[0]
        forms = torch.einsum("jaiuv,ic->jacuv", B[:, HELD][:, :, TRAIN], residuals(lab))
        samples = sum(torch.einsum("nu,acuv,nv->nac", x, forms[j], x)
                      * slope(torch.einsum("nu,uv,nv->n", x, A[j], x), 0.0)[:, None, None] for j in range(J.shape[0]))
        sgd = transport(Pi, iso * (J @ C @ J.mT).sum((0, 1)))[HELD][:, TRAIN] @ residuals(lab)
        zs.append(zscore(samples, sign))
        sgd_zs.append(zscore(samples, sgd))
    bar = threshold(sum(z.numel() for z in zs))
    assert max(z.abs().max() for z in zs) < bar
    assert min(z.abs().max() for z in sgd_zs) > bar


# ------------------------------------------------------------------ the convention on an executed network (P119 (2.2)-(2.9))

NET_TOKENS = torch.tensor([[0, 1, 2, 3], [1, 4, 0, 5], [2, 6, 7, 1]])    # sequences 0, 1 train; 2 held out
NET_EPS, NET_ALPHA, NET_DH, NET_DV = 0.1, 0.7, 4, 8
NET_SIGMA = dict(q=1.5, k=0.8, v=1.2, o=2.0)


def executed(n: int, seed: int):
    """One pre-norm attention block read by the final RMSNorm, z = N(x + alpha W_o heads(N(x))), through the shipped
    ops at width n (W_o fan-in H d_v, d_v != d_h). Returns the head preactivations, the head map, the readout map and
    its exact transport kernel (Pi_(a,s),(i,s') = delta_as delta_is' alpha^2 <D_a, D_i>_F / n, D_a = dN/dx at row a)."""
    g = torch.Generator().manual_seed(seed)
    heads = n // NET_DH
    width = dict(q=NET_DH, k=NET_DH, v=NET_DV)
    W = {b: torch.randn(heads * width[b], n, generator=g, dtype=F64) * math.sqrt(NET_SIGMA[b] / n) for b in "qkv"}
    Wo = torch.randn(n, heads * NET_DV, generator=g, dtype=F64) * math.sqrt(NET_SIGMA["o"] / (heads * NET_DV))
    x0 = torch.randn(8, n, generator=g, dtype=F64)[NET_TOKENS]
    norm = lambda x: torch_ops.norm(x, (-1,), eps=NET_EPS)
    pre = {b: torch_ops.linear(norm(x0), W[b], 1, 1).unflatten(-1, (heads, width[b])) for b in "qkv"}

    def mix(pre):
        return attend(causal_softmax(torch_ops.contract(pre["q"], pre["k"], 1, 1 / NET_DH)), pre["v"])

    def readout(o):
        return norm(torch_ops.residual(x0, torch_ops.linear(o.flatten(2), Wo, 1, 1), NET_ALPHA)).flatten(0, 1)
    o = mix(pre)
    x1 = torch_ops.residual(x0, torch_ops.linear(o.flatten(2), Wo, 1, 1), NET_ALPHA).flatten(0, 1)
    D = torch.func.vmap(torch.func.jacrev(norm))(x1)
    gram = NET_ALPHA ** 2 * torch.einsum("akl,ikl->ai", D, D) / n
    return pre, mix, readout, o.flatten(0, 1), D, gram


def network_labels(rows):
    gen = torch.Generator().manual_seed(7)
    train = torch.arange(2 * NET_TOKENS.shape[1])
    lab = ag.labels(torch.randint(0, 3, (len(train),), generator=gen), torch.full((len(train),), 1 / len(train),
                                                                                  dtype=F64), 3)
    UU = torch.zeros(rows, rows, dtype=F64)
    UU[:len(train), :len(train)] = lab.gram
    return lab, UU


def projection_errors(n, seed):
    """Relative error of `variance_form` (and of its two wrong twins) against the executed per-coordinate gradient
    variance form, n^2 Gamma(beta) = x_beta^T A x_beta exactly, A = sum_ij UU_ij <dz_i/da_u, dz_j/da_u'>."""
    pre, mix, readout, _, _, gram = executed(n, seed)
    rows = gram.shape[0]
    lab, UU = network_labels(rows)
    P = gram * UU                            # T*(UU^T) for the diagonal Pi
    iso = NET_SIGMA["o"] * NET_DH / NET_DV
    errs = {"engine": [], "alpha^2 twice": [], "sigma_o^2 (no d_h/d_v)": []}
    for h in (0, 1, 2):
        local = lambda q, k, v: mix(dict(q=q[:, :, None], k=k[:, :, None], v=v[:, :, None]))[:, :, 0]
        J = local_jacobians(local, *(pre[b][:, :, h] for b in "qkv"))
        for b in "qkv":
            for j in (0, J[b].shape[0] - 1):
                def moved(delta):
                    shifted = dict(pre)
                    shifted[b] = pre[b].clone()
                    shifted[b][:, :, h, j] = shifted[b][:, :, h, j] + delta
                    return readout(mix(shifted))
                G = torch.func.jacfwd(moved)(torch.zeros(NET_TOKENS.shape, dtype=F64)).flatten(2)   # (a, k, u)
                exact_form = torch.einsum("ij,iku,jkv->uv", UU, G, G)
                A = ag.variance_form(J[b][None, j:j + 1], P, iso)[0, 0]
                rel = lambda X: ((X - exact_form).norm() / exact_form.norm()).item()
                errs["engine"].append(rel(A))
                errs["alpha^2 twice"].append(rel(NET_ALPHA ** 2 * A))
                errs["sigma_o^2 (no d_h/d_v)"].append(rel(A * NET_DV / NET_DH))
    return {k: float(np.mean(v)) for k, v in errs.items()}


def output_errors(n, seed):
    """W_o (P119 (2.9), (4.6)) under sign: the executed frozen-residual tangent, mean over the output coordinate beta of
    sum_i n^2 S_ai(beta) U_ic L_0(n^2 Gamma(beta)) summed over (head, channel), against `direct_source`; twin: alpha^2
    counted twice (scale alpha^2)."""
    _, _, _, o, D, gram = executed(n, seed)
    rows = gram.shape[0]
    lab, UU = network_labels(rows)
    held, train = torch.arange(2 * NET_TOKENS.shape[1], rows), torch.arange(2 * NET_TOKENS.shape[1])
    diag = NET_ALPHA ** 2 * torch.einsum("akb,ikb->aib", D, D)          # (D_a^T D_i)_bb alpha^2
    cols = o.flatten(1).T                                                # (coords, rows): o_{a,(h,c)}
    gamma = torch.einsum("ij,pi,pj,ijb->pb", UU, cols, cols, diag)
    slope0 = math.sqrt(2 / math.pi) * gamma.rsqrt()
    target = torch.einsum("pa,pi,aib,pb->ai", cols[:, held], cols[:, train], diag[held][:, train], slope0) / n
    target = target @ residuals(lab)
    P = gram * UU

    def engine(scale):
        Q = ag.direct_source(cols[:, :, None], P, scale, 0.0).value.sum(0)
        return ((gram * Q)[held][:, train]) @ residuals(lab)
    rel = lambda z: ((z - target).norm() / target.norm()).item()
    return {"engine": rel(engine(1.0)), "alpha^2 twice": rel(engine(NET_ALPHA ** 2))}


def test_variance_form_convention_on_an_executed_attention_block():
    """The engine's (4.3) with Pi taken before alpha and iso = sigma_o^2 d_h / d_v converges to the executed form like
    n^-1/2 (backward isotropy); the referee's two wrong twins stay at their O(1) offsets (1 - alpha^2 and 1)."""
    small, large = projection_errors(256, 0), projection_errors(1024, 0)
    assert large["engine"] < 0.75 * small["engine"]
    for twin, offset in (("alpha^2 twice", 1 - NET_ALPHA ** 2), ("sigma_o^2 (no d_h/d_v)", NET_DV / NET_DH - 1)):
        assert abs(large[twin] - offset) <= large["engine"] * max(NET_ALPHA ** 2, NET_DV / NET_DH)
        assert large[twin] > 3 * large["engine"]


def test_output_source_convention_on_an_executed_attention_block():
    """(4.6) with no alpha^2 matches the executed W_o tangent up to the output coordinate's O(1/n) self-averaging
    error; alpha^2 counted twice is off by 1 - alpha under sign."""
    small, large = output_errors(256, 0), output_errors(1024, 0)
    assert large["engine"] < 0.5 * small["engine"]
    assert abs(large["alpha^2 twice"] - (1 - NET_ALPHA)) <= 2 * large["engine"]
    assert large["alpha^2 twice"] > 10 * large["engine"]
