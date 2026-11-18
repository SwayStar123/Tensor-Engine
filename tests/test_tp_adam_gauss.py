"""`tp.adam_gauss` against brute force (ported from the P118 / P119 referee scripts): Monte Carlo over an explicit
Gaussian readout and input coordinate (calibrated z-tests), quadrature references, label enumeration, and a finite-width
transformer's explicit Pi. Each formula with a natural wrong twin has a control that must fire."""
import numpy as np
import pytest
import torch
from scipy import integrate

from tensor_engine.tp import adam_gauss
from tensor_engine.tp.adam_gauss import (Readout, Site, Source, Transport, class_tangent, curvature, damped_gain, gain,
                                         gradient_variance, layer, move, mu, projection_source, range_moment,
                                         sqrt_psd, tangent_source)

Z_PASS, Z_FIRE = 4.0, 10.0  # |z| < 4 over the few dozen z-tests here: family-wise false alarm < 1e-2
PHI = lambda x: np.exp(-x * x / 2) / np.sqrt(2 * np.pi)


class Explicit:
    """T from an explicit Pi[(a, s), (i, s')] (P119 (4.1)): the brute-force reference for the matrix-free transport."""

    def __init__(self, pi):
        self.pi = pi

    def __call__(self, q):
        return np.einsum("asit,st->ai", self.pi, q)

    def adjoint(self, x):
        return np.einsum("asit,ai->st", self.pi, x)


def _psd(rng, m, rank, ridge=0.0):
    f = rng.normal(size=(m, rank))
    return f @ f.T / rank + ridge * np.eye(m)


def _mu_quad(z):
    return 1.0 if z == 0 else integrate.quad(lambda w: np.exp(-w) * w * w / (w * w + z * z), 0, np.inf,
                                             epsabs=0, epsrel=1e-13, limit=500)[0]


def _weights_quad(lam, e):
    """Reference determinant weights (P119 (3.2)) by adaptive quadrature in s, to infinity, independent of the module."""
    f = lambda s, k: (2 * np.sqrt(2) / np.pi * _mu_quad(np.sqrt(2) * e * s) * np.prod((1 + 2 * s * s * lam) ** -0.5)
                      / (1 + 2 * s * s * lam[k]))
    return np.array([integrate.quad(f, 0, np.inf, args=(k,), epsabs=0, epsrel=1e-12, limit=1000)[0]
                     for k in range(len(lam))]), f


def _psi(g, e):
    return np.sign(g) if e == 0 else g / (np.abs(g) + e)


def _readout(rows, train, held, classes, held_prob, vocab, rng):
    return Readout(rows, np.asarray(train), np.asarray(held), rng.uniform(0.5, 1.5, len(train)),
                   rng.uniform(0.5, 1.5, len(held)), np.asarray(classes), np.asarray(held_prob, float), vocab)


def test_mu_and_damped_gain_against_quadrature():
    """mu (P119 §3.1) and L_e (3.1) against direct quadrature; the certificate covers."""
    for z in (0.0, 1e-3, 0.7, 12.0, 39.9, 40.0, 300.0):
        assert mu(np.array([z]))[0] == pytest.approx(_mu_quad(z), rel=1e-10)
    for e in (0.05, 0.4, 3.0):
        for v in (0.01, 1.0, 7.0):
            value, err = damped_gain(v, e)
            ref = integrate.quad(lambda z: 2 * PHI(z) * e / (e + np.sqrt(v) * z) ** 2, 0, 40, epsabs=0, epsrel=1e-13,
                                 limit=500, points=[e / np.sqrt(v)])[0]
            assert abs(value - ref) <= err <= 1e-7 * ref
    assert damped_gain(2.0, 0.0) == (np.sqrt(1 / np.pi), 0.0)


@pytest.mark.parametrize("m, rank, e", [(5, 5, 0.0), (6, 2, 0.5), (6, 1, 0.0), (5, 3, 2.0)])
def test_range_moment_certificate_covers(m, rank, e):
    """Weights against quadrature to infinity: the certified error covers; the (3.3) tail covers the truncation and is
    within 50x of it."""
    rng = np.random.default_rng(m * 10 + rank)
    gram, a = _psd(rng, m, m, 0.3), _psd(rng, m, rank)
    root = np.linalg.cholesky(gram)
    lam = np.linalg.eigvalsh(root.T @ a @ root)[-rank:]
    ref, f = _weights_quad(lam, e)
    for rtol in (1e-2, 1e-8):
        rm = range_moment(a, sqrt_psd(gram), e, rtol)
        assert np.all(np.abs(rm.weights - ref) <= rm.err)
        assert np.all(rm.err <= 4 * rtol * ref)
        trunc = np.array([integrate.quad(f, rm.cutoff, np.inf, args=(k,), epsabs=0, epsrel=1e-10, limit=1000)[0]
                          for k in range(rank)])
        assert np.all(trunc <= rm.tail) and np.all(rm.tail <= 50 * trunc)


def _system(seed, m, d, d_v, vocab, classes, e, gram_rank=None, pi_rank=6):
    """A random explicit Pi, one head's channel Jacobians, an input Gram and labels: train rows 0..N_T-1, the rest held."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(m * m, pi_rank)) / np.sqrt(pi_rank)
    pi = (f @ f.T).reshape(m, m, m, m)
    n_t = len(classes)
    seen = len(np.unique(classes))
    prob = rng.dirichlet(np.ones(vocab), m - n_t)[:, :seen]
    readout = _readout(m, np.arange(n_t), np.arange(n_t, m), classes, prob, vocab, rng)
    transport = Explicit(pi)
    gram = _psd(rng, m, gram_rank or m, 0.0 if gram_rank else 0.2)
    site = Site(gram, transport.adjoint(readout.seed()), 1.3, 4, 4, e)
    return f, rng.normal(size=(d, 1, m, m, d_v)), site, transport, readout


def _residuals(readout):
    """Training residuals r_i in R^K (seen classes first) and E r_a over each held label (unseen mass spread evenly:
    every unseen class enters alike, so only its total matters)."""
    k, seen = readout.vocab, readout.held_prob.shape[1]
    r = np.full((len(readout.train), k), 1 / k)
    r[np.arange(len(readout.train)), np.searchsorted(readout.classes, readout.train_class)] -= 1
    prob = np.zeros((len(readout.held), k))
    prob[:, :seen] = readout.held_prob
    if seen < k:
        prob[:, seen:] = (1 - readout.held_prob.sum(1, keepdims=True)) / (k - seen)
    return r, 1 / k - prob


def _mc_gain(f, tangent_of, n_coords, site, readout, e, draws, seed):
    """Brute force: draw the readout R (and the coordinate), step psi_e on the realised gradient, average r_a' R D_a psi.

    D_a = sqrt(g) sum_s F[(a, s)] (x) t_s so that <D_a, D_i> = g sum Pi (t t')_{ss'} exactly."""
    rng = np.random.default_rng(seed)
    m = site.gram.shape[0]
    r_train, r_held = _residuals(readout)
    fr = f.reshape(m, m, -1)
    out = []
    for _ in range(draws // 20000):
        tot = 0.0
        for j in range(n_coords):
            t = tangent_of(j, rng, 20000)                      # (draws, M, c)
            dvec = np.einsum("ask,nsc->nakc", fr, t)            # (draws, a, k, c)
            big = rng.normal(size=(20000, readout.vocab) + dvec.shape[2:])
            jac = np.einsum("nykc,nakc->nay", big, dvec)        # logit tangents per row and class
            g = np.einsum("i,iy,niy->n", readout.train_weight, r_train, jac[:, readout.train])
            tot = tot + np.einsum("a,ay,nay->n", readout.held_weight, r_held, jac[:, readout.held]) * _psi(g, e)
        out.append(tot)
    out = np.concatenate(out)
    return out.mean(), out.std() / np.sqrt(len(out))


@pytest.mark.parametrize("d_v, vocab, e, pi_rank, a_rank", [(2, 3, 0.4, 6, 5), (2, 3, 0.0, 6, 5), (1, 2, 0.0, 1, 1)])
def test_projection_gain_matches_explicit_readout_step(d_v, vocab, e, pi_rank, a_rank):
    """P118 Th 2 + P119 (3.2)-(4.5): the eliminated gain equals Monte Carlo of the real psi step on drawn readouts and
    input coordinates (the last case: rank-one Pi, so rank-one A_j under sign, where single tau_ai diverge and only the
    range-projected, label-contracted form is finite). Controls: L_e at E x'Ax (Jensen plug-in) and SGD's M = C fire."""
    m, d = 5, 2
    f, jac, site, transport, readout = _system(8, m, d, d_v, vocab, [0, 1, 1], e, pi_rank=pi_rank)
    assert all(np.linalg.matrix_rank(a, 1e-9 * np.abs(a).max()) == a_rank for a in gradient_variance(jac, site))
    g = site.head_var
    root = np.linalg.cholesky(site.gram)
    tangent_of = lambda j, rng, n: np.sqrt(g) * np.einsum("suc,nu->nsc", jac[j, 0], rng.normal(size=(n, m)) @ root.T)
    mean, se = _mc_gain(f, tangent_of, d, site, readout, e, 400000, 3)
    value, err = gain(move(projection_source(jac, site), transport), readout)
    assert err < 1e-6 * abs(value)
    assert abs(mean - value) < Z_PASS * se
    plug = np.zeros((m, m))
    for j, a in enumerate(gradient_variance(jac, site)):
        v = np.sum(a * site.gram)
        plug += g * damped_gain(v, e)[0] * np.einsum("suc,uv,tvc->st", jac[j, 0], site.gram, jac[j, 0])
    assert abs(gain(move(Source(plug, 0.0), transport), readout)[0] - mean) > Z_FIRE * se
    sgd = g * np.einsum("jsuc,uv,jtvc->st", jac[:, 0], site.gram, jac[:, 0])
    assert abs(gain(move(Source(sgd, 0.0), transport), readout)[0] - mean) > Z_FIRE * se


@pytest.mark.parametrize("e", [0.0, 0.4])
def test_tangent_gain_matches_explicit_readout_step(e):
    """P119 (4.6)-(4.7): coordinates without an input integral (W_o: g = 1; per-head parameters: g = n Var(W_o)).
    Control: the step without L_e (SGD) fires."""
    m = 5
    f, jac, site, transport, readout = _system(11, m, 2, 3, 3, [0, 1, 1], e)
    tangents = jac[:, 0, :, 0, :]                               # (k, M, c): two coordinates' head tangents
    for weight in (1.0, site.head_var):
        tangent_of = lambda j, rng, n: np.broadcast_to(np.sqrt(weight) * tangents[j], (n,) + tangents[j].shape)
        mean, se = _mc_gain(f, tangent_of, len(tangents), site, readout, e, 200000, 5)
        value, err = gain(move(tangent_source(tangents, weight, site), transport), readout)
        assert err < 1e-6 * abs(value)
        assert abs(mean - value) < Z_PASS * se
        sgd = weight * np.einsum("ksc,ktc->st", tangents, tangents)
        assert abs(gain(move(Source(sgd, 0.0), transport), readout)[0] - mean) > Z_FIRE * se


def _direct_tau(pi, jac, site, seed, project):
    """tau_ai = sum_j tr(B^j_ai M_{A_j}) one label pair at a time (P118 (2.3), P119 (2.4)-(2.5), (3.2)), A_j summed from
    B over the label seed, weights by quadrature to infinity; project=False keeps A's null directions too (finite only
    for e > 0)."""
    g, m = site.head_var, site.gram.shape[0]
    root = np.linalg.cholesky(site.gram)
    tau = np.zeros((m, m))
    for j in range(len(jac)):
        b = g * np.einsum("asit,suc,tvc->aiuv", pi, jac[j, 0], jac[j, 0])
        a = np.einsum("ij,ijuv->uv", seed, (b + b.transpose(0, 1, 3, 2)) / 2)
        lam, vec = np.linalg.eigh(root.T @ a @ root)
        keep = lam > 1e-12 * lam.max()
        w, _ = _weights_quad(lam[keep], site.damping)
        if not project:
            full = np.zeros(m)
            for k in range(m):
                f = lambda s: (2 * np.sqrt(2) / np.pi * _mu_quad(np.sqrt(2) * site.damping * s)
                               * np.prod((1 + 2 * s * s * lam[keep]) ** -0.5) / (1 + 2 * s * s * max(lam[k], 0)))
                full[k] = integrate.quad(f, 0, np.inf, epsabs=0, epsrel=1e-12, limit=1000)[0]
            w, keep = full, np.ones(m, bool)
        moment = root @ vec[:, keep] @ np.diag(w) @ vec[:, keep].T @ root.T
        tau += np.einsum("aiuv,uv->ai", b, moment)
    return tau


def _direct_gain_curvature(tau, readout):
    """P118 (2.4) and (3.2) with explicit residual vectors in R^K and H0 = I/K - 11'/K^2 (no class sums)."""
    r, r_held = _residuals(readout)
    k = readout.vocab
    t = tau[np.ix_(readout.held, readout.train)] * readout.train_weight     # (N_H, N_T)
    a = np.sum(readout.held_weight * np.einsum("ay,ai,iy->a", r_held, t, r))
    tangent = t @ r                                                           # (N_H, K)
    b = np.sum(readout.held_weight * ((tangent ** 2).sum(1) / k - tangent.sum(1) ** 2 / k ** 2))
    return a, b


@pytest.mark.parametrize("vocab, e", [(3, 0.5), (3, 0.0), (50304, 0.3)])
def test_contracted_sources_equal_per_label_sums(vocab, e):
    """(4.3)-(4.5), (4.10): T(Q)U from the matrix-free source equals tau U summed one label pair at a time with explicit
    K-vectors (full-rank A, where no projection is needed); the certificate covers the difference."""
    f, jac, site, transport, readout = _system(21, 5, 2, 2, vocab, [0, 1, 1], e)
    source = projection_source(jac, site)
    a, a_err = gain(move(source, transport), readout)
    tangent = class_tangent(move(source, transport), readout)
    b, b_err = curvature([tangent, tangent])
    a_ref, b_ref = _direct_gain_curvature(_direct_tau(transport.pi, jac, site, readout.seed(), True), readout)
    assert all(np.linalg.matrix_rank(x) == 5 for x in gradient_variance(jac, site))
    assert abs(a - a_ref) <= a_err + 1e-10 * abs(a_ref) and a_err < 1e-6 * abs(a_ref)
    assert abs(b - b_ref) <= b_err + 1e-10 * abs(b_ref) and b_err < 1e-6 * abs(b_ref)


def test_range_projection_preserves_the_contracted_tangent():
    """P119 (3.5) and §4.1's null removal: with rank-one A (e > 0) the projected tau U equals the full one while tau
    itself differs (the control: reading single tau_ai is not invariant)."""
    rng = np.random.default_rng(5)
    m = 5
    f = rng.normal(size=(m * m, 1))
    pi = (f @ f.T).reshape(m, m, m, m)
    transport = Explicit(pi)
    readout = _readout(m, np.arange(3), np.arange(3, m), [0, 1, 1], [[0.4, 0.6]] * 2, 2, rng)
    site = Site(_psd(rng, m, m, 0.2), transport.adjoint(readout.seed()), 1.3, 4, 4, 0.5)
    jac = rng.normal(size=(1, 1, m, m, 1))
    assert np.linalg.matrix_rank(gradient_variance(jac, site)[0], 1e-9) == 1
    full, proj = (_direct_tau(pi, jac, site, readout.seed(), p) for p in (False, True))
    u = readout.class_sum()
    contracted = lambda tau: tau[np.ix_(readout.held, readout.train)] @ u
    tangent = class_tangent(move(projection_source(jac, site), transport), readout)
    # every class is seen here, so U's kernel shifts z by a constant per held row, which gain and H0 ignore
    assert np.allclose(contracted(full) - contracted(full).mean(1, keepdims=True),
                       tangent.z - tangent.z.mean(1, keepdims=True), rtol=1e-8, atol=0)
    assert np.allclose(contracted(proj), tangent.z, rtol=1e-8, atol=0)
    assert np.abs(full - proj).max() > 1e-2 * np.abs(proj).max()


def test_curvature_ustatistic_unbiased_over_heads_and_label_patterns():
    """P118 Th 11 and §7: sampled training-label patterns with the distinct-head U-statistic on one pattern are unbiased
    for E_labels b(E_head z) (all 27 label assignments enumerated, heads from a finite law). Controls: the squared head
    mean (bias tr Cov / V) and copies on independent label patterns fire."""
    rng = np.random.default_rng(3)
    m, vocab, law = 5, 3, np.array([0.6, 0.3, 0.1])
    f = rng.normal(size=(m * m, 6)) / np.sqrt(6)
    transport = Explicit((f @ f.T).reshape(m, m, m, m))
    gram, heads = _psd(rng, m, m, 0.2), rng.normal(size=(6, 1, 1, m, m, 2))
    train_w, held_w = rng.uniform(0.5, 1.5, 3), rng.uniform(0.5, 1.5, 2)
    labels = [np.array(c) for c in np.ndindex(3, 3, 3)]
    prob = np.array([law[c].prod() for c in labels])
    tangents, full = [], []
    for c in labels:
        seen = np.unique(c)
        readout = Readout(m, np.arange(3), np.arange(3, m), train_w, held_w, c, np.tile(law[seen], (2, 1)), vocab)
        site = Site(gram, transport.adjoint(readout.seed()), 1.3, 4, 4, 0.0)
        tangents.append([class_tangent(move(projection_source(h, site), transport), readout) for h in heads])
        full.append(np.zeros((len(heads), 2, vocab)))
        full[-1][:, :, seen] = [t.z for t in tangents[-1]]
    pair = lambda x, y: np.sum(held_w * ((x * y).sum(-1) - x.sum(-1) * y.sum(-1) / vocab)) / vocab
    target = sum(p * pair(z.mean(0), z.mean(0)) for p, z in zip(prob, full))
    draws, v = 40000, 3
    pick = rng.choice(len(labels), size=(draws, 2), p=prob)
    who = rng.integers(0, len(heads), size=(draws, v))
    ustat = np.array([curvature([tangents[pk[0]][h] for h in hs])[0] for pk, hs in zip(pick, who)])
    plugin = np.array([pair(full[pk[0]][hs].mean(0), full[pk[0]][hs].mean(0)) for pk, hs in zip(pick, who)])
    crossed = np.array([pair(full[pk[0]][hs[0]], full[pk[1]][hs[1]]) for pk, hs in zip(pick, who)])
    z = lambda x: (x.mean() - target) / (x.std() / np.sqrt(draws))
    assert abs(z(ustat)) < Z_PASS
    assert abs(z(plugin)) > Z_FIRE and abs(z(crossed)) > Z_FIRE


# ---- a finite-width two-block pre-norm attention transformer with its explicit Pi (P119 referee, transport.py)
EPS, ALPHA, VAR = 0.1, 0.5, dict(q=1.5, k=0.8, v=1.2, o=2.0)
TOKENS = np.array([[0, 1, 2, 3], [1, 4, 0, 5], [2, 6, 7, 1]])  # sequences 0, 1 train; 2 held out
BS, T = TOKENS.shape
ROWS = BS * T


def _rms(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS)


def _heads(x, wq, wk, wv, dh, dv):
    h = wq.shape[0] // dh
    q, k, v = ((x @ w.T).view(BS, T, h, d) for w, d in ((wq, dh), (wk, dh), (wv, dv)))
    scores = torch.einsum("bthd,buhd->bhtu", q, k) / dh
    p = torch.softmax(scores.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), -torch.inf), -1)
    return q, k, v, p, torch.einsum("bhtu,buhc->bthc", p, v)


def _head_jacobians(q, k, v, p, o, dh):
    """Attention's local Jacobians (P119 (2.6)-(2.8)) per sequence: (H, channel, B, T, T, d_v)."""
    vmo = v[:, None] - o[:, :, None]                                    # (b, s, w, h, c): v_w - o_s
    jq = torch.einsum("bhjsc,su->bhjsuc", torch.einsum("bhsw,bwhj,bswhc->bhjsc", p, k, vmo) / dh, torch.eye(T))
    jk = torch.einsum("bshj,bhsu,bsuhc->bhjsuc", q, p, vmo) / dh
    jv = torch.einsum("bhsu,jc->bhjsuc", p, torch.eye(v.shape[-1]))
    return {name: jac.permute(1, 2, 0, 3, 4, 5).numpy() for name, jac in (("q", jq), ("k", jk), ("v", jv))}


def _full(jac):
    """A per-sequence (..., B, T, T, d_v) Jacobian as the block-diagonal (..., rows, rows, d_v) one."""
    out = np.zeros(jac.shape[:-4] + (ROWS, ROWS, jac.shape[-1]))
    for b in range(BS):
        out[..., b * T:(b + 1) * T, b * T:(b + 1) * T, :] = jac[..., b, :, :, :]
    return out


def _finite_width(n, dh, dv, seed):
    """Weights, forward tape and the exact K_(a,s) = dz_a / dy_s of block 1's output y (before alpha), hence Pi."""
    g = torch.Generator().manual_seed(seed)
    h = n // dh
    w = dict(E=torch.randn(8, n, generator=g, dtype=torch.float64))
    for l in (1, 2):
        for b, rows, fan in (("q", h * dh, n), ("k", h * dh, n), ("v", h * dv, n)):
            w[b + str(l)] = torch.randn(rows, fan, generator=g, dtype=torch.float64) * np.sqrt(VAR[b] / fan)
        w[f"o{l}"] = torch.randn(n, h * dv, generator=g, dtype=torch.float64) * np.sqrt(VAR["o"] / (h * dv))
    x0 = w["E"][torch.as_tensor(TOKENS)]
    block = lambda x, l: _heads(_rms(x), w[f"q{l}"], w[f"k{l}"], w[f"v{l}"], dh, dv)[4].reshape(BS, T, -1) @ w[f"o{l}"].T
    x1 = x0 + ALPHA * block(x0, 1)
    x2 = x1 + ALPHA * block(x1, 2)
    x1f, x2f = x1.reshape(ROWS, n), x2.reshape(ROWS, n)
    s1, s2 = torch.sqrt((x1f ** 2).mean(-1) + EPS), torch.sqrt((x2f ** 2).mean(-1) + EPS)
    q, k, v, p, o = _heads(_rms(x1), w["q2"], w["k2"], w["v2"], dh, dv)
    pairs = [(a, s) for a in range(ROWS) for s in range(ROWS) if a // T == s // T and s % T <= a % T]
    kmat = torch.empty(len(pairs), n, n, dtype=torch.float64)
    where = {pr: i for i, pr in enumerate(pairs)}
    for r0 in range(ROWS):
        b, t0 = divmod(r0, T)
        proj = lambda wt, width: (ALPHA / s1[r0] * (wt.T - torch.outer(x1f[r0], x1f[r0] @ wt.T) / (n * s1[r0] ** 2))
                                  ).view(n, h, width)
        dq, dk, dvv = proj(w["q2"], dh), proj(w["k2"], dh), proj(w["v2"], dv)
        ds = torch.zeros(n, h, T, T, dtype=torch.float64)
        ds[:, :, t0, :t0 + 1] += torch.einsum("khd,uhd->khu", dq, k[b, :t0 + 1]) / dh
        ds[:, :, t0:, t0] += torch.einsum("thd,khd->kht", q[b, t0:], dk) / dh
        dp = p[b] * (ds - (p[b] * ds).sum(-1, keepdim=True))
        do = torch.einsum("khtu,uhc->kthc", dp, v[b])
        do[:, t0:] += torch.einsum("ht,khc->kthc", p[b][:, t0:, t0], dvv)
        for t in range(t0, T):
            r = b * T + t
            dx2 = ALPHA * (do[:, t].reshape(n, h * dv) @ w["o2"].T) + (ALPHA * torch.eye(n, dtype=torch.float64)
                                                                       if t == t0 else 0)
            kmat[where[(r, r0)]] = (dx2 - torch.outer(dx2 @ x2f[r], x2f[r]) / (n * s2[r] ** 2)) / s2[r]
    flat = kmat.view(len(pairs), -1)
    gram = (flat @ flat.T).numpy() / n
    pi = np.zeros((ROWS,) * 4)
    for i, (a, s) in enumerate(pairs):
        for j, (b2, t) in enumerate(pairs):
            pi[a, s, b2, t] = gram[i, j]
    later = _head_jacobians(q, k, v, p, o, dh)
    first = _head_jacobians(*_heads(_rms(x0), w["q1"], w["k1"], w["v1"], dh, dv), dh)
    return dict(w=w, pi=pi, kmat=kmat.numpy(), where=where, later=later, first=first, x0=_rms(x0).reshape(ROWS, n).numpy(),
                scale1=(1 / s1).numpy(), scale2=(1 / s2).numpy(), heads=h)


@pytest.fixture(scope="module")
def finite():
    return _finite_width(512, 4, 8, 0)


def _finite_readout(rng):
    classes = rng.integers(0, 3, 2 * T)
    return Readout(ROWS, np.arange(2 * T), np.arange(2 * T, ROWS), np.full(2 * T, 1 / (2 * T)), np.ones(T), classes,
                   np.full((T, len(np.unique(classes))), 1 / 3), 3)


def _layer(fw, out_var, paths="qkv"):
    """Block 2's (4.9) from its realised heads: channel weights alpha^2 sigma_b^2 sigma_o^2 / (d_v H)."""
    jac = np.concatenate([fw["later"][b] for b in "qkv"], axis=1)
    in_var = np.concatenate([np.full(fw["later"][b].shape[1], VAR[b] * (b in paths)) for b in "qkv"])
    return layer(jac, ALPHA ** 2 * out_var / (jac.shape[-1] * len(jac)) * in_var, fw["scale1"], (BS, T))


def test_matrix_free_transport_matches_explicit_pi(finite):
    """(4.8)-(4.9) with block 2's realised heads against the finite-width explicit Pi (n = 512, d_h = 4, d_v = 8): the
    adjoint is exact; the transport is within 5e-3 (realised 1.7-2.8e-3, the referee's n^-1/2 isotropy scale).
    Controls: sigma_o^2 / d_h in place of / d_v (> 0.1) and dropping the q, k paths (> 1e-2, realised 1.7-2.3e-2)."""
    rng = np.random.default_rng(1)
    exact = Explicit(finite["pi"])
    transport = Transport(ALPHA, (_layer(finite, VAR["o"]),), finite["scale2"])
    wrong = Transport(ALPHA, (_layer(finite, VAR["o"] * 8 / 4),), finite["scale2"])
    x, q = _psd(rng, ROWS, 3), _psd(rng, ROWS, ROWS)
    assert np.sum(x * transport(q)) == pytest.approx(np.sum(transport.adjoint(x) * q), rel=1e-12)
    rel = lambda t, q: np.linalg.norm(t(q) - exact(q)) / np.linalg.norm(exact(q))
    v_only = Transport(ALPHA, (_layer(finite, VAR["o"], "v"),), finite["scale2"])
    for q in (np.eye(ROWS), _finite_readout(rng).seed(), _psd(rng, ROWS, ROWS)):
        assert rel(transport, q) < 5e-3 and rel(v_only, q) > 1e-2 and rel(wrong, q) > 0.1


def test_gradient_variance_matches_finite_width(finite):
    """P119 (2.3)-(2.5), (4.3) at d_h = 4 != d_v = 8: block 1's per-coordinate variance form A_j from T* against the
    exact finite-width one (W_o and K explicit), within n^-1/2. Controls: plain sigma_o^2 (fan-in factor dropped) and
    nothing else: the answer's extra alpha^2 would be off by 1 - alpha^2 = 0.75, far outside the 0.15 band)."""
    rng = np.random.default_rng(2)
    readout = _finite_readout(rng)
    seed = readout.seed()
    adjoint = Explicit(finite["pi"]).adjoint(seed)
    site = Site(np.eye(ROWS), adjoint, VAR["o"], 4, 8, 0.0)
    plain = Site(np.eye(ROWS), adjoint, VAR["o"], 8, 8, 0.0)
    wo, kmat, where = finite["w"]["o1"].numpy(), finite["kmat"], finite["where"]
    errs = {"fixed": [], "plain": []}
    for b in "vqk":
        for h in (0, 1, finite["heads"] // 2):
            jac = finite["first"][b][h]
            for j in (0, jac.shape[0] - 1):
                wj = np.einsum("nc,suc->sun", wo[:, h * 8:(h + 1) * 8], _full(jac[j]))
                grad = np.zeros((ROWS, ROWS, wo.shape[0]))
                for (a, s), i in where.items():
                    grad[a] += wj[s] @ kmat[i]
                exact = np.einsum("ij,iun,jvn->uv", seed, grad, grad)
                exact = (exact + exact.T) / 2
                for key, form in (("fixed", gradient_variance(jac, site)[j]), ("plain", gradient_variance(jac, plain)[j])):
                    errs[key].append(np.linalg.norm(form - exact) / np.linalg.norm(exact))
    errs = {k: np.mean(v) for k, v in errs.items()}
    assert errs["fixed"] < 0.15 and errs["plain"] > 0.5


def test_query_gain_is_defined_at_uniform_attention():
    """P118 §1.2: a uniform softmax row at fixed d_h still has dO/dq != 0 (finite differences of the attention op), so
    W_Q's source and gain are finite and nonzero; W_K's Jacobian vanishes at q = 0, so its source is exactly zero."""
    d = 2
    q = np.array([[0.3, -0.2], [1.0, 0.0]])
    k, v = np.array([[0.0, 1.0], [0.0, -1.0]]), np.array([[1.0], [-1.0]])

    def attend(q, k):
        scores = np.where(np.tril(np.ones((2, 2))) > 0, q @ k.T / d, -np.inf)
        p = np.exp(scores - scores.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)) @ v

    def jacobian(which, q, k):
        out = np.zeros((d, 1, 4, 4, 1))                                # two copies: rows 0-1 train, 2-3 held
        for u in range(2):
            for j in range(d):
                step = np.zeros((2, d))
                step[u, j] = 1e-6
                args = lambda sgn: (q + sgn * step, k) if which == "q" else (q, k + sgn * step)
                block = (attend(*args(1)) - attend(*args(-1))) / 2e-6
                out[j, 0, :2, u] = out[j, 0, 2:, 2 + u] = block
        return out

    assert np.allclose(jacobian("q", q, k)[:, 0, 1, 1, 0], [0, 0.5], atol=1e-8)   # the uniform row t = 1
    rng = np.random.default_rng(4)
    f = rng.normal(size=(16, 6))
    transport = Explicit((f @ f.T).reshape(4, 4, 4, 4))
    readout = _readout(4, [0, 1], [2, 3], [0, 1], [[0.7, 0.2]] * 2, 3, rng)
    site = Site(_psd(rng, 4, 4, 0.2), transport.adjoint(readout.seed()), 1.0, d, 1, 0.0)
    value, err = gain(move(projection_source(jacobian("q", q, k), site), transport), readout)
    assert abs(value) > 1e3 * err > 0
    assert not projection_source(jacobian("k", 0 * q, k), site).q.any()


def test_tangent_source_keeps_small_nonzero_variance():
    """Under sign a coordinate with tiny gradient variance v still moves tau U by O(1) (L_0(v) ~ v^-1/2 against a
    contraction ~ sqrt v): tangent n + eps r, n in P's null space, r its top eigenvector, tends to the analytic eps -> 0
    limit down to v ~ 1e-12 ||P||; only the exact null tangent (v zero to rounding) contributes nothing."""
    f, jac, site, transport, readout = _system(13, 5, 1, 1, 3, [0, 1, 1], 0.0, pi_rank=1)
    lam, vec = np.linalg.eigh(site.adjoint)
    null, top = vec[:, 0], vec[:, -1]
    assert abs(lam[0]) < 1e-12 * lam[-1]
    limit = np.sqrt(2 / np.pi / lam[-1]) * (np.outer(null, top) + np.outer(top, null))
    target = gain(move(Source(limit, 0.0), transport), readout)[0]
    for eps in (1e-3, 1e-6):
        value = gain(move(tangent_source((null + eps * top)[None, :, None], 1.0, site), transport), readout)[0]
        assert value == pytest.approx(target, rel=10 * eps) and abs(target) > 1e-2
    assert not tangent_source(null[None, :, None], 1.0, site).q.any()


def test_invalid_inputs_raise(monkeypatch):
    """Every refusal path: indefinite Gram, a quadrature budget missed at the panel cap, and each malformed Readout."""
    with pytest.raises(ValueError, match="indefinite"):
        sqrt_psd(np.diag([1.0, 1.0, -1e-3]))
    monkeypatch.setattr(adam_gauss, "_MAX_PANELS", 8)
    with pytest.raises(ArithmeticError, match="budget"):
        damped_gain(1.0, 0.5, rtol=1e-12)
    monkeypatch.undo()
    good = dict(rows=5, train=np.arange(3), held=np.arange(3, 5), train_weight=np.ones(3), held_weight=np.ones(2),
                train_class=np.array([0, 1, 1]), held_prob=np.full((2, 2), 0.3), vocab=3)
    Readout(**good)
    for change in (dict(held=np.arange(2, 4)), dict(train_weight=np.ones(2)), dict(held_weight=np.ones(3)),
                   dict(held_prob=np.full((2, 3), 0.3)), dict(held_prob=np.array([[0.7, 0.4], [0.3, 0.3]])),
                   dict(held_prob=np.array([[-0.1, 0.3], [0.3, 0.3]])), dict(vocab=2)):
        with pytest.raises(ValueError):
            Readout(**{**good, **change})


def test_head_width_sets_the_isotropy_constant():
    """n Var(W_o) = sigma_o^2 (n / H) / d_v with H != n / d_h: A_j scales with the given width per head."""
    f, jac, site, transport, readout = _system(2, 5, 2, 3, 3, [0, 1, 1], 0.0)
    wide = Site(site.gram, site.adjoint, 2.0, 6.0, 3, 0.0)
    assert wide.head_var == 4.0
    direct = 4.0 * np.einsum("jsuc,st,jtvc->juv", jac[:, 0], site.adjoint, jac[:, 0])
    assert np.allclose(gradient_variance(jac, wide), (direct + direct.transpose(0, 2, 1)) / 2, rtol=1e-12, atol=0)
