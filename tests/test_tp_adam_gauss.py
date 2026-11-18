"""`tp.adam_gauss` against brute force (ported from the P118 / P119 referee scripts): Monte Carlo over an explicit
Gaussian readout and input coordinate (calibrated z-tests), quadrature references, label enumeration, and a finite-width
transformer's explicit Pi. Each formula with a natural wrong twin has a control that must fire."""
import numpy as np
import pytest
import torch
from scipy import integrate

from tensor_engine.tp.adam_gauss import (ClassTangent, Layer, Readout, Site, Source, Transport, class_tangent,
                                         curvature, damped_gain, gain, gradient_variance, mu, projection_source,
                                         range_moment, tangent_source)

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
    """mu (P119 §3.1) and L_e (3.1) against direct quadrature; the certificate covers; mu = 1 (sign's L_0) fires."""
    for z in (0.0, 1e-3, 0.7, 12.0, 39.9, 40.0, 300.0):
        assert mu(np.array([z]))[0] == pytest.approx(_mu_quad(z), rel=1e-10)
    for e in (0.05, 0.4, 3.0):
        for v in (0.01, 1.0, 7.0):
            value, err = damped_gain(v, e)
            ref = integrate.quad(lambda z: 2 * PHI(z) * e / (e + np.sqrt(v) * z) ** 2, 0, 40, epsabs=0, epsrel=1e-13,
                                 limit=500, points=[e / np.sqrt(v)])[0]
            assert abs(value - ref) <= err <= 1e-7 * ref
            assert abs(np.sqrt(2 / np.pi / v) - ref) > 1e3 * err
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
        rm = range_moment(a, gram, e, rtol)
        assert np.all(np.abs(rm.weights - ref) <= rm.err)
        assert np.all(rm.err <= 4 * rtol * ref)
        trunc = np.array([integrate.quad(f, rm.cutoff, np.inf, args=(k,), epsabs=0, epsrel=1e-10, limit=1000)[0]
                          for k in range(rank)])
        assert np.all(trunc <= rm.tail) and np.all(rm.tail <= 50 * trunc)



def _system(seed, m, d, d_v, vocab, classes, e, gram_rank=None):
    """A random explicit Pi, one head's channel Jacobians, an input Gram and labels: train rows 0..N_T-1, the rest held."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(m * m, 6)) / np.sqrt(6)
    pi = (f @ f.T).reshape(m, m, m, m)
    n_t = len(classes)
    seen = len(np.unique(classes))
    prob = rng.dirichlet(np.ones(vocab), m - n_t)[:, :seen]
    readout = _readout(m, np.arange(n_t), np.arange(n_t, m), classes, prob, vocab, rng)
    transport = Explicit(pi)
    gram = _psd(rng, m, gram_rank or m, 0.0 if gram_rank else 0.2)
    site = Site(gram, transport.adjoint(readout.seed()), 1.3, 4, 4, e)
    return f, rng.normal(size=(d, m, m, d_v)), site, transport, readout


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


@pytest.mark.parametrize("d_v, vocab, classes, e", [(2, 3, [0, 1, 1], 0.4), (2, 3, [0, 1, 1], 0.0),
                                                    (1, 2, [0, 1, 1], 0.0)])
def test_projection_gain_matches_explicit_readout_step(d_v, vocab, classes, e):
    """P118 Th 2 + P119 (3.2)-(4.5): the eliminated gain equals Monte Carlo of the real psi step on drawn readouts and
    input coordinates (the last case: rank-one A under sign, where single tau_ai diverge). Controls: L_e taken at
    E x'Ax (Jensen plug-in) and SGD's M = C fire."""
    m, d = 5, 2
    f, jac, site, transport, readout = _system(8, m, d, d_v, vocab, classes, e)
    g = site.head_var
    root = np.linalg.cholesky(site.gram)
    tangent_of = lambda j, rng, n: np.sqrt(g) * np.einsum("suc,nu->nsc", jac[j], rng.normal(size=(n, m)) @ root.T)
    mean, se = _mc_gain(f, tangent_of, d, site, readout, e, 400000, 3)
    value, err = gain([projection_source(jac, site)], transport, readout)
    assert err < 1e-6 * abs(value)
    assert abs(mean - value) < Z_PASS * se
    plug = np.zeros((m, m))
    for j, a in enumerate(gradient_variance(jac, site)):
        v = np.sum(a * site.gram)
        plug += g * damped_gain(v, e)[0] * np.einsum("suc,uv,tvc->st", jac[j], site.gram, jac[j])
    assert abs(gain([Source(plug, 0 * plug)], transport, readout)[0] - mean) > Z_FIRE * se
    sgd = g * np.einsum("jsuc,uv,jtvc->st", jac, site.gram, jac)
    assert abs(gain([Source(sgd, 0 * sgd)], transport, readout)[0] - mean) > Z_FIRE * se


@pytest.mark.parametrize("e", [0.0, 0.4])
def test_tangent_gain_matches_explicit_readout_step(e):
    """P119 (4.6)-(4.7): coordinates without an input integral (W_o: g = 1; per-head parameters: g = n Var(W_o)).
    Control: the step without L_e (SGD) fires."""
    m = 5
    f, jac, site, transport, readout = _system(11, m, 2, 3, 3, [0, 1, 1], e)
    tangents = jac[:, :, 0, :]                                  # (k, M, c): two coordinates' head tangents
    for weight in (1.0, site.head_var):
        tangent_of = lambda j, rng, n: np.broadcast_to(np.sqrt(weight) * tangents[j], (n,) + tangents[j].shape)
        mean, se = _mc_gain(f, tangent_of, len(tangents), site, readout, e, 200000, 5)
        value, err = gain([tangent_source(tangents, weight, site)], transport, readout)
        assert err < 1e-6 * abs(value)
        assert abs(mean - value) < Z_PASS * se
        sgd = weight * np.einsum("ksc,ktc->st", tangents, tangents)
        assert abs(gain([Source(sgd, 0 * sgd)], transport, readout)[0] - mean) > Z_FIRE * se
