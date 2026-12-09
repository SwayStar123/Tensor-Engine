"""Thm 3 check (Model A, u trained by sign descent, W and v by SGD): referee's vectorised executed network and row
system; Lemma R at n = 4 / 8; Var sqrt(n)(f1 - f1lim) from the row system at n = 20000 vs the author's theory
values 0.3704 (with flip-surface Jacobian) and 0.3563 (flip terms dropped); mean across n for centring."""
import numpy as np
from scipy.stats import ks_2samp
from rowsys import phi, dphi, m, chunked
eta, y = 0.7, 1.0


def execS(n, reps, rng):
    u, v = rng.standard_normal((reps, n)), rng.standard_normal((reps, n))
    W = rng.standard_normal((reps, n, n)) / np.sqrt(n)
    h = np.einsum('rij,rj->ri', W, u)
    f0 = m(v * phi(h))
    chi = f0 - y
    dh = v * dphi(h)
    u1 = u - eta * np.sign(chi * np.einsum('rji,rj->ri', W, dh))
    v1 = v - eta * chi * phi(h)
    g = np.einsum('rij,rj->ri', W, u1) - eta * chi * dh * m(u * u1)
    return f0[:, 0], m(v1 * phi(g))[:, 0]


def rowsS(n, reps, rng):
    u, v, e1, e2, e3 = (rng.standard_normal((reps, n)) for _ in range(5))
    q = m(u * u)
    h = np.sqrt(q) * e1
    f0 = m(v * phi(h))
    chi = f0 - y
    dh = v * dphi(h)
    D = m(dh * dh)
    a = (m(h * dh) / q) * u + np.sqrt(D) * (e2 - (m(u * e2) / q) * u)
    sa = np.sign(chi * a)
    u1 = u - eta * sa
    c = m(u * sa) / q
    r = sa - c * u
    Wsa = c * h + (m(a * r) / D) * dh + np.sqrt(m(r * r)) * (e3 - (m(dh * e3) / D) * dh)
    g = h - eta * Wsa - eta * chi * dh * m(u * u1)
    v1 = v - eta * chi * phi(h)
    return f0[:, 0], m(v1 * phi(g))[:, 0]


if __name__ == '__main__':
    rng = np.random.default_rng(2024)
    for n in [4, 8]:
        E = chunked(execS, n, 200000, 50000, rng)
        R = chunked(rowsS, n, 200000, 50000, rng)
        print('n=%d f1 exec mean %.4f sd %.4f | rows %.4f %.4f | KS p=%.3f' % (
            n, E[1].mean(), E[1].std(), R[1].mean(), R[1].std(), ks_2samp(E[1], R[1]).pvalue), flush=True)
    fl = chunked(rowsS, 4_000_000, 10, 1, rng)[1]
    print('f1 limit (rows n=4e6, 10 reps): %.5f +- %.5f (author: 0.6202)' % (fl.mean(), fl.std() / np.sqrt(10)), flush=True)
    fl = fl.mean()
    n, reps = 20000, 30000
    f0, f1 = chunked(rowsS, n, reps, 250, rng)
    print('rows n=%d reps=%d: Var sqrt n (f1 - lim) = %.4f (se %.4f; lim error adds %.4f to mean only)' % (
        n, reps, n * f1.var(), n * f1.var() * np.sqrt(2 / reps), 0), flush=True)
    for n, reps in [(250, 200000), (1000, 100000)]:
        f0, f1 = chunked(rowsS, n, reps, 2000, rng)
        z = np.sqrt(n) * (f1 - fl)
        print('n=%d mean sqrt n (f1-lim) %.4f (se %.4f) Var %.4f' % (n, z.mean(), z.std() / np.sqrt(reps), z.var()), flush=True)
