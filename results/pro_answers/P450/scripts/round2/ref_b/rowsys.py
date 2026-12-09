"""Referee's own vectorised implementations (reps x n) of Models A and B: executed networks and Lemma R row systems.
Row systems written from the Lemma R formulas (B_CLT.md §1), not from the author's models.py.
freeze: dict of conditioning scalars to replace by fixed values (power checks / 'naive' variance)."""
import numpy as np

phi = np.tanh
dphi = lambda x: 1.0 / np.cosh(x) ** 2
m = lambda a: a.mean(axis=-1, keepdims=True)


def execA(n, reps, eta, y, rng):
    u, v = rng.standard_normal((reps, n)), rng.standard_normal((reps, n))
    W = rng.standard_normal((reps, n, n)) / np.sqrt(n)
    h = np.einsum('rij,rj->ri', W, u)
    f0 = m(v * phi(h))
    chi = f0 - y
    dh = v * dphi(h)
    a = np.einsum('rji,rj->ri', W, dh)
    u1 = u - eta * chi * a
    v1 = v - eta * chi * phi(h)
    g = np.einsum('rij,rj->ri', W, u1) - eta * chi * dh * m(u * u1)
    return f0[:, 0], m(v1 * phi(g))[:, 0]


def rowsA(n, reps, eta, y, rng, freeze=None, wrong=None):
    fr = freeze or {}
    u, v, e1, e2, e3 = (rng.standard_normal((reps, n)) for _ in range(5))
    q = m(u * u)
    h = np.sqrt(q) * e1
    f0 = m(v * phi(h))
    chi = f0 - y
    dh = v * dphi(h)
    A = fr.get('A', m(h * dh))
    D = m(dh * dh)
    B = fr.get('B', m(u * e2))
    if wrong == 'noproj':
        B = 0.0
    a = (A / q) * u + np.sqrt(D) * (e2 - (B / q) * u)
    u1 = u - eta * chi * a
    v1 = v - eta * chi * phi(h)
    c = m(u * a) / q
    r = a - c * u
    s2 = m(r * r)
    dcoef = m(a * r) / D
    if wrong == 'zdot1':
        dcoef = 1.0
    E3 = fr.get('E3', m(dh * e3))
    if wrong == 'noproj':
        E3 = 0.0
    Wa = c * h + dcoef * dh + np.sqrt(s2) * (e3 - (E3 / D) * dh)
    g = h - eta * chi * Wa - eta * chi * dh * m(u * u1)
    return f0[:, 0], m(v1 * phi(g))[:, 0]


def execB(n, reps, eta, y, rng):
    U, v = rng.standard_normal((reps, n)), rng.standard_normal((reps, n))
    W = rng.standard_normal((reps, n, n)) / np.sqrt(n)
    x1 = phi(U)
    h2 = np.einsum('rij,rj->ri', W, x1)
    f0 = m(v * phi(h2))
    chi = f0 - y
    dh2 = v * dphi(h2)
    dh1 = dphi(U) * np.einsum('rji,rj->ri', W, dh2)
    x1p = phi(U - eta * chi * dh1)
    v1 = v - eta * chi * phi(h2)
    h2p = np.einsum('rij,rj->ri', W, x1p) - eta * chi * dh2 * m(x1 * x1p)
    return f0[:, 0], m(v1 * phi(h2p))[:, 0]


def rowsB(n, reps, eta, y, rng, freeze=None):
    fr = freeze or {}
    U, v, e1, e2, e3 = (rng.standard_normal((reps, n)) for _ in range(5))
    x1 = phi(U)
    q1 = m(x1 * x1)
    h2 = np.sqrt(q1) * e1
    f0 = m(v * phi(h2))
    chi = f0 - y
    dh2 = v * dphi(h2)
    A = fr.get('A', m(h2 * dh2))
    D = m(dh2 * dh2)
    B = fr.get('B', m(x1 * e2))
    dx1 = (A / q1) * x1 + np.sqrt(D) * (e2 - (B / q1) * x1)
    x1p = phi(U - eta * chi * dphi(U) * dx1)
    v1 = v - eta * chi * phi(h2)
    c = m(x1 * x1p) / q1
    r = x1p - c * x1
    s2 = m(r * r)
    Dr = fr.get('Dr', m(dx1 * r))
    E3 = fr.get('E3', m(dh2 * e3))
    Wx = c * h2 + (Dr / D) * dh2 + np.sqrt(s2) * (e3 - (E3 / D) * dh2)
    h2p = Wx - eta * chi * dh2 * m(x1 * x1p)
    return f0[:, 0], m(v1 * phi(h2p))[:, 0]


def chunked(fn, n, reps, chunk, *args, **kw):
    out0, out1 = [], []
    done = 0
    while done < reps:
        k = min(chunk, reps - done)
        a, b = fn(n, k, *args, **kw)
        out0.append(a)
        out1.append(b)
        done += k
    return np.concatenate(out0), np.concatenate(out1)
