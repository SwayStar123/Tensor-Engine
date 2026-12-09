"""Model A (vector u through square W, used as W, W^T, W) and Model B (two-hidden-layer MLP), one SGD step.
Executed networks and their iid-row representations (Lemma R)."""
import numpy as np

phi = np.tanh
dphi = lambda x: 1.0 / np.cosh(x) ** 2


def exec_A(n, eta, y, rng):
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    h = W @ u
    f0 = v @ phi(h) / n
    chi = f0 - y
    dh = v * dphi(h)
    u1 = u - eta * chi * (W.T @ dh)
    v1 = v - eta * chi * phi(h)
    g = W @ u1 - eta * chi * dh * (u @ u1 / n)
    return f0, v1 @ phi(g) / n


def exec_B(n, eta, y, rng):
    U, v = rng.standard_normal(n), rng.standard_normal(n)
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    x1 = phi(U)
    h2 = W @ x1
    f0 = v @ phi(h2) / n
    chi = f0 - y
    dh2 = v * dphi(h2)
    dh1 = dphi(U) * (W.T @ dh2)
    x1p = phi(U - eta * chi * dh1)
    v1 = v - eta * chi * phi(h2)
    h2p = W @ x1p - eta * chi * dh2 * (x1 @ x1p / n)
    return f0, v1 @ phi(h2p) / n


# iid-row representations: w columns are (u or U, v, e1, e2, e3); th = scalars in program order.
def rows_A(w, th, eta, y):
    u, v, e1, e2, e3 = w.T
    q, f0, A, D, B, Cua, Caa, E3, Cuu1 = (list(th) + [0.0] * 9)[:9]
    out = {}
    h = np.sqrt(max(q, 1e-12)) * e1
    dh = v * dphi(h)
    chi = f0 - y
    out['h'], out['dh'] = h, dh
    a = (A / q if q else 0) * u + np.sqrt(max(D, 0)) * (e2 - (B / q if q else 0) * u)
    out['a'] = a
    u1 = u - eta * chi * a
    s3sq = max(Caa - (Cua ** 2 / q if q else 0), 0)
    Wa = (Cua / q if q else 0) * h + (s3sq / D if D else 0) * dh + np.sqrt(s3sq) * (e3 - (E3 / D if D else 0) * dh)
    g = h - eta * chi * Wa - eta * chi * dh * Cuu1
    out['u1'], out['g'] = u1, g
    out['v1'] = v - eta * chi * phi(h)
    return out


def moments_A(eta, y):
    R = lambda w, th: rows_A(w, th, eta, y)
    u = lambda w: w[:, 0]
    v = lambda w: w[:, 1]
    return [
        lambda w, th: u(w) ** 2,                                   # q
        lambda w, th: v(w) * phi(R(w, th)['h']),                    # f0
        lambda w, th: (lambda r: r['h'] * r['dh'])(R(w, th)),       # A
        lambda w, th: R(w, th)['dh'] ** 2,                          # D
        lambda w, th: u(w) * w[:, 3],                               # B
        lambda w, th: u(w) * R(w, th)['a'],                         # Cua
        lambda w, th: R(w, th)['a'] ** 2,                           # Caa
        lambda w, th: R(w, th)['dh'] * w[:, 4],                     # E3
        lambda w, th: u(w) * R(w, th)['u1'],                        # Cuu1
        lambda w, th: (lambda r: r['v1'] * phi(r['g']))(R(w, th)),  # f1
    ]


def exec_A_rep(n, eta, y, rng):
    w = rng.standard_normal((n, 5))
    ms = moments_A(eta, y)
    th = np.zeros(len(ms))
    for k, m in enumerate(ms):
        th[k] = m(w, th).mean()
    return th[1], th[-1]


def rows_B(w, th, eta, y):
    U, v, e1, e2, e3 = w.T
    q1, f0, A, D, B, C, X2, Dr, E3 = (list(th) + [0.0] * 9)[:9]
    out = {}
    x1 = phi(U)
    h2 = np.sqrt(max(q1, 1e-12)) * e1
    dh2 = v * dphi(h2)
    chi = f0 - y
    dx1 = (A / q1) * x1 + np.sqrt(max(D, 0)) * (e2 - (B / q1) * x1)
    x1p = phi(U - eta * chi * dphi(U) * dx1)
    c = C / q1
    s3sq = max(X2 - C ** 2 / q1, 0)
    h2p = c * h2 + (Dr / D if D else 0) * dh2 + np.sqrt(s3sq) * (e3 - (E3 / D if D else 0) * dh2) - eta * chi * dh2 * C
    out.update(x1=x1, h2=h2, dh2=dh2, dx1=dx1, x1p=x1p, r=x1p - c * x1, h2p=h2p, v1=v - eta * chi * phi(h2))
    return out


def moments_B(eta, y):
    R = lambda w, th: rows_B(w, th, eta, y)
    return [
        lambda w, th: phi(w[:, 0]) ** 2,                            # q1
        lambda w, th: w[:, 1] * phi(R(w, th)['h2']),                # f0
        lambda w, th: (lambda r: r['h2'] * r['dh2'])(R(w, th)),     # A
        lambda w, th: R(w, th)['dh2'] ** 2,                         # D
        lambda w, th: phi(w[:, 0]) * w[:, 3],                       # B
        lambda w, th: (lambda r: r['x1'] * r['x1p'])(R(w, th)),     # C
        lambda w, th: R(w, th)['x1p'] ** 2,                         # X2
        lambda w, th: (lambda r: r['dx1'] * r['r'])(R(w, th)),      # Dr
        lambda w, th: R(w, th)['dh2'] * w[:, 4],                    # E3
        lambda w, th: (lambda r: r['v1'] * phi(r['h2p']))(R(w, th)),  # f1
    ]


def exec_B_rep(n, eta, y, rng):
    w = rng.standard_normal((n, 5))
    ms = moments_B(eta, y)
    th = np.zeros(len(ms))
    for k, m in enumerate(ms):
        th[k] = m(w, th).mean()
    return th[1], th[-1]
