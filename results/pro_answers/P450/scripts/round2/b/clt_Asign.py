"""Theorem 3 check: Model A with the vector u trained by SIGN descent (u1 = u - eta sign(chi0 W^T dh)), W, v by SGD.
The kink argument a = W^T dh is affine in its innovation e2 with scalar pivot sqrt(D) (Prop 3.2 form).
Compare: IF covariance (J by central differences of population means: includes the flip-surface terms) /
'pathwise' covariance (kink pattern frozen at the limit scalars: drops the flip-surface terms) / executed networks."""
import functools
import numpy as np
from iflib import population, influence
from models import phi, dphi

print = functools.partial(print, flush=True)
eta, y = 0.7, 1.0


def moments_true(frozen=None):
    R = lambda w, th: rows2(w, th, None if frozen is None else frozen(w))
    return [
        lambda w, th: w[:, 0] ** 2,
        lambda w, th: w[:, 1] * phi(R(w, th)['h']),
        lambda w, th: (lambda r: r['h'] * r['dh'])(R(w, th)),
        lambda w, th: R(w, th)['dh'] ** 2,
        lambda w, th: w[:, 0] * w[:, 3],
        lambda w, th: w[:, 0] * R(w, th)['sa'],          # Cus = <u, sa>/n
        lambda w, th: R(w, th)['a'] * R(w, th)['sa'],    # Cas = <a, sa>/n
        lambda w, th: R(w, th)['sa'] ** 2,               # Css
        lambda w, th: R(w, th)['dh'] * w[:, 4],          # E3
        lambda w, th: w[:, 0] * R(w, th)['u1'],          # Cuu1
        lambda w, th: (lambda r: r['v1'] * phi(r['g']))(R(w, th)),
    ]


def rows2(w, th, frozen_sign=None):
    u, v, e1, e2, e3 = w.T
    q, f0, A, D, B, Cus, Cas, Css, E3, Cuu1 = (list(th) + [0.0] * 10)[:10]
    h = np.sqrt(max(q, 1e-12)) * e1
    dh = v * dphi(h)
    chi = f0 - y
    a = (A / q if q else 0) * u + np.sqrt(max(D, 0)) * (e2 - (B / q if q else 0) * u)
    sa = np.sign(chi * a) if frozen_sign is None else frozen_sign
    u1 = u - eta * sa
    Cua = A + np.sqrt(max(D, 0)) * (B - B)  # <u,a>/n = (A/q) q + sqrt(D)(B - (B/q) q) = A
    aPs = Cas - Cua * Cus / q if q else 0          # <a, P_u^perp sa>/n
    s3sq = max(Css - Cus ** 2 / q, 0) if q else 0  # |P_u^perp sa|^2/n
    Wsa = (Cus / q if q else 0) * h + (aPs / D if D else 0) * dh + np.sqrt(s3sq) * (e3 - (E3 / D if D else 0) * dh)
    g = h - eta * Wsa - eta * chi * dh * Cuu1
    return dict(h=h, dh=dh, a=a, sa=sa, u1=u1, g=g, v1=v - eta * chi * phi(h))


def exec_Asign(n, rng):
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    h = W @ u
    f0 = v @ phi(h) / n
    chi = f0 - y
    dh = v * dphi(h)
    u1 = u - eta * np.sign(chi * (W.T @ dh))
    v1 = v - eta * chi * phi(h)
    g = W @ u1 - eta * chi * dh * (u @ u1 / n)
    return f0, v1 @ phi(g) / n


def rep_Asign(n, rng):
    w = rng.standard_normal((n, 5))
    ms = moments_true()
    th = np.zeros(len(ms))
    for k, m in enumerate(ms):
        th[k] = m(w, th).mean()
    return th[1], th[-1]


if __name__ == '__main__':
    rng = np.random.default_rng(11)
    from scipy.stats import ks_2samp
    E = np.array([exec_Asign(30, rng) for _ in range(20000)])
    Rr = np.array([rep_Asign(30, rng) for _ in range(20000)])
    print('Lemma R check n=30: f1 mean %.4f/%.4f sd %.4f/%.4f KS p=%.3f' % (
        E[:, 1].mean(), Rr[:, 1].mean(), E[:, 1].std(), Rr[:, 1].std(), ks_2samp(E[:, 1], Rr[:, 1]).pvalue))
    w = rng.standard_normal((4_000_000, 5))
    ms = moments_true()
    th = population(ms, w)
    J, IF = influence(ms, w, th, h=2e-3)
    sa0 = rows2(w, th)['sa']
    msf = moments_true(frozen=lambda ww: sa0 if ww is w else None)
    Jf, IFf = influence(msf, w, th, h=2e-3)
    print('limits', np.round(th, 4))
    print('theory (with flip-surface): Var f1 = %.4f   pathwise (flip terms dropped): %.4f' % (IF[-1].var(), IFf[-1].var()))
    print('flip-surface Jacobian entries (J - J_pathwise) in rows Cus, Cas, Css, Cuu1, f1:')
    print(np.round((J - Jf)[5:, :5], 3))
    for n, reps in [(250, 6000)]:
        Z = np.array([exec_Asign(n, rng) for _ in range(reps)])
        z1 = np.sqrt(n) * (Z[:, 1] - th[-1])
        print('n=%5d mean %.4f (se %.4f) Var f1 %.4f' % (n, z1.mean(), z1.std() / np.sqrt(reps), z1.var()))
