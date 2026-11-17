"""P119 §5: Wishart-conditioned score law (5.1), value integration (5.3), GDN unrolling (5.4), the GDN-RMS double
Laplace integral (5.5), and the cube quadrature bound (5.6)."""
import math
import numpy as np
from scipy import integrate
from common import check, summary

rng = np.random.default_rng(1195)
d, T, sq, sk, sv = 4, 4, 1.1, 0.9, 1.3
G = rng.standard_normal((T, T))
C = G @ G.T / T + 0.2 * np.eye(T)
Lc = np.linalg.cholesky(C)
t, s = 3, 2                      # query rows; keys I = {0..t}, J = {0..s}
NS = 2_000_000


def softmax_rows(sc):
    p = np.exp(sc - sc.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


# direct: q, k, v Gaussian fields with channel covariance sigma^2 C
Zq, Zk, Zv = (rng.standard_normal((NS, T, d)) for _ in range(3))
q = sq * np.einsum("tu,nuc->ntc", Lc, Zq)
k = sk * np.einsum("tu,nuc->ntc", Lc, Zk)
v = sv * np.einsum("tu,nuc->ntc", Lc, Zv)
pt = softmax_rows(np.einsum("nc,nuc->nu", q[:, t], k[:, :t + 1]) / d)
ps = softmax_rows(np.einsum("nc,nuc->nu", q[:, s], k[:, :s + 1]) / d)
direct = pt[:, 1] * ps[:, 0]                                   # E[p_{t,1} p_{s,0}]


def conditional(drop_offdiag=False):
    """(5.1): draw W = Gram of (q_t, q_s) from its Wishart law, then the scores from N(0, sk^2/d^2 [W_ab C_IJ])."""
    Zw = rng.standard_normal((NS, d, 2)) @ np.linalg.cholesky(sq ** 2 * C[np.ix_([t, s], [t, s])]).T
    W = np.einsum("nca,ncb->nab", Zw, Zw)
    if drop_offdiag:
        W[:, 0, 1] = W[:, 1, 0] = 0
    I, J = np.arange(t + 1), np.arange(s + 1)
    idx = np.concatenate([I, J])
    blk = np.zeros((NS, len(idx), len(idx)))
    blk[:, :len(I), :len(I)] = W[:, :1, :1] * C[np.ix_(I, I)]
    blk[:, :len(I), len(I):] = W[:, :1, 1:] * C[np.ix_(I, J)]
    blk[:, len(I):, :len(I)] = W[:, 1:, :1] * C[np.ix_(J, I)]
    blk[:, len(I):, len(I):] = W[:, 1:, 1:] * C[np.ix_(J, J)]
    blk *= sk ** 2 / d ** 2
    ev, evec = np.linalg.eigh(blk)
    sc = np.einsum("nij,nj->ni", evec * np.sqrt(np.clip(ev, 0, None))[:, None, :], rng.standard_normal((NS, len(idx))))
    return softmax_rows(sc[:, :len(I)])[:, 1] * softmax_rows(sc[:, len(I):])[:, 0]


cond = conditional()
z = (direct.mean() - cond.mean()) / math.sqrt(direct.var() / NS + cond.var() / NS)
check("(5.1) Wishart-conditioned Gaussian scores reproduce E[p_t1 p_s0]", abs(z) < 4,
      f"direct {direct.mean():.5f}, conditional {cond.mean():.5f}, z={z:+.2f}")
wrong = conditional(drop_offdiag=True)
zw = (direct.mean() - wrong.mean()) / math.sqrt(direct.var() / NS + wrong.var() / NS)
check("control: dropping W_12 (independent queries) fails", abs(zw) > 6, f"z={zw:+.1f}")

# (5.3) E[o_tc o_sc'] = delta sigma_v^2 E[p_t' C_IJ p_s]
o = np.einsum("nu,nuc->nc", pt, v[:, :t + 1]), np.einsum("nu,nuc->nc", ps, v[:, :s + 1])
lhs = np.einsum("nc,nc->n", o[0], o[1]) / d
rhs = sv ** 2 * np.einsum("nu,uv,nv->n", pt, C[:t + 1, :s + 1], ps)
off = (o[0][:, 0] * o[1][:, 1])
zz = (lhs.mean() - rhs.mean()) / (np.std(lhs - rhs) / math.sqrt(NS))
check("(5.3) value integration", abs(zz) < 4 and abs(off.mean()) < 4 * off.std() / math.sqrt(NS),
      f"z={zz:+.2f}; cross-channel mean {off.mean():+.5f}")


# (5.4) GDN unrolling o_t = sum_r h_tr v_r
def scan(al, be, kk, vv, qq):
    S = np.zeros((vv.shape[1], kk.shape[1]))
    out = []
    for i in range(len(al)):
        S = al[i] * S @ (np.eye(kk.shape[1]) - be[i] * np.outer(kk[i], kk[i])) + be[i] * np.outer(vv[i], kk[i])
        out.append(S @ qq[i])
    return np.array(out)


Tg, dk, dv = 6, 3, 4
al, be = rng.uniform(0.3, 1, Tg), rng.uniform(0, 1, Tg)
kk = rng.standard_normal((Tg, dk))
kk /= np.linalg.norm(kk, axis=1, keepdims=True)
qq, vv = rng.standard_normal((Tg, dk)), rng.standard_normal((Tg, dv))
h = np.zeros((Tg, Tg))
for tt in range(Tg):
    for r in range(tt + 1):
        P = np.eye(dk)
        for j in range(r + 1, tt + 1):
            P = P @ (al[j] * (np.eye(dk) - be[j] * np.outer(kk[j], kk[j])))
        h[tt, r] = be[r] * kk[r] @ P @ qq[tt]
check("(5.4) o_t = sum_r h_tr v_r", np.max(np.abs(scan(al, be, kk, vv, qq) - h @ vv)) < 1e-12,
      f"max diff {np.max(np.abs(scan(al, be, kk, vv, qq) - h @ vv)):.1e}")

# (5.5) E[N_eps(o_t).N_eps(o_s)/d_v] for o channels iid N(0, [[A, C*],[C*, B]])
worst = 0
for (A, B, Cs, eps, dv) in ((1.0, 0.7, 0.5, 0.1, 4), (2.0, 0.3, -0.6, 0.01, 8), (0.5, 0.5, 0.45, 1.0, 2)):
    def integrand(u, w):
        Dl = (1 + 2 * A * u / dv) * (1 + 2 * B * w / dv) - 4 * Cs ** 2 * u * w / dv ** 2
        return (u * w) ** -0.5 * math.exp(-eps * (u + w)) * Dl ** (-dv / 2 - 1)
    # substitute u = x^2, w = y^2 to remove the (uw)^-1/2 singularity
    val = Cs / math.pi * 4 * integrate.dblquad(lambda y, x: integrand(x * x, y * y) * x * y, 0, np.inf, 0, np.inf,
                                               epsabs=1e-11)[0]
    Lo = np.linalg.cholesky(np.array([[A, Cs], [Cs, B]]))
    X = rng.standard_normal((2_000_000, dv, 2)) @ Lo.T
    N = lambda o: o / np.sqrt(eps + (o ** 2).sum(1, keepdims=True) / dv)
    mc = (N(X[:, :, 0]) * N(X[:, :, 1])).sum(1) / dv
    zz = (mc.mean() - val) / (mc.std() / math.sqrt(len(mc)))
    worst = max(worst, abs(zz))
    print(f"  (5.5) A={A} B={B} C*={Cs} eps={eps} d_v={dv}: formula {val:.6f}, MC {mc.mean():.6f}, z={zz:+.2f}")
check("(5.5) GDN-RMS double Laplace integral", worst < 4, f"max |z| {worst:.2f}")
# control: exponent -d_v/2 (drops the tilted cross-covariance's extra 1/Delta), last case
wrong = Cs / math.pi * 4 * integrate.dblquad(
    lambda y, x: math.exp(-eps * (x * x + y * y)) * ((1 + 2 * A * x * x / dv) * (1 + 2 * B * y * y / dv)
                                                     - 4 * Cs ** 2 * x * x * y * y / dv ** 2) ** (-dv / 2),
    0, np.inf, 0, np.inf, epsabs=1e-11)[0]
check("control: exponent -d_v/2 fails", abs(wrong - mc.mean()) > 6 * mc.std() / math.sqrt(len(mc)),
      f"{wrong:.5f} vs MC {mc.mean():.5f}")


# (5.6) cube quadrature with exact cell probabilities, D = 2, bounded Lipschitz f
from scipy.special import ndtr
f = lambda x, y: np.tanh(x - 0.5 * y) * np.cos(y)
F, Lip = 1.0, math.sqrt(1 + 0.25 + 1.0) * 1.0 + 1.0                   # |grad f| <= |grad tanh part| + |sin| bound
exact = integrate.dblquad(lambda y, x: f(x, y) * np.exp(-(x * x + y * y) / 2) / (2 * math.pi), -12, 12, -12, 12,
                          epsabs=1e-12)[0]
worst = 0
for R in (2.0, 3.0, 4.0):
    for hh in (0.5, 0.1):
        edges = np.arange(-R, R + 1e-12, hh)
        cp = np.diff(ndtr(edges))
        mid = (edges[:-1] + edges[1:]) / 2
        Q = np.sum(cp[:, None] * cp[None, :] * f(mid[:, None], mid[None, :]))
        bd = 2 * 2 * F * math.exp(-R * R / 2) + 0.5 * Lip * math.sqrt(2) * hh
        worst = max(worst, abs(Q - exact) / bd)
check("(5.6) cube quadrature error <= 2DF e^{-R^2/2} + L sqrt(D) h/2", worst <= 1, f"max err/bound {worst:.3f}")
check("(5.7) 2^513 > 1e154", 513 * math.log10(2) > 154, f"log10 2^513 = {513 * math.log10(2):.1f}")
summary()
