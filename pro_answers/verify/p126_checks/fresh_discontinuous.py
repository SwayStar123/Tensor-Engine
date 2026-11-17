"""Adversarial numerical referee of P126 sections 1, 2, 4 and the boundary-term claims of 3.5 (gpt-6-pro answer p126.txt).
Everything is checked against brute force (MC, quadrature, finite differences, exact formulas). Wrong-variant controls are
reported as PASS 'control fires' when the wrong twin is (correctly) violated. Coarse size n, fine size 2n (answer's convention)."""
import math
import sys
import time
import numpy as np
from scipy import special, integrate, optimize
from scipy.stats import norm, chi
from common import check as _check, summary, A_of, FAILS

NCHECK = [0]


def check(name, ok, detail):
    NCHECK[0] += 1
    _check(name, bool(ok), detail)


T0 = time.time()
rng = np.random.default_rng(126)
Phi, phi = norm.cdf, norm.pdf
ONLY = set(sys.argv[1:])


def want(s):
    return not ONLY or s in ONLY


def tl():
    return f"[{time.time() - T0:.0f}s]"


def note(s):
    print("NOTE " + s, flush=True)


def head(s):
    print(f"\n===== {s} {tl()}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# generic split-coupled chain simulator (fresh samples each stage; coarse a/b use the two halves of the fine samples)
# ----------------------------------------------------------------------------------------------------------------------
def levels(f, draw, n, R, J, x0, G, elems=3_000_000):
    """returns (R, J+1): per-stage Delta_j = X_F - (X_A+X_B)/2 (j = 1..J) and terminal Delta_G."""
    outs = []
    step = max(1, elems // (2 * n))
    for s in range(0, R, step):
        r = min(step, R - s)
        xF = xA = xB = np.full((r, 1), float(x0))
        D = np.empty((r, J + 1))
        for j in range(J):
            parts = draw(rng, r, 2 * n)
            nF = f(xF, *parts).mean(1, keepdims=True)
            nA = f(xA, *[p[:, :n] for p in parts]).mean(1, keepdims=True)
            nB = f(xB, *[p[:, n:] for p in parts]).mean(1, keepdims=True)
            xF, xA, xB = nF, nA, nB
            D[:, j] = (xF - (xA + xB) / 2)[:, 0]
        D[:, J] = (G(xF) - (G(xA) + G(xB)) / 2)[:, 0]
        outs.append(D)
    return np.concatenate(outs)


def plug(f, draw, n, R, J, x0, G, elems=3_000_000):
    outs = []
    step = max(1, elems // n)
    for s in range(0, R, step):
        r = min(step, R - s)
        x = np.full((r, 1), float(x0))
        for _ in range(J):
            x = f(x, *draw(rng, r, n)).mean(1, keepdims=True)
        outs.append(G(x)[:, 0])
    return np.concatenate(outs)


def reps_for(n, budget=1.5e8, J=3, lo=20_000, hi=1_500_000):
    return int(min(hi, max(lo, budget / (6 * n))))


def d_recursion(L, H, sig2, M4, w2, n0, J, LF, HF, eta=0.5, drop_w=False):
    """(2), (4)/(12), (11): lists a_j, b_j, d_j (j=0..J) and d_F. Constants may be per-stage lists."""
    pick = (lambda x, j: x[j]) if isinstance(L, (list, tuple)) else (lambda x, j: x)
    a, b, d = [0.0], [0.0], [0.0]
    for j in range(J):
        Lj, Hj, s2, m4, ww = (pick(v, j) for v in (L, H, sig2, M4, w2))
        K = (3 * s2 ** 2 + max(m4 - 3 * s2 ** 2, 0) / n0) ** 0.25
        b.append(math.sqrt(Lj ** 2 * b[j] ** 2 + s2))
        a.append(Lj * a[j] + K)
        first = (Lj * d[j] + Hj / 2 * a[j] ** 2 * n0 ** (-(1 - eta) / 2)) ** 2
        second = 0.0 if drop_w else ww / 2 * (d[j] ** 2 * n0 ** (-eta) + b[j] ** 2 / 2) ** eta
        d.append(math.sqrt(first + second))
    dF = LF * d[J] + HF / 2 * a[J] ** 2 * n0 ** (-(1 - eta) / 2)
    return a, b, d, dF


def table_check(label, Ds, ns, n0s, bound_fn, J, eta, ctl_fn=None, stage_cols=True):
    """Ds[n] = (R,J+1) array. bound_fn(n0) -> (a,b,d,dF). Prints ratio measured/bound at every n for every n0."""
    for n0 in n0s:
        a, b, d, dF = bound_fn(n0)
        rat, rat_up, srat = [], [], []
        for n in ns:
            if n < n0:
                continue
            col = Ds[n][:, J] ** 2
            m, se = col.mean(), col.std() / math.sqrt(len(col))
            rat.append(m / (dF ** 2 * n ** (-(1 + eta))))
            rat_up.append((m + 3 * se) / (dF ** 2 * n ** (-(1 + eta))))
            if stage_cols:
                for j in range(2, J + 1):
                    cj = Ds[n][:, j - 1] ** 2
                    srat.append((cj.mean() + 3 * cj.std() / math.sqrt(len(cj))) / (d[j] ** 2 * n ** (-(1 + eta))))
        print(f"   {label} n0={n0}: dF={dF:.4g} (d_J={d[J]:.4g}); ratio measured/bound at n={[n for n in ns if n >= n0]}:"
              f" {[f'{r:.3f}' for r in rat]}", flush=True)
        check(f"{label}: terminal bound (5)/(11) holds at every n >= n0={n0}", max(rat_up) <= 1,
              f"max (mean+3SE)/bound {max(rat_up):.3f}, min ratio {min(rat):.3f} (looseness x{1 / max(rat):.1f}.. x{1 / min(rat):.1f})")
        if stage_cols:
            check(f"{label}: per-stage bound d_j (4) holds for j=2..{J}, n0={n0}", max(srat) <= 1,
                  f"max (mean+3SE)/bound {max(srat):.3f}, min {min(srat):.3f}")
    if ctl_fn is not None:
        for n0 in n0s:
            a, b, d, dF = ctl_fn(n0)
            rr = {j: [(Ds[n][:, j - 1] ** 2).mean() / (d[j] ** 2 * n ** (-(1 + eta))) for n in ns if n >= n0] for j in range(2, J + 1)}
            rr["F"] = [(Ds[n][:, J] ** 2).mean() / (dF ** 2 * n ** (-(1 + eta))) for n in ns if n >= n0]
            mx = max(max(v) for v in rr.values())
            check(f"{label} control (recursion without the w^2 term), n0={n0}: bound must be violated", mx > 1,
                  "max measured/bound-without-w^2 per stage: " + ", ".join(f"{k}: {max(v):.2f}" for k, v in rr.items()))


def slope_fit(ns, Vs):
    x, y = np.log(ns), np.log(Vs)
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    s2 = res[0] / (len(x) - 2) if len(x) > 2 and len(res) else 0.0
    se = math.sqrt(s2 / np.sum((x - x.mean()) ** 2))
    return coef[0], se


# ======================================================================================================================
# 1. scalar jump chain
# ======================================================================================================================
J, AA, BB, X0 = 3, 0.8, 0.5, 0.3
mu1 = lambda x: AA * Phi(x) + BB * x
G1 = lambda x: np.sin(2 * x)
f1 = lambda x, Z: AA * (x + Z > 0) + BB * x
draw_g = lambda rng_, R, m: (rng_.standard_normal((R, m)),)
NS = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
S1 = {}


def exact_ref1():
    x = X0
    for _ in range(J):
        x = mu1(x)
    return G1(x)


REF1 = exact_ref1()

if want("1"):
    head("1. scalar jump chain: Theorem (4)/(5)/(11)")
    # exact constants
    xs = np.linspace(-8, 8, 400001)
    L1 = AA * phi(0) + BB
    mu_p = AA * phi(xs) + BB
    mu_pp = -AA * xs * phi(xs)
    p = Phi(xs)
    sig2_1 = AA ** 2 * np.max(p * (1 - p))
    m4_1 = AA ** 4 * np.max(p * (1 - p) ** 4 + (1 - p) * p ** 4)
    H1 = AA * phi(1)
    check("constants: L = a phi(0)+b = sup|mu'|", abs(mu_p.max() - L1) < 1e-9 and mu_p.min() > 0, f"{L1:.6f} vs grid {mu_p.max():.6f}")
    check("constants: H = a phi(1) = sup|mu''|", abs(np.abs(mu_pp).max() - H1) < 1e-8, f"{H1:.6f} vs grid {np.abs(mu_pp).max():.6f}")
    check("constants: sigma^2 = a^2/4 (exact sup)", abs(sig2_1 - AA ** 2 / 4) < 1e-12, f"{sig2_1:.6f}")
    note(f"M4 exact sup = a^4/12 = {AA ** 4 / 12:.6f} (grid {m4_1:.6f}); the 'a^4/16' (p=1/2) value would be wrong: sup is at p(1-p)=1/6")
    w2_1 = AA ** 2 * phi(0)
    # variogram sup over pairs
    X_, Y_ = np.meshgrid(np.linspace(-6, 6, 1201), np.linspace(-6, 6, 1201))
    msk = X_ != Y_
    dP = Phi(X_) - Phi(Y_)
    vario = AA ** 2 * (np.abs(dP) - dP ** 2)
    ratio_v = np.max(vario[msk] / np.abs(X_ - Y_)[msk])
    check("constants (1): centered variogram <= w^2 |x-y|, w^2 = a^2 phi(0)", ratio_v <= w2_1 * (1 + 1e-12),
          f"sup ratio {ratio_v:.6f} vs w^2 {w2_1:.6f} (sharp)")
    # MC check of the variogram formula
    Zs = rng.standard_normal(4_000_000)
    xx, yy = 0.2, 0.9
    mcv = np.mean((AA * ((xx + Zs > 0) - Phi(xx)) - AA * ((yy + Zs > 0) - Phi(yy))) ** 2)
    ex = AA ** 2 * (abs(Phi(xx) - Phi(yy)) - (Phi(xx) - Phi(yy)) ** 2)
    check("variogram formula E|1-1|^2 = |Phi(x)-Phi(y)| (centered: minus square)", abs(mcv - ex) < 4 * 1e-3 * 0.5, f"MC {mcv:.5f} exact {ex:.5f}")
    # measurement
    t = time.time()
    for n in NS:
        S1[n] = levels(f1, draw_g, n, reps_for(n), J, X0, G1)
    print(f"   scalar measurement done in {time.time() - t:.0f}s; R(n)={[reps_for(n) for n in NS]}", flush=True)
    LF, HF = 2.0, 4.0
    bf = lambda n0: d_recursion(L1, H1, sig2_1, AA ** 4 / 12, w2_1, n0, J, LF, HF)
    cf = lambda n0: d_recursion(L1, H1, sig2_1, AA ** 4 / 12, w2_1, n0, J, LF, HF, drop_w=True)
    table_check("scalar jump", S1, NS, [4, 16], bf, J, 0.5, cf)
    ms = np.array([(S1[n][:, J] ** 2).mean() for n in NS])
    sl, se = slope_fit(NS[2:], ms[2:])
    check("scalar jump: measured slope of E Delta^2 vs n is -3/2", abs(sl + 1.5) < 0.1, f"{sl:.3f} +- {se:.3f}")
    asym = math.sqrt(ms[-1] * NS[-1] ** 1.5)
    a4, b4, d4, dF4 = bf(4)
    a16, b16, d16, dF16 = bf(16)
    print(f"   n^(3/2) E Delta^2 = {[f'{m * n ** 1.5:.4g}' for m, n in zip(ms, NS)]}", flush=True)
    note(f"INFORMATIVENESS scalar jump chain: sqrt(n^1.5 E Delta^2) measured (n=1024) = {asym:.4g}; d_F bound n0=4: {dF4:.4g} "
         f"(x{dF4 / asym:.1f}); n0=16: {dF16:.4g} (x{dF16 / asym:.1f})  [P122 toy: 1.15e7 vs 0.036 = x3e8]")
    note(f"d_F (n0=4) = L_F d_J + H_F/2 a_J^2 n0^-1/4 = {LF * d4[J]:.4f} + {HF / 2 * a4[J] ** 2 * 4 ** -0.25:.4f} (curvature of G dominates; true terminal curvature enters only at n^-1)")
    # per-stage d_j
    for j in range(2, J + 1):
        mj = (S1[1024][:, j - 1] ** 2).mean() * 1024 ** 1.5
        note(f"   stage {j}: sqrt(n^1.5 E Delta_j^2) = {math.sqrt(mj):.4g} vs d_j(n0=4) = {d4[j]:.4g}")

    # ---- identity (9) conditional, one stage
    n = 16
    Xc, Yc, Zc = 0.9, 0.7, 1.2
    Rr = 3_000_000
    D_ = np.empty(Rr)
    step = 500_000
    for s in range(0, Rr, step):
        Zz = rng.standard_normal((step, 2 * n))
        Xn = f1(Xc, Zz).mean(1)
        Ya = f1(Yc, Zz[:, :n]).mean(1)
        Zb = f1(Zc, Zz[:, n:]).mean(1)
        D_[s:s + step] = Xn - (Ya + Zb) / 2
    vf = lambda x, y: AA ** 2 * (abs(Phi(x) - Phi(y)) - (Phi(x) - Phi(y)) ** 2)
    Bc = mu1(Xc) - (mu1(Yc) + mu1(Zc)) / 2
    cond_var_pred = (vf(Xc, Yc) + vf(Xc, Zc)) / (4 * n)
    mvar = D_.var()
    se_var = mvar * math.sqrt(2 / Rr)
    check("(9) conditional noise variance (v(X,Y)+v(X,Z))/(4n) at fixed (X,Y,Z)", abs(mvar - cond_var_pred) < 4 * se_var and abs(D_.mean() - Bc) < 4 * D_.std() / math.sqrt(Rr),
          f"MC var {mvar:.4e} vs {cond_var_pred:.4e} (SE {se_var:.1e}); conditional mean {D_.mean():.5f} vs B {Bc:.5f}")
    wrong = (vf(Xc, Yc) + vf(Xc, Zc)) / (2 * n)
    check("(9) control: denominator 2n instead of 4n must fail", abs(mvar - wrong) > 10 * se_var, f"MC {mvar:.4e} vs wrong {wrong:.4e}")
    # (49) unconditional at stage 3 (states from stage-2 chain), paired difference
    n = 16
    Rr = 400_000
    diffs, rhs_parts = [], []
    for s in range(0, Rr, 20_000):
        r = 20_000
        xF = xA = xB = np.full((r, 1), X0)
        for _ in range(2):
            Zz = rng.standard_normal((r, 2 * n))
            xF, xA, xB = f1(xF, Zz).mean(1, keepdims=True), f1(xA, Zz[:, :n]).mean(1, keepdims=True), f1(xB, Zz[:, n:]).mean(1, keepdims=True)
        Zz = rng.standard_normal((r, 2 * n))
        d3 = (f1(xF, Zz).mean(1, keepdims=True) - (f1(xA, Zz[:, :n]).mean(1, keepdims=True) + f1(xB, Zz[:, n:]).mean(1, keepdims=True)) / 2)[:, 0]
        Bv = (mu1(xF) - (mu1(xA) + mu1(xB)) / 2)[:, 0]
        vv = (vf(xF, xA) + vf(xF, xB))[:, 0]
        diffs.append(d3 ** 2 - (Bv ** 2 + vv / (4 * n)))
        rhs_parts.append(Bv ** 2 + vv / (4 * n))
    diffs = np.concatenate(diffs)
    rhs = np.concatenate(rhs_parts)
    z = diffs.mean() / (diffs.std() / math.sqrt(len(diffs)))
    check("(49) E Delta_{j+1}^2 = E B^2 + E[v(X,Y)+v(X,Z)]/(4n) (paired z-test)", abs(z) < 4, f"E Delta^2 {(diffs + rhs).mean():.4e} vs RHS {rhs.mean():.4e}, z {z:.2f}")
    # (6) fourth moment of a mean
    for nn, pp in ((5, 0.3), (16, 0.3), (64, 0.5)):
        k = np.arange(nn + 1)
        pk = special.comb(nn, k) * pp ** k * (1 - pp) ** (nn - k)
        S = (k - nn * pp)
        ES4 = np.sum(pk * S ** 4)
        s2, m4 = pp * (1 - pp), pp * (1 - pp) * ((1 - pp) ** 3 + pp ** 3)
        pred = nn * m4 + 3 * nn * (nn - 1) * s2 ** 2
        check(f"(6) scalar equality E S^4 = n M4 + 3n(n-1) sigma^4 (n={nn}, Bernoulli {pp}), exact", abs(ES4 - pred) < 1e-9 * pred, f"{ES4:.8f} vs {pred:.8f}")
    Mx = rng.standard_normal((3, 3))
    nn = 8
    Ub = (rng.random((2_000_000, nn, 3)) < 0.3) * 1.0 - 0.3
    Uv = Ub @ Mx.T
    mean4 = np.mean(np.sum(Uv.mean(1) ** 2, axis=-1) ** 2)
    nrm = np.sum(Uv[:, 0, :] ** 2, axis=-1)
    s2v, m4v = nrm.mean(), np.mean(nrm ** 2)
    bound6 = m4v / nn ** 3 + 3 * (nn - 1) * s2v ** 2 / nn ** 3
    check("(6) Hilbert-valued (3-dim correlated) E|mean|^4 <= M4/n^3 + 3(n-1) sigma^4/n^3", mean4 <= bound6, f"{mean4:.5f} <= {bound6:.5f} (ratio {mean4 / bound6:.3f})")
    # unit (7)-(8): D second-moment and L4 claims
    # (3) L2/L4 strong error bounds via first-stage states
    n = 16
    a_, b_, d_, dF_ = bf(16)
    xx_ = np.full((100_000, 1), X0)
    for _ in range(J):
        xx_ = f1(xx_, rng.standard_normal((100_000, n))).mean(1, keepdims=True)
    xp = X0
    for _ in range(J):
        xp = mu1(xp)
    e = xx_[:, 0] - xp
    check("(3) ||X_J^n - x_J||_L2 <= b_J n^-1/2 and L4 <= a_J n^-1/2 (n=16, n0=16)",
          math.sqrt(np.mean(e ** 2)) <= b_[J] / 4 and np.mean(e ** 4) ** 0.25 <= a_[J] / 4,
          f"L2 {math.sqrt(np.mean(e ** 2)):.4f} <= {b_[J] / 4:.4f}; L4 {np.mean(e ** 4) ** 0.25:.4f} <= {a_[J] / 4:.4f}")

# ======================================================================================================================
# 1b. 2x2 covariance chain through the clamp Jacobian (numerical constants)
# ======================================================================================================================
EPS, AL2, CC = 0.1, 0.5, 1.0
C0 = np.array([[1.0, 0.4], [0.4, 0.8]])
TH = np.linspace(0, 2 * np.pi, 512, endpoint=False)
ETH = np.stack([np.cos(TH), np.sin(TH)], -1)


def h_jac(C, Z):
    q = np.einsum("rab,rnb->rna", A_of(C, EPS), Z)
    nq = np.linalg.norm(q, axis=-1, keepdims=True)
    u = q / nq
    Jm = (np.eye(2) - (nq > CC)[..., None] * u[..., :, None] * u[..., None, :]) / np.maximum(nq, CC)[..., None]
    return Jm @ np.swapaxes(Jm, -1, -2)


def Eh(C):
    """exact E h(C, Z): polar quadrature (z = rho e(theta), rho ~ chi_2). C (...,2,2)."""
    A = A_of(C, EPS)
    Ae = np.einsum("...ab,tb->...ta", A, ETH)
    s = np.linalg.norm(Ae, axis=-1)
    u = Ae / s[..., None]
    t = CC ** 2 / (2 * s ** 2)
    inside = (1 - np.exp(-t)) / CC ** 2
    out = 0.5 * special.exp1(t) / s ** 2
    I2 = np.eye(2)
    P = I2 - u[..., :, None] * u[..., None, :]
    return (inside[..., None, None] * I2 + out[..., None, None] * P).mean(-3)


def mu2(C):
    return C + AL2 * Eh(C)


def to_mat(x):
    x = np.asarray(x)
    M = np.zeros(x.shape[:-1] + (2, 2))
    M[..., 0, 0], M[..., 1, 1], M[..., 0, 1], M[..., 1, 0] = x[..., 0], x[..., 1], x[..., 2] / math.sqrt(2), x[..., 2] / math.sqrt(2)
    return M


def to_vec(M):
    return np.stack([M[..., 0, 0], M[..., 1, 1], math.sqrt(2) * M[..., 0, 1]], -1)


gfun = lambda C: C[..., 0, 1] / np.sqrt(C[..., 0, 0] * C[..., 1, 1])


def sample_domain(k, mode):
    """mode 'box': C0 <= C <= C0+(J-1)AL2 I (convex hull of every reachable state); 'local': 0.1-neighbourhood of trajectory."""
    pts = []
    traj = [C0]
    for _ in range(J):
        traj.append(mu2(traj[-1]))
    for i in range(k):
        if mode == "box":
            lam = rng.random(2) if i >= 8 else np.array([[0, 0], [1, 1], [0, 1], [1, 0]][i % 4]) * 1.0
            lam = lam * (J - 1) * AL2
            th = rng.random() * np.pi
            Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            pts.append(C0 + Q @ np.diag(lam) @ Q.T)
        else:
            base = traj[rng.integers(0, J)]
            lam = rng.random(2) * 0.1
            th = rng.random() * np.pi
            Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            pts.append(base + Q @ np.diag(lam) @ Q.T)
    return np.array(pts), traj


def est_constants(mode, nb=100, nm=60):
    Cs, traj = sample_domain(nb, mode)
    if mode == "box":                      # the box contains the trajectory neighbourhood: include those points too
        Cl, _ = sample_domain(nb // 2, "local")
        keep = [C for C in Cl if np.linalg.eigvalsh(C - C0)[0] >= 0 and np.linalg.eigvalsh((J - 1) * AL2 * np.eye(2) + C0 - C)[0] >= 0]
        Cs = np.concatenate([np.array(keep[:nm // 2]), Cs]) if keep else Cs
    X = to_vec(Cs)
    hh, h2 = 1e-4, 1e-3
    # L
    Lmax = 0.0
    I3 = np.eye(3)
    for x in X:
        Jc = np.stack([(to_vec(mu2(to_mat(x + hh * e))) - to_vec(mu2(to_mat(x - hh * e)))) / (2 * hh) for e in I3], -1)
        Lmax = max(Lmax, np.linalg.svd(Jc, compute_uv=False)[0])
    # H = sup_E |D^2 mu[E,E]|
    dirs = rng.standard_normal((400, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    Hmax = 0.0
    for x in X[:nb // 2]:
        base = to_vec(mu2(to_mat(x)))
        vp = to_vec(mu2(to_mat(x[None] + h2 * dirs)))
        vm = to_vec(mu2(to_mat(x[None] - h2 * dirs)))
        Hmax = max(Hmax, np.linalg.norm((vp + vm - 2 * base) / h2 ** 2, axis=1).max())
    # terminal g
    LFm, HFm = 0.0, 0.0
    for x in X:
        gr = np.array([(gfun(to_mat(x + hh * e)) - gfun(to_mat(x - hh * e))) / (2 * hh) for e in I3])
        LFm = max(LFm, np.linalg.norm(gr))
        g0 = gfun(to_mat(x))
        Hs = np.abs((gfun(to_mat(x[None] + h2 * dirs)) + gfun(to_mat(x[None] - h2 * dirs)) - 2 * g0) / h2 ** 2)
        HFm = max(HFm, Hs.max())
    # sigma^2, M4, w^2 (MC)
    s2m, m4m, w2m = 0.0, 0.0, 0.0
    for C in Cs[:nm]:
        Z = rng.standard_normal((1, 200_000, 2))
        h = h_jac(C[None], Z)[0]
        xi = AL2 * (h - Eh(C))
        n2 = np.sum(xi ** 2, axis=(-2, -1))
        s2m, m4m = max(s2m, n2.mean()), max(m4m, np.mean(n2 ** 2))
    Cp = Cs[:nm]
    for i, C in enumerate(Cp):
        for dl in (1e-3, 1e-2, 1e-1, 0.5):
            e = rng.standard_normal(3)
            e /= np.linalg.norm(e)
            D = C + dl * to_mat(e)
            if mode == "box":
                if np.linalg.eigvalsh(D - C0)[0] < 0 or np.linalg.eigvalsh((J - 1) * AL2 * np.eye(2) + C0 - D)[0] < 0:
                    continue
            elif np.linalg.eigvalsh(D)[0] <= 0.05:
                continue
            Z = rng.standard_normal((1, 400_000 if dl < 0.05 else 100_000, 2))
            dh = AL2 * (h_jac(C[None], Z) - h_jac(D[None], Z))[0]
            ev = AL2 * (Eh(C) - Eh(D))
            val = (np.mean(np.sum(dh ** 2, axis=(-2, -1))) - np.sum(ev ** 2)) / np.linalg.norm(C - D)
            w2m = max(w2m, val)
    return dict(L=Lmax, H=Hmax, sig2=s2m, M4=m4m, w2=w2m, LF=LFm, HF=HFm), traj


if want("1b"):
    head("1b. 2x2 clamp-Jacobian chain: constants (numerical) and measured level variance")
    Cmc = C0.copy()
    Z = rng.standard_normal((1, 4_000_000, 2))
    hm = h_jac(C0[None], Z)[0].mean(0)
    check("Eh(C) polar quadrature equals MC E h", np.max(np.abs(hm - Eh(C0))) < 4e-4, f"max abs diff {np.max(np.abs(hm - Eh(C0))):.2e}")
    t = time.time()
    consts = {}
    for mode in ("box", "local"):
        consts[mode], traj = est_constants(mode)
        print(f"   [{mode}] numerical constants (sample sup, lower estimates): " + ", ".join(f"{k}={v:.4g}" for k, v in consts[mode].items()), flush=True)
    print(f"   constants took {time.time() - t:.0f}s", flush=True)

    def g2_levels(n, R):
        outs = []
        step = max(1, 400_000 // (2 * n))
        for s in range(0, R, step):
            r = min(step, R - s)
            XF = XA = XB = np.broadcast_to(C0, (r, 2, 2)).copy()
            Dj = []
            for _ in range(J):
                Zz = rng.standard_normal((r, 2 * n, 2))
                XF = XF + AL2 * h_jac(XF, Zz).mean(1)
                XA, XB = XA + AL2 * h_jac(XA, Zz[:, :n]).mean(1), XB + AL2 * h_jac(XB, Zz[:, n:]).mean(1)
                Dj.append(np.sum((XF - (XA + XB) / 2) ** 2, axis=(-2, -1)))
            outs.append(np.column_stack(Dj + [gfun(XF) - (gfun(XA) + gfun(XB)) / 2]))
        return np.concatenate(outs)

    NS2 = [4, 16, 64, 256, 1024]
    S2 = {}
    t = time.time()
    for n in NS2:
        S2[n] = g2_levels(n, int(min(60_000, max(3000, 3e7 / (n * 16)))))
        print(f"   n={n} R={len(S2[n])} n^1.5 E Delta_g^2 = {(S2[n][:, J] ** 2).mean() * n ** 1.5:.4e} ({time.time() - t:.0f}s)", flush=True)
    ms2 = np.array([(S2[n][:, J] ** 2).mean() for n in NS2])
    sl2, se2 = slope_fit(NS2[1:], ms2[1:])
    check("clamp-Jacobian chain: measured slope -3/2 (P122: -1.49)", abs(sl2 + 1.5) < 0.15, f"{sl2:.3f} +- {se2:.3f}")
    for mode in ("box", "local"):
        c = consts[mode]
        bf2 = lambda n0, c=c: d_recursion(c["L"], c["H"], c["sig2"], c["M4"], c["w2"], n0, J, c["LF"], c["HF"])
        a_, b_, d_, dF_ = bf2(4)
        asym = math.sqrt(ms2[-1] * NS2[-1] ** 1.5)
        ratios = [ms2[i] / (dF_ ** 2 * n ** -1.5) for i, n in enumerate(NS2)]
        ub = [(S2[n][:, J] ** 2).mean() + 3 * (S2[n][:, J] ** 2).std() / math.sqrt(len(S2[n]))for n in NS2]
        if mode == "box":
            check(f"clamp chain [{mode}]: (5)/(11) holds with numerically estimated constants (n0=4)", all(u <= dF_ ** 2 * n ** -1.5 for u, n in zip(ub, NS2)),
                  f"ratios measured/bound {[f'{r:.2e}' for r in ratios]}")
        else:
            note(f"clamp chain [{mode}, not a valid sup]: ratios measured/bound {[f'{r:.2e}' for r in ratios]}")
        note(f"INFORMATIVENESS clamp chain [{mode}]: d_F bound {dF_:.4g} vs measured sqrt(n^1.5 E Delta^2) {asym:.4g} -> bound/measured = x{dF_ / asym:.3g}")
        # per-stage Frobenius-squared defect vs d_j
        for j in range(2, J + 1):
            mj = S2[1024][:, j - 1].mean() * 1024 ** 1.5
            note(f"   [{mode}] stage {j}: sqrt(n^1.5 E|Delta_j|_F^2) = {math.sqrt(mj):.4g} vs d_j = {d_[j]:.4g}")

# ======================================================================================================================
# 2. general exponent: eta = 1/4
# ======================================================================================================================
if want("2"):
    head("2. 1.2 general exponent: L2-Holder eta=1/4 sample map f = b x + a U 1{W|W| > x}")
    A2, B2 = 0.8, 0.7
    draw_w = lambda rng_, R, m: (lambda W: (W * np.abs(W), np.where(rng_.random((R, m)) < .5, -1.0, 1.0)))(rng_.standard_normal((R, m)))
    f2 = lambda x, Z, U: B2 * x + A2 * U * (Z > x)
    F2 = lambda z: Phi(np.sign(z) * np.sqrt(np.abs(z)))
    # w^2 = a^2 sup |F(x)-F(y)| / |x-y|^(1/2)
    tt = np.concatenate([np.logspace(-12, 1, 3000)])
    best = 0.0
    for sgnx in (-1, 1):
        X_ = sgnx * tt[:, None]
        Y_ = np.concatenate([-tt, tt, [0.0]])[None, :]
        ok = X_ != Y_
        r_ = np.abs(F2(X_) - F2(Y_)) / np.sqrt(np.abs(X_ - Y_) + (~ok))
        best = max(best, np.max(np.where(ok, r_, 0)))
    w2_2 = A2 ** 2 * best
    note(f"eta=1/4 toy: variogram a^2|F(x)-F(y)| with F Holder-1/2: w^2 = a^2 * {best:.4f} (analytic limit sqrt2 phi(0) = {math.sqrt(2) * phi(0):.4f})")
    X20 = 0.0
    G2 = lambda x: np.sin(2 * x)
    S22 = {}
    ns22 = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
    t = time.time()
    for n in ns22:
        S22[n] = levels(f2, draw_w, n, reps_for(n, budget=2.0e8), J, X20, G2)
    print(f"   done {time.time() - t:.0f}s", flush=True)
    ms = np.array([(S22[n][:, J] ** 2).mean() for n in ns22])
    for lo in (3, 4):
        sl, se = slope_fit(ns22[lo:], ms[lo:])
        check(f"eta=1/4: slope of E Delta^2 over n>={ns22[lo]} is -(1+eta) = -1.25", abs(sl + 1.25) < 0.08, f"{sl:.3f} +- {se:.3f} (Lipschitz would be -2; Holder-1/2 -1.5)")
    print(f"   n^(5/4) E Delta^2 = {[f'{m * n ** 1.25:.4g}' for m, n in zip(ms, ns22)]}", flush=True)
    bf = lambda n0: d_recursion(B2, 0.0, A2 ** 2, A2 ** 4, w2_2, n0, J, 2.0, 4.0, eta=0.25)
    cf = lambda n0: d_recursion(B2, 0.0, A2 ** 2, A2 ** 4, w2_2, n0, J, 2.0, 4.0, eta=0.25, drop_w=True)
    table_check("eta=1/4 toy", S22, ns22, [4, 16], bf, J, 0.25, cf)
    # wrong-exponent control: the eta=1/2 exponent would claim n^-1.5
    check("eta=1/4 control: measured level variance violates the n^-3/2 law", ms[-1] * ns22[-1] ** 1.5 > 1.5 * ms[4] * ns22[4] ** 1.5,
          f"n^1.5 E Delta^2 grows {ms[4] * ns22[4] ** 1.5:.4g} -> {ms[-1] * ns22[-1] ** 1.5:.4g}")

# ======================================================================================================================
# 3. 1.3 counterexample
# ======================================================================================================================
if want("3"):
    head("3. 1.3 counterexample f = U |Z|^-alpha 1{Z>x}")
    al = 0.2
    for x in (0.5, 0.1, 0.01):
        q = integrate.quad(lambda z: 0.5 * z ** (-2 * al), 0, x)[0]
        form = x ** (1 - 2 * al) / (2 * (1 - 2 * al))
        Zs = rng.uniform(-1, 1, 20_000_000)
        Us = np.where(rng.random(20_000_000) < .5, -1.0, 1.0)
        fx = Us * np.abs(Zs) ** (-al) * (Zs > x)
        f0 = Us * np.abs(Zs) ** (-al) * (Zs > 0)
        mc = np.mean((fx - f0) ** 2)
        se = np.std((fx - f0) ** 2) / math.sqrt(len(Zs))
        check(f"E|f(x)-f(0)|^2 = x^(1-2a)/(2(1-2a)) at x={x}, a=0.2", abs(q - form) < 1e-9 and abs(mc - form) < 4 * se, f"formula {form:.6f}, quad {q:.6f}, MC {mc:.6f} (SE {se:.1e})")
    xs_ = np.linspace(-1, 1, 20001)
    m4s = np.array([0.5 * (integrate.quad(lambda z: abs(z) ** (-4 * al), max(x, 0), 1)[0] + (integrate.quad(lambda z: abs(z) ** (-4 * al), 0, -x)[0] if x < 0 else 0)) for x in xs_[::2000]])
    check("sup_x E|f|^4 bounded (= 1/(1-4a) at x<=-1... on [-1,1] at x=-1)", np.all(np.isfinite(m4s)) and m4s.max() <= 1 / (1 - 4 * al) + 1e-9, f"max over grid {m4s.max():.4f}, 1/(1-4a)={1 / (1 - 4 * al):.4f}")
    rat = [x ** (1 - 2 * al) / (2 * (1 - 2 * al)) / x for x in (1e-2, 1e-4, 1e-6, 1e-8)]
    check("no finite w: E|f(x)-f(0)|^2 / x -> infinity", rat[-1] > 10 * rat[0], f"ratios {[f'{r:.3g}' for r in rat]} (~x^-2a)")
    # chain with this noise, X0 = 0
    B3 = 0.7
    draw_u = lambda rng_, R, m: (rng_.uniform(-1, 1, (R, m)), np.where(rng_.random((R, m)) < .5, -1.0, 1.0))
    f3 = lambda x, Z, U: B3 * x + U * np.abs(Z) ** (-al) * (Z > x)
    ns3 = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
    S3 = {}
    t = time.time()
    for n in ns3:
        S3[n] = levels(f3, draw_u, n, reps_for(n, budget=2.0e8), J, 0.0, G2 if want("2") else (lambda x: np.sin(2 * x)))
    print(f"   done {time.time() - t:.0f}s", flush=True)
    ms = np.array([(S3[n][:, J] ** 2).mean() for n in ns3])
    eta3 = (1 - 2 * al) / 2
    pred = -(1 + eta3)
    for lo in (3, 4):
        sl, se = slope_fit(ns3[lo:], ms[lo:])
        check(f"alpha-weighted chain: slope over n>={ns3[lo]} is -(1+eta), eta=(1-2a)/2 -> {pred:.2f}; worse than -3/2", abs(sl - pred) < 0.08 and sl > -1.5, f"{sl:.3f} +- {se:.3f}")
    print(f"   n^(1+eta) E Delta^2 = {[f'{m * n ** (1 + eta3):.4g}' for m, n in zip(ms, ns3)]}", flush=True)
    w2_3 = 0.5 ** (1 - 2 * al) / (1 - 2 * al)
    sig2_3 = 1 / (1 - 2 * al)
    m4_3 = 1 / (1 - 4 * al)
    bf = lambda n0: d_recursion(B3, 0.0, sig2_3, m4_3, w2_3, n0, J, 2.0, 4.0, eta=eta3)
    table_check("alpha-weighted chain", S3, ns3, [4, 16], bf, J, eta3)
    check("alpha-weighted control: E Delta^2 violates the n^-3/2 law", ms[-1] * ns3[-1] ** 1.5 > 1.4 * ms[4] * ns3[4] ** 1.5, f"n^1.5 E Delta^2: {ms[4] * ns3[4] ** 1.5:.4g} -> {ms[-1] * ns3[-1] ** 1.5:.4g}")

# ======================================================================================================================
# 4. 2.1 clamp coupling constants
# ======================================================================================================================
def Jmat_(q, c):
    r = np.linalg.norm(q, axis=-1, keepdims=True)
    d = q.shape[-1]
    u = q / r
    out = (np.eye(d) - u[..., :, None] * u[..., None, :]) / r[..., None]
    return np.where((r < c)[..., None], np.eye(d) / c, out)


def Br_closed(r):
    return (r + 1) ** ((r + 1) / 2) * math.exp(-(r + 1) / 2) / (2 ** (r / 2 - 1) * math.gamma(r / 2))


def Lc(d, c):
    return (math.sqrt(d - 1) + math.sqrt(2)) / c ** 2


if want("4"):
    head("4. 2.1 clamp coupling: (14)-(18)")
    d, c = 8, 0.7
    psi = lambda q: q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), c)
    errs = []
    for rad in (0.3, 0.5, 1.1, 2.5):
        q = rng.standard_normal(d)
        q *= rad * c / np.linalg.norm(q) if rad < 1 else rad * c / np.linalg.norm(q)
        Jfd = np.stack([(psi(q + 1e-6 * e) - psi(q - 1e-6 * e)) / 2e-6 for e in np.eye(d)], -1)
        errs.append(np.linalg.norm(Jfd - Jmat_(q, c)))
    check("(14) Jacobian I/c inside and I/|q| - qq^T/|q|^3 outside vs central FD", max(errs) < 1e-6, f"max Frobenius error {max(errs):.2e}")
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    jump = np.linalg.norm(Jmat_(u * c * (1 + 1e-9), c) - Jmat_(u * c * (1 - 1e-9), c))
    check("(14) Frobenius jump across the sphere is 1/c", abs(jump - 1 / c) < 1e-6, f"{jump:.8f} vs {1 / c:.8f}")
    bad = []
    for r in range(1, 30):
        us = np.linspace(1e-3, 30, 400001)
        num = np.max(us ** 2 * chi.pdf(us, r))
        bad.append(abs(num / Br_closed(r) - 1))
    check("B_r closed form = numerical sup_u u^2 f_chi_r(u), r=1..29", max(bad) < 1e-6, f"max rel error {max(bad):.2e}; B_16={Br_closed(16):.4f}")

    # (15)(16)(17)(18) pair experiments
    t = time.time()
    rows = []
    rec_p, rec_17, rec_18, rec_16 = [], [], [], []
    ctl_p, ctl_17 = [], []
    cfgs = [(m, sc, eps, "random") for m in (8, 16, 24) for sc in (0.5, 1.0, 2.0) for eps in (0.02, 0.2, 1.0)]
    cfgs += [(8, 0.0, 0.01, "radial"), (8, 0.0, 0.1, "radial")]      # A = alpha I, B = (1+eps) A, c/alpha = sqrt(r+1): u^2 f_chi maximal
    for m, sc, eps, kind in cfgs:
        if True:
            if True:
                cc = 1.0
                if kind == "radial":
                    Am = np.eye(d) * cc / math.sqrt(d + 1)
                    Bm = (1 + eps) * Am
                else:
                    Am = rng.standard_normal((d, m)) * (cc / math.sqrt(d * m)) * sc
                    Em = rng.standard_normal((d, m))
                    Bm = Am + eps * np.linalg.norm(Am) / np.linalg.norm(Em) * Em
                r = np.linalg.matrix_rank(np.vstack([Am, Bm]))
                dAB = np.linalg.norm(Am - Bm)
                N = 500_000
                cross = 0
                s1 = np.zeros((d, d))
                sq = 0.0
                s_unc = 0.0
                worst16 = 0.0
                for _ in range(N // 125_000):
                    Z = rng.standard_normal((125_000, m))
                    qa, qb = Z @ Am.T, Z @ Bm.T
                    ina, inb = np.linalg.norm(qa, axis=1) < cc, np.linalg.norm(qb, axis=1) < cc
                    cr = ina != inb
                    cross += cr.sum()
                    Dm = Jmat_(qa, cc) - Jmat_(qb, cc)
                    nD = np.linalg.norm(Dm, axis=(1, 2))
                    s1 += Dm.sum(0)
                    sq += np.sum(nD ** 2)
                    dq = np.linalg.norm(qa - qb, axis=1)
                    worst16 = max(worst16, np.max((nD - cr / cc) / dq) / Lc(d, cc))
                Pc = cross / N
                bnd15 = Br_closed(r) / (cc * math.sqrt(r)) * dAB
                cent = sq / N - np.sum((s1 / N) ** 2)
                b17 = 2 * Lc(d, cc) ** 2 * dAB ** 2 + 2 * Br_closed(r) * dAB / (cc ** 3 * math.sqrt(r))
                b18sq = (Lc(d, cc) * dAB + (1 / cc) * math.sqrt(Br_closed(r) * dAB / (cc * math.sqrt(r)))) ** 2   # w_J^2 delta with D0 = delta
                b17_nocross = 2 * Lc(d, cc) ** 2 * dAB ** 2
                rec_p.append((Pc, bnd15, r, m, sc, eps))
                rec_17.append((cent, sq / N, b17, b17_nocross))
                rec_18.append((cent, b18sq))
                rec_16.append(worst16)
                ctl_p.append((Pc, Br_closed(r) / (cc * r) * dAB))
    print(f"   pair experiments {time.time() - t:.0f}s", flush=True)
    rp = np.array([p[0] / p[1] for p in rec_p])
    se15 = np.array([math.sqrt(max(p[0], 1 / 500_000) / 500_000) for p in rec_p])
    check("(15) crossing probability <= B_r/(c sqrt r) ||A-B||_F (MC + 3 binomial SE) on 27 random rectangular (A,B) + 2 radial (d=8)",
          np.all([p[0] <= p[1] + 3 * s for p, s in zip(rec_p, se15)]),
          f"MC/bound ratio: max {rp.max():.3f}, median {np.median(rp):.3f}, min {rp.min():.3f}; radial (sharp) cases {rp[-2:].round(3)} (binomial SE of ratio {(se15[-2:] / np.array([p[1] for p in rec_p[-2:]])).round(3)}); r values {sorted(set(int(p[2]) for p in rec_p))}")
    for eps_ in (0.01, 0.1):
        u_ = math.sqrt(9.0)
        ex = chi.cdf(u_, 8) - chi.cdf(u_ / (1 + eps_), 8)
        bd = Br_closed(8) / math.sqrt(8) * (eps_ / math.sqrt(9.0)) * math.sqrt(8)
        check(f"(15) radial case A=alpha I, B=(1+{eps_})A, c/alpha=3 = sqrt(r+1): exact probability (chi CDF) <= bound, and sharp as eps->0", ex <= bd and ex / bd > (0.99 if eps_ == 0.01 else 0.9),
              f"exact {ex:.6e} vs bound {bd:.6e}, ratio {ex / bd:.4f}")
    rc = np.array([p[0] / p[1] for p in ctl_p])
    check("(15) control: with 1/r instead of 1/sqrt(r) the bound must be violated somewhere", rc.max() > 1, f"max MC/ctl {rc.max():.3f}")
    check("(16) pathwise ||J(q)-J(q')||_F - 1{cross}/c <= L_c ||q-q'|| on 29x500k sampled pairs", max(rec_16) <= 1, f"max ratio to L_c {max(rec_16):.3f}")
    r17 = np.array([x[0] / x[2] for x in rec_17])
    r17u = np.array([x[1] / x[2] for x in rec_17])
    check("(17) E|J~(C,Z)-J~(D,Z)|_F^2 <= 2 L_c^2 K_F^2 d^2 + 2 B_r K_F d/(c^3 sqrt r)", np.all(r17 <= 1) and np.all(r17u <= 1), f"centered/bound max {r17.max():.3f}, median {np.median(r17):.3f}; uncentered/bound max {r17u.max():.3f}")
    r17c = np.array([x[1] / x[3] for x in rec_17])
    check("(17) control: dropping the crossing term must be violated", r17c.max() > 1, f"max uncentered/(2L_c^2 d^2 only) {r17c.max():.3f} (small perturbations)")
    r18 = np.array([a / b for a, b in rec_18])
    check("(18) pure-Holder w_J^2 delta (D0 = delta) bounds centered E|J~-J~'|^2 (Minkowski form)", np.all(r18 <= 1), f"max {r18.max():.3f}, median {np.median(r18):.3f}")
    note("(17) vs (18): (18) follows from (16) by Minkowski without the factor sqrt2 of the (a+b)^2<=2a^2+2b^2 step, so (17)'s own pure-Holder reduction gives w_J^2 = 2(...) not (18)'s w_J; (18) as stated is nevertheless the correct Minkowski bound.")

    # (16) adversarial sup via closed form  ||J1-J2||^2 = d(s1-s2)^2 - 2(s1-s2)(t1-t2) + t1^2 + t2^2 - 2 t1 t2 cos^2(theta)
    def ratio16(r1, r2, th, d_, c_=1.0):
        s1 = np.where(r1 < c_, 1 / c_, 1 / r1)
        t1 = np.where(r1 < c_, 0.0, 1 / r1)
        s2 = np.where(r2 < c_, 1 / c_, 1 / r2)
        t2 = np.where(r2 < c_, 0.0, 1 / r2)
        nrm2 = d_ * (s1 - s2) ** 2 - 2 * (s1 - s2) * (t1 - t2) + t1 ** 2 + t2 ** 2 - 2 * t1 * t2 * np.cos(th) ** 2
        cr = (r1 < c_) != (r2 < c_)
        dist = np.sqrt(r1 ** 2 + r2 ** 2 - 2 * r1 * r2 * np.cos(th))
        return (np.sqrt(np.maximum(nrm2, 0)) - cr / c_) / dist
    # closed form vs full-dimension matrices
    q1, q2 = rng.standard_normal(8) * 1.3, rng.standard_normal(8) * 0.4
    cth = q1 @ q2 / np.linalg.norm(q1) / np.linalg.norm(q2)
    direct = (np.linalg.norm(Jmat_(q1, 1.0) - Jmat_(q2, 1.0)) - 1.0 * (np.linalg.norm(q1) < 1) != (np.linalg.norm(q2) < 1)) / np.linalg.norm(q1 - q2)
    cr_ = (np.linalg.norm(q1) < 1) != (np.linalg.norm(q2) < 1)
    direct = (np.linalg.norm(Jmat_(q1, 1.0) - Jmat_(q2, 1.0)) - cr_) / np.linalg.norm(q1 - q2)
    check("(16) closed-form 2-plane reduction of ||J1-J2||_F matches full 8x8 matrices", abs(direct - ratio16(np.linalg.norm(q1), np.linalg.norm(q2), math.acos(cth), 8)) < 1e-10, f"{direct:.8f}")
    for d_ in (3, 8, 32):
        lr = np.concatenate([np.linspace(-4, 3, 700)])  # log r
        best = (-1, None)
        for i1 in range(0, len(lr), 35):
            r1 = np.exp(lr[i1:i1 + 35])[:, None, None]
            r2 = np.exp(lr)[None, :, None]
            th = np.linspace(1e-4, math.pi, 400)[None, None, :]
            v = ratio16(r1, r2, th, d_)
            k = np.nanargmax(v)
            if v.flat[k] > best[0]:
                idx = np.unravel_index(k, v.shape)
                best = (v.flat[k], (r1[idx[0], 0, 0], r2[0, idx[1], 0], th[0, 0, idx[2]]))
        # local refine
        res = optimize.minimize(lambda p: -ratio16(math.exp(p[0]), math.exp(p[1]), p[2], d_), [math.log(best[1][0]), math.log(best[1][1]), best[1][2]], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
        sup = max(best[0], -res.fun)
        check(f"(16) adversarial sup ratio at d={d_}, c=1 <= L_c = (sqrt(d-1)+sqrt2)", sup <= Lc(d_, 1.0), f"sup {sup:.4f} at (r,r',theta)=({math.exp(res.x[0]):.3f},{math.exp(res.x[1]):.3f},{res.x[2]:.3f}); L_c {Lc(d_, 1.0):.4f} (loose x{Lc(d_, 1.0) / sup:.2f}); radial-derivative value sqrt(d-1) {math.sqrt(d_ - 1):.3f}")
    # control: drop the 1/c crossing term
    r1v, r2v, thv = 1.0 - 1e-6, 1.0 + 1e-6, 0.0
    rr = np.sqrt(8) / 1.0
    dd = np.linalg.norm(Jmat_(np.array([1 - 1e-6] + [0] * 7), 1.0) - Jmat_(np.array([1 + 1e-6] + [0] * 7), 1.0)) / 2e-6
    check("(16) control: without the 1{cross}/c term the ratio is unbounded", dd > 1e3 * Lc(8, 1.0), f"ratio at |q|=c(1+-1e-6): {dd:.3g} vs L_c {Lc(8, 1.0):.3f}")

# ======================================================================================================================
# 5. 2.2 radial constants
# ======================================================================================================================
def chi_pdf(u, d_):
    return chi.pdf(u, d_)


def Kx_fn(c, vlo, vhi, d_, ng=400):
    vs = np.linspace(vlo, vhi, ng)
    val = chi_pdf(c / np.sqrt(vs), d_) / np.sqrt(d_ * vs) * (c / np.sqrt(vs) + math.sqrt(2 / math.pi))
    return val.max()


def Ksm2_v(c, v, d_):
    """E_{R=sqrt(v) chi_d}[l_d(R)^2 (1+R^2/(dv))] by quadrature in u=R/sqrt(v)."""
    uc = c / math.sqrt(v)
    ins = lambda u: 4 * (v * u * u) / c ** 6 * (1 + u * u / d_) * chi.pdf(u, d_)
    out = lambda u: max(d_ - 1, 2) / (v * u * u) ** 2 * (1 + u * u / d_) * chi.pdf(u, d_)
    a = integrate.quad(ins, 0, uc, epsabs=1e-13, epsrel=1e-10)[0]
    b = integrate.quad(out, uc, np.inf, epsabs=1e-13, epsrel=1e-10)[0]
    return a + b, a, b


def Ksm2_fn(c, vlo, vhi, d_, ng=15):
    return max(Ksm2_v(c, v, d_)[0] for v in np.linspace(vlo, vhi, ng))


if want("5"):
    head("5. 2.2 radial certificate (20)-(24), d=8")
    d_ = 8
    # incomplete gamma closed form of E[R^k 1{R<c}]
    v, c = 0.9, 1.3
    for k in (2, 4):
        cf = v ** (k / 2) * 2 ** (k / 2) * special.gammainc((d_ + k) / 2, c * c / (2 * v)) * math.gamma((d_ + k) / 2) / math.gamma(d_ / 2)
        qd = integrate.quad(lambda u: (math.sqrt(v) * u) ** k * chi.pdf(u, d_), 0, c / math.sqrt(v))[0]
        check(f"incomplete-gamma formula E[R^{k} 1{{R<c}}] (with gamma = lower incomplete) vs quadrature", abs(cf - qd) < 1e-10, f"{cf:.10f} vs {qd:.10f}")
    cases = []
    a0 = np.array([1.0, 0.0, 0.0])
    for cr_ in (0.05, 0.3, 1.0, 3.0, 8.0):            # c in units of sqrt(v) at the base
        for eps in (0.02, 0.1, 0.5):
            for ph in (0.3, 1.8):
                a1 = a0 + eps * np.array([math.cos(ph), math.sin(ph), 0.0])
                cases.append((cr_, eps, ph, a0, a1))
    rec = []
    t = time.time()
    for cr_, eps, ph, a0_, a1_ in cases:
        c = cr_ * np.linalg.norm(a0_)
        tt_ = np.linspace(0, 1, 2001)
        vt = np.sum(((1 - tt_)[:, None] * a0_ + tt_[:, None] * a1_) ** 2, axis=1)
        vlo, vhi = vt.min(), vt.max()
        dF = math.sqrt(d_) * np.linalg.norm(a1_ - a0_)
        Kx = Kx_fn(c, vlo, vhi, d_)
        Ks = Ksm2_fn(c, vlo, vhi, d_)
        N = 500_000
        cov = np.array([[a0_ @ a0_, a0_ @ a1_], [a0_ @ a1_, a1_ @ a1_]])
        Lch = np.linalg.cholesky(cov)
        cross, sq, se_acc = 0, 0.0, []
        dsup = 0.0
        for _ in range(N // 125_000):
            g = rng.standard_normal((125_000, d_, 2)) @ Lch.T
            q0, q1 = g[..., 0], g[..., 1]
            i0, i1 = np.linalg.norm(q0, axis=1) < c, np.linalg.norm(q1, axis=1) < c
            cross += (i0 != i1).sum()
            DJ = np.linalg.norm(Jmat_(q1, c) - Jmat_(q0, c), axis=(1, 2)) ** 2
            sq += DJ.sum()
        Pc, EJ = cross / N, sq / N
        b21 = Kx * dF
        b23 = 2 * Ks * dF ** 2 + 2 * d_ * Kx * dF / c ** 2
        rec.append((cr_, eps, Pc, b21, EJ, b23, vlo, vhi, c, dF, 2 * Ks * dF ** 2, 2 * d_ * Kx * dF / c ** 2))
    print(f"   {time.time() - t:.0f}s", flush=True)
    for r in rec[::2]:
        print(f"   c/sqrt(v0)={r[0]:<5} eps={r[1]:<5} v in [{r[6]:.3f},{r[7]:.3f}] dF={r[9]:.3f}: P(cross) MC {r[2]:.3e} <= K_x dF {r[3]:.3e} (ratio {r[2] / max(r[3], 1e-300):.3f}); E|dJ|^2 MC {r[4]:.3e} <= (23) {r[5]:.3e} (ratio {r[4] / r[5]:.3e})", flush=True)
    check("(21) P(endpoint crossing) <= K_x delta_F on 30 (v_*, c, delta) cases", all(r[2] <= r[3] for r in rec), f"max MC/bound {max(r[2] / r[3] for r in rec):.3f}, min {min(r[2] / r[3] for r in rec):.3f}")
    check("(23) E|J(q1)-J(q0)|_F^2 <= 2 K_sm^2 dF^2 + 2 d K_x dF/c^2 on 30 cases", all(r[4] <= r[5] for r in rec), f"max MC/bound {max(r[4] / r[5] for r in rec):.3f}, min {min(r[4] / r[5] for r in rec):.3e}")
    check("(21) control: with K_x/2 the crossing bound must be violated somewhere", any(r[2] > r[3] / 2 for r in rec), f"max MC/(K_x/2 dF) {max(2 * r[2] / r[3] for r in rec):.3f}")
    # separate terms: smooth-only part and jump-only part
    ctl = [r[4] > r[10] for r in rec]
    check("(23) control: dropping the crossing term 2dK_x dF/c^2 must be violated somewhere", any(ctl), f"{sum(ctl)} of {len(ctl)} cases have MC > smooth-only part; jump-only part exceeds MC in {sum(r[4] > r[11] for r in rec)} cases")
    # limit (24)
    v = 1.0
    cs = [1e-1, 1e-2, 1e-3, 1e-4]
    vals = [Ksm2_v(c_, v, 8)[0] for c_ in cs]
    check("(24) lim_{c->0} K_sm^2 = 7/(16 v^2) at d=8, v=1", abs(vals[-1] - 7 / 16) < 1e-6, f"K_sm^2(c) = {[f'{x:.8f}' for x in vals]} -> {7 / 16}")
    for vv in (0.3, 2.5):
        check(f"(24) same limit at v={vv}: 7/(16 v^2)", abs(Ksm2_v(1e-4 * math.sqrt(vv), vv, 8)[0] - 7 / (16 * vv ** 2)) < 1e-5 * 7 / (16 * vv ** 2) + 1e-6, f"{Ksm2_v(1e-4 * math.sqrt(vv), vv, 8)[0]:.8f} vs {7 / (16 * vv ** 2):.8f}")
    kx_c2 = [Kx_fn(c_, 1.0, 1.0, 8) / c_ ** 2 for c_ in cs]
    check("(24) K_x/c^2 -> 0 (~c^5)", kx_c2[-1] < 1e-15 and kx_c2[-1] < kx_c2[0] * 1e-12, f"K_x/c^2 = {[f'{x:.2e}' for x in kx_c2]}")
    # scrutinise the sketch
    head("5b. scrutiny of the (23) proof sketch")
    v, c = 1.0, 4.0
    N = 2_000_000
    ccov = np.array([[1.0, 0.8], [0.8, 1.2]])
    Lch = np.linalg.cholesky(ccov)
    g = rng.standard_normal((N, 8, 2)) @ Lch.T
    q0, q1 = g[..., 0], g[..., 1]
    n0_, n1_ = np.linalg.norm(q0, axis=1), np.linalg.norm(q1, axis=1)

    def Sfun(q, nq):
        return (nq < c)[:, None, None] * q[:, :, None] * q[:, None, :] / c ** 3
    both_in = (n0_ < c) & (n1_ < c)
    dS = np.linalg.norm(Sfun(q1, n1_) - Sfun(q0, n0_), axis=(1, 2))
    cr = (n0_ < c) != (n1_ < c)
    note(f"sketch: J = K + I/c + S, S(q)=1{{|q|<c}} q q^T/c^3 is NOT supported on the crossing event: P(both inside) = {both_in.mean():.3f}, "
         f"E|S(q1)-S(q0)|^2 on both-inside = {np.sum(dS[both_in] ** 2) / N:.3e} vs on crossing = {np.sum(dS[cr] ** 2) / N:.3e}")
    dJn = np.linalg.norm(Jmat_(q1, c) - Jmat_(q0, c), axis=(1, 2))
    check("sketch: ||J(q1)-J(q0)|| on a crossing is <= sqrt(d)/c (attained limit) so the 'sqrt d/c' size is a valid jump bound", dJn[cr].max() <= math.sqrt(8) / c + 1e-12, f"max over crossings {dJn[cr].max():.4f} vs sqrt(d)/c {math.sqrt(8) / c:.4f}")
    note("(23) numerically holds on all cases, but the stated reason ('remaining discontinuous part norm <= sqrt d /c' supported on endpoint crossing) skips that both-inside pairs carry S(q1)-S(q0) != 0 (cancelled by K); a correct proof must use J-I/c = 0 inside, i.e. count only exterior path variation + jumps at each sphere traversal (2 per chord through the ball when both ends are outside).")

# ======================================================================================================================
# 6. 3.5 boundary terms
# ======================================================================================================================
if want("6"):
    head("6. 3.5 boundary terms")
    x = 0.7
    h = 1e-4
    Ef = lambda xx: 1 - Phi(xx)
    DEf = (Ef(x + h) - Ef(x - h)) / (2 * h)
    check("(a) f=1{Z>x}: D E f = -phi(x) != 0 = E D f", abs(DEf + phi(x)) < 1e-7 and abs(DEf) > 0.1, f"FD {DEf:.6f}, -phi(x) {-phi(x):.6f}; pathwise derivative is 0 a.s.")
    # score formula (42)
    for C, s in ((1.3, 1), (0.8, 3)):
        Gs = rng.standard_normal((6_000_000, s)) * math.sqrt(C)
        Sc = 0.5 * np.sum(Gs ** 2 / C ** 2 - 1 / C, axis=1)
        Hh = (Gs[:, 0] > x).astype(float)
        est = np.mean(Hh * Sc)
        se = np.std(Hh * Sc) / math.sqrt(len(Gs))
        exact = phi(x / math.sqrt(C)) * x / (2 * C ** 1.5)
        check(f"(42) D_C E H(G_C) = E[H S_E] for H=1{{g_1>x}}, s={s}, C={C}", abs(est - exact) < 4 * se, f"MC {est:.5f} +- {se:.5f} vs exact {exact:.5f}")
    # E|G+t|'' 
    Eabs = lambda t_: t_ * (2 * Phi(t_) - 1) + 2 * phi(t_)
    hh = 1e-3
    d2 = (Eabs(hh) + Eabs(-hh) - 2 * Eabs(0)) / hh ** 2
    check("d^2/dt^2 E|G+t| at 0 = sqrt(2/pi) while pathwise |.|'' = 0 a.s.", abs(d2 - math.sqrt(2 / math.pi)) < 1e-4, f"FD {d2:.6f} vs {math.sqrt(2 / math.pi):.6f}")

    # clamp surface term, d=8, q ~ N(t0 e, s2 I)
    d, s2 = 8, 0.8
    S_ = 2 * math.pi ** ((d - 1) / 2) / math.gamma((d - 1) / 2)
    gt, gw = np.polynomial.legendre.leggauss(160)
    tt = gt
    wt = gw * (1 - tt ** 2) ** ((d - 3) / 2) * S_

    def radial_nodes(c):
        edges = [0, c, 2 * c, 4 * c, 8 * c, 14 * c + 8]
        R_, W_ = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            x_, w_ = np.polynomial.legendre.leggauss(160)
            R_.append((b - a) / 2 * x_ + (a + b) / 2)
            W_.append((b - a) / 2 * w_)
        return np.concatenate(R_), np.concatenate(W_)

    def dens(r_, t_, t0):
        return (2 * math.pi * s2) ** (-d / 2) * np.exp(-(r_ ** 2 - 2 * r_ * t_ * t0 + t0 ** 2) / (2 * s2))
    for c in (1.0, 2.5):
        rr, wr = radial_nodes(c)
        R2, T2 = np.meshgrid(rr, tt, indexing="ij")
        W2 = (wr[:, None]) * wt[None, :] * R2 ** (d - 1)
        mclip = np.minimum(R2 / c, 1.0)

        def g_exp(t0):
            return np.sum(W2 * dens(R2, T2, t0) * T2 * mclip)      # E[ e^T psi(q) ], q ~ N(t0 e, s2 I)
        check(f"quadrature sanity (c={c}): total mass 1", abs(np.sum(W2 * dens(R2, T2, 0.6)) - 1) < 1e-9, f"{np.sum(W2 * dens(R2, T2, 0.6)):.12f}")
        rows = []
        for t0 in (0.0, 0.6, 1.2, 2.0):
            lhs_h = np.sum(W2 * dens(R2, T2, t0) * T2 * mclip * ((R2 * T2 - t0) ** 2 / s2 ** 2 - 1 / s2))
            hfd = 0.02
            lhs_fd = (g_exp(t0 + hfd) + g_exp(t0 - hfd) - 2 * g_exp(t0)) / hfd ** 2
            path = np.sum(W2 * dens(R2, T2, t0) * np.where(R2 > c, 3 * T2 * (T2 ** 2 - 1) / R2 ** 2, 0.0))
            surf = -(1 / c) * c ** (d - 1) * np.sum(wt * T2[0] ** 3 * dens(c, T2[0], t0))
            rows.append((t0, lhs_h, lhs_fd, path, surf))
            print(f"   c={c} t0={t0}: d^2/dt^2 E e.psi(q+te): Hermite {lhs_h:+.6e}, FD {lhs_fd:+.6e}; pathwise E psi'' {path:+.6e}; surface {surf:+.6e}; path+surface {path + surf:+.6e}", flush=True)
        for t0, lh, lf, pa, su in rows:
            if t0 == 0:
                note("t0=0: by oddness of psi every term is 0 (degenerate; informative only for shifted q)")
                continue
            res = abs(lh - (pa + su))
            check(f"(3.5) d^2/dt^2 E psi = E[pathwise psi''] + surface term, c={c}, mean shift t0={t0}", res < 1e-9 * max(1, abs(lh)) and abs(lf - lh) < 1e-5 * max(1, abs(lh)),
                  f"LHS {lh:+.6e} (FD {lf:+.6e}) vs path+surface {pa + su:+.6e}; residual {res:.1e}")
            check(f"(3.5) control: omitting the surface term misses the curvature (c={c}, t0={t0})", abs(lh - pa) > 1e6 * max(res, 1e-15), f"mismatch {lh - pa:+.4e} = {abs(lh - pa) / abs(lh) * 100:.1f}% of LHS vs verified agreement {res:.1e}")
            check(f"(3.5) control: wrong-sign surface term (c={c}, t0={t0})", abs(lh - (pa - su)) > 1e6 * max(res, 1e-15), f"mismatch {lh - pa + su:+.4e}")
    # pathwise formula vs FD at random points
    errm = 0.0
    for _ in range(50):
        q = rng.standard_normal(d) * 2
        c = 1.0
        if abs(np.linalg.norm(q) - c) < 0.05:
            continue
        e = rng.standard_normal(d)
        e /= np.linalg.norm(e)
        ps = lambda z: z / max(np.linalg.norm(z), c)
        fdv = (ps(q + 1e-4 * e) + ps(q - 1e-4 * e) - 2 * ps(q)) / 1e-8
        r_ = np.linalg.norm(q)
        u_ = q / r_
        ana = (-2 * (u_ @ e) * e + u_ * (3 * (u_ @ e) ** 2 - 1)) / r_ ** 2 if r_ > c else np.zeros(d)
        errm = max(errm, np.linalg.norm(fdv - ana))
    check("pathwise psi''[e,e] = (-2(u.e)e + u(3(u.e)^2-1))/|q|^2 outside, 0 inside (FD)", errm < 1e-4, f"max error {errm:.2e}")

# ======================================================================================================================
# 7/8. section 4: estimator
# ======================================================================================================================
if want("7"):
    head("7. section 4: unbiased estimator (43)-(48), (99), (101)")
    if not S1:
        for n in NS:
            S1[n] = levels(f1, draw_g, n, reps_for(n), J, X0, G1)
    n0, beta = 4, 1.5
    vk = np.array([(S1[n][:, J] ** 2).mean() for n in NS])           # k = 1..9, n_k = 4 * 2^(k-1)
    mk = np.array([S1[n][:, J].mean() for n in NS])
    mk_se = np.array([S1[n][:, J].std() / math.sqrt(len(S1[n])) for n in NS])
    nk = np.array(NS, float)
    kk = np.arange(1, len(NS) + 1)
    # constants (47), (99)
    q = 2 ** -1.25
    S_v = 1 / ((1 - q) * (1 - 2 ** (1.25 - 1.5)))
    S_c = (1 - q) / (1 - 2 * q)
    check("(47) q = 0.4204482076; 10.84495569 = sum 2^-(k-1)beta/p_k; 3.642606754 = sum p_k 2^(k-1)",
          abs(q - 0.4204482076) < 1e-10 and abs(S_v - 10.84495569) < 1e-7 and abs(S_c - 3.642606754) < 1e-8, f"q {q:.10f}, {S_v:.8f}, {S_c:.9f}")
    chk = sum(2 ** (-1.5 * (k - 1)) / ((1 - q) * q ** (k - 1)) for k in range(1, 500))
    chk2 = sum((1 - q) * q ** (k - 1) * 2 ** (k - 1) for k in range(1, 500))
    check("(47) series summed by brute force", abs(chk - S_v) < 1e-6 and abs(chk2 - S_c) < 1e-9, f"{chk:.8f}, {chk2:.9f}")
    c99 = 1 + 4 * S_c
    check("(99) 15.57042702 = 1 + 4*3.6426 (4 n_k evaluations/stage); 498.2536645 (R=32); 3986.03 (L=4); 11958.09 (L=12); 9.82843 (r=3/2)",
          abs(c99 - 15.57042702) < 1e-7 and abs(32 * c99 - 498.2536645) < 1e-6 and abs(8 * 32 * c99 - 3986.03) < 0.01 and abs(24 * 32 * c99 - 11958.09) < 0.01
          and abs(1 + 4 * (1 - 2 ** -1.5) / (1 - 2 ** -0.5) - 9.82843) < 1e-5, f"{c99:.8f}, {32 * c99:.7f}, {256 * c99:.2f}, {768 * c99:.2f}, {1 + 4 * (1 - 2 ** -1.5) / (1 - 2 ** -0.5):.6f}")
    prod = lambda r_: 1 / ((1 - 2.0 ** (r_ - beta)) * (1 - 2.0 ** (1 - r_)))
    rs = np.linspace(1.0001, beta - 1e-4, 200001)
    ropt = rs[np.argmin(prod(rs))]
    check("r* = (beta+1)/2 minimises the envelope product (sum v/p)(sum p c); beta=1.5 and 2", abs(ropt - 1.25) < 1e-3 and abs(rs[np.argmin(1 / ((1 - 2.0 ** (rs - 2)) * (1 - 2.0 ** (1 - rs))))] - 1.5) < 1e-3 if False else abs(ropt - 1.25) < 1e-3, f"argmin {ropt:.4f}")
    rs2 = np.linspace(1.0001, 2 - 1e-4, 200001)
    ropt2 = rs2[np.argmin(1 / ((1 - 2.0 ** (rs2 - 2)) * (1 - 2.0 ** (1 - rs2))))]
    check("r* = 3/2 for beta = 2", abs(ropt2 - 1.5) < 1e-3, f"argmin {ropt2:.4f}")
    # (46) finiteness region
    fin = []
    ln2 = math.log(2)
    for r_ in (1.02, 1.25, 1.48, 0.9, 1.0, 1.5, 1.6):
        q_ = 2.0 ** -r_
        def sums(K):
            k_ = np.arange(1, K + 1)
            sv = np.sum(np.exp((k_ - 1) * (r_ - 1.5) * ln2) / (1 - q_))
            sc = np.sum((1 - q_) * np.exp((k_ - 1) * (1 - r_) * ln2))
            return sv, sc
        a1, a2 = sums(20000), sums(40000)
        fin.append((r_, a2[0] / a1[0], a2[1] / a1[1]))
    okfin = all((abs(a - 1) < 1e-6 and abs(b - 1) < 1e-6) == (1 < r_ < 1.5) for r_, a, b in fin)
    check("(46) both sums converge iff 1 < r < beta (partial-sum ratio S(40000)/S(20000) = 1 vs growth; nan = overflow = divergent)", okfin, "; ".join(f"r={r_}: v-sum x{a:.3g}, c-sum x{b:.3g}" for r_, a, b in fin))

    # simulation of (43)
    q = 2 ** -1.25
    REF = REF1
    NR = 1_200_000
    t = time.time()

    def simulate(NR, p_of_k_fn, Kmax=None):
        if Kmax is None:
            K = rng.geometric(1 - q, NR)
            pk = (1 - q) * q ** (K - 1)
        else:
            u = rng.random(NR)
            cdf = np.cumsum([(1 - q) * q ** (k - 1) for k in range(1, Kmax + 1)])
            cdf /= cdf[-1]
            K = 1 + np.searchsorted(cdf, u)
            pk = (1 - q) * q ** (K - 1) / (1 - q ** Kmax)
        Y0 = plug(f1, draw_g, n0, NR, J, X0, G1)
        W = np.empty(NR)
        cost = np.empty(NR)
        for k in np.unique(K):
            idx = np.where(K == k)[0]
            Nc = n0 * 2 ** (k - 1)
            W[idx] = levels(f1, draw_g, Nc, len(idx), J, X0, G1)[:, J] / pk[idx]
            cost[idx] = 4 * Nc
        return Y0, W, cost + n0, pk

    Y0, W, cost, pk = simulate(NR, None)
    Y = Y0 + W
    z = (Y.mean() - REF) / (Y.std() / math.sqrt(NR))
    pl = Y0
    zp = (pl.mean() - REF) / (pl.std() / math.sqrt(NR))
    check("(43) unbiased: E Y = exact population G(x_J) (z-score)", abs(z) < 4, f"mean {Y.mean():.6f} +- {Y.std() / math.sqrt(NR):.6f} vs {REF:.6f}; z {z:.2f}; sampling took {time.time() - t:.0f}s")
    check("control: the n0=4 plug-in Y0 alone is biased", abs(zp) > 10, f"z {zp:.1f} (bias {pl.mean() - REF:+.5f})")
    # measured level moments (independent data), extrapolated tail v_k = v_9 2^{-beta(k-9)} (label: extrapolation)
    KT = 60
    kall = np.arange(1, KT + 1)
    v_all = np.concatenate([vk, vk[-1] * 2.0 ** (-beta * np.arange(1, KT - len(vk) + 1))])
    c_all = 4 * n0 * 2.0 ** (kall - 1)
    p_all = (1 - q) * q ** (kall - 1)
    var_Y0 = plug(f1, draw_g, n0, 2_000_000, J, X0, G1)
    EQ0, VQ0 = var_Y0.mean(), var_Y0.var()
    Ssum = REF - EQ0
    a_ = VQ0 - Ssum ** 2
    var44 = VQ0 + np.sum(v_all / p_all) - Ssum ** 2
    # SE of the sample variance by batch
    bat = np.array([b.var() for b in np.array_split(Y, 30)])
    se_bv = bat.std() / math.sqrt(30)
    note(f"S = sum E Delta_k = REF - E Q_n0 = {Ssum:.6f}; measured sum m_k up to k=9: {mk.sum():.6f} (tail beyond k=9 ~ {Ssum - mk.sum():+.2e}); Var Y0 {VQ0:.4e}")
    check("(44) Var Y = Var Y0 + sum v_k/p_k - (sum E Delta_k)^2 (measured v_k k<=9 + extrapolated tail, 1.2M replicas)", abs(Y.var() - var44) < 3 * se_bv + 0.0,
          f"sample Var {Y.var():.5f} (batch SE {se_bv:.5f}) vs formula {var44:.5f}; sum_(k<=9) v_k/p_k = {np.sum(v_all[:9] / p_all[:9]):.5f}, extrapolated tail {np.sum(v_all[9:] / p_all[9:]):.5f}")
    # truncated, exactly-checkable variant (no extrapolation): Kmax = 7
    Km = 7
    Y0t, Wt, costt, pkt = simulate(1_000_000, None, Kmax=Km)
    Yt = Y0t + Wt
    ptr = np.array([(1 - q) * q ** (k - 1) for k in range(1, Km + 1)])
    ptr /= ptr.sum()
    Skm = mk[:Km].sum()
    var_tr = VQ0 + np.sum(vk[:Km] / ptr) - Skm ** 2
    bat = np.array([b.var() for b in np.array_split(Yt, 30)])
    se_t = bat.std() / math.sqrt(30)
    ztr = (Yt.mean() - (EQ0 + Skm)) / (Yt.std() / math.sqrt(len(Yt)))
    check("(43) truncated (K<=7) estimator unbiased for E Q_{2 n_7}", abs(ztr) < 4, f"z {ztr:.2f}")
    check("(44) identity, truncated K<=7 (no extrapolation involved)", abs(Yt.var() - var_tr) < 3 * se_t,
          f"sample Var {Yt.var():.5f} (batch SE {se_t:.5f}) vs formula {var_tr:.5f}")
    check("(44) control: dropping the -(sum E Delta)^2 term is wrong", abs(Yt.var() - (var_tr + Skm ** 2)) > 3 * se_t, f"Skm^2 = {Skm ** 2:.3e}, SE {se_t:.1e} (S small => term hard to resolve)")
    check("(44) control: v_k/p_k with wrong p (without 1/p) is wrong", abs(Yt.var() - (VQ0 + np.sum(vk[:Km]) - Skm ** 2)) > 10 * se_t, f"wrong formula gives {VQ0 + np.sum(vk[:Km]) - Skm ** 2:.5f} vs sample {Yt.var():.5f}")
    # (45)
    c45 = n0 + np.sum(p_all * c_all)
    se_c = cost.std() / math.sqrt(NR)
    check("(45) E cost = c0 + sum p_k c_k (c_k = 4 n_k evaluations/stage, c0 = n0), empirical mean cost", abs(cost.mean() - c45) < 4 * se_c, f"mean {cost.mean():.3f} +- {se_c:.3f} vs {c45:.3f} (= n0 * {c45 / n0:.4f}; (99) bound {15.57042702 * n0:.3f}); note the cost has infinite variance for r=5/4 (sum p_k c_k^2 diverges) so the naive SE understates")
    # (47) with measured v_k
    Vfit = np.max(vk * 2.0 ** (beta * (kk - 1)))
    note(f"V = max_k v_k 2^(1.5(k-1)) = {Vfit:.4e} (levels k<=9); v_k 2^(1.5(k-1)) = {[f'{x:.3g}' for x in vk * 2.0 ** (beta * (kk - 1))]}")
    check("(47) sum v_k/p_k <= 10.845 V with measured v_k (k<=9) and V = max v_k 2^(1.5(k-1))", np.sum(vk / p_all[:9]) <= 10.84495569 * Vfit, f"{np.sum(vk / p_all[:9]):.4f} <= {10.84495569 * Vfit:.4f}")

    # (48)
    b0 = float(n0)
    den = lambda eta: eta * (c_all + b0) - a_
    def p_of(eta):
        return np.sqrt(v_all / np.maximum(den(eta), 1e-300))
    def varcost(p):
        pp = p / p.sum()
        return (VQ0 + np.sum(v_all / pp) - Ssum ** 2) * (b0 + np.sum(pp * c_all)), (VQ0 + np.sum(v_all / pp) - Ssum ** 2), (b0 + np.sum(pp * c_all))
    note(f"(48) ingredients: a = Var Y0 - S^2 = {a_:.4e}, b = c0 = {b0}")
    eta_lo = max(a_ / (c_all.min() + b0), 0.0) * (1 + 1e-12) + 1e-300
    f_root = lambda eta: p_of(eta).sum() - 1
    try:
        eta_grid = np.logspace(math.log10(max(eta_lo, 1e-12)), 6, 4000)
        fv = np.array([f_root(e) for e in eta_grid])
        sgn = np.where(np.diff(np.sign(fv)) != 0)[0]
        if len(sgn):
            eta_star = optimize.brentq(f_root, eta_grid[sgn[0]], eta_grid[sgn[0] + 1], xtol=1e-14, rtol=1e-14)
            p48 = p_of(eta_star)
            VC48, V48, C48 = varcost(p48)
            check("(48) the normalisation equation has a root and self-consistency eta = Var/E cost holds", abs(eta_star - V48 / C48) < 0.02 * eta_star,
                  f"eta root {eta_star:.5e}; Var/Cost at p(48) {V48 / C48:.5e}; sum p {p48.sum():.8f}")
        else:
            eta_star = None
            p48 = None
            note(f"(48): no interior root found: sum p(eta) range [{fv.min() + 1:.3g}, {fv.max() + 1:.3g}] (degenerate case: boundary optimum)")
    except Exception as e:
        eta_star, p48 = None, None
        note(f"(48) root failure {e}")
    # numerical minimisation of Var*cost over simplex (levels 1..60)
    obj = lambda th: varcost(np.exp(th - th.max()) / np.exp(th - th.max()).sum())[0]
    best = None
    for r_ in (1.1, 1.25, 1.4):
        th0 = np.log((1 - 2.0 ** -r_) * (2.0 ** -r_) ** (kall - 1))
        res = optimize.minimize(obj, th0, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=300000))
        if best is None or res.fun < best.fun:
            best = res
    pbest = np.exp(best.x - best.x.max())
    pbest /= pbest.sum()
    VCgeo = varcost(p_all)
    VCrs = {r_: varcost((1 - 2.0 ** -r_) * (2.0 ** -r_) ** (kall - 1)) for r_ in (1.1, 1.25, 1.4)}
    # P122 style: single-term estimator Z_K/p_K with level 0 randomised: p_k = (1-q) q^k, k >= 0 (Z_0 = plug-in)
    kk0 = np.arange(0, KT + 1)
    p0 = (1 - q) * q ** kk0
    vZ = np.concatenate([[VQ0 + EQ0 ** 2], v_all])
    cZ = np.concatenate([[n0], c_all])
    VarP122 = np.sum(vZ / p0) - REF ** 2
    CostP122 = np.sum(p0 * cZ)
    print(f"   Var*cost: geometric r=5/4 law (43): {VCgeo[0]:.5f} (Var {VCgeo[1]:.5f}, cost {VCgeo[2]:.3f}); r=1.1: {VCrs[1.1][0]:.5f}; r=1.4: {VCrs[1.4][0]:.5f}", flush=True)
    print(f"   numerically optimised p over simplex (60 levels): {varcost(pbest)[0]:.5f}; mass on k=1..4: {pbest[:4].round(4)}", flush=True)
    if p48 is not None:
        print(f"   (48) solution: {VC48:.5f}; p_k (k=1..6) {p48[:6].round(4)}  vs geometric {p_all[:6].round(4)}", flush=True)
        check("(48) is the optimum of Var*cost: matches the numerical simplex minimiser and beats the geometric law", VC48 <= varcost(pbest)[0] * 1.001 and VC48 <= VCgeo[0], f"(48) {VC48:.5f}, numeric min {varcost(pbest)[0]:.5f}, geometric {VCgeo[0]:.5f} (gain x{VCgeo[0] / VC48:.3f})")
    else:
        check("(48) numeric minimiser beats or ties geometric (no interior (48) root)", varcost(pbest)[0] <= VCgeo[0] * 1.0001, f"min {varcost(pbest)[0]:.5f} vs geometric {VCgeo[0]:.5f}")
    note(f"P122-style randomised-level-0 single-term estimator (p_k=(1-q)q^k, k>=0): Var {VarP122:.5f} cost {CostP122:.3f} product {VarP122 * CostP122:.5f} vs (43) geometric {VCgeo[0]:.5f}; "
         f"always-computed base is x{VarP122 * CostP122 / VCgeo[0]:.3f} better; pure plug-in Q_n0 is biased (bias {EQ0 - REF:+.5f}, Var {VQ0:.3e}, cost {n0})")
    # (101)
    Vb = Vfit
    bias_K = np.array([Ssum - mk[:K].sum() for K in range(1, 9)])
    bias_se = np.array([math.sqrt(np.sum(mk_se[:K] ** 2)) for K in range(1, 9)])
    bnd101 = np.array([math.sqrt(Vb) * 2 ** (-beta * K / 2) / (1 - 2 ** (-beta / 2)) for K in range(1, 9)])
    ok101 = np.abs(bias_K) - 3 * bias_se <= bnd101
    check("(101) cap bias |sum_{k>K} E Delta_k| <= sqrt(V) 2^(-beta K/2)/(1-2^(-beta/2)), K=1..8 (V from measured v_k, k<=9)", np.all(ok101),
          f"|bias| {[f'{abs(b):.2e}' for b in bias_K]} vs bound {[f'{b:.2e}' for b in bnd101]} (SE {[f'{s:.0e}' for s in bias_se]}); looseness x{[f'{bn / max(abs(b), 1e-12):.0f}' for b, bn in zip(bias_K, bnd101)]}")
    check("(101) control: bound with 2^(-beta K) (square-root dropped) is violated", np.any(np.abs(bias_K) - 3 * bias_se > math.sqrt(Vb) * 2 ** (-beta * np.arange(1, 9)) / (1 - 2 ** (-beta))), f"bound^2-style {[f'{math.sqrt(Vb) * 2 ** (-beta * K) / (1 - 2 ** (-beta)):.2e}' for K in range(1, 9)]}")

# ======================================================================================================================
# 8. (50), (51)
# ======================================================================================================================
if want("8"):
    head("8. (50) variogram estimator and (51) pilot bound")
    for xx, yy in ((0.2, 0.9), (-0.3, -0.25), (0.0, 1.5)):
        N = 6_000_000
        Z, Zp = rng.standard_normal(N), rng.standard_normal(N)
        fd = lambda x_, z_: AA * (x_ + z_ > 0) + BB * x_
        est = 0.5 * ((fd(xx, Z) - fd(yy, Z)) - (fd(xx, Zp) - fd(yy, Zp))) ** 2
        ex = AA ** 2 * (abs(Phi(xx) - Phi(yy)) - (Phi(xx) - Phi(yy)) ** 2)
        se = est.std() / math.sqrt(N)
        check(f"(50) unbiased variogram estimator at (x,y)=({xx},{yy})", abs(est.mean() - ex) < 4 * se and est.min() >= 0, f"MC {est.mean():.5e} +- {se:.1e} vs exact {ex:.5e}")
        check(f"(50) control: without the 1/2 factor the estimator is biased by x2", abs(2 * est.mean() - ex) > 4 * se, f"{2 * est.mean():.4e} vs {ex:.4e}")
    n_ = 64
    if n_ not in S1:
        S1[n_] = levels(f1, draw_g, n_, reps_for(n_), J, X0, G1)
    Dk = S1[n_][:, J]
    v_true, K4 = np.mean(Dk ** 2), np.mean(Dk ** 4)
    K4c = K4 * 1.05
    r0, delta, trials = 500, 0.1, 20000
    idx = rng.integers(0, len(Dk), (trials, r0))
    mean_sq = (Dk[idx] ** 2).mean(1)
    for lab, t_ in (("(51) Chebyshev bound", math.sqrt(K4c / (r0 * delta))), ("control sqrt(K/r0) (delta=1)", math.sqrt(K4c / r0))):
        fail = np.mean(v_true > mean_sq + t_)
        if lab.startswith("(51)"):
            check("(51) P(v_k > pilot mean + sqrt(K/(r0 delta))) <= delta on the level-5 jump chain (n_k=64)", fail <= delta, f"failure prob {fail:.4f} <= {delta}; bound/v = 1 + {t_ / v_true:.2f} ({(mean_sq.mean() + t_) / v_true:.2f}x v_k for upper bound)")
        else:
            check("(51) control: dropping 1/delta must fail at the delta=0.1 level", fail > delta, f"failure prob {fail:.4f} > {delta}")
    note(f"(51) looseness: certified upper bound / true v_k = {(mean_sq.mean() + math.sqrt(K4c / (r0 * delta))) / v_true:.2f} at r0={r0} (kurtosis-driven)")

print(f"\n{len(FAILS) and 'FAILURES' or 'no failures'} {tl()}")
print(f"{NCHECK[0]} checks run")
summary()
