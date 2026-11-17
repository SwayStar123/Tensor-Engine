"""P122 §3 and §5 on a depth-3 attention toy with Gaussian (unbounded) values: B = 1, T = 2, d = 2, eps = 0.1,
alpha^2 = 0.5, J = 3 blocks, terminal G(C) = R(C)_01. The population map E[P R P^T] (values integrated, (2.9)) reduces
to one 2-D integral (chi_d radius x Gaussian), so the reference G(x_J) is exact to ~1e-14. Sample map: values sampled,
f(C, Z) = C + alpha^2 O O^T / d (the unbounded case). Checks: (3.5)/(3.6)/(3.7) against the measured moments, level
second moments 4^-k, unbiasedness of (3.9), (3.10) and (3.11); the nested 1/V expansion of the plug-in (5.6)/(5.7),
Richardson (5.10)/(5.11), and #291's `_particle` bound. Controls: independent coarse paths; the plug-in's bias."""
import math
import sys
import time
import numpy as np
from scipy import optimize, special
from common import check, summary, G_consts

rng = np.random.default_rng(1220)
D, EPS, AL2, J, T, M = 2, 0.1, 0.5, 3, 2, 2
TAU = 1 / D
C0 = np.array([[1.0, 0.3], [0.3, 1.0]])
c0 = np.linalg.eigvalsh(C0)[0]
T0 = time.time()

# ---- population map: E[PRP^T] = [[R00, (R00+R01)/2], [., m2 (R00+R11-2R01) + R01]], m2 = E sigmoid(u)^2,
#      u = q1.(k0-k1)/d = (sqrt(R11) s_w / d) chi_d Z
zg, wg = np.polynomial.hermite_e.hermegauss(120)
wg = wg / wg.sum()
xl, wl = special.roots_genlaguerre(120, D / 2 - 1)               # chi_d^2 / 2 ~ Gamma(d/2)
wl = wl / wl.sum()
rho = np.sqrt(2 * xl)


def Rn(C):
    s = np.sqrt(np.diagonal(C, axis1=-2, axis2=-1) + EPS)
    return C / (s[..., :, None] * s[..., None, :])


def pop_H(C):
    R = Rn(C)
    sw = math.sqrt(R[0, 0] + R[1, 1] - 2 * R[0, 1])
    c = math.sqrt(R[1, 1]) * sw / D
    sig = special.expit(c * rho[:, None] * zg[None, :])
    m2 = (wl[:, None] * wg[None, :] * sig ** 2).sum()
    H = np.empty((2, 2))
    H[0, 0] = R[0, 0]
    H[0, 1] = H[1, 0] = (R[0, 0] + R[0, 1]) / 2
    H[1, 1] = m2 * (R[0, 0] + R[1, 1] - 2 * R[0, 1]) + R[0, 1]
    return H


def Gt(C):
    return Rn(C)[..., 0, 1]


x = [C0]
for _ in range(J):
    x.append(x[-1] + AL2 * pop_H(x[-1]))
REF = Gt(x[-1])
print(f"population C^J = {np.round(x[-1], 6).tolist()}, G(x_J) = {REF:.12f}")


# ---- sample map, vectorised: C (R, 2, 2), Z (R, N, 3, 2, d) -> mean_i f(C, Z_i) (R, 2, 2)
def sqrt2(C):
    det = C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] ** 2
    s = np.sqrt(det)
    t = np.sqrt(C[:, 0, 0] + C[:, 1, 1] + 2 * s)
    return (C + s[:, None, None] * np.eye(2)) / t[:, None, None]


def A2(C):
    return sqrt2(C) / np.sqrt(np.diagonal(C, axis1=1, axis2=2) + EPS)[:, :, None]


def hmean(C, Z):
    A = A2(C)
    Y = np.einsum("rab,rnjbc->rnjac", A, Z)                       # (R, N, 3, 2, d): q, k, v rows
    q1, k, v = Y[:, :, 0, 1], Y[:, :, 1], Y[:, :, 2]
    u = TAU * np.einsum("rnc,rnc->rn", q1, k[:, :, 0] - k[:, :, 1])
    p = special.expit(u)
    o0 = v[:, :, 0]
    o1 = p[..., None] * v[:, :, 0] + (1 - p[..., None]) * v[:, :, 1]
    h = np.empty(C.shape[:1] + (2, 2))
    h[:, 0, 0] = (o0 * o0).sum(-1).mean(1)
    h[:, 0, 1] = h[:, 1, 0] = (o0 * o1).sum(-1).mean(1)
    h[:, 1, 1] = (o1 * o1).sum(-1).mean(1)
    return C + AL2 * h / D


def plugin(N, R, states=False):
    X = np.broadcast_to(C0, (R, 2, 2)).copy()
    out = [X]
    for _ in range(J):
        X = hmean(X, rng.standard_normal((R, N, 3, 2, D)))
        out.append(X)
    return out if states else Gt(X)


def level(N, R, split=True):
    """(Delta, states F, A, B per stage) of the antithetic difference with fine count 2N, coarse N."""
    XF = XA = XB = np.broadcast_to(C0, (R, 2, 2)).copy()
    hist = []
    for _ in range(J):
        Z = rng.standard_normal((R, 2 * N, 3, 2, D))
        XF2 = hmean(XF, Z)
        if split:
            XA, XB = hmean(XA, Z[:, :N]), hmean(XB, Z[:, N:])
        else:                                                      # control: independent coarse samples
            XA, XB = hmean(XA, rng.standard_normal((R, N, 3, 2, D))), hmean(XB, rng.standard_normal((R, N, 3, 2, D)))
        XF = XF2
        hist.append((XF, XA, XB))
    return Gt(XF) - (Gt(XA) + Gt(XB)) / 2, hist


def chunked(fn, R, chunk):
    return np.concatenate([fn(min(chunk, R - i)) for i in range(0, R, chunk)])


# ---- explicit constants of (3.3), (3.4), (3.8) for this toy
G0, G1, G2 = (G_consts(2, M, T, D, c0, EPS, TAU)[j] for j in range(3))
G04 = G_consts(4, M, T, D, c0, EPS, TAU)[0]
Lc, Hc, mc, vc = 1 + AL2 * G1, AL2 * G2, 2 * AL2 * G04, 2 * AL2 * G1
a, b = [0.0], [0.0]
for j in range(J):
    a.append(Lc * a[-1] + 3 ** 0.25 * mc)
    b.append(Lc * b[-1] + Hc / 2 * a[-2] ** 2 + (1 + 1 / math.sqrt(2)) * vc * a[-2])


def negG(x, j):
    L = x[:4].reshape(2, 2)
    C = c0 * np.eye(2) + L @ L.T
    U = x[4:].reshape(2, 2)
    U = U + U.T
    U /= np.linalg.norm(U)
    h = 1e-4
    g = lambda t: Gt((C + t * U)[None])[0]
    return -abs((g(h) - g(-h)) / (2 * h)) if j == 0 else -abs((g(h) - 2 * g(0) + g(-h)) / h ** 2)


LG, HG = (max(-optimize.minimize(negG, rng.standard_normal(8), args=(j,), method="Nelder-Mead").fun for _ in range(30))
          for j in (0, 1))
Dstar = LG * b[J] + HG / 2 * a[J] ** 2
print(f"constants: c0 {c0:.2f}; L {Lc:.3g} H {Hc:.3g} m {mc:.3g} v {vc:.3g}; a_j {[f'{t:.3g}' for t in a]}; "
      f"b_j {[f'{t:.3g}' for t in b]}; L_G {LG:.3f} H_G {HG:.3f} (numerical sup); D* {Dstar:.3g}")

# ---- (3.5): sqrt(N) ||X^N_j - x_j||_L4 <= a_j
for N in (4, 64):
    st = plugin(N, 40_000, states=True)
    r = max(math.sqrt(N) * np.mean(np.linalg.norm(st[j] - x[j], axis=(1, 2)) ** 4) ** 0.25 / a[j] for j in range(1, J + 1))
    check(f"(3.5) sqrt(N) ||X_j^N - x_j||_L4 <= a_j, N = {N}, j = 1..3", r <= 1, f"max ratio {r:.2e}")

# ---- level second moments: (3.6), (3.7), 4^-k decay; control without the split
N0 = 2
KS = range(0, 8)
lv, lv_ind, mean_d = [], [], []
for k in KS:
    N = N0 * 2 ** k                                                 # coarse count N, fine 2N: this is level k+1
    Rk = 40_000 if N < 64 else 8000
    dl, hist = level(N, Rk)
    fm = max(N * np.sqrt(np.mean(np.linalg.norm(F - (A_ + B_) / 2, axis=(1, 2)) ** 2)) / b[j + 1]
             for j, (F, A_, B_) in enumerate(hist) if b[j + 1] > 0)  # stage 1: b_1 = 0, X_F = m up to rounding
    lv.append(np.mean(dl ** 2))
    mean_d.append((dl.mean(), dl.std() / math.sqrt(Rk)))
    lv_ind.append(np.mean(level(N, min(Rk, 8000), split=False)[0] ** 2))
    print(f"   coarse N = {N:4d}: E Delta^2 = {lv[-1]:.3e}, N^2 E Delta^2 = {N * N * lv[-1]:.3e}, "
          f"independent-coarse control N E Delta^2 = {N * lv_ind[-1]:.3e}; N ||X_F - m||_L2 / b_j max {fm:.2e}", flush=True)
    if k in (0, 4):
        check(f"(3.6) N ||X_F - (X_A + X_B)/2||_L2 <= b_j (coarse N = {N}, all stages)", fm <= 1, f"max ratio {fm:.2e}")
        check(f"(3.7) N^2 E Delta^2 <= D*^2 (coarse N = {N})", N * N * lv[-1] <= Dstar ** 2, f"{N * N * lv[-1]:.2e} vs {Dstar ** 2:.2e}")
Ns = np.array([N0 * 2 ** k for k in KS], float)
sl = np.polyfit(np.log(Ns[2:]), np.log(lv[2:]), 1)[0]
sli = np.polyfit(np.log(Ns[2:]), np.log(lv_ind[2:]), 1)[0]
check("level second moments decay like N^-2 (4^-k), slope over coarse N = 8..256", abs(sl + 2) < 0.15, f"slope {sl:.3f}")
check("control: independent coarse paths decay only like N^-1", abs(sli + 1) < 0.15, f"slope {sli:.3f}")
print(f"   [{time.time() - T0:.0f}s]", flush=True)

# ---- (3.9) single-term randomised estimator: unbiased; (3.10) second moment; (3.11) cost
q = 2 ** -1.5
NR = 600_000
Kst = rng.geometric(1 - q, NR) - 1                                   # P(K = k) = (1 - q) q^k
Zs, cost = np.empty(NR), 0.0
for k in np.unique(Kst):
    idx = np.where(Kst == k)[0]
    pk = (1 - q) * q ** k
    if k == 0:
        val = chunked(lambda r: plugin(N0, r), len(idx), 50_000)
        cost += len(idx) * N0
    else:
        Nc = N0 * 2 ** (k - 1)
        val = chunked(lambda r: level(Nc, r)[0], len(idx), max(1, 2_000_000 // (Nc * 2)))
        cost += len(idx) * 2 * N0 * 2 ** k
    Zs[idx] = val / pk
EZ, se = Zs.mean(), Zs.std() / math.sqrt(NR)
zz = (EZ - REF) / se
check("(3.9) E Z_ML = G(x_J) (600k replicas, exact reference)", abs(zz) < 4, f"E Z {EZ:.6f} ± {se:.6f} vs {REF:.6f}, z {zz:.2f}")
pl = chunked(lambda r: plugin(N0, r), 600_000, 50_000)
zp = (pl.mean() - REF) / (pl.std() / math.sqrt(len(pl)))
check("control: the N0 = 2 plug-in alone is biased", abs(zp) > 10, f"bias {pl.mean() - REF:.5f}, z {zp:.1f}")
ED0 = np.mean(pl ** 2)
bd = ED0 / (1 - q) + 4 * Dstar ** 2 / (N0 ** 2 * (1 - q) * (4 * q - 1))
check("(3.10) E Z^2 <= E Delta_0^2/(1-q) + 4 D*^2 / (N0^2 (1-q)(4q-1))", np.mean(Zs ** 2) <= bd,
      f"E Z^2 {np.mean(Zs ** 2):.4f} vs bound {bd:.3g}; measured-D version {ED0 / (1 - q) + sum(lv[i] / ((1 - q) * q ** (i + 1)) for i in range(len(lv))):.4f}")
check("(3.10) coefficients 1/(1-q) = 1.546918, 4/((1-q)(4q-1)) = 14.938363", abs(1 / (1 - q) - 1.546918) < 1e-6 and
      abs(4 / ((1 - q) * (4 * q - 1)) - 14.938363) < 1e-6, f"{1 / (1 - q):.6f}, {4 / ((1 - q) * (4 * q - 1)):.6f}")
ew = (1 - q) * (1 + sum(q ** k * 2 * 2 ** k for k in range(1, 400)))
check("(3.11) expected work / N0 = (1-q)(1 + sum_k q^k 2^(k+1)) = 2 + 5 sqrt2/4 = 3.76777", abs(ew - (2 + 5 * math.sqrt(2) / 4)) < 1e-9,
      f"{ew:.6f}; sample mean {cost / NR / N0:.4f} (the work has infinite variance at q = 2^-3/2: sum q^k 4^k diverges)")
# variants that always run level 0 (the answer's §4.5 remark): Z = G(X^N0) + correction, the correction drawn with
# p_k = (1-q) q^(k-1) (always one) or p_k = (1-q) q^k (none with probability q). Compared per unit work (Var x work)
# with R3 Richardson from independent runs at V/2, V, 2V (variance 70/9 S/V, work 3.5 V: Var x work = 70/9 x 3.5 S).
S = pl.var() * N0                                                    # Var(G(X^N)) ~ S / N
lvl = sum(lv[i] for i in range(len(lv)))
for lab, pk in (("always a correction", lambda k: (1 - q) * q ** (k - 1)), ("correction w.p. q", lambda k: (1 - q) * q ** k)):
    var_v = pl.var() + sum(lv[i] / pk(i + 1) for i in range(len(lv)))
    work_v = N0 * (1 + sum(pk(k) * 2 * 2 ** k for k in range(1, 400)))
    print(f"   level-0-always, {lab}: Var {var_v:.4g}, work/N0 {work_v / N0:.3f}, Var x work {var_v * work_v:.4g}")
    if lab == "correction w.p. q":
        best = var_v * work_v
r3 = 70 / 9 * S * 3.5
print(f"   single-term (3.9): Var {Zs.var():.4g}, Var x work {Zs.var() * ew * N0:.4g}; R3 Richardson (independent runs): "
      f"Var x work {r3:.4g} (biased O(V^-3)); plug-in: Var x work {S:.4g} but bias {pl.mean() - REF:+.4f} at N0 = {N0}")
check("unbiased MLMC (level 0 always, correction w.p. q) beats R3 Richardson per unit work on this toy", best < r3,
      f"{best:.4g} vs {r3:.4g}")
print(f"   [{time.time() - T0:.0f}s]", flush=True)

# ---- §5: nested pure 1/V expansion of the plug-in, Richardson, and #291's `_particle` bound
VS = [2, 4, 8, 16, 32, 64]
Y = {}
for V in VS:
    R = int(min(16_000_000, 4e8 / V ** 0.5 / 12))
    vals = chunked(lambda r: plugin(V, r), R, max(2000, 4_000_000 // V))
    Y[V] = (vals.mean() - REF, vals.std() / math.sqrt(R))
    print(f"   V = {V:3d}: bias {Y[V][0]:+.3e} ± {Y[V][1]:.1e}, V*bias {V * Y[V][0]:+.5f} ± {V * Y[V][1]:.5f}", flush=True)
y = np.array([Y[V][0] for V in VS])
s = np.array([Y[V][1] for V in VS])
Vv = np.array(VS, float)


def wls(cols):
    X = np.stack(cols, 1) / s[:, None]
    cov = np.linalg.inv(X.T @ X)
    beta = cov @ X.T @ (y / s)
    return beta, np.sqrt(np.diag(cov)), (((X @ beta) - y / s) ** 2).sum()


be, bse, chi = wls([1 / Vv, 1 / Vv ** 2, 1 / Vv ** 3])
be2, bse2, chi2 = wls([1 / Vv, Vv ** -1.5, 1 / Vv ** 2, 1 / Vv ** 3])
print(f"   fit c1/V + c2/V^2 + c3/V^3: c = {np.round(be, 5).tolist()} ± {np.round(bse, 5).tolist()}, chi2 {chi:.1f} (3 dof)")
check("(5.6) pure 1/V: a V^-3/2 term fitted alongside is zero", abs(be2[1]) < 4 * bse2[1],
      f"c_3/2 = {be2[1]:.5f} ± {bse2[1]:.5f}")
for V in (4, 8, 16, 32):
    r3 = Y[V // 2][0] / 3 - 2 * Y[V][0] + 8 / 3 * Y[2 * V][0]
    r3s = math.sqrt((Y[V // 2][1] / 3) ** 2 + (2 * Y[V][1]) ** 2 + (8 / 3 * Y[2 * V][1]) ** 2)
    d0, d1 = Y[V // 2][0] - Y[V][0], Y[V][0] - Y[2 * V][0]
    bias291, curve = d1 - (d0 - 2 * d1) / 3, abs(d0 - 2 * d1) / 6
    print(f"   V = {V}: R3 bias {r3:+.2e} ± {r3s:.1e} (Y_2V bias {Y[2 * V][0]:+.2e}); #291: true 2V error {Y[2 * V][0]:+.2e}, "
          f"bias estimate {bias291:+.2e}, |true - estimate| {abs(Y[2 * V][0] - bias291):.1e} vs its remainder bound |c2| term {curve:.1e}")
check("(5.11) the R3 combination removes the 1/V and 1/V^2 terms (V = 4: |R3 bias| << |Y_2V bias|)",
      abs(Y[2][0] / 3 - 2 * Y[4][0] + 8 / 3 * Y[8][0]) < 0.1 * abs(Y[8][0]), "see table")
summary()
print(f"[{time.time() - T0:.0f}s]")
