"""Answer 3.2 / 3.5 / 3.6 / 3.3-3.4 numbers: three-bag identity, Toeplitz FFT, semiseparable rank, token classes, tables."""
import math
import time
import numpy as np
from scipy import integrate, special
from scipy.linalg import matmul_toeplitz
import mpmath as mp
import headlaw as hl
import k4_lib as L
from common import check, summary

rng = np.random.default_rng(1)

# ---------------- 3.3 numbers
check("10T^3+5T^2 at 256", 10 * 256**3 + 5 * 256**2 == 168_099_840, f"{10*256**3+5*256**2:,}")
check("T^4 at 256", 256**4 == 4_294_967_296, f"{256**4:,}; ratio {256**4/168_099_840:.3f}")
for r in (4, 5, 6):
    m = math.comb(r, 2) - 1
    check(f"3.4 m=C(r,2)-1 r={r}", m == {4: 5, 5: 9, 6: 14}[r], f"m={m}; cost 2mT^(r-1)+mT^(r-2) at r=4: {2*m*256**(r-1)+m*256**(r-2):,}")
fb = lambda v: math.exp(3 * v) * (math.exp(v) - 1) ** 5
for v, claim in ((1 / 8, 6.09e-5), (1 / 4, 3.91e-3), (1 / 2, 5.15e-1)):
    check(f"fallback table v={v}", abs(fb(v) / claim - 1) < 5e-3, f"{fb(v):.4e} vs claimed {claim:.3e}")
f = lambda x: fb(x / 64) * math.exp(-x / 2) * x ** 3 / (2 ** 4 * math.gamma(4))
Ev = integrate.quad(f, 0, 400, epsabs=0, epsrel=1e-13, limit=500)[0]
mpv = mp.quad(lambda x: mp.e ** (3 * x / 64) * (mp.e ** (x / 64) - 1) ** 5 * mp.e ** (-x / 2) * x ** 3 / (16 * 6), [0, 50, 200, mp.inf])
check("E[e^{3v}(e^v-1)^5], v=chi2_8/64", abs(Ev / 1.12307e-3 - 1) < 1e-4 and abs(Ev - float(mpv)) < 1e-12, f"quad {Ev:.6e}, mpmath {float(mpv):.6e}, claimed 1.12307e-3")
# 3.6 table
for k in range(5):
    r = k + 2
    d = 256 ** r
    tz = 256 ** (k + 1) * 8 if k >= 1 else None
    print(f"INFO 3.6 k={k} vertices={r}: direct {d:.3e}" + (f", Toeplitz T^(k+1)log2T {tz:.3e}" if tz else ""))
tab = {0: 6.55e4, 1: 1.68e7, 2: 4.29e9, 3: 1.10e12, 4: 2.81e14}
tz = {1: 5.24e5, 2: 1.34e8, 3: 3.44e10, 4: 8.80e12}
check("3.6 table direct column", all(abs(256 ** (k + 2) / tab[k] - 1) < 5e-3 for k in tab), "all match to 3 digits")
check("3.6 table Toeplitz column", all(abs(256 ** (k + 1) * 8 / tz[k] - 1) < 5e-3 for k in tz), "all match to 3 digits")
check("32640 off-diagonal pairs", 256 * 255 // 2 == 32640, "")

# ---------------- 3.2 three-bag identity r=6, T=4
T = 4
G = rng.standard_normal((T, T))
S = G @ G.T
S *= 0.5 / np.abs(S).max()
K = np.exp(S)
a = [rng.random(T) + 0.2 for _ in range(6)]
u = [x / x.sum() * np.exp(np.diag(S) / 2) for x in a]
Rm = rng.standard_normal((T, T))
Kv = lambda v, w: Rm * K if (v, w) == (0, 1) else K
import itertools
ops, subs, ltr = [], [], "abcdef"
for v in range(6):
    ops.append(u[v]), subs.append(ltr[v])
for v, w in itertools.combinations(range(6), 2):
    ops.append(Kv(v, w)), subs.append(ltr[v] + ltr[w])
Mbrute = np.einsum(",".join(subs) + "->", *ops, optimize=False)


def bag_trace(drop=None):
    """bags (0,1),(2,3),(4,5); lifted index = pair. Each of the 15 edges assigned to exactly one of A12, A23, A31."""
    bag = [(0, 1), (2, 3), (4, 5)]

    def mat(b1, b2, internal):
        # M[(x1,x2),(y1,y2)] = [internal edge of b1] * u weights of b1 * cross edges b1-b2
        (p, q), (r_, s) = bag[b1], bag[b2]
        out = np.einsum("a,b,ab->ab", u[p], u[q], Kv(p, q)).reshape(T * T, 1) * np.ones((1, T * T))
        for (x, y) in ((p, r_), (p, s), (q, r_), (q, s)):
            if (x, y) == drop:
                continue
            cx = [p, q].index(x)
            cy = [r_, s].index(y)
            E = Kv(x, y)
            full = np.ones((T, T, T, T))
            idx = ["a", "b", "c", "d"]
            sub = idx[cx] + idx[2 + cy]
            full = np.einsum(sub + ",abcd->abcd", E, full)
            out = out * full.reshape(T * T, T * T)
        return out
    return np.trace(mat(0, 1, 0) @ mat(1, 2, 1) @ mat(2, 0, 2))


Mt = bag_trace()
check("3.2 three-bag tr(A12 A23 A31), r=6, T=4", abs(Mt - Mbrute) < 1e-12 * abs(Mbrute), f"trace {Mt:.10e} brute {Mbrute:.10e}")
Mc = bag_trace(drop=(0, 3))
check("CONTROL drop one cross edge", abs(Mc - Mbrute) > 1e-6 * abs(Mbrute), f"rel {abs(Mc-Mbrute)/abs(Mbrute):.2e}")
print(f"INFO r=6, T=256 lifted matrices: {(256**2)**2*8/2**30:.0f} GiB each (float64)")

# ---------------- 3.5 Toeplitz
n = 64
c0 = 0.15
i = np.arange(n)
K0 = 0.5 * np.eye(n) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)
aw = np.full(n, 1 / n)
Hc = np.eye(n) - np.outer(np.ones(n), aw)
A = Hc @ K0 @ Hc.T
m = K0 @ aw
cc = aw @ K0 @ aw
fac = np.exp(c0 * K0) * np.exp(-c0 * m)[:, None] * np.exp(-c0 * m)[None, :] * math.exp(c0 * cc)
check("3.5 exp(c*centred Toeplitz) = Toeplitz x unary x const", np.abs(np.exp(c0 * A) - fac).max() < 1e-14, f"max dev {np.abs(np.exp(c0*A)-fac).max():.2e}; exp(cK0) Toeplitz dev {max(np.abs(np.diag(np.exp(c0*K0),k)-np.exp(c0*K0)[0,abs(k)]).max() for k in range(n)):.1e}")
Tk = np.exp(c0 * K0)
Tcol = Tk[:, 0]


def r3_toeplitz(Rm, Aeff, mm, ccst, c0_, u_):
    """M = sum u_a u_b u_c R_ab K_ab K_ac K_bc with K = exp(c0 * centred Toeplitz). Last edge (b,c) by FFT; R_ab arbitrary."""
    Kc = np.exp(c0_ * Aeff)          # K_ab, K_ac as matrices (any structure)
    d = np.exp(-c0_ * mm)
    X = u_[None, :] * Rm * Kc * d[None, :]      # [a, b]
    Y = u_[None, :] * Kc * d[None, :]           # [a, c]
    W = matmul_toeplitz(Tcol, Y.T)              # [b, a] = sum_c Tk(b,c) Y[a,c]
    return u_ @ np.sum(X * W.T, 1) * math.exp(c0_ * ccst)


def r3_brute(Rm, Aeff, c0_, u_):
    Kc = np.exp(c0_ * Aeff)
    return np.einsum("a,b,c,ab,ab,ac,bc->", u_, u_, u_, Rm, Kc, Kc, Kc)


for n_ in (24, 64):
    i = np.arange(n_)
    K0_ = 0.5 * np.eye(n_) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)
    aw_ = np.full(n_, 1 / n_)
    H_ = np.eye(n_) - np.outer(np.ones(n_), aw_)
    A_ = H_ @ K0_ @ H_.T
    u_ = np.exp(c0 * np.diag(A_) / 2) / n_
    R_ = rng.standard_normal((n_, n_))
    Tcol = np.exp(c0 * K0_)[:, 0]
    mm, ccn = K0_ @ aw_, aw_ @ K0_ @ aw_
    Mf = r3_toeplitz(R_, A_, mm, ccn, c0, u_)
    Mb = r3_brute(R_, A_, c0, u_)
    check(f"3.5 Toeplitz FFT r=3 vs brute n={n_}", abs(Mf - Mb) < 1e-12 * abs(Mb), f"{Mf:.10e} vs {Mb:.10e}")
# control: put the arbitrary R on the Toeplitz (last) edge -> FFT route invalid
Rw = R_
Wbad = matmul_toeplitz(Tcol, (u_[None, :] * np.exp(c0 * A_) * np.exp(-c0 * mm)[None, :]).T)
Mbad = u_ @ np.sum((u_[None, :] * np.exp(c0 * A_) * np.exp(-c0 * mm)[None, :]) * Wbad.T, 1) * math.exp(c0 * ccn)
print(f"INFO control: Toeplitz route without R (R=1 on that edge) differs from the R-weighted brute by {abs(Mbad-Mb)/abs(Mb):.2e} rel (R cannot be put on the FFT edge)")
print("timings r=3 (best of 3): FFT route T^2 log T vs BLAS route T^3")
for n_ in (256, 512, 1024, 2048):
    i = np.arange(n_)
    K0_ = 0.5 * np.eye(n_) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)
    aw_ = np.full(n_, 1 / n_)
    Hh = np.eye(n_) - np.outer(np.ones(n_), aw_)
    A_ = Hh @ K0_ @ Hh.T
    u_ = np.exp(c0 * np.diag(A_) / 2) / n_
    R_ = rng.standard_normal((n_, n_))
    Tcol = np.exp(c0 * K0_)[:, 0]
    mm, ccn = K0_ @ aw_, aw_ @ K0_ @ aw_
    Kc = np.exp(c0 * A_)

    def blas():
        P = (Kc * u_) @ Kc.T
        return np.sum(np.outer(u_, u_) * R_ * Kc * P)
    tf = min(((lambda t0: (r3_toeplitz(R_, A_, mm, ccn, c0, u_), time.perf_counter() - t0)[1])(time.perf_counter())) for _ in range(3))
    tb = min(((lambda t0: (blas(), time.perf_counter() - t0)[1])(time.perf_counter())) for _ in range(3))
    print(f"   n={n_}: FFT {tf*1e3:.1f} ms, GEMM {tb*1e3:.1f} ms; agree rel {abs(r3_toeplitz(R_, A_, mm, ccn, c0, u_)/blas()-1):.1e}")

# ---------------- semiseparable counterexample
print("semiseparable exp(ij/T^2), i,j=1..T: exact rank T (Vandermonde, distinct nodes e^{i/T^2}); numerical eps-ranks")
mp.mp.dps = 80
for T in (8, 16, 32, 64):
    j = np.arange(1, T + 1)
    Kss = np.exp(np.outer(j, j) / T ** 2)
    sv = np.linalg.svd(Kss, compute_uv=False)
    r8 = int((sv > 1e-8 * sv[0]).sum())
    r12 = int((sv > 1e-12 * sv[0]).sum())
    msg = f"   T={T}: sigma_min/sigma_1 {sv[-1]/sv[0]:.2e}, eps-rank(1e-8)={r8}, eps-rank(1e-12)={r12}, first sv {np.array2string(sv[:5]/sv[0], precision=2)}"
    if T <= 16:
        Mm = mp.matrix(T, T)
        for a_ in range(T):
            for b_ in range(T):
                Mm[a_, b_] = mp.e ** (mp.mpf((a_ + 1) * (b_ + 1)) / T ** 2)
        svm = mp.svd_r(Mm, compute_uv=False)
        msg += f"; mpmath(80 digits) sigma_min/sigma_1 {float(svm[T-1]/svm[0]):.3e} > 0 (full rank)"
        check(f"semiseparable full rank (exact, mpmath) T={T}", svm[T - 1] > 0, f"sigma_min = {mp.nstr(svm[T-1],5)}")
    print(msg)
for q2 in (2, 8, 40):
    R256 = hl.R_of(hl.cov_C(256), hl.EPS)
    Hh = np.eye(256) - 1.0 / 256
    A256 = Hh @ R256 @ Hh.T
    Kt = np.exp(q2 / 64 * A256)
    svk = np.linalg.svd(Kt, compute_uv=False)
    svh = np.linalg.svd(Kt - 1, compute_uv=False)
    print(f"toy centred kernel e^Gamma, T=256, |q|^2={q2}: eps-rank of K (rel sigma_1): "
          f"1e-8 -> {(svk>1e-8*svk[0]).sum()}, 1e-12 -> {(svk>1e-12*svk[0]).sum()}; of H=K-1 (rel sigma_1(K)): 1e-8 -> {(svh>1e-8*svk[0]).sum()}, 1e-12 -> {(svh>1e-12*svk[0]).sum()}; sigma(K)[:4]={np.array2string(svk[:4],precision=3)}")

# ---------------- token classes
T, Gc = 12, 3
g = np.arange(T) // 4
Cc = rng.standard_normal((Gc, Gc))
Cc = Cc @ Cc.T
Cc *= 0.4 / np.abs(Cc).max()
S = Cc[g][:, g]
R_ = rng.standard_normal((T, T))
c = L.Clique(S, [T], [0] * 4, R_)
Mx = L.exact_M(c)
a_ = np.full(T, 1 / T)
Rc = np.array([[a_[g == p] @ R_[np.ix_(g == p, g == q)] @ a_[g == q] for q in range(Gc)] for p in range(Gc)])
Ag = np.array([a_[g == p].sum() for p in range(Gc)])
Kc_ = np.exp(Cc)
Mcl = 0.0
for gs in itertools.product(range(Gc), repeat=4):
    ex = sum(Cc[x, x] / 2 for x in gs) + sum(Cc[gs[p], gs[q]] for p in range(4) for q in range(p + 1, 4))
    Mcl += Rc[gs[0], gs[1]] * Ag[gs[2]] * Ag[gs[3]] * math.exp(ex)
check("3.5 token classes: G^4 sum equals T^4 sum", abs(Mcl - Mx) < 1e-12 * abs(Mx), f"{Mcl:.10e} vs {Mx:.10e} (G={Gc}, T={T})")
Rbad = np.array([[R_[p * 4, q * 4] for q in range(Gc)] for p in range(Gc)]) / 16
Mbd = sum(Rbad[gs[0], gs[1]] * Ag[gs[2]] * Ag[gs[3]] * math.exp(sum(Cc[x, x] / 2 for x in gs) + sum(Cc[gs[p], gs[q]] for p in range(4) for q in range(p + 1, 4))) for gs in itertools.product(range(Gc), repeat=4))
check("CONTROL token classes without aggregating numerator", abs(Mbd - Mx) > 1e-3 * abs(Mx), f"rel {abs(Mbd-Mx)/abs(Mx):.2e}")
summary()
