"""Referee check of G item 4 (Lion, zero-init V, skip net). Independent implementation:
(1) finite-n training with V never stored: every Lion argument is a sum of rank-one terms (1/n) d_t x_{t+1}^T, so V_k x
    is computed row-chunk-wise from the definitions; checked against a dense brute-force run at n = 400;
(2) the exact limit law of Theta(H): mean in closed form, variance by the arcsin identity
    Var = ((1-lam^2)/2)^2 (2/pi) B^T arcsin(Corr) B on a fine angle grid (no Monte Carlo over H), plus Monte Carlo of
    Theta(H) with H drawn from its covariance (eigendecomposition), for the sd and to see the law.
Usage: python3 lion_check.py [brute|train|limit]"""
import sys, numpy as np
gam, lam, eta_V, eta_v, y, b1, b2 = 0.5, 0.2, 1.0, 0.5, 1.0, 0.9, 0.99
psi = lambda z: np.where(z > 0, z, lam * z)
dpsi = lambda z: np.where(z > 0, 1.0, lam)

def data(n, rng):
    z = rng.standard_normal((3, n))
    return [z[0], gam * z[0] + np.sqrt(1 - gam**2) * z[1], z[2]], rng.standard_normal(n)

def brute(n, seed):
    rng = np.random.default_rng(seed); xs, v = data(n, rng)
    V = np.zeros((n, n)); mV = np.zeros((n, n)); mv = np.zeros(n); out = {}
    for t, x in enumerate(xs):
        g = V @ x; f = v @ (x + psi(g)) / n; chi = f - y
        gV = np.outer(chi * v * dpsi(g) / n, x); gv = chi * (x + psi(g)) / n
        if t == 2:
            out['g2'] = g.copy(); out['theta'] = np.mean((v * dpsi(g))**2)
        V -= eta_V / n * np.sign(b1 * mV + (1 - b1) * gV); v = v - eta_v * np.sign(b1 * mv + (1 - b1) * gv)
        mV = b2 * mV + (1 - b2) * gV; mv = b2 * mv + (1 - b2) * gv
    g = V @ xs[0]; out['f3'] = v @ (xs[0] + psi(g)) / n
    return out

def lowrank(n, seed, chunk=512):
    """Same run; V's increments are sign((1/n) sum_t c_t[alpha] x_t[beta]) with row coefficients c_t."""
    rng = np.random.default_rng(seed); xs, v = data(n, rng); X = np.stack(xs)      # 3 x n
    incs = []          # list of (coefficient matrix C: k x n rows, cols index set) : increment = -eta_V/n sign(C^T X[cols])
    mVc = np.zeros((3, n)); mv = np.zeros(n); out = {}
    def Vx(x):
        res = np.zeros(n)
        for C, k in incs:
            for s in range(0, n, chunk):
                res[s:s + chunk] += -eta_V / n * (np.sign(C[:, s:s + chunk].T @ X[:k]) @ x)
        return res
    for t in range(3):
        x = X[t]; g = Vx(x); f = v @ (x + psi(g)) / n; chi = f - y
        d = chi * v * dpsi(g) / n          # grad V = d x_t^T
        gv = chi * (x + psi(g)) / n
        if t == 2:
            out['g2'] = g; out['theta'] = np.mean((v * dpsi(g))**2)
        arg = b1 * mVc.copy(); arg[t] += (1 - b1) * d    # Lion argument = sum_s arg[s] x_s^T
        incs.append((arg[:t + 1].copy(), t + 1))
        v = v - eta_v * np.sign(b1 * mv + (1 - b1) * gv)
        mVc = b2 * mVc; mVc[t] += (1 - b2) * d; mv = b2 * mv + (1 - b2) * gv
    out['f3'] = v @ (X[0] + psi(Vx(X[0]))) / n
    return out

mode = sys.argv[1] if len(sys.argv) > 1 else 'train'
if mode == 'brute':
    for s in range(3):
        A, B = brute(400, s), lowrank(400, s)
        print(f"seed {s}: max|g2 diff| = {np.abs(A['g2']-B['g2']).max():.2e}, theta {A['theta']:.6f} {B['theta']:.6f}, "
              f"f3 {A['f3']:.6f} {B['f3']:.6f}")
    # the author's exact formula (a): sqrt(n) g2_a = -eta_V s_a H_n(rho_{n,a})
    n = 400; rng = np.random.default_rng(0); xs, v0 = data(n, rng); x1, x2, x3 = xs
    out = lowrank(n, 0)
    chi0 = v0 @ x1 / n - y; v1 = v0 - eta_v * np.sign(chi0 * x1 / n)
    g1 = -eta_V / n * np.sign(chi0 * v0) * (np.sign(x1) @ x2)
    chi1 = v1 @ (x2 + psi(g1)) / n - y
    rho = (1 - b1) * chi1 * v1 * dpsi(g1) / (b1 * (1 - b2) * chi0 * lam * v0)
    Hn = np.array([((np.sign(x1) + np.sign(x1 + r * x2)) @ x3) / np.sqrt(n) for r in rho])
    s = np.sign(chi0 * v0)
    print("formula (a) max err:", np.abs(np.sqrt(n) * out['g2'] + eta_V * s * Hn).max())
elif mode == 'train':
    for n in [1000, 2000, 4000, 8000, 16000]:
        seeds = 40 if n <= 4000 else (24 if n == 8000 else 12)
        R = [lowrank(n, 1000 + s) for s in range(seeds)]
        th = np.array([r['theta'] for r in R]); f3 = np.array([r['f3'] for r in R])
        print(f"n={n:6d} seeds={seeds}: theta mean {th.mean():.4f} sd {th.std(ddof=1):.4f} | f3 mean {f3.mean():.4f} "
              f"sd {f3.std(ddof=1):.4f} | sqrt(n) rms g2 {np.mean([np.sqrt(n*np.mean(r['g2']**2)) for r in R]):.3f}",
              flush=True)
else:
    rng = np.random.default_rng(42); N = 4_000_000
    x1 = rng.standard_normal(N); x2 = gam * x1 + np.sqrt(1 - gam**2) * rng.standard_normal(N); v0 = rng.standard_normal(N)
    chi0 = -y; v1 = v0 + eta_v * np.sign(x1)
    c12 = gam * np.sqrt(2 / np.pi); g1 = eta_V * np.sign(v0) * c12
    f1 = gam * np.sqrt(2 / np.pi) * (eta_v + eta_V * (1 + lam) / np.sqrt(2 * np.pi)); chi1 = f1 - y
    print(f"f1 = {f1:.5f} (MC {np.mean(v1*(x2+psi(g1))):.5f}), chi1 = {chi1:.5f}")
    rho = (1 - b1) * chi1 * v1 * dpsi(g1) / (b1 * (1 - b2) * chi0 * lam * v0)
    v2 = v1 - eta_v * np.sign(b1 * (1 - b2) * chi0 * x1 + (1 - b1) * chi1 * (x2 + psi(g1)))
    s = np.sign(chi0 * v0); w = v2**2
    M = 3000; thg = np.linspace(-np.pi / 2, np.pi / 2, M + 1); mid = (thg[:-1] + thg[1:]) / 2
    k = np.clip(np.searchsorted(thg, np.arctan(rho)) - 1, 0, M - 1)
    Bk = np.bincount(k, weights=w * s, minlength=M) / N          # E[v2^2 s; bin k]
    Ev2 = w.mean(); mean = Ev2 * (1 + lam**2) / 2
    r = np.tan(mid)
    def corr_x1(r):
        return (1 + r * gam) / np.sqrt(1 + 2 * r * gam + r**2)
    u = np.stack([np.cos(mid), np.sin(mid)])                       # direction of (1, rho) normalised
    S = np.array([[1, gam], [gam, 1]]); Su = S @ u; nrm = np.sqrt((u * Su).sum(0))
    cyy = (u.T @ Su) / np.outer(nrm, nrm); c1 = (Su[0]) / nrm    # corr(Y_r, Y_r'), corr(X1, Y_r)
    asn = lambda z: (2 / np.pi) * np.arcsin(np.clip(z, -1, 1))
    C = 1 + asn(c1)[:, None] + asn(c1)[None, :] + asn(cyy)          # covariance of H on the grid
    sig = np.sqrt(np.diag(C))
    print(f"min Var H on grid = {np.min(np.diag(C)):.4f} (claim >= 4/3 = 1.3333, inf at rho -> -inf)")
    Corr = C / np.outer(sig, sig)
    var = ((1 - lam**2) / 2)**2 * (2 / np.pi) * Bk @ np.arcsin(np.clip(Corr, -1, 1)) @ Bk
    lin = ((1 - lam**2) / 2)**2 * (2 / np.pi) * Bk @ Corr @ Bk
    print(f"limit Theta(H): mean {mean:.4f}, exact sd {np.sqrt(var):.4f} (first arcsin term alone: sd {np.sqrt(lin):.4f})")
    ev, V = np.linalg.eigh(C); ev = np.clip(ev, 0, None)
    L = V * np.sqrt(ev); draws = []
    rng2 = np.random.default_rng(1)
    for _ in range(4000):
        h = L @ rng2.standard_normal(M)
        draws.append(Ev2 * lam**2 + (1 - lam**2) * (0.5 * Ev2 - 0.5 * Bk @ np.sign(h)))
    draws = np.array(draws); np.save("theta_limit_draws.npy", draws)
    print(f"MC over H (4000 draws): mean {draws.mean():.4f} sd {draws.std(ddof=1):.4f}, quantiles 5/25/50/75/95% "
          f"{np.round(np.percentile(draws,[5,25,50,75,95]),4)}; eigenvalues of C: top {np.round(ev[::-1][:6],3)}, "
          f"#>1e-3: {(ev>1e-3).sum()}")
