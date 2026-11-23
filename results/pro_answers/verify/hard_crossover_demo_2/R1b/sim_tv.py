"""Copy of REF_R1/sim.py (the referee's simulator) with one change: tau may be a per-token vector.
L(W) = (1/2m) sum_v p_v |W x_v - a_v|^2, W (m x n) from 0, lr = eta0 s_t / n, batch = P tokens drawn from p,
G = sum_v (c_v r_v - sqrt(c_v) tau zeta_v) x_v^T. Population loss via S = X^T D X, B = A D X (exact).
Usage: python sim.py <case> ; prints per-seed optima, paired drifts per doubling and secant."""
import sys
import time
import numpy as np


def sched(T, warm=0.02, floor=0.1):
    t = np.arange(1, T + 1)
    w = max(1, round(warm * T))
    return np.where(t <= w, t / w, floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * (t - w) / max(1, T - w))))


def features(kind, V, nmax, n, seed, p=None):
    rng = np.random.default_rng(seed)
    if kind == "gauss":
        return rng.standard_normal((V, nmax))[:, :n]
    if kind == "orth":           # exact X X^T / n = I_V at every width (needs V <= n)
        Q, _ = np.linalg.qr(np.random.default_rng(seed * 7919 + n).standard_normal((n, V)))
        return np.sqrt(n) * Q.T
    raise ValueError(kind)


def run(p, A, feat, widths, opt, T, P, tau, seeds, lo=-8, hi=10, betas=(0.9, 0.95), const=False, label=""):
    V = len(p)
    m = A.shape[0]
    cum = np.cumsum(p)
    s = np.ones(T) if const else sched(T)
    big = V > 8192
    nmax = max(widths)
    tauv = np.broadcast_to(np.asarray(tau, dtype=float), (V,))
    tau = float(np.sqrt((p * tauv**2).sum()))

    def losses(n, seed, octs):
        X = feat(n, seed)
        S = X.T @ (p[:, None] * X)
        Bm = (A * p) @ X
        c0 = (A * A * p).sum()
        Lg = len(octs)
        eta = (2.0 ** np.asarray(octs) / n)[:, None, None]
        W = np.zeros((Lg, m, n))
        m1 = np.zeros_like(W)
        v2 = np.zeros_like(W)
        rng = np.random.default_rng(10_000 + seed)
        b1, b2 = betas
        for t in range(1, T + 1):
            if big:
                idx = np.searchsorted(cum, rng.random(P) * cum[-1])
                U, c = np.unique(np.minimum(idx, V - 1), return_counts=True)
            else:
                c = rng.multinomial(P, p)
                U = np.nonzero(c)[0]
                c = c[U]
            c = c.astype(float)
            XU = X[U]
            zeta = rng.standard_normal((m, len(U)))
            R = W @ XU.T - A[:, U][None]
            G = (c * R - np.sqrt(c) * tauv[U] * zeta[None]) @ XU
            if opt == "sign":
                u = np.sign(G)
            else:
                m1 = b1 * m1 + (1 - b1) * G
                v2 = b2 * v2 + (1 - b2) * G * G
                u = (m1 / (1 - b1**t)) / (np.sqrt(v2 / (1 - b2**t)) + 1e-30)
            W -= eta * s[t - 1] * u
        L = (np.einsum("lij,jk,lik->l", W, S, W) - 2 * np.einsum("lij,ij->l", W, Bm) + c0) / (2 * m)
        return L

    def vertex(octs, ll):
        k = int(np.argmin(ll))
        j = slice(max(0, k - 2), min(len(octs), k + 3))
        a, b, _ = np.polyfit(octs[j], ll[j], 2)
        v = -b / (2 * a)
        edge = k in (0, len(octs) - 1) or a <= 0 or not (octs[j][0] <= v <= octs[j][-1])
        return (v if not edge else octs[k]), edge

    opts = np.zeros((len(seeds), len(widths)))
    flags = []
    t0 = time.time()
    for i, n in enumerate(widths):
        co = np.arange(lo, hi + 1e-9, 1.0)
        with np.errstate(all="ignore"):
            lc = np.log(losses(n, seeds[0], co))
        o0 = co[int(np.nanargmin(np.where(np.isfinite(lc), lc, 1e9)))]
        fo = o0 + np.arange(-1.5, 1.5001, 0.25)
        for j, sd in enumerate(seeds):
            with np.errstate(all="ignore"):
                ll = np.log(losses(n, sd, fo))
            ll = np.where(np.isfinite(ll), ll, 1e9)
            opts[j, i], e = vertex(fo, ll)
            if e:
                flags.append((n, sd))
    k = np.diff(np.log2(widths))
    d = np.diff(opts, axis=1) / k
    sec = (opts[:, -1] - opts[:, 0]) / np.log2(widths[-1] / widths[0])
    se = lambda x: x.std(0, ddof=1) / np.sqrt(len(seeds))
    print(f"== {label} opt={opt} T={T} P={P} tau={tau} widths={widths} seeds={len(seeds)} ({time.time()-t0:.0f}s)")
    print("   log2 eta0*:", " ".join(f"{v:+.3f}" for v in opts.mean(0)))
    print("   drift     :", " ".join(f"{a:+.3f}({b:.3f})" for a, b in zip(d.mean(0), se(d))),
          f"  secant {sec.mean():+.3f}({se(sec):.3f})" + (f"  EDGE {flags}" if flags else ""), flush=True)
    return opts


def zipf(V, a=1.0, q=2.7):
    p = 1.0 / (np.arange(V) + 1 + q) ** a
    return p / p.sum()


def targets(m, V, seed, mask=None):
    A = np.random.default_rng(20_000 + seed).standard_normal((m, V))
    return A if mask is None else A * mask


if __name__ == "__main__":
    case = sys.argv[1]
    W4 = [64, 128, 256, 512]
    seeds = list(range(6))
    if case in ("a_sign", "a_adam", "a_orth_sign", "a_orth_adam"):     # uniform V=32
        V, m = 32, 64
        p = np.full(V, 1 / V)
        kind = "orth" if "orth" in case else "gauss"
        opt = case.split("_")[-1]
        for tau in (1.0,):
            A = targets(m, V, 0)
            run(p, A, lambda n, sd: features(kind, V, 512, n, sd), W4, opt, 128 if opt == "sign" else 256, 64,
                tau if opt == "sign" else 0.1, seeds, label=case)
    elif case in ("b_sign", "b_adam"):        # orthogonal V=64, same as R1's G1/G2
        V, m = 64, 64
        p = np.full(V, 1 / V)
        run(p, targets(m, V, 0), lambda n, sd: features("orth", V, 512, n, sd), W4, case[2:], 128, 64, 1.0,
            seeds, label=case)
    elif case in ("c_sign", "c_adam"):        # Zipf V=512
        V, m = 512, 8
        p = zipf(V)
        run(p, targets(m, V, 0), lambda n, sd: features("gauss", V, 512, n, sd), W4, case[2:], 128, 64, 1.0,
            seeds, label=case)
    elif case in ("c_hi_gauss", "c_hi_orth"):  # Zipf V=512 at n >= V: Gaussian vs width-invariant Gram
        V, m = 512, 8
        p = zipf(V)
        kind = case.split("_")[-1]
        run(p, targets(m, V, 0), lambda n, sd: features(kind, V, 2048, n, sd), [512, 1024, 2048], "adam", 128, 64,
            1.0, list(range(5)), label=case)
    elif case.startswith("geo"):              # resolved, non-degenerate population spectrum: p_k ~ r^k, V=16
        _, r, kind, opt = case.split("_")
        V, m = 16, 64
        p = float(r) ** np.arange(V)
        p /= p.sum()
        run(p, targets(m, V, 0), lambda n, sd: features(kind, V, 1024, n, sd), [128, 256, 512, 1024], opt, 128, 64,
            1.0, list(range(8)), label=case)
