"""Answer §6.3 / (41): is E[R] infinite for the Muon Stein coherence ratio R = K tr((S_D M)^2) / tr(S_D M)^2 with
S_D = X^T D X (D the exact divergence of the executed normalised NS5, correlated with X through G = Delta X^T)?
Executed Monte Carlo: P(T_D <= 0), the density of T_D at 0, the Hill tail index of R (infinite mean iff index <= 1;
the answer's mechanism predicts 1/2), fractional moments. Controls: SGD (D = m I) and the polar map (D positive
definite) must have light tails; Muon with fresh independent inputs isolates the correlation. Also the quantity the
engine's consumer needs, K E[B] / (E T)^2 (ratio of expectations), with its Monte Carlo standard error.
Usage: python stein_tail.py [draws]"""
import sys
import numpy as np
import ns

DRAWS = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
CHUNK = 20_000
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def ones(t):
    return np.ones_like(t)


def zeros(t):
    return np.zeros_like(t)


MAPS = {  # name: (f, f', divided difference of f, normalised)
    "muon": (ns.p, ns.dp, ns.pdd, True),
    "sgd": (lambda t: t, ones, lambda x, y: np.ones(np.broadcast(x, y).shape), False),
    "polar": (ones, zeros, lambda x, y: np.zeros(np.broadcast(x, y).shape), False),
}


def draws(m, n, k, lg, ls, rng, size):
    z1 = rng.standard_normal((size, m, k))
    z2 = rng.standard_normal((size, n, k))
    delta = z1 @ lg.T
    x = z2 @ ls.T
    return delta @ np.swapaxes(x, 1, 2), x


def moments(g, x, mroot, fmap, fresh=None):
    m, n = g.shape[1:]
    f, df, fdd, normalised = MAPS[fmap]
    _, s, vt = np.linalg.svd(g, full_matrices=True)
    c = ns.divergence_coeffs(s, m, n, f, df, fdd, normalised)
    w = vt @ (x if fresh is None else fresh)                  # V^T X, (size, n, K)
    w = w @ mroot                                             # V^T X M^1/2: H = M^1/2 X^T D X M^1/2
    h = np.swapaxes(w, 1, 2) @ (c[:, :, None] * w)
    t = np.trace(h, axis1=1, axis2=2)
    b = np.einsum("bij,bij->b", h, h)
    return t, b


def hill(r, ks=(200, 500, 1000, 2000)):
    s = np.sort(r)[::-1]
    return {k: 1.0 / np.mean(np.log(s[:k] / s[k])) for k in ks if k < s.size}


def run(name, m, n, k, gamma, s_in, mmat, fmap, fresh=False, seed=0):
    rng = np.random.default_rng(seed)
    lg, ls = (np.linalg.cholesky(a + 1e-12 * np.eye(k)) for a in (gamma, s_in))
    w_, v_ = np.linalg.eigh(mmat)
    mroot = (v_ * np.sqrt(np.clip(w_, 0, None))) @ v_.T
    ts, bs = [], []
    for start in range(0, DRAWS, CHUNK):
        g, x = draws(m, n, k, lg, ls, rng, min(CHUNK, DRAWS - start))
        xf = (rng.standard_normal(x.shape) @ ls.T) if fresh else None
        t, b = moments(g, x, mroot, fmap, xf)
        ts.append(t)
        bs.append(b)
    t, b = np.concatenate(ts), np.concatenate(bs)
    r = k * b / t ** 2
    scale = np.mean(np.abs(t))
    near = [np.mean(np.abs(t) < h * scale) / (2 * h) for h in (0.004, 0.016, 0.064)]
    roe = k * b.mean() / t.mean() ** 2
    # delta-method SE of the ratio of expectations
    cov = np.cov(np.vstack([b, t])) / t.size
    grad = np.array([k / t.mean() ** 2, -2 * k * b.mean() / t.mean() ** 3])
    se = float(np.sqrt(grad @ cov @ grad))
    halves = [np.mean(np.minimum(r, q)) for q in (1e2, 1e4, 1e6)]
    print(f"[{name}] map={fmap} fresh={fresh} draws={t.size}: P(T<=0)={np.mean(t <= 0):.4g}  density of T/E|T| at 0 "
          f"(windows .004/.016/.064) = {near[0]:.3g} {near[1]:.3g} {near[2]:.3g}  Hill index {hill(r)}  "
          f"E[R^0.4]={np.mean(r ** 0.4):.4g} E[R^0.6]={np.mean(r ** 0.6):.4g}  E[min(R,q)] q=1e2,1e4,1e6: "
          f"{halves[0]:.4g} {halves[1]:.4g} {halves[2]:.4g}  median R={np.median(r):.4f}  max R={r.max():.4g}  "
          f"RoE=K E B/(E T)^2={roe:.5f}±{se:.5f}", flush=True)
    return dict(t=t, b=b, r=r, roe=roe, se=se, hill=hill(r), near=near)


if __name__ == "__main__":
    # the answer's mechanism: T of positive density at 0 gives P(R > x) ~ x^(-1/2), tail index 1/2 (infinite mean)
    for size in (4, 6):
        eye = np.eye(size)
        muon = run(f"flat {size}", size, size, size, eye, eye, eye, "muon")
        hi = list(muon["hill"].values())
        check(f"Muon flat m=n=K={size}: P(T_D <= 0) > 0 observed", np.mean(muon["t"] <= 0) > 1e-3)
        check(f"Muon flat {size}: density of T at 0 positive, stable across windows (ratio < 1.5)",
              min(muon["near"]) > 0 and max(muon["near"]) / min(muon["near"]) < 1.5)
        check(f"Muon flat {size}: Hill tail index of R in 0.35..0.7 (pred 1/2)", all(0.35 < h < 0.7 for h in hi), str(hi))
        for fmap in ("sgd", "polar"):
            ctl = run(f"flat {size}", size, size, size, eye, eye, eye, fmap)
            check(f"control {fmap} flat {size}: T > 0 always and Hill index > 3", np.all(ctl["t"] > 0)
                  and min(ctl["hill"].values()) > 3, str(ctl["hill"]))
    # P(T <= 0) against size: the divergent mass vanishes fast (answer's m = n = K = 16 example)
    for size in (8, 10, 12, 16):
        eye = np.eye(size)
        muon = run(f"flat {size}", size, size, size, eye, eye, eye, "muon")
        neg = int(np.sum(muon["t"] <= 0))
        print(f"   m=n=K={size}: {neg} of {muon['t'].size} draws with T <= 0 (95% upper bound "
              f"{(3.0 if neg == 0 else neg + 2 * np.sqrt(neg)) / muon['t'].size:.2g}); min T / E|T| = "
              f"{muon['t'].min() / np.mean(np.abs(muon['t'])):.3f}", flush=True)
    eye = np.eye(16)
    run("flat 16", 16, 16, 16, eye, eye, eye, "muon", fresh=True)
    print("FAILS:", fails)
