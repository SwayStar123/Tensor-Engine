"""G1: two-layer toy. Embedding E (V x n, std 1, Adam at lr eta) -> [RMSNorm] -> read W (m x n, std c/n, Adam at
lr eta*256/n) -> quadratic loss L = (1/2m) sum_v p_v |W x_v - a_v|^2 (iid per-token targets, label noise tau).
Optimum base lr eta* per width by quarter-octave grid + 5-point parabola, paired seeds (nested draws).
Usage: python g1.py <law> <mode> [key=val ...]   law: zipf512|zipf2048|uni ; mode: fixE|trainE|normE|onlyE|normfix
"""
import sys
import time
import numpy as np

SP = "<scratch>"
B1, B2 = 0.9, 0.95


def sched(T, warm=0.02, floor=0.1):
    t = np.arange(1, T + 1)
    w = max(1, round(warm * T))
    return np.where(t <= w, t / w, floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * (t - w) / max(1, T - w))))


def zipf(V, a=1.0, q=2.7):
    p = 1.0 / (np.arange(V) + 1 + q) ** a
    return p / p.sum()


def law(name):
    if name.startswith("zipf"):
        return zipf(int(name[4:]))
    p = np.load(f"{SP}/work/DATA/unigram.npy").astype(float)
    p = np.sort(p[p > 0])[::-1]
    return p / p.sum()


class Adam:
    def __init__(self, shape, dtype):
        self.m = np.zeros(shape, dtype)
        self.v = np.zeros(shape, dtype)

    def step(self, g, t):
        self.m *= B1
        self.m += (1 - B1) * g
        self.v *= B2
        self.v += (1 - B2) * g * g
        return (self.m / (1 - B1**t)) / (np.sqrt(self.v / (1 - B2**t)) + 1e-30)


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def resid2(W, X, A, idx, p):
    """Population loss contribution of tokens idx (X their features, (L|1, k, n))."""
    Z = W @ X.transpose(0, 2, 1)
    if LOSS == "ce":
        q = A[0][idx]
        return 2 * W.shape[1] * np.einsum("v,vy,lyv->l", p[idx], q, np.log(np.maximum(q, 1e-300)).T[None]
                                         - np.log(np.maximum(softmax(Z), 1e-300)))
    R = Z - A[:, idx][None]
    return (R * R * p[idx]).sum((1, 2))


def losses(p, A, E0, W0, n, seed, octs, mode, T, P, tau, dtype=np.float64, diag=None):
    """Final population loss for each base lr 2^octs. E0 (V x nmax), W0 (m x nmax) unit normals (nested)."""
    V = len(p)
    m = W0.shape[0]
    rng = np.random.default_rng(10_000 + seed)
    cum = np.cumsum(p)
    batches = [np.unique(np.minimum(np.searchsorted(cum, rng.random(P) * cum[-1]), V - 1), return_counts=True)
               for _ in range(T)]
    act = np.unique(np.concatenate([b[0] for b in batches])) if mode not in ("fixE", "normfix") else np.zeros(0, int)
    loc = np.full(V, -1)
    loc[act] = np.arange(len(act))
    L = len(octs)
    eta = (2.0 ** np.asarray(octs, dtype=float)).astype(dtype)[:, None, None]
    s = sched(T)
    trainE = mode in ("trainE", "normE", "onlyE")
    trainW = mode != "onlyE"
    norm = mode in ("normE", "normfix")
    Ea = np.broadcast_to(E0[act, :n].astype(dtype), (L, len(act), n)).copy() if trainE else None
    W = np.broadcast_to((CW / n * W0[:, :n]).astype(dtype), (L, m, n)).copy()
    aW, aE = Adam(W.shape, dtype), (Adam(Ea.shape, dtype) if trainE else None)
    for t in range(1, T + 1):
        U, c = batches[t - 1]
        c = c.astype(dtype)
        EU = Ea[:, loc[U]] if trainE else E0[U, :n].astype(dtype)[None]       # (L|1, u, n)
        if norm:
            rho = np.sqrt((EU * EU).mean(-1, keepdims=True))
            XU = EU / rho
        else:
            XU = EU
        if LOSS == "ce":                                                       # A = (q, cdf): teacher q(y|v), m = Vout
            Y = np.zeros((m, len(U)), dtype)
            for k, (v, cv) in enumerate(zip(U, batches[t - 1][1])):
                np.add.at(Y[:, k], np.minimum(np.searchsorted(A[1][v], rng.random(cv)), m - 1), 1.0)
            D = softmax(W @ XU.transpose(0, 2, 1)) * c - Y[None]
        else:
            zeta = rng.standard_normal((m, len(U))).astype(dtype)
            R = W @ XU.transpose(0, 2, 1) - A[:, U][None]                      # (L, m, u)
            D = c * R - np.sqrt(c) * tau * zeta[None]
        if trainE:
            gX = D.transpose(0, 2, 1) @ W                                      # (L, u, n)
            if norm:
                gX = (gX - XU * (XU * gX).mean(-1, keepdims=True)) / rho
            gE = np.zeros_like(Ea)
            gE[:, loc[U]] = gX
        if trainW:
            W -= eta * (256.0 / n) * s[t - 1] * aW.step(D @ XU, t)
        if trainE:
            Ea -= eta * s[t - 1] * aE.step(gE, t)
    out = np.zeros(L)
    mask = np.ones(V, bool)
    mask[act] = False if trainE else True
    for lo in range(0, V, 8192):                                                # tokens with untouched embeddings
        idx = np.arange(lo, min(V, lo + 8192))[mask[lo:lo + 8192]]
        if len(idx) == 0:
            continue
        X = E0[idx, :n].astype(dtype)
        if norm:
            X = X / np.sqrt((X * X).mean(-1, keepdims=True))
        out += resid2(W, X[None], A, idx, p)
    if diag is not None:
        diag["Phi"] = n * (W * W).sum((1, 2)) / m
    if trainE:
        X = Ea / np.sqrt((Ea * Ea).mean(-1, keepdims=True)) if norm else Ea
        out += resid2(W, X, A, act, p)
        if diag is not None:
            diag["dE_rms"] = np.sqrt(((Ea - E0[act, :n][None]) ** 2 * p[act][None, :, None]).sum((1, 2)) / p[act].sum() / n)
    return out / (2 * m)


def targets(V, m, sd):
    r = np.random.default_rng(20_000 + sd)
    if LOSS != "ce":
        return r.standard_normal((m, V))
    lg = np.log(zipf(m, 1.0, 0.0))[None] + SCALE * r.standard_normal((V, m))
    q = np.exp(lg - lg.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return q, np.cumsum(q, 1)


def vertex(octs, ll):
    k = int(np.argmin(ll))
    j = slice(max(0, k - 2), min(len(octs), k + 3))
    a, b, _ = np.polyfit(octs[j], ll[j], 2)
    v = -b / (2 * a) if a > 0 else octs[k]
    edge = k in (0, len(octs) - 1) or a <= 0 or not (octs[j][0] <= v <= octs[j][-1])
    return (v if not edge else octs[k]), edge


def run(name, mode, widths, T, P, tau, seeds, m=8, lo=-14, hi=0, dtype=np.float64, half=1.5):
    p = law(name)
    V = len(p)
    nmax = max(widths)
    opts = np.zeros((len(seeds), len(widths)))
    minl = np.zeros((len(seeds), len(widths)))
    flags = []
    t0 = time.time()
    draws = {}

    def draw(sd):
        if sd not in draws:
            draws.clear()
            r = np.random.default_rng(sd)
            draws[sd] = (r.standard_normal((V, nmax), dtype=np.float32 if V > 4096 else np.float64),
                         np.random.default_rng(40_000 + sd).standard_normal((m, nmax)),
                         targets(V, m, sd))
        return draws[sd]

    cen = {}
    E0, W0, A = draw(seeds[0])
    for n in widths:
        co = np.arange(lo, hi + 1e-9, 1.0)
        with np.errstate(all="ignore"):
            lc = np.log(losses(p, A, E0, W0, n, seeds[0], co, mode, T, P, tau, dtype))
        cen[n] = co[int(np.nanargmin(np.where(np.isfinite(lc), lc, 1e9)))]
    for j, sd in enumerate(seeds):
        E0, W0, A = draw(sd)
        for i, n in enumerate(widths):
            fo = cen[n] + np.arange(-half, half + 1e-9, 0.25)
            with np.errstate(all="ignore"):
                ll = np.log(losses(p, A, E0, W0, n, sd, fo, mode, T, P, tau, dtype))
            ll = np.where(np.isfinite(ll), ll, 1e9)
            opts[j, i], e = vertex(fo, ll)
            minl[j, i] = np.exp(ll.min())
            if e:
                flags.append((n, sd))
    k = np.diff(np.log2(widths))
    d = np.diff(opts, axis=1) / k
    sec = (opts[:, -1] - opts[:, 0]) / np.log2(widths[-1] / widths[0])
    se = lambda x: x.std(0, ddof=1) / np.sqrt(len(seeds))
    L0 = 0.5 * (1 + 0)  # initial loss ~ 1/2 (unit targets) for reference
    print(f"== {name} {mode} loss={LOSS} cW={CW} T={T} P={P} tau={tau} m={m} widths={widths} seeds={len(seeds)} ({time.time()-t0:.0f}s)")
    print("   log2 eta*:", " ".join(f"{v:+.3f}" for v in opts.mean(0)), "  min loss:", " ".join(f"{v:.4f}" for v in minl.mean(0)))
    print("   drift    :", " ".join(f"{a:+.3f}({b:.3f})" for a, b in zip(d.mean(0), se(d))),
          f"  secant {sec.mean():+.3f}({se(sec):.3f})" + (f"  EDGE {flags}" if flags else ""), flush=True)
    return opts


CW = 9.2376   # head std = (1/sqrt(768)) * 256/n = CW/n
LOSS, SCALE = "quad", 2.0
if __name__ == "__main__":
    name, mode = sys.argv[1], sys.argv[2]
    kw = dict(a.split("=") for a in sys.argv[3:])
    CW = float(kw.get("cW", CW))
    LOSS, SCALE = kw.get("loss", "quad"), float(kw.get("s", 2.0))
    widths = [int(x) for x in kw.get("widths", "64,128,256,512").split(",")]
    run(name, mode, widths, int(kw.get("T", 128)), int(kw.get("P", 64)), float(kw.get("tau", 1.0)),
        list(range(int(kw.get("seeds", 5)))), m=int(kw.get("m", 8)), dtype=np.float32 if kw.get("f32") else np.float64,
        lo=float(kw.get("lo", -14)), hi=float(kw.get("hi", 0)), half=float(kw.get("half", 1.5)))
