"""Referee's own two-layer toy. tokens v~p; x_v = E[v] (V x n, std 1, Adam lr eta*eE(n));
optional hidden H (n x n, std 1/sqrt(3n), Adam lr eta*256/n); read W (m x n, std sW(n), Adam lr eta*256/n).
Loss (1/2m) sum_v p_v |f_v - a_v|^2, a_v iid N(0,1), label noise tau. Population loss at the end.
Usage: python toy.py key=val ...  (V, m ('n/2' allowed), P, T, widths, seeds, mode=frozen|trained, winit=cn|sp,
c, hidden=0|1, elr=const|isqrt, law=zipf|uni)"""
import sys, time
import numpy as np

B1, B2 = 0.9, 0.95
kw = dict(a.split("=") for a in sys.argv[1:])
V = int(kw.get("V", 512)); MSPEC = kw.get("m", "8"); P = int(kw.get("P", 64)); T = int(kw.get("T", 128))
WID = [int(x) for x in kw.get("widths", "64,128,256,512").split(",")]
NS = int(kw.get("seeds", 5)); MODE = kw.get("mode", "trained"); WINIT = kw.get("winit", "cn")
C = float(kw.get("c", 256 / np.sqrt(768))); HID = int(kw.get("hidden", 0)); ELR = kw.get("elr", "const")
TAU = float(kw.get("tau", 1.0)); HALF = float(kw.get("half", 1.5))

k = np.arange(V)
p = 1.0 / (k + 3.7); p /= p.sum()
cum = np.cumsum(p)
t_ = np.arange(1, T + 1); w = max(1, round(0.02 * T))
SCH = np.where(t_ <= w, t_ / w, 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t_ - w) / (T - w))))


def mof(n):
    return n // 2 if MSPEC == "n/2" else int(MSPEC)


class Adam:
    def __init__(s, sh): s.m = np.zeros(sh); s.v = np.zeros(sh)
    def __call__(s, g, t):
        s.m *= B1; s.m += (1 - B1) * g; s.v *= B2; s.v += (1 - B2) * g * g
        return (s.m / (1 - B1 ** t)) / (np.sqrt(s.v / (1 - B2 ** t)) + 1e-30)


def train(n, seed, octs, diag=False):
    m = mof(n)
    rf = np.random.default_rng(seed)                       # nested feature draws: first n columns of a 2048-wide draw
    NMAX = max(max(WID), 2048)
    E0 = rf.standard_normal((V, NMAX))[:, :n]
    W0 = np.random.default_rng(1000 + seed).standard_normal((max(mof(NMAX), 64), NMAX))[:m, :n]
    H0 = np.random.default_rng(2000 + seed).standard_normal((NMAX, NMAX))[:n, :n] if HID else None
    A = np.random.default_rng(3000 + seed).standard_normal((V, max(mof(NMAX), 64)))[:, :m]
    rb = np.random.default_rng(4000 + seed)
    L = len(octs); eta = 2.0 ** np.asarray(octs)[:, None, None]
    sW = C / n if WINIT == "cn" else 1 / np.sqrt(3 * n)
    W = np.repeat((sW * W0)[None], L, 0)
    E = np.repeat(E0[None], L, 0)
    H = np.repeat((H0 / np.sqrt(3 * n))[None], L, 0) if HID else None
    aW, aE, aH = Adam(W.shape), Adam(E.shape), (Adam(H.shape) if HID else None)
    eE = 1.0 if ELR == "const" else np.sqrt(256 / n)
    for t in range(1, T + 1):
        U, c = np.unique(np.minimum(np.searchsorted(cum, rb.random(P)), V - 1), return_counts=True)
        z = rb.standard_normal((len(U), m))
        X = E[:, U]                                          # (L,u,n)
        Hx = X @ H.transpose(0, 2, 1) if HID else X
        R = Hx @ W.transpose(0, 2, 1) - A[U][None]           # (L,u,m)
        D = (c[:, None] * R - np.sqrt(c)[:, None] * TAU * z[None]) / P
        gW = D.transpose(0, 2, 1) @ Hx
        gHx = D @ W                                           # (L,u,n)
        if HID:
            gH = gHx.transpose(0, 2, 1) @ X
            gX = gHx @ H
        else:
            gX = gHx
        lr = SCH[t - 1]
        if MODE == "trained":
            gE = np.zeros_like(E); gE[:, U] = gX
            E -= eta * eE * lr * aE(gE, t)
        if HID:
            H -= eta * (256 / n) * lr * aH(gH, t)
        W -= eta * (256 / n) * lr * aW(gW, t)
    F = (E @ H.transpose(0, 2, 1) if HID else E) @ W.transpose(0, 2, 1)
    loss = ((F - A[None]) ** 2 * p[None, :, None]).sum((1, 2)) / (2 * m)
    if diag:
        return loss, n * (W ** 2).sum((1, 2)) / m
    return loss


def vertex(o, ll):
    j = int(np.argmin(ll)); s = slice(max(0, j - 2), min(len(o), j + 3))
    a, b, _ = np.polyfit(o[s], ll[s], 2)
    v = -b / (2 * a)
    edge = j in (0, len(o) - 1) or a <= 0 or not (o[s][0] <= v <= o[s][-1])
    return (o[j] if edge else v), edge


t0 = time.time()
cen = {}
for n in WID:
    co = np.arange(-14.0, 1.0)
    with np.errstate(all="ignore"):
        l = np.log(train(n, 0, co))
    cen[n] = co[int(np.nanargmin(np.where(np.isfinite(l), l, 1e9)))]
opt = np.zeros((NS, len(WID))); mins = np.zeros_like(opt); phis = np.zeros_like(opt); edges = []
for s in range(NS):
    for i, n in enumerate(WID):
        fo = cen[n] + np.arange(-HALF, HALF + 1e-9, 0.25)
        with np.errstate(all="ignore"):
            l, ph = train(n, s, fo, diag=True)
        ll = np.where(np.isfinite(l), np.log(l), 1e9)
        opt[s, i], e = vertex(fo, ll)
        mins[s, i] = np.exp(ll.min()); phis[s, i] = ph[int(np.argmin(ll))]
        if e: edges.append((n, s))
d = np.diff(opt, 1) / np.diff(np.log2(WID))
sec = (opt[:, -1] - opt[:, 0]) / np.log2(WID[-1] / WID[0])
se = lambda x: x.std(0, ddof=1) / np.sqrt(NS)
print("==", " ".join(sys.argv[1:]), f"({time.time()-t0:.0f}s)")
print("  log2 eta*:", " ".join(f"{v:+.3f}" for v in opt.mean(0)), " minloss:", " ".join(f"{v:.4f}" for v in mins.mean(0)),
      " Phi*:", " ".join(f"{v:.1f}" for v in phis.mean(0)))
print("  drift:", " ".join(f"{a:+.3f}({b:.3f})" for a, b in zip(d.mean(0), se(d))), f" secant {sec.mean():+.3f}({se(sec):.3f})",
      f"EDGE {edges}" if edges else "", flush=True)
