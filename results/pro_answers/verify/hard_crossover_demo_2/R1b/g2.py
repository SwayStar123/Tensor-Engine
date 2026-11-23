"""G2: softmax heads. Input tokens v ~ p (uniform or Zipf), fixed features (gauss | orth), head W (Vout x n) from 0,
teacher q(y|v) = softmax(log pi_y + s g_vy) (pi Zipf(1)), CE on sampled y; population KL at the end.
loss=ggn: same inputs, the exact local quadratic of the KL at the teacher (H = diag q - q q^T, multinomial noise).
loss=quad: same inputs, quadratic loss on the centred teacher logits with unit label noise (the init-curvature twin).
Usage: python g2.py key=val ...  (Vin, law=unif|zipf, feat, Vout, s, opt, loss, widths, T, P, seeds)"""
import sys
import time
import numpy as np
from g1 import sched, zipf, vertex

B1, B2 = 0.9, 0.95


def teacher(Vin, Vout, s, seed):
    rng = np.random.default_rng(30_000 + seed)
    pi = zipf(Vout, 1.0, 0.0)
    lg = np.log(pi)[None] + s * rng.standard_normal((Vin, Vout))
    lg -= lg.max(1, keepdims=True)
    q = np.exp(lg)
    q /= q.sum(1, keepdims=True)
    return q


def feats(kind, Vin, nmax, n, seed):
    if kind == "gauss":
        return np.random.default_rng(seed).standard_normal((Vin, nmax))[:, :n]
    Q, _ = np.linalg.qr(np.random.default_rng(seed * 7919 + n).standard_normal((n, Vin)))
    return np.sqrt(n) * Q.T


def losses(p, q, X, seed, octs, opt, loss, T, P, diag=None):
    Vin, Vout = q.shape
    n = X.shape[1]
    rng = np.random.default_rng(10_000 + seed)
    L = len(octs)
    eta = (2.0 ** np.asarray(octs, dtype=float) / n)[:, None, None]
    W = np.zeros((L, Vout, n))
    m1 = np.zeros_like(W)
    v2 = np.zeros_like(W)
    s = sched(T)
    cum = np.cumsum(p)
    cdf = np.cumsum(q, 1)
    lq = np.log(np.maximum(q, 1e-300))
    A = lq - lq.mean(1, keepdims=True)                 # centred teacher logits (quad twin targets)

    def probs(Z):
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)

    for t in range(1, T + 1):
        tok = np.minimum(np.searchsorted(cum, rng.random(P) * cum[-1]), Vin - 1)
        U, inv, c = np.unique(tok, return_inverse=True, return_counts=True)
        XU = X[U]
        Z = W @ XU.T                                    # (L, Vout, u)
        if loss == "ce":
            ys = np.minimum((cdf[tok] < rng.random(P)[:, None]).sum(1), Vout - 1)
            Y = np.zeros((Vout, len(U)))
            np.add.at(Y, (ys, inv), 1.0)
            D = probs(Z) * c - Y[None]
        elif loss == "ggn":                             # exact local quadratic of the KL at the teacher
            qU = q[U].T[None]                           # (1, Vout, u)
            dl = Z - A[U].T[None]
            zt = np.sqrt(qU) * rng.standard_normal((Vout, len(U)))[None]
            D = c * qU * (dl - (qU * dl).sum(1, keepdims=True)) - np.sqrt(c) * (zt - qU * zt.sum(1, keepdims=True))
        else:
            D = c * (Z - A[U].T[None]) - np.sqrt(c) * rng.standard_normal((Vout, len(U)))[None]
        G = D @ XU
        if opt == "sign":
            u = np.sign(G)
        else:
            m1 = B1 * m1 + (1 - B1) * G
            v2 = B2 * v2 + (1 - B2) * G * G
            u = (m1 / (1 - B1**t)) / (np.sqrt(v2 / (1 - B2**t)) + 1e-30)
        W -= eta * s[t - 1] * u
    out = np.zeros(L)
    for lo in range(0, Vin, 512):
        sl = slice(lo, lo + 512)
        Z = W @ X[sl].T
        if loss == "ce":
            pr = np.maximum(probs(Z), 1e-300)
            out += np.einsum("v,vy,lyv->l", p[sl], q[sl], lq[sl].T[None] - np.log(pr))
        elif loss == "ggn":
            dl = Z - A[sl].T[None]
            qs = q[sl].T[None]
            out += 0.5 * ((((qs * dl * dl).sum(1) - (qs * dl).sum(1) ** 2)) * p[sl]).sum(1)
        else:
            out += (((Z - A[sl].T[None]) ** 2) * p[sl]).sum((1, 2)) / (2 * Vout)
    return out


def run(Vin=64, law="unif", feat="gauss", Vout=16, s=2.0, opt="sign", loss="ce", widths=(128, 256, 512), T=128, P=64,
        seeds=5, lo=-6, hi=8):
    p = np.full(Vin, 1 / Vin) if law == "unif" else zipf(Vin)
    nmax = max(widths)
    opts = np.zeros((seeds, len(widths)))
    minl = np.zeros((seeds, len(widths)))
    flags = []
    t0 = time.time()
    cen = {}
    for j in range(seeds):
        q = teacher(Vin, Vout, s, j)
        for i, n in enumerate(widths):
            X = feats(feat, Vin, nmax, n, j)
            if j == 0:
                co = np.arange(lo, hi + 1e-9, 1.0)
                with np.errstate(all="ignore"):
                    lc = np.log(losses(p, q, X, j, co, opt, loss, T, P))
                cen[n] = co[int(np.nanargmin(np.where(np.isfinite(lc), lc, 1e9)))]
            fo = cen[n] + np.arange(-1.5, 1.5001, 0.25)
            with np.errstate(all="ignore"):
                ll = np.log(losses(p, q, X, j, fo, opt, loss, T, P))
            ll = np.where(np.isfinite(ll), ll, 1e9)
            opts[j, i], e = vertex(fo, ll)
            minl[j, i] = np.exp(ll.min())
            if e:
                flags.append((n, j))
    k = np.diff(np.log2(widths))
    d = np.diff(opts, axis=1) / k
    sec = (opts[:, -1] - opts[:, 0]) / np.log2(widths[-1] / widths[0])
    se = lambda x: x.std(0, ddof=1) / np.sqrt(seeds)
    print(f"== Vin={Vin} {law} {feat} Vout={Vout} s={s} {opt} {loss} T={T} P={P} widths={list(widths)} seeds={seeds} ({time.time()-t0:.0f}s)")
    print("   log2 eta0*:", " ".join(f"{v:+.3f}" for v in opts.mean(0)), "  min loss:", " ".join(f"{v:.4f}" for v in minl.mean(0)))
    print("   drift     :", " ".join(f"{a:+.3f}({b:.3f})" for a, b in zip(d.mean(0), se(d))),
          f"  secant {sec.mean():+.3f}({se(sec):.3f})" + (f"  EDGE {flags}" if flags else ""), flush=True)


if __name__ == "__main__":
    kw = dict(a.split("=") for a in sys.argv[1:])
    conv = dict(Vin=int, Vout=int, s=float, T=int, P=int, seeds=int, lo=float, hi=float,
                widths=lambda x: tuple(int(a) for a in x.split(",")))
    run(**{k: conv.get(k, str)(v) for k, v in kw.items()})
