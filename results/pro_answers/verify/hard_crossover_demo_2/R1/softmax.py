"""Softmax-head toys (V_out << n and V_out >> n): measured optimum drift against the row-wise NSR [heuristic].

Model: Vin = 64 uniform input tokens with Gaussian features (n), trained head W (Vout x n) from 0, teacher
q(y|v) = softmax(log pi_y + 2 g_vy), pi Zipf(1). Batch: P positions, y ~ q(.|v). Population excess loss
sum_v p_v KL(q_v || softmax(W x_v)).
Row-wise NSR: second-order expansion at the teacher with H(q) -> diag(q): row y is a regression read with atom
measure p_v q_vy, unit label noise, residual = centred logit error. Not exact: the start is far from the teacher.
Usage: python softmax.py Vout opt n1 n2 ..."""
import sys
import numpy as np
import core

VIN, P, T, SEEDS = 64, 64, 128, 5


def teacher(Vout, seed):
    rng = np.random.default_rng(30_000 + seed)
    pi = core.zipf(Vout, 1.0, 0.0)
    lg = np.log(pi)[None] + 2 * rng.standard_normal((VIN, Vout))
    lg -= lg.max(1, keepdims=True)
    q = np.exp(lg)
    q /= q.sum(1, keepdims=True)
    return q, np.log(q)


def simulate(Vout, n, seed, eta0s, opt):
    q, lq = teacher(Vout, seed)
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((VIN, 512))[:, :n]
    drng = np.random.default_rng(10_000 + seed)
    L = len(eta0s)
    W = np.zeros((L, Vout, n))
    m1 = np.zeros_like(W)
    v2 = np.zeros_like(W)
    lrs = core.schedule(T)
    eta = np.asarray(eta0s)[:, None, None] / n
    cdf = np.cumsum(q, 1)

    def probs(W):
        Z = W @ X.T                                   # (L, Vout, VIN)
        Z = Z - Z.max(1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(1, keepdims=True)

    for t in range(1, T + 1):
        cnt = drng.multinomial(P, np.full(VIN, 1 / VIN))
        Y = np.zeros((Vout, VIN))
        for v in np.nonzero(cnt)[0]:
            ys = np.minimum(np.searchsorted(cdf[v], drng.random(cnt[v])), Vout - 1)
            np.add.at(Y[:, v], ys, 1.0)
        G = (probs(W) * cnt[None, None] - Y[None]) @ X
        if opt == "sign":
            u = np.sign(G)
        else:
            m1 = 0.9 * m1 + 0.1 * G
            v2 = 0.95 * v2 + 0.05 * G * G
            u = (m1 / (1 - 0.9**t)) / (np.sqrt(v2 / (1 - 0.95**t)) + 1e-30)
        W -= eta * lrs[t - 1] * u
    pr = np.maximum(probs(W), 1e-300)
    return np.einsum("vy,lyv->l", q, lq.T[None] - np.log(pr)) / VIN


def nsr_rows(Vout, n, seed, eta0s, opt, nrows=48):
    q, lq = teacher(Vout, 1000 + seed)
    X = np.random.default_rng(1000 + seed).standard_normal((VIN, 512))[:, :n]
    rows = np.unique(np.round(np.geomspace(1, Vout, nrows)).astype(int) - 1) if Vout > nrows else np.arange(Vout)
    edges = np.r_[0, (rows[1:] + rows[:-1]) / 2 + 0.5, Vout]
    wts = np.diff(edges) if Vout > nrows else np.ones(len(rows))
    cen = lq - (q * lq).sum(1, keepdims=True)
    tot = np.zeros(len(eta0s))
    for y, w in zip(rows, wts):
        pt = q[:, y] / VIN
        Yh = np.sqrt(pt)[:, None] * X / np.sqrt(n)
        Q, sv, _ = np.linalg.svd(Yh, full_matrices=False)
        lam = sv**2
        rt = -cen[:, y] * np.sqrt(pt)
        z = rt @ Q
        null = (rt - Q @ z) ** 2
        tot += w * core.nsr(lam, Q**2, z**2, null, pt, n, eta0s, opt, T, P, 1.0)
    return tot


if __name__ == "__main__":
    Vout, opt = int(sys.argv[1]), sys.argv[2]
    widths = [int(a) for a in sys.argv[3:]]
    meas = np.zeros((SEEDS, len(widths)))
    pred = np.zeros(len(widths))
    for i, n in enumerate(widths):
        pred[i], _, _, _ = core.find_opt(lambda e: nsr_rows(Vout, n, 0, e, opt), lo=-6.0, hi=8.0, fine=0.25)
        co = np.arange(-4.0, 8.01, 1.0)
        with np.errstate(all="ignore"):
            lc = np.log(simulate(Vout, n, 0, 2.0**co, opt))
            o0 = co[int(np.argmin(np.where(np.isfinite(lc), lc, 1e3)))]
            fo = o0 + np.arange(-1.5, 1.501, 0.1875)
            ll = np.log(np.stack([simulate(Vout, n, s, 2.0**fo, opt) for s in range(SEEDS)]))
        meas[:, i] = [core.parab_opt(fo, ll[s])[0] for s in range(SEEDS)]
        print(f"Vout={Vout} {opt} n={n}: measured opt {meas[:, i].mean():+.3f}±{meas[:, i].std(ddof=1)/np.sqrt(SEEDS):.3f}"
              f" (min loss {np.exp(ll.mean(0).min()):.4f})  row-NSR {pred[i]:+.3f}", flush=True)
    k = np.diff(np.log2(widths))
    dm = np.diff(meas, axis=1) / k
    print(f"Vout={Vout} {opt} drift measured:", " ".join(f"{a:+.3f}±{b:.3f}" for a, b in zip(dm.mean(0), dm.std(0, ddof=1) / np.sqrt(SEEDS))))
    print(f"Vout={Vout} {opt} drift row-NSR :", " ".join(f"{a:+.3f}" for a in np.diff(pred) / k), flush=True)
