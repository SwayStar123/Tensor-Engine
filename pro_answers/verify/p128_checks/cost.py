"""Section 12 at the engine's shapes: wall time of the IP transfer (dense 8x8, T x T pairs) and of MC per head (forward,
RMS, adjoint) at T = 32 (B = 4) and T = 256 (B = 2), and the per-head variance of the entries the engine reads, hence
the heads (and seconds) an MC needs for a relative standard error of 1e-2 / 1e-3 on E[o_t . o_s]/p and E[y_t . y_s]/p.
B sequences of one head share its conv taps, so B only multiplies the per-head work; cross-sequence entries
E[o^(1)_t . o^(2)_s]/p are measured against E o_t . E o_s / p (nonzero: silu means)."""
import time
import numpy as np
from common import D, P, W, check, summary, silu, sigmoid, decay_map, l2, conv, scan, rms, key_moments, gate_moments, transfer

rng = np.random.default_rng(28011)


def heads(m, T, B, kda):
    """m heads x B sequences, block 0 distinct tokens; conv taps shared by a head's sequences."""
    tq, tk, tv = (rng.standard_normal((m, D, W)) / 2 for _ in range(3))
    rep = lambda x: np.repeat(x, B, 0)
    k = l2(silu(conv(rng.standard_normal((m * B, T, D)), rep(tk))))
    q = l2(silu(conv(rng.standard_normal((m * B, T, D)), rep(tq))))
    v = silu(conv(rng.standard_normal((m * B, T, P)), rep(tv)))
    beta = sigmoid(rng.standard_normal((m * B, T)))
    alpha = decay_map(rng.standard_normal((m * B, T, D) if kda else (m * B, T)))
    return q, k, v, beta, alpha


for T, B in ((32, 4), (256, 2)):
    for kda in (False, True):
        m = 4000 if T == 32 else 1000
        t0 = time.time()
        q, k, v, beta, alpha = heads(m, T, B, kda)
        o = scan(q, k, v, beta, alpha)
        y = rms(o)
        dt = time.time() - t0
        per = dt / m
        o4, y4 = o.reshape(m, B, T, P), y.reshape(m, B, T, P)
        F = np.einsum("nbtp,nbsp->nts", o4, o4) / (P * B)          # per-head, averaged over its B sequences
        Y = np.einsum("nbtp,nbsp->nts", y4, y4) / (P * B)
        cross = np.einsum("ntp,nsp->nts", o4[:, 0], o4[:, 1]) / P
        mo = o.mean(0)
        cv = lambda X: (X.std(0) / np.abs(X.mean(0)).clip(1e-12))
        lag = [1, 4, 16]
        cvF = {L: np.median(np.diagonal(cv(F), -L)) for L in [0] + lag}
        cvY = {L: np.median(np.diagonal(cv(Y), -L)) for L in lag}
        need = lambda c, r: (c / r) ** 2
        name = f"{'KDA' if kda else 'GDN'} T={T} B={B}"
        print(f"{name}: MC forward+RMS {per * 1e3:.3f} ms/head (numpy, 1 core); per-head CV of F_tt {cvF[0]:.2f}, "
              f"F_t,t-1 {cvF[1]:.2f}, F_t,t-4 {cvF[4]:.2f}, F_t,t-16 {cvF[16]:.2f}; Y_t,t-1 {cvY[1]:.2f}, Y_t,t-4 "
              f"{cvY[4]:.2f}, Y_t,t-16 {cvY[16]:.2f}")
        for r in (1e-2, 1e-3):
            hF, hY = need(cvF[16], r), need(cvY[16], r)
            print(f"   rel se {r:g} at lag 16: {hF:.2e} heads ({hF * per:.0f} s) for F, {hY:.2e} ({hY * per:.0f} s) for Y")
        cm = cross.mean(0)
        pm = mo @ mo.T / P
        print(f"   cross-sequence E o^1_t.o^2_s/p (t=s=T-1) {cm[-1, -1]:.2e} vs E o_t.E o_s/p {pm[-1, -1]:.2e}; "
              f"F_tt {F.mean(0)[-1, -1]:.3e}")
        check(f"{name}: timing and variance (reported)", True, f"{per * 1e3:.3f} ms/head")
    km = key_moments(l2(silu(rng.standard_normal((200_000, D)))))
    gm = gate_moments(sigmoid(rng.standard_normal(200_000)), decay_map(rng.standard_normal((200_000, D))))
    t0 = time.time()
    transfer([km] * T, [gm] * T, np.eye(T), np.zeros((T, T, D, D)))
    print(f"IP transfer T={T}: {time.time() - t0:.2f} s per sequence law (python loop over {T * (T + 1) // 2} pairs)")
summary()
