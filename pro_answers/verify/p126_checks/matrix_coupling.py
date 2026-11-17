"""Referee check for the queued κ lead: can #291's `LimitModel` (a finite network at virtual width V, weight matrices
indexed by two growing dims) be debiased by a coupled-particle multilevel estimator? The answer's §7.5 couples
per-particle seeds; a V x V weight matrix is indexed by particle PAIRS, so its fine/coarse coupling is a block coupling:
coarse a uses sqrt(2) W_fine[a, a] (its own law exactly), and the cross blocks W[a, b], W[b, a] enter the fine system
only. The telescope is unbiased for any coupling with the right marginals; the question is the level-variance rate.
Toy: depth-4 pre-norm residual tanh network on 3 inputs, readout v; functionals of the forward Gram (kernel) and of the
empirical NTK (backward through W^T, as the engine's gain a_h is). Width limit by the antithetic estimator's own
telescope (no separate reference needed for the rate); bias by a 3-width fit."""
import math
import numpy as np
from common import check, summary

rng = np.random.default_rng(126)
D, L, BETA, EPS = 3, 4, 0.8 / math.sqrt(4), 1e-6
XIN = np.array([[1.0, 0.2, -0.4], [0.3, -1.0, 0.5], [0.9, 0.8, 0.1]])  # 3 inputs (rows)


def net(U, Ws, v):
    """Batched over replicas r. U (r, n, D), Ws list of (r, n, n), v (r, n). Returns (kernel corr, NTK corr)."""
    n = U.shape[1]
    h = np.einsum("rnd,md->rmn", U, XIN) / math.sqrt(D)          # (r, m, n)
    tape = []
    for W in Ws:
        s = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS)
        z = h / s
        a = np.tanh(z)
        tape.append((h, s, z, a))
        h = h + BETA * np.einsum("rij,rmj->rmi", W, a)
    K = np.einsum("rmi,rli->rml", h, h) / n
    delta = np.broadcast_to(v[:, None, :], h.shape) / math.sqrt(n)  # df_m/dh^L
    theta = np.zeros_like(K)
    for W, (h_, s, z, a) in zip(reversed(Ws), reversed(tape)):
        theta += BETA ** 2 * np.einsum("rmi,rli->rml", delta, delta) * np.einsum("rmi,rli->rml", a, a) / n
        g = BETA * np.einsum("rij,rmi->rmj", W, delta) * (1 - a ** 2)         # through tanh
        g = (g - z * (g * z).mean(-1, keepdims=True)) / s                      # through RMSNorm
        delta = delta + g
    corr = lambda A: A[:, 0, 1] / np.sqrt(A[:, 0, 0] * A[:, 1, 1])
    return np.stack([corr(K), corr(theta)], -1)


def level(n, R, coupled=True):
    U = rng.standard_normal((R, 2 * n, D))
    Ws = [rng.standard_normal((R, 2 * n, 2 * n)) / math.sqrt(2 * n) for _ in range(L)]
    v = rng.standard_normal((R, 2 * n))
    fine = net(U, Ws, v)
    if coupled:
        A = net(U[:, :n], [math.sqrt(2) * W[:, :n, :n] for W in Ws], v[:, :n])
        B = net(U[:, n:], [math.sqrt(2) * W[:, n:, n:] for W in Ws], v[:, n:])
    else:
        A, B = (net(rng.standard_normal((R, n, D)), [rng.standard_normal((R, n, n)) / math.sqrt(n) for _ in range(L)],
                    rng.standard_normal((R, n))) for _ in range(2))
    return fine - (A + B) / 2, fine


def batched(fn, n, R, **kw):
    chunk = max(1, int(3e7 // (L * 4 * n * n)))
    outs = [fn(n, min(chunk, R - i), **kw) for i in range(0, R, chunk)]
    return tuple(np.concatenate(o) for o in zip(*outs))


if __name__ == "__main__":
    NS = [4, 8, 16, 32, 64, 128, 256]
    res = {}
    for coupled in (True, False):
        rows = []
        for n in NS:
            R = int(min(40000, 4e6 / n))
            dlt, fine = batched(level, n, R, coupled=coupled)
            m2 = (dlt ** 2).mean(0)
            se = (dlt ** 2).std(0) / math.sqrt(R)
            rows.append((n, R, m2, se, fine.mean(0), fine.std(0) / math.sqrt(R)))
            print(f"   {'coupled' if coupled else 'independent'} n={n:4d} R={R:6d}: E D^2 = {m2[0]:.3e} ± {se[0]:.1e} "
                  f"(kernel), {m2[1]:.3e} ± {se[1]:.1e} (NTK); n^2 E D^2 = {n * n * m2[0]:.3e}, {n * n * m2[1]:.3e}",
                  flush=True)
        res[coupled] = rows
    for k, lab in enumerate(("kernel corr", "NTK corr")):
        for coupled, target in ((True, -2.0), (False, -1.0)):
            rows = res[coupled]
            x = np.log([r[0] for r in rows[2:]])
            y = np.log([r[2][k] for r in rows[2:]])
            sl = np.polyfit(x, y, 1)[0]
            check(f"{lab}: {'block-coupled' if coupled else 'independent coarse (control)'} level slope ≈ {target}",
                  abs(sl - target) < 0.15, f"slope over n = 16..256: {sl:.3f}")

    # bias of the plain fine estimate (V = 2n) and the c1/V law: V * (E F_V - F_inf) with F_inf from the telescope
    fine_means = np.array([r[4] for r in res[True]])            # E F at V = 2n
    fine_se = np.array([r[5] for r in res[True]])
    mlmc_tail = np.array([r[2] for r in res[True]])
    # F_inf - E F_{2n_j} = sum_{k>j} E Delta_k (coupled level means): estimate with the level means
    lvl_mean = []
    for n in NS:
        R = int(min(40000, 4e6 / n))
        dlt, _ = batched(level, n, R)
        lvl_mean.append((dlt.mean(0), dlt.std(0) / math.sqrt(R)))
    for k, lab in enumerate(("kernel corr", "NTK corr")):
        m = np.array([lm[0][k] for lm in lvl_mean])
        s = np.array([lm[1][k] for lm in lvl_mean])
        print(f"   {lab}: (2n) E Delta_n = {[f'{2 * n * mm:.4f}±{2 * n * ss:.4f}' for n, mm, ss in zip(NS, m, s)]} "
              f"(c1/V law: E Delta_n = c1/(2n) - c1/n = -c1/(2n), so (2n) E Delta_n -> -c1)", flush=True)
        c1s = -2 * np.array(NS) * m
        ok = np.all(np.abs(c1s[2:] - c1s[-1]) < 4 * 2 * np.array(NS[2:]) * s[2:] + 0.15 * abs(c1s[-1]))
        check(f"{lab}: E Delta_n ∝ 1/n (a 1/V bias law, not 1/sqrt V)", ok, f"c1 estimates {np.round(c1s, 4).tolist()}")
    summary()
