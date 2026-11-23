"""Referee toy for premises F / Q / R (a CHECK of a premise in a toy, never an input).
Linear regression y = W* x + tau*zeta with token inputs x = E_v (E_v ~ N(0, I_n), Zipf unigram), student W (m x n) from 0,
entrywise Adam (0.9, 0.95), eps tiny, lr = eta0 / n, batch P positions (multinomial counts), T steps, schedule
warmup 2% + cosine to 10%. Objective: final population excess loss (1/2m) sum_v p_v ||(W - W*) E_v||^2.
Widths nested (first n columns of one embedding draw). Common random numbers across lrs and widths.
Usage: python toy.py n lo_oct hi_oct npts seeds [tau] [T] [P]
"""
import sys
import numpy as np

B1, B2, EPS = 0.9, 0.95, 1e-12
V, M, NMAX = 1024, 16, 2048


def zipf(V, a=1.0, q=2.7):
    p = 1.0 / (np.arange(V) + 1 + q) ** a
    return p / p.sum()


def schedule(T, warm=0.02, floor=0.1):
    t = np.arange(1, T + 1)
    w = max(1, round(warm * T))
    lr = np.where(t <= w, t / w, floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * (t - w) / max(1, T - w))))
    return lr


MODE = "gauss"
OPT = __import__("os").environ.get("TOY_OPT", "adam")   # "sgd": momentum SGD on G/P (control without the sign nonlinearity)


def run(n, eta0s, seed, tau, T, P):
    p = zipf(V) if ZIPF else np.full(V, 1.0 / V)
    rng = np.random.default_rng(seed)
    if MODE == "gauss":   # Gaussian token embeddings, teacher W* in R^{m x n}: the task changes with n below V
        E = rng.standard_normal((V, NMAX))[:, :n]
        Ws = rng.standard_normal((M, NMAX))[:, :n] / np.sqrt(n)
    elif MODE == "gaussA":  # Gaussian embeddings, per-token targets a_v (target function width-independent)
        E = rng.standard_normal((V, NMAX))[:, :n]
        A = rng.standard_normal((M, V))
    else:                 # orthogonal embeddings E E^T = n I, per-token targets a_v: the task is width-independent
        A = rng.standard_normal((M, V))
        Q, _ = np.linalg.qr(np.random.default_rng(50_000 + seed + n).standard_normal((n, V)))
        E = np.sqrt(n) * Q.T
        Ws = A @ E / n
    if MODE != "gauss":
        resid = lambda W: W @ E.T - A[None]
    else:
        resid = lambda W: (W - Ws[None]) @ E.T
    drng = np.random.default_rng(10_000 + seed)        # data stream shared across widths and lrs
    L = len(eta0s)
    W = np.zeros((L, M, n))
    m1 = np.zeros_like(W)
    v2 = np.zeros_like(W)
    lrs = schedule(T)
    eta = np.asarray(eta0s)[:, None, None] / n
    for t in range(1, T + 1):
        cnt = drng.multinomial(P, p).astype(float)
        zeta = drng.standard_normal((M, V))
        R = resid(W)                                     # (L, M, V) residual mean per token
        Bm = cnt * R - np.sqrt(cnt) * tau * zeta[None]
        G = Bm @ E
        m1 = B1 * m1 + (1 - B1) * G
        v2 = B2 * v2 + (1 - B2) * G * G
        u = (m1 / (1 - B1**t)) / (np.sqrt(v2 / (1 - B2**t)) + EPS) if OPT == "adam" else m1 / (1 - B1**t) / P
        W -= eta * lrs[t - 1] * u
    R = resid(W)
    return 0.5 * np.einsum("lmv,v->l", R * R, p) / M


if __name__ == "__main__":
    MODE = sys.argv[9] if len(sys.argv) > 9 else "gauss"
    V = int(sys.argv[10]) if len(sys.argv) > 10 else V
    ZIPF = (sys.argv[11] == "zipf") if len(sys.argv) > 11 else True
    n = int(sys.argv[1])
    lo, hi, npts, seeds = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    tau = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    T = int(sys.argv[7]) if len(sys.argv) > 7 else 128
    P = int(sys.argv[8]) if len(sys.argv) > 8 else 256
    octs = np.linspace(lo, hi, npts)
    eta0s = 2.0**octs
    losses = np.stack([run(n, eta0s, s, tau, T, P) for s in range(seeds)])
    lm = np.log(losses).mean(0)
    i = int(np.argmin(lm))
    j = slice(max(0, i - 3), min(npts, i + 4))
    a, b, c = np.polyfit(octs[j], lm[j], 2)
    opt = -b / (2 * a)
    # per-seed optima (for an SE)
    ops = []
    for s in range(seeds):
        ls = np.log(losses[s])
        k = int(np.argmin(ls))
        jj = slice(max(0, k - 3), min(npts, k + 4))
        aa, bb, _ = np.polyfit(octs[jj], ls[jj], 2)
        ops.append(-bb / (2 * aa))
    ops = np.array(ops)
    edge = " EDGE" if i in (0, npts - 1) else ""
    print(f"[{MODE} V={V} {'zipf' if ZIPF else 'unif'}] n={n} tau={tau} T={T} P={P}: opt log2 eta0 = {opt:.3f} (per-seed mean {ops.mean():.3f} se {ops.std(ddof=1)/np.sqrt(seeds):.3f})"
          f" min loss {np.exp(lm[i]):.4g}{edge}")
    print("  curve:", " ".join(f"{o:.2f}:{np.exp(l):.4g}" for o, l in zip(octs, lm)), flush=True)
