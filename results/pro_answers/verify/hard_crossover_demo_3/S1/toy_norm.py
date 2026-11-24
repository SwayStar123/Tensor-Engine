"""Embedding-only toy for the norm-growth clocks (profile_law.py) at the demo's token counts.

A read W (m x n, std 1/sqrt(3n)) on fixed Gaussian token features x_u (RMS-normed), output RMS-normalised per token.
Cotangent at an occurrence of u: (I - qhat qhat^T)(mu + xi) / nu_u.  Sign step, lr_t = sched_t / n (lam = sched).
Top VS tokens exact (Poisson counts at P = 262144); the tail's gradient as white Gaussian entries of the same energy.
regime N: mu = 0, xi white.   regime S: xi = 0, mu a fixed vector (persistent, token-blind).
"""
import sys, json, math, numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.train import _schedule
from profile_law import run as clock
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy").astype(np.float64)
p = np.sort(p[p > 0] / p.sum())[::-1]
P, VS, m, T = 262144, 4096, 32, 64
TIMES = (4, 8, 16, 32, 64)
out = open("toy_norm.jsonl", "w")
for n in (256, 1024):
    for regime in "NS":
        acc = {t: [] for t in TIMES}
        for seed in range(3):
            rng = np.random.default_rng(100 * n + seed)
            X = rng.standard_normal((VS, n))
            X *= math.sqrt(n) / np.linalg.norm(X, axis=1, keepdims=True)
            W = rng.standard_normal((m, n)) / math.sqrt(3 * n)
            q0 = np.linalg.norm(X @ W.T, axis=1)
            mu = rng.standard_normal(m)
            ztail = rng.standard_normal(n)
            pt, mass_t, p2_t = p[VS:], p[VS:].sum(), (p[VS:] ** 2).sum()
            u = 0.0
            for t in range(T + 1):
                Q = X @ W.T
                qn = np.linalg.norm(Q, axis=1)
                nu2 = (qn / q0) ** 2
                if t in TIMES:
                    w = np.concatenate([1 / nu2, np.full(len(pt), 1 / (1 + u))])
                    acc[t].append((float((p * w).sum() / (p * p * w).sum()), float((p * p * w).sum() / (p ** 3 * w).sum()), float(nu2[0]), float(nu2[2000:].mean())))
                if t == T:
                    break
                lam = _schedule(t, 512, 0.02, 0.1)
                c = rng.poisson(P * p[:VS]).astype(np.float64)
                qh = Q / qn[:, None]
                if regime == "N":
                    eta = rng.standard_normal((VS, m)) * np.sqrt(c)[:, None]
                    tail = rng.standard_normal((m, n)) * math.sqrt(P * mass_t / (1 + u) * (1 - 1 / m))
                else:
                    eta = c[:, None] * mu[None, :]
                    tail = np.outer(mu, ztail) * math.sqrt((P * P * p2_t + P * mass_t) / (1 + u) * (1 - 1 / m))
                D = (eta - qh * (qh * eta).sum(1, keepdims=True)) / np.sqrt(nu2)[:, None]
                G = D.T @ X + tail
                W -= (lam / n) * np.sign(G)
                u += 3 * lam * lam / n
        ck = clock(regime, n, T)
        for t in TIMES:
            a = np.array(acc[t])
            rec = {"n": n, "regime": regime, "t": t, "toy_P_N": a[:, 0].mean(), "se": a[:, 0].std(ddof=1) / math.sqrt(len(a)), "clock_P_N": ck[t]["P_N"],
                   "toy_P_G": a[:, 1].mean(), "clock_P_G": ck[t]["P_G"], "toy_nu2_the": a[:, 2].mean(), "clock_nu2_the": ck[t]["nu2_top"][0],
                   "toy_nu2_tail": a[:, 3].mean(), "clock_uniform": 1 + sum(3 * _schedule(s, 512, 0.02, 0.1) ** 2 / n for s in range(t))}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"n {n} {regime} t={t:2d}: P_N toy {rec['toy_P_N']:7.0f}({rec['se']:.0f}) clock {rec['clock_P_N']:7.0f} | P_G toy {rec['toy_P_G']:6.1f} clock {rec['clock_P_G']:6.1f} | nu2[the] toy {rec['toy_nu2_the']:8.2f} clock {rec['clock_nu2_the']:8.2f} | nu2 tail toy {rec['toy_nu2_tail']:.3f} uniform part {rec['clock_uniform']:.3f}", flush=True)
