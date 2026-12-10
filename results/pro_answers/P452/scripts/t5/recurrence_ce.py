"""P452 T5 item 4: counterexamples to feeding the damped recurrence CLT-size gradients. Seeds fixed.
CE-4a: model F (here u ~ U(-sqrt3, sqrt3), v_u = E u^2 = 1) plus a scalar q (zero init) entering f through
       q*<y-1, u-mean u>/n; q's step-2 gradient is chi_1 S_2/n. eps_alpha = n^-1/4 (regime c), eps_q = n^-1/8, q by
       sign-with-eps: n^(1/8) dq_2 / xi -> -t^2 chi1 v_u (engine, S_2 read at CLT size: order n^-3/8).
CE-4b: f = <w, Z^3>/n + B_n mean(w) + p (B'_n + mean(w)), w sign-trained; p's step-2 gradient / chi_1 =
       B'_n + t mean(sign(Z^3 + B_n)), and n^(1/6) t mean(sign(Z^3+B_n)) -> 2 phi(0) t (sqrt(n) B_n)^(1/3)."""
import numpy as np
from scipy.stats import norm
from model_tf import adam_q, A

t = 0.3


def ce4a(ns=(10 ** 4, 10 ** 5, 10 ** 6), seeds=12):
    chi1 = t * A - 1
    print("CE-4a: n^(1/8) dq2 / xi  vs  -t^2 chi1 v_u =", -t ** 2 * chi1)
    for n in ns:
        e, eq = n ** -0.25, n ** -0.125
        vals = []
        for s in range(seeds):
            rng = np.random.default_rng(800 + s)
            R, u = rng.standard_normal(n), np.sqrt(3) * (2 * rng.random(n) - 1)
            chi0 = np.mean(R) - 1                       # y0 = 1, f0 = mean(R)
            g0 = chi0 * np.mean(R * u)
            alpha1 = -t * g0 / (abs(g0) + e)
            c1 = -t * np.sign(chi0) * np.sign(R)
            y1 = 1 + alpha1 * u + c1
            chi1n = np.mean(R * y1) - 1                 # q1 = 0: q's step-1 gradient chi0*<y0-1,.> = 0
            gq1 = chi1n * np.mean((y1 - 1) * (u - u.mean()))
            dq2 = -t * adam_q([0.0, gq1], eq, 0.0, 0.0)
            vals.append(n ** 0.125 * dq2 / (np.sum(R * u) / np.sqrt(n)))
        print(f"  n={n:>7d}: median {np.median(vals):.4f}, range [{min(vals):.4f}, {max(vals):.4f}];"
              f" engine order n^-3/8 = {n ** -0.375:.2e} vs n^-1/8 = {n ** -0.125:.2e}")


def ce4b(ns=(10 ** 4, 10 ** 5, 10 ** 6), seeds=12):
    print("CE-4b: n^(1/6) mean(sign(Z^3 + B_n)) / (2 phi(0) (sqrt(n) B_n)^(1/3)) -> 1; sqrt(n)|B'_n| stays O(1)")
    for n in ns:
        r, bp = [], []
        for s in range(seeds):
            rng = np.random.default_rng(900 + s)
            Z, R, v, R2, v2 = rng.standard_normal((5, n))
            B, B2 = np.mean(R * v), np.mean(R2 * v2)
            m = np.mean(np.sign(Z ** 3 + B))
            r.append(n ** (1 / 6) * m / (2 * norm.pdf(0) * np.cbrt(np.sqrt(n) * B)))
            bp.append(n ** (1 / 6) * abs(m) / abs(B2))
        print(f"  n={n:>7d}: ratio median {np.median(r):.4f} range [{min(r):.3f}, {max(r):.3f}];"
              f" |mean sign| / |B'_n| median {np.median(bp) / n ** (1 / 6):.2f} (grows like n^(1/3))")


if __name__ == "__main__":
    ce4a()
    ce4b()
