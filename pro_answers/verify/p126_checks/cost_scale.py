"""Arithmetic for the κ lead: the answer's (47)/(99) cost constants, the head-law (fresh covariance-state) multilevel
cost at the tiny models and the demo, and the cost exponent of a coupled-particle multilevel inside #291's
`LimitModel` (V x V weight matrices: cost ~ n^2 per level, against level variance ~ n^-2)."""
import math
from common import check, summary


def geo(beta, gamma=1.0):
    """p_k = (1-q) q^(k-1), q = 2^-r, r = (beta+gamma)/2: (sum v_k/p_k / V, sum p_k c_k / C), v_k = V 2^-beta(k-1),
    c_k = C 2^gamma(k-1); both finite iff gamma < r < beta."""
    r = (beta + gamma) / 2
    q = 2 ** -r
    return r, 1 / ((1 - q) * (1 - 2 ** (r - beta))), (1 - q) / (1 - 2 ** (gamma - r))


r, var_c, cost_c = geo(1.5)
check("(47) r = 5/4: sum v/p = 10.84495569 V, sum p c = 3.642606754 C", abs(var_c - 10.84495569) < 1e-7 and
      abs(cost_c - 3.642606754) < 1e-8, f"{var_c:.8f}, {cost_c:.9f}")
ev = 1 + 4 * cost_c
check("(99) evaluations per stage per replica 15.57042702 n0; R = 32: 498.2536645 n0", abs(ev - 15.57042702) < 1e-7
      and abs(32 * ev - 498.2536645) < 1e-6, f"{ev:.8f}, {32 * ev:.7f}")
check("§8.2 tiny 8 stages 3986.03 n0; demo 24 stages 11958.09 n0", abs(8 * 32 * ev - 3986.03) < 0.01 and
      abs(24 * 32 * ev - 11958.09) < 0.01, f"{8 * 32 * ev:.2f}, {24 * 32 * ev:.2f}")
_, _, cost2 = geo(2.0)
check("§8.2 beta = 2, r = 3/2: 9.82843 n0", abs(1 + 4 * cost2 - 9.82843) < 1e-5, f"{1 + 4 * cost2:.5f}")

# variance x cost envelope constant sum v/p * sum p c as the cost exponent approaches the variance exponent
for beta, gamma in ((2.0, 1.0), (1.5, 1.0), (2.0, 1.5), (2.0, 1.9), (2.0, 1.99)):
    r, a, b = geo(beta, gamma)
    print(f"   beta {beta}, gamma {gamma}: r {r:.3f}, (sum v/p)(sum p c) = {a * b:.1f}  (diverges as gamma -> beta)")
print("   beta = gamma = 2 (smooth coupled particles in a V x V LimitModel): sum_k sqrt(v_k c_k) = sum_k const = inf, "
      "so no level law gives finite variance and finite expected cost (Cauchy-Schwarz, as (85))")

# head-law multilevel: per head forward MACs with sampled values, joint train + held-out rows (P122 report: M x 2)
for name, B, T, L, att in (("tiny", 4, 32, 4, 4), ("demo", 2, 256, 12, 3)):
    d, M = 8, 2 * B * T
    mac = 4 * M * M * d + B * T * (T + 1) * d
    for beta, n0 in ((2.0, 16), (1.5, 16), (1.5, 64)):
        _, _, cc = geo(beta)
        e = (1 + 4 * cc) * n0
        fwd = 32 * att * e * mac
        eig = 32 * 4 * L * 10 * M ** 3        # 4 paths per replica (base + fine + 2 coarse), one eigh per stage
        print(f"   {name}: M = {M}, per-head MAC {mac:.3g}; beta {beta}, n0 {n0}: E heads/stage/replica {e:.1f}; "
              f"R = 32 forward attention MACs {fwd:.3g} (x {att} attention blocks), eigh ~{eig:.3g} flops")
summary()
