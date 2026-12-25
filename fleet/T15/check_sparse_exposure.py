"""F200-T15 check: the sparse-exposure law of a routed member selected with probability p (REPORT.md).

Numpy only. Each law is compared with a Monte Carlo of the process it describes; each comparison has a negative
control (a wrong law, or a process breaking a premise) that the same comparator must reject. Exit code 0 iff every
law passes and every control is rejected.
"""
import math
import sys

import numpy as np

BETA1, BETA2 = 0.9, 0.99
P, MU, SIGMA = 64, 0.3, 1.0            # positions per step, per-token gradient mean and noise (rho = 0.3)
COUNTS = (16.0, 4.0, 1.0, 0.25, 0.03, 0.003, 0.0002)     # c = P p, from dense to under one token per memory window
BURN, STEPS, CHAINS = 1500, 4000, 50000
FAILED = []


def law(c):
    """Closed forms at mean count c (p = c / P): live chance, E g, E g^2, per-step SNR."""
    p = c / P
    q = -math.expm1(P * math.log1p(-p))
    mean = p * MU
    second = c / P ** 2 * (SIGMA ** 2 + MU ** 2 * (1 - p + c))
    snr = c * MU ** 2 / (SIGMA ** 2 + (1 - p) * MU ** 2)
    return p, q, mean, second, snr


def operand_live(c, beta2=BETA2):
    """E[v | the member is live at this step] for a stationary EMA that also reads its zero gradients."""
    _, q, _, second, _ = law(c)
    return second * (beta2 + (1 - beta2) / q)


def burst():
    """A lone live step's total sign displacement per unit lr (eps -> 0, beta1 < sqrt(beta2))."""
    return (1 - BETA1) / math.sqrt(1 - BETA2) / (1 - BETA1 / math.sqrt(BETA2))


def fourth(c):
    """E g^4 by an exact sum over the binomial count (Gaussian tokens)."""
    p, total = c / P, 0.0
    for n in range(P + 1):
        pmf = math.comb(P, n) * p ** n * (1 - p) ** (P - n)
        total += pmf * (3 * n ** 2 * SIGMA ** 4 + 6 * n ** 3 * MU ** 2 * SIGMA ** 2 + n ** 4 * MU ** 4)
    return total / P ** 4


def amplification_live(c, positions):
    """E[(n / c)^-1/2 | n >= 1] for n ~ Binomial(positions, c / positions), summed exactly."""
    p = c / positions
    n = np.arange(1, positions + 1)
    log_pmf = (math.lgamma(positions + 1) - np.array([math.lgamma(k + 1) + math.lgamma(positions - k + 1) for k in n])
               + n * math.log(p) + (positions - n) * math.log1p(-p))
    pmf = np.exp(log_pmf)
    return float((pmf * np.sqrt(c / n)).sum() / pmf.sum())


def simulate(c, rng, lazy=False, clumped=False):
    """Scalar Adam chains on g = (1 / P) sum of the selected tokens' gradients. ``lazy``: moments step only when live
    (a sparse optimizer: breaks the zero-gradient premise). ``clumped``: all P positions select together (breaks
    independent selection)."""
    p = c / P
    m, v = np.zeros(CHAINS), np.zeros(CHAINS)
    acc = dict(g=0.0, g2=0.0, live=0.0, n_live=0.0, v_live=0.0, v=0.0, v2=0.0, drift=0.0)
    for step in range(BURN + STEPS):
        n = P * (rng.random(CHAINS) < p) if clumped else rng.binomial(P, p, CHAINS)
        g = (n * MU + np.sqrt(n) * SIGMA * rng.standard_normal(CHAINS)) / P
        live = n > 0
        if lazy:
            m = np.where(live, BETA1 * m + (1 - BETA1) * g, m)
            v = np.where(live, BETA2 * v + (1 - BETA2) * g * g, v)
            update = np.where(live, m / np.sqrt(np.maximum(v, 1e-300)), 0.0)
        else:
            m = BETA1 * m + (1 - BETA1) * g
            v = BETA2 * v + (1 - BETA2) * g * g
            update = m / np.sqrt(np.maximum(v, 1e-300))
        if step < BURN:
            continue
        acc["g"] += g.mean()
        acc["g2"] += (g * g).mean()
        acc["live"] += live.mean()
        acc["n_live"] += n.sum()
        acc["v_live"] += v[live].sum()
        acc["v"] += v.mean()
        acc["v2"] += (v * v).mean()
        acc["drift"] += update.mean()
    hits = acc["live"] * CHAINS
    return dict(g=acc["g"] / STEPS, g2=acc["g2"] / STEPS, q=acc["live"] / STEPS, n_live=acc["n_live"] / hits,
                v_live=acc["v_live"] / hits, v_rel_var=acc["v2"] / STEPS / (acc["v"] / STEPS) ** 2 - 1,
                drift=acc["drift"] / STEPS)


def agrees(name, measured, predicted, tol, expect=True):
    ok = abs(measured / predicted - 1) <= tol
    verdict = "ok" if ok == expect else "FAIL"
    kind = "law" if expect else "control (must be rejected)"
    print(f"  [{verdict}] {kind}: {name}: measured {measured:.5g}, predicted {predicted:.5g}, "
          f"ratio {measured / predicted:.4f}, tol {tol}")
    if ok != expect:
        FAILED.append(name)


def slope(xs, ys):
    return (math.log(ys[1]) - math.log(ys[0])) / (math.log(xs[1]) - math.log(xs[0]))


def main():
    rng = np.random.default_rng(15)
    runs = {}
    for c in COUNTS:
        runs[c] = simulate(c, rng)
        p, q, mean, second, snr = law(c)
        r = runs[c]
        print(f"c = {c:g} (p = {p:.3g}, q = {q:.4g}, q K2 = {q / (1 - BETA2):.3g}, per-step SNR = {snr:.3g})")
        sparse = q / (1 - BETA2) < 1
        loose = 0.08 if c < 0.01 else 0.03     # few live steps: Monte Carlo error
        agrees("live chance q = 1 - (1 - p)^P", r["q"], q, loose)
        agrees("own batch E[n | live] = c / q", r["n_live"], c / q, loose)
        agrees("E g = p mu", r["g"], mean, loose)
        agrees("E g^2 = (c / P^2)(sigma^2 + mu^2 (1 - p + c))", r["g2"], second, loose)
        agrees("operand E[v | live] = E g^2 (beta2 + (1 - beta2) / q)", r["v_live"], operand_live(c), loose)
        kappa = fourth(c) / second ** 2
        agrees("Var v / (E v)^2 = (1 - beta2) / (1 + beta2) (E g^4 / (E g^2)^2 - 1)", r["v_rel_var"],
               (1 - BETA2) / (1 + BETA2) * (kappa - 1), 0.15)
        if sparse:      # control: the dense reading (the operand is sqrt(E g^2), no memory factor)
            agrees("dense reading E[v | live] = E g^2 in the sparse regime", r["v_live"], second, loose, expect=False)
        assert snr < c / (1 - p)        # the structural SNR bound, any rho
    print("exponents of the operand sqrt(E[v | live]) in c at fixed P")
    dense = slope((4.0, 16.0), [math.sqrt(runs[c]["v_live"]) for c in (4.0, 16.0)])
    fast = slope((0.0002, 0.003), [math.sqrt(runs[c]["v_live"]) for c in (0.0002, 0.003)])
    law_dense = slope((4.0, 16.0), [math.sqrt(operand_live(c)) for c in (4.0, 16.0)])
    law_fast = slope((0.0002, 0.003), [math.sqrt(operand_live(c)) for c in (0.0002, 0.003)])
    print(f"  dense c 4..16: measured {dense:.3f}, law {law_dense:.3f} (1/2 noise-dominated, 1 signal-dominated)")
    print(f"  sparse-fast c 2e-4..3e-3: measured {fast:.3f}, law {law_fast:.3f} (limit 0: E^0 B^-1)")
    if abs(dense - law_dense) > 0.03 or abs(fast - law_fast) > 0.03 or fast > 0.15:
        FAILED.append("operand exponents")
    print("drift per step (lr = 1, eps = 0)")
    c = COUNTS[-1]
    _, q, mean, second, _ = law(c)
    sign = math.erf(MU / SIGMA / math.sqrt(2))
    agrees("sparse-fast drift = q G E sign(g_live)", runs[c]["drift"], q * burst() * sign, 0.10)
    agrees("slow-memory reading E g / sqrt(E g^2) in the sparse-fast regime", runs[c]["drift"],
           mean / math.sqrt(second), 0.10, expect=False)
    c = COUNTS[0]
    _, q, mean, second, _ = law(c)
    agrees("dense drift = E g / sqrt(E g^2)", runs[c]["drift"], mean / math.sqrt(second), 0.10)
    drift = slope((0.0002, 0.003), [runs[x]["drift"] for x in (0.0002, 0.003)])
    print(f"  sparse-fast drift exponent in c: measured {drift:.3f} (law 1; the dense noise-dominated law is 1/2)")
    if abs(drift - 1) > 0.1:
        FAILED.append("drift exponent")
    print("negative controls: processes breaking a premise, against the same laws")
    c = 0.03
    lazy = simulate(c, rng, lazy=True)
    agrees("lazy moments (no zero-gradient steps): operand law", lazy["v_live"], operand_live(c), 0.03, expect=False)
    c = 1.0
    clumped = simulate(c, rng, clumped=True)
    agrees("clumped selection (positions not independent): E g^2 law", clumped["g2"], law(c)[3], 0.03, expect=False)
    print("per-step reading: mean amplification A = E[(n / c)^-1/2 | live], exact binomial sum, P = 4096")
    for c in (8.0, 16.0, 32.0, 64.0):       # A = 1 + 3 (1 - p) / (8 c) + r, 0 <= r <= 1 / c^2 (checked, not proved)
        amplification, leading = amplification_live(c, 4096), 1 + 3 * (1 - c / 4096) / (8 * c)
        rest = amplification - leading
        ok = 0 <= rest <= 1 / c ** 2
        print(f"  [{'ok' if ok else 'FAIL'}] c = {c:g}: A = {amplification:.6f}, leading {leading:.6f}, "
              f"remainder c^2 = {rest * c * c:.3f}")
        if not ok:
            FAILED.append(f"amplification remainder at c = {c:g}")
    wrong = amplification_live(8.0, 4096) - (1 + 1 / (2 * 8.0))      # control: the coefficient 1/2 in place of 3/8
    print(f"  [{'ok' if not 0 <= wrong <= 1 / 64 else 'FAIL'}] control (must be rejected): coefficient 1/2 at c = 8: "
          f"remainder c^2 = {wrong * 64:.3f}")
    if 0 <= wrong <= 1 / 64:
        FAILED.append("amplification control")
    print("FAILED: " + ", ".join(FAILED) if FAILED else "ALL LAWS PASS, ALL CONTROLS REJECTED")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
