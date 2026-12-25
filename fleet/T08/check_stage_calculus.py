"""F200-T08: numpy check of the stage calculus (REPORT.md) on executed compositions at a frozen parameter.

g_t = a mu + xi_t, xi iid N(0, 1). Each case compares a composition's measured mean response or long-run covariance
with the stage laws' prediction; a control violates one law's condition and must miss. Exit 0 iff every verdict holds.
"""
import math
import sys

import numpy as np

RNG = np.random.default_rng(20261225)
ROWS = []


def verdict(name, law, measured, predicted, se, *, holds):
    """A positive case passes within 5 Monte Carlo SE; a control must miss by 10."""
    gap = measured - predicted
    ok = abs(gap) <= 5 * se if holds else abs(gap) >= 10 * se
    ROWS.append((name, law, measured, predicted, gap, se, "law holds" if holds else "control: must miss", ok))


def remainder(name, chi, product, n_eff):
    """L4's remainder: the relative gap to the product is c / n_eff, c of order one (not derived); n_eff < 10 is the
    control (state not concentrated) and must miss by more than 10%."""
    gap = chi.mean() / product - 1
    c = gap * n_eff
    control = n_eff < 10
    ok = abs(gap) > 0.1 if control else abs(c) < 4 + 5 * se(chi) / product * n_eff
    ROWS.append((f"{name} (n_eff {n_eff:.0f}, gap x n_eff {c:+.2f})", "L4", chi.mean(), product, chi.mean() - product,
                 se(chi), "control: must miss" if control else "gap = O(1 / n_eff)", ok))


def ema_taps(beta, n=4000):
    return (1 - beta) * beta ** np.arange(n)


def autocorrelation(taps):
    full = np.correlate(taps, taps, "full")
    return full / full.max()        # rho_j, j = -(n-1) .. n-1


def filtered_sign(beta_outer, beta1, beta2, a, steps, coords, window=None):
    """u = sign(EMA_outer(sign(beta1 m + (1 - beta1) g))), m = EMA_beta2(g) (Lion's argument; beta_outer None: Lion).
    Returns the mean response (antithetic in a, common noise) and, at a = 0, the long-run covariance of u."""
    m = np.zeros((2, coords))
    y = np.zeros((2, coords))
    shift = np.array([[a], [-a]])
    burn = steps // 4
    total = np.zeros(coords)
    sums, acc = [], np.zeros(coords)
    for t in range(steps):
        g = RNG.standard_normal(coords) + shift
        m = beta2 * m + (1 - beta2) * g
        u = np.sign(beta1 * m + (1 - beta1) * g)
        if beta_outer is not None:
            y = beta_outer * y + (1 - beta_outer) * u
            u = np.sign(y)
        if t >= burn:
            total += (u[0] - u[1]) / (2 * a)
            if window:
                acc += u[0]
                if (t - burn + 1) % window == 0:
                    sums.append(acc)
                    acc = np.zeros(coords)
    chi = total / (steps - burn)
    gamma = np.var(np.stack(sums), axis=0) / window if window else None
    return chi, gamma


def se(x):
    return float(np.std(x) / math.sqrt(x.size))


def lion():
    """L1 then L2: one convolved filter, then a degree-0 entrywise map of a Gaussian state."""
    beta1, beta2 = 0.9, 0.95
    taps = beta1 * ema_taps(beta2)
    taps[0] += 1 - beta1
    s = math.sqrt((taps ** 2).sum())
    rho = autocorrelation(taps)
    chi, _ = filtered_sign(None, beta1, beta2, 0.02 * s, 3000, 20000)
    verdict("Lion mean response", "L1+L2", chi.mean(), taps.sum() * math.sqrt(2 / math.pi) / s, se(chi), holds=True)
    # covariance at a = 0: tiny a keeps the antithetic pair's first chain at the null to O(a^2)
    _, gamma = filtered_sign(None, beta1, beta2, 1e-9, 200 * 400 + 400 * 100 // 3, 4000, window=400)
    lags = np.abs(np.arange(rho.size) - rho.size // 2)
    weight = np.clip(1 - lags / 400, 0, None)       # Var(window sum) / W = sum_j (1 - |j| / W) C_j, exactly
    arcsine = (2 / math.pi) * (weight * np.arcsin(rho)).sum()
    verdict("Lion long-run covariance (window 400)", "L2 (arcsine)", gamma.mean(), arcsine, se(gamma), holds=True)
    linear = (weight * rho).sum()       # the linear stage's Gamma / Var, wrongly carried through the sign
    verdict("  same, linear Gamma/Var carried through sign", "control", gamma.mean(), linear, se(gamma), holds=False)
    lower = (2 / math.pi) * linear
    ROWS.append(("  Mehler sandwich lower <= Gamma <= upper", "L2", gamma.mean(), lower, linear, 0.0, "bounds",
                 lower <= gamma.mean() <= linear))


def sign_of_filtered_sign():
    """Two nonlinear stages: the responses multiply iff the filter between them Gaussianises the interface."""
    for beta, holds in ((0.98, True), (0.0, False)):
        s_mid = math.sqrt((1 - beta) / (1 + beta))      # std of EMA(sign(g)) at a = 0
        chi, _ = filtered_sign(beta, 0.0, 0.0, 0.01 * s_mid, 6000, 20000)
        product = math.sqrt(2 / math.pi) * math.sqrt(2 / math.pi) / s_mid
        verdict(f"sign(EMA_{beta}(sign g)) mean response", "L2*L1*L2", chi.mean(), product, se(chi), holds=holds)


def polar(x):
    u, _, vt = np.linalg.svd(x, full_matrices=False)
    return u @ vt


def newton_schulz(x, iterations=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = x / np.linalg.norm(x, axis=(-2, -1), keepdims=True)
    for _ in range(iterations):
        gram = x @ np.swapaxes(x, -1, -2)
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x


def balance(x, iterations=11):
    for k in range(iterations):
        axis = -1 if k % 2 == 0 else -2
        x = x / np.sqrt((x ** 2).mean(axis=axis, keepdims=True))
    return x


def stein(q, r):
    """(1/N) tr E DQ at unit noise, by Stein's identity: E<Q(R), R> / N, per draw."""
    return (q * r).sum(axis=(-2, -1)) / r[0].size


def rescalers():
    """L3: U = Q / RMS(Q). Exact where RMS(Q) is constant; else the gap is Cov(1/RMS, <Q, R>), shrinking with size."""
    for label, direction, sizes in (("exact polar", polar, ((12, 16),)),
                                    ("quintic NS", newton_schulz, ((6, 8), (12, 16), (24, 32), (48, 64)))):
        gaps = []
        for n, m in sizes:
            r = RNG.standard_normal((20000 if n < 40 else 6000, n, m))
            q = direction(r)
            scale = 1 / np.sqrt((q ** 2).mean(axis=(-2, -1)))
            whole = stein(q * scale[:, None, None], r)
            product = scale.mean() * stein(q, r).mean()
            gaps.append((whole.mean() - product) / product)
            if label == "exact polar":
                verdict(f"muon_rms({label}) {n}x{m}", "L3 exact", whole.mean(), product, 1e-12, holds=True)
        if len(gaps) > 1:
            names = ", ".join(f"{n}x{m}: {g:+.2e}" for (n, m), g in zip(sizes, gaps))
            ROWS.append((f"muon_rms({label}) relative gap {names}", "L3", gaps[-1], 0.0, gaps[-1], 0.0,
                         "shrinks with size", all(abs(x) > 2 * abs(y) for x, y in zip(gaps, gaps[2:]))
                         and abs(gaps[-1]) < 2e-3))
    for n, m in ((8, 12), (32, 48), (128, 192)):
        r = RNG.standard_normal((4000, n, m))
        whole = stein(balance(r), r)
        rows = np.sqrt(m) / np.linalg.norm(r, axis=-1)
        first = rows.mean() * (1 - 1 / m)       # the first stage alone (Euler: E[x . grad(1/|x|)] = -E[1/|x|])
        ROWS.append((f"Balanced {n}x{m}: whole vs its first row stage", "L3", whole.mean(), first,
                     whole.mean() - first, se(whole), "gap = later stages, O(1/n)",
                     abs(whole.mean() - first) < 1.5 / n))


def pooled_second_moment():
    """L4: U = M / sqrt(V), V an EMA of the block mean of g^2. The product E[V^-1/2] E[M] holds as V concentrates
    (n_eff = pool (1 + beta2) / (1 - beta2)); an entry's own fast V is the control (Adam's skew, not a product)."""
    a, steps, chains = 0.05, 1500, 400
    for pool, beta2 in ((1, 0.5), (16, 0.9), (256, 0.5), (1, 0.999)):
        v = np.ones((2, chains, pool))
        shift = np.array([a, -a])[:, None, None]
        chi, inv = [], []
        for t in range(steps):
            g = RNG.standard_normal((chains, pool)) + shift
            v = beta2 * v + (1 - beta2) * (g ** 2).mean(axis=-1, keepdims=True)
            if t >= 100:
                u = g / np.sqrt(v)
                chi.append(((u[0] - u[1]) / (2 * a)).mean(axis=-1))
                inv.append((v[0] ** -0.5).mean(axis=-1))
        chi, inv = np.mean(chi, axis=0), np.mean(inv, axis=0)
        n_eff = pool * (1 + beta2) / (1 - beta2)
        remainder(f"moment-RMS pool {pool}, beta2 {beta2}", chi, inv.mean(), n_eff)


def root_inverse(x, power):
    w, q = np.linalg.eigh(x)
    return (q * w[..., None, :] ** -power) @ np.swapaxes(q, -1, -2)


def shampoo():
    """L4 on matrices: U = L^-1/4 G R^-1/4, L, R EMAs of G G^T, G^T G."""
    n, m, a, steps, chains = 8, 12, 0.05, 500, 300
    mu = RNG.standard_normal((n, m))
    for beta2 in (0.3, 0.9, 0.99):
        left = np.broadcast_to(m * np.eye(n), (2, chains, n, n)).copy()
        right = np.broadcast_to(n * np.eye(m), (2, chains, m, m)).copy()
        shift = np.array([a, -a])[:, None, None, None] * mu
        chi, pl, pr = [], 0, 0
        for t in range(steps):
            g = RNG.standard_normal((chains, n, m)) + shift
            left = beta2 * left + (1 - beta2) * g @ np.swapaxes(g, -1, -2)
            right = beta2 * right + (1 - beta2) * np.swapaxes(g, -1, -2) @ g
            if t >= 200:
                li, ri = root_inverse(left, 0.25), root_inverse(right, 0.25)
                u = li @ g @ ri
                chi.append(((u[0] - u[1]) * mu).sum(axis=(-2, -1)) / (2 * a * (mu ** 2).sum()))
                pl, pr = pl + li[0].mean(axis=0), pr + ri[0].mean(axis=0)
        chi = np.mean(chi, axis=0)
        count = steps - 200
        product = ((pl / count) @ mu @ (pr / count) * mu).sum() / (mu ** 2).sum()
        remainder(f"Shampoo {n}x{m}, beta2 {beta2}", chi, product, (1 + beta2) / (1 - beta2))


def main():
    lion()
    sign_of_filtered_sign()
    rescalers()
    pooled_second_moment()
    shampoo()
    for name, law, measured, predicted, gap, err, kind, ok in ROWS:
        print(f"{'ok  ' if ok else 'FAIL'} {name:<58} {law:<12} measured {measured:+.5f} predicted {predicted:+.5f} "
              f"gap {gap:+.2e} se {err:.1e}  [{kind}]")
    failed = sum(not row[-1] for row in ROWS)
    print(f"{len(ROWS) - failed} / {len(ROWS)} verdicts hold")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
