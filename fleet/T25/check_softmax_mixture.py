"""F200-T25 check: softmax row moments and their step change for masked correlated keys and top-k selection, as one
rule (a mixture of conditionally independent rows), against Monte Carlo, each with a negative control.

    python fleet/T25/check_softmax_mixture.py        (numpy only, ~30 s)

Rule (REPORT.md): given a mixing variable G the row's distinct scores are independent, class c (multiplicity c: c
colliding keys share one score) having kernel phi_l^(c)(t | G) = E[exp(l s - c t e^s) | G]. Then for distinct groups
    E prod_j x_j^(l_j) = E_G Gamma(L)^-1 int_0^inf t^(L-1) prod_j phi_(l_j)^(c_j) prod_rest phi_0^(c) dt,  x = e^s / Z.
(b) correlated keys: G = the shared score factor. (e) top-k: G = the selector's threshold (its (k+1)-th largest value).
"""
import math
import sys

import numpy as np

V = np.linspace(-26.0, 26.0, 833)       # t = e^v
T = np.exp(V)
PHI = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)))


def density(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def gamma_integral(L, F):
    y = np.exp(V * L) * F
    return float(np.sum((y[1:] + y[:-1]) * np.diff(V)) / 2.0) / math.gamma(L)


def row(s, w, classes):
    """(E sum p^2, E sum p^3, E sum p^4, E (sum p^2)^2, E |J d|^2 per unit variance of d) of one conditionally
    independent row: one group's score law is the nodes ``s`` with weights ``w``; ``classes`` = ((multiplicity, groups),)."""
    phi = {}
    for c, _ in classes:
        decay = np.exp(-c * T[None, :] * np.exp(s)[:, None])
        phi[c] = [(w * np.exp(l * s)) @ decay for l in range(5)]

    def rest(*taken):
        out = np.ones_like(T)
        for c, n in classes:
            out = out * phi[c][0] ** (n - taken.count(c))
        return out

    def one(a, j):          # E sum_g c^a x_g^j
        return sum(n * c ** a * gamma_integral(j, phi[c][j] * rest(c)) for c, n in classes)

    def two(a, b):          # E (sum_g c^a x_g^2)(sum_g c^b x_g^2)
        total = sum(n * c ** (a + b) * gamma_integral(4, phi[c][4] * rest(c)) for c, n in classes)
        for c, n in classes:
            for d, m in classes:
                pairs = n * (m - (c == d))
                if pairs:
                    total += pairs * c ** a * d ** b * gamma_integral(4, phi[c][2] * phi[d][2] * rest(c, d))
        return total

    # |J d|^2 = sum_i p_i^2 (d_i - p.d)^2, d constant on a group, i.i.d. unit over groups (a common part cancels)
    return np.array([one(1, 2), one(1, 3), one(1, 4), two(1, 1), one(1, 2) - 2 * one(2, 3) + two(1, 2)])


def mix(nodes, weights, law, classes):
    return sum(wt * row(*law(g), classes) for g, wt in zip(nodes, weights))


def relu_gaussian(mu, sigma, order=28, reach=9.0):
    """Nodes and weights of ReLU(mu + sigma z), z ~ N(0, 1): its atom at 0 and Gauss-Legendre past the kink."""
    lo = -mu / sigma
    hi = max(lo, 0.0) + reach
    x, wx = np.polynomial.legendre.leggauss(order)
    z = lo + (x + 1.0) * (hi - lo) / 2.0
    return np.concatenate([[0.0], mu + sigma * z]), np.concatenate([[float(PHI(lo))], wx * (hi - lo) / 2.0 * density(z)])


# ---- (b) masked keys of an indexer row: s_i = sum_h w_h ReLU(sqrt(rho) a_h + sqrt(1 - rho) z_hi) ----------------------
def indexer_law(w_row, rho):
    def law(a):
        heads = [relu_gaussian(math.sqrt(rho) * a_h, math.sqrt(1.0 - rho)) for a_h in a]
        s = w_row[0] * heads[0][0][:, None] + w_row[1] * heads[1][0][None, :]
        return s.ravel(), np.outer(heads[0][1], heads[1][1]).ravel()
    return law


def indexer_rule(w_row, rho, classes, order=14):
    if rho == 0.0:
        return row(*indexer_law(w_row, 0.0)((0.0, 0.0)), classes)
    x, wx = np.polynomial.hermite_e.hermegauss(order)
    wx = wx / wx.sum()
    nodes = [(a, b) for a in x for b in x]
    weights = [wa * wb for wa in wx for wb in wx]
    return mix(nodes, weights, indexer_law(w_row, rho), classes)


def statistics(scores, group, rng, eps=1e-4):
    """Per-row samples of the five statistics; the last is measured: |softmax(s + eps d) - softmax(s)|^2 / eps^2 with d
    one shared draw plus i.i.d. unit draws per group."""
    def softmax(x):
        e = np.exp(x - x.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    full = scores[:, group]
    p = softmax(full)
    p2 = (p ** 2).sum(axis=1)
    d = (rng.standard_normal(scores.shape) + rng.standard_normal((len(scores), 1)))[:, group]
    change = ((softmax(full + eps * d) - p) ** 2).sum(axis=1) / eps ** 2
    return np.stack([p2, (p ** 3).sum(axis=1), (p ** 4).sum(axis=1), p2 ** 2, change], axis=1)


def monte_carlo(draw, rows, rng, batch=200_000):
    total, square, done = 0.0, 0.0, 0
    while done < rows:
        x = draw(batch, rng)
        total, square, done = total + x.sum(axis=0), square + (x ** 2).sum(axis=0), done + batch
    mean = total / done
    return mean, np.sqrt((square / done - mean ** 2) / done)


def indexer_draw(w_row, rho, classes):
    sizes = [c for c, n in classes for _ in range(n)]
    group = np.repeat(np.arange(len(sizes)), sizes)

    def draw(batch, rng):
        a = rng.standard_normal((batch, 1, 2))
        z = rng.standard_normal((batch, len(sizes), 2))
        scores = np.maximum(math.sqrt(rho) * a + math.sqrt(1.0 - rho) * z, 0.0) @ np.asarray(w_row)
        return statistics(scores, group, rng)
    return draw


# ---- (e) top-k: softmax over the scores s = beta (r u + sqrt(1 - r^2) e) of the k keys with the largest selector u ---
def topk_rule(n, k, beta, r, order=40):
    x, wx = np.polynomial.legendre.leggauss(order)
    y, wy = np.polynomial.legendre.leggauss(3 * order)
    tau = -3.0 + (y + 1.0) * 3.75                       # the threshold's range, [-3, 4.5]
    cdf = PHI(tau)
    log_density = (math.lgamma(n + 1) - math.lgamma(n - k) - math.lgamma(k + 1)
                   + (n - k - 1) * np.log(cdf) + k * np.log1p(-cdf))
    weights = wy * 3.75 * np.exp(log_density) * density(tau)
    assert abs(weights.sum() - 1.0) < 1e-9, weights.sum()
    e, we = np.polynomial.hermite_e.hermegauss(order)
    we = we / we.sum()

    def law(threshold):
        u = threshold + (x + 1.0) * 5.0                 # the selected selector values, [tau, tau + 10]
        wu = wx * density(u)
        wu = wu / wu.sum()
        s = beta * (r * u[:, None] + math.sqrt(1.0 - r * r) * e[None, :])
        return s.ravel(), np.outer(wu, we).ravel()
    return mix(tau, weights, law, ((1, k),))


def topk_draw(n, k, beta, r):
    def draw(batch, rng):
        u = rng.standard_normal((batch, n))
        s = beta * (r * u + math.sqrt(1.0 - r * r) * rng.standard_normal((batch, n)))
        chosen = np.argpartition(-u, k - 1, axis=1)[:, :k]
        return statistics(np.take_along_axis(s, chosen, axis=1), np.arange(k), rng)
    return draw


NAMES = ("E sum p^2", "E sum p^3", "E sum p^4", "E (sum p^2)^2", "E |dp|^2 / var ds")
HIT, MISS = 4.0, 10.0       # standard errors: a rule's band, and the least a negative control must miss by
FD = 2e-3                   # the measured change's finite-difference relative error at eps = 1e-4 (O(eps |d|))


def compare(label, rule, mean, error, negative=False):
    z = np.abs(rule - mean) / (error + FD * np.abs(mean) * (np.arange(5) == 4) / HIT)
    ok = bool(z.max() > MISS) if negative else bool((z < HIT).all())
    print(f"\n{label}: {'negative control, must miss' if negative else 'rule, must hit'} -> {'ok' if ok else 'FAILED'}")
    for name, a, b, c, d in zip(NAMES, rule, mean, error, z):
        print(f"  {name:20s} rule {a:.6f}  mc {b:.6f} +- {c:.1e}  |z| {d:6.1f}")
    return ok


def main():
    rng = np.random.default_rng(20261225)
    rows = 2_000_000
    ok = []

    w_row, rho, distinct = (2.0, -1.5), 0.4, ((1, 12),)
    mc = monte_carlo(indexer_draw(w_row, rho, distinct), rows, rng)
    ok.append(compare("(b) 12 masked keys, pair correlation 0.4", indexer_rule(w_row, rho, distinct), *mc))
    ok.append(compare("(b) the rho = 0 rule on the rho = 0.4 rows", indexer_rule(w_row, 0.0, distinct), *mc, negative=True))
    mc0 = monte_carlo(indexer_draw(w_row, 0.0, distinct), rows, rng)
    ok.append(compare("(b) the rho = 0 rule on rho = 0 rows", indexer_rule(w_row, 0.0, distinct), *mc0))

    collided = ((3, 1), (2, 1), (1, 7))         # 12 keys over 9 tokens: one token three times, one twice
    mc = monte_carlo(indexer_draw(w_row, rho, collided), rows, rng)
    ok.append(compare("(b) token collisions (3, 2, 1 x 7), rho 0.4 between tokens", indexer_rule(w_row, rho, collided), *mc))
    ok.append(compare("(b) the collision-free rule on the collided rows", indexer_rule(w_row, rho, distinct), *mc,
                      negative=True))

    n, k, beta = 32, 6, 1.5
    independent = topk_rule(n, k, beta, 0.0)
    for r in (0.0, 0.6, 1.0):
        mc = monte_carlo(topk_draw(n, k, beta, r), rows, rng)
        ok.append(compare(f"(e) top-{k} of {n}, selector-score correlation {r}", topk_rule(n, k, beta, r), *mc))
        if r:
            ok.append(compare(f"(e) the independent-selection rule at correlation {r}", independent, *mc, negative=True))
    print("\nALL OK" if all(ok) else "\nFAILED")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
