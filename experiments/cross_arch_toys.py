"""Deterministic numerical checks for cross_arch_constants.md and cross_arch_conversion.md (CPU, numpy, under a minute).

    python -m experiments.cross_arch_toys
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

LAM = np.exp(np.linspace(np.log(1e-7), 0.0, 3000))            # curvature grid, seven decades
DLOG = np.log(LAM[1]) - np.log(LAM[0])
CS = np.exp(np.linspace(np.log(1e-6), 0.0, 3000))             # rate grid up to the stability edge 1 / max(LAM)
T_QUAD, B_QUAD = 20000, 1.0
SEEDS = (0, 1, 2)


def _measures(alpha):
    return alpha * LAM ** alpha * DLOG, LAM * DLOG               # mu weights, nu weights (per-mode noise times lambda)


def risk(cs, alpha, T=T_QUAD, B=B_QUAD):
    mu_w, nu_w = _measures(alpha)
    r = 1 - cs[:, None] * LAM[None, :]
    decay = r ** (2 * T)
    return decay @ mu_w + (cs / B) * (((1 - decay) / (2 - cs[:, None] * LAM[None, :])) @ nu_w)


def best(alpha, B=B_QUAD):
    rs = risk(CS, alpha, B=B)
    i = rs.argmin()
    return CS[i], rs[i]


def exposure_law(alpha, frac):
    return frac ** (1 / (alpha + 1) - 0.5)


def exposure_ratio(alpha, frac):
    """Optimal base constant at exposure ``frac`` over the dense one (the sqrt(B_g) of the effective rate divided out)."""
    return best(alpha, B=B_QUAD * frac)[0] / best(alpha)[0] / np.sqrt(frac)


def phi(alpha, delta):
    return (np.exp(-alpha * delta) + alpha * np.exp(delta)) / (1 + alpha)


def regret_ratio(alpha, delta):
    c_star, r_star = best(alpha)
    return risk(np.array([c_star * np.exp(delta)]), alpha)[0] / r_star


def _adam(p, grad, state, lr, t, b1=0.9, b2=0.99, eps=1e-8):
    state[0] = b1 * state[0] + (1 - b1) * grad
    state[1] = b2 * state[1] + (1 - b2) * grad ** 2
    p -= lr * (state[0] / (1 - b1 ** t)) / (np.sqrt(state[1] / (1 - b2 ** t)) + eps)


def gate_run(c1, c2, c_g, gated, seed, d=32, T=400, B=16, noise=0.5, f2=1.0):
    """Terminal test loss of the two-group bilinear model; matrix lr c / d (fan-in rule), gate lr c_g; group 2 sees the
    first ``f2 * B`` samples of every batch (an expert's exposure)."""
    rng = np.random.default_rng(seed)
    W1s, W2s = rng.standard_normal((d, d)) / np.sqrt(d), rng.standard_normal((d, d)) / np.sqrt(d)
    W1, W2, g = np.zeros((d, d)), np.zeros((d, d)), np.ones(d)
    s1, s2, sg = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    for t in range(1, T + 1):
        x = rng.standard_normal((B, d))
        y1 = x @ W1s.T + noise * rng.standard_normal((B, d))
        y2 = x @ W2s.T + noise * rng.standard_normal((B, d))
        h1 = x @ W1.T
        n2 = int(round(f2 * B))
        e1, e2 = h1 * g - y1, x[:n2] @ W2.T - y2[:n2]
        _adam(W1, (e1 * g).T @ x / B, s1, c1 / d, t)
        _adam(W2, e2.T @ x[:n2] / n2, s2, c2 / d, t)
        if gated:
            _adam(g, (e1 * h1).mean(0), sg, c_g, t)
    xt = rng.standard_normal((4096, d))
    return np.mean(((xt @ W1.T) * g - xt @ W1s.T) ** 2) + np.mean((xt @ W2.T - xt @ W2s.T) ** 2)


def gate_loss(c1, c2, c_g, gated, f2=1.0, T=400):
    return float(np.mean([gate_run(c1, c2, c_g, gated, s, f2=f2, T=T) for s in SEEDS]))


def log_search(f, lo, hi, per_decade=12, refine=9):
    """Minimise ``f`` on a log grid of ``per_decade`` points per decade over [lo, hi], then on ``refine`` points over
    one coarse step either side of the coarse argmin. Returns (x, f(x), interior): interior is False when either
    argmin sits on its grid's edge."""
    coarse = np.exp(np.linspace(np.log(lo), np.log(hi), int(round(per_decade * np.log10(hi / lo))) + 1))
    fc = np.array([f(x) for x in coarse])
    i = int(fc.argmin())
    step = np.log(coarse[1] / coarse[0])
    fine = np.exp(np.linspace(np.log(coarse[i]) - step, np.log(coarse[i]) + step, refine))
    ff = np.array([f(x) for x in fine])
    j = int(ff.argmin())
    return float(fine[j]), float(ff[j]), 0 < i < len(coarse) - 1 and 0 < j < refine - 1


@lru_cache(maxsize=None)
def a_optimum():
    return log_search(lambda c: gate_loss(c, c, 0.0, False), 0.005, 1.0)


@lru_cache(maxsize=None)
def gated_optimum(c_g):
    """The gated group's own optimum (c1, loss, interior) at c2 = cA."""
    return log_search(lambda c: gate_loss(c, a_optimum()[0], c_g, True), 1e-4, 1.0)


def gate_toy(c_g):
    """A's shared optimum, then B with the gate at ``c_g``: zero-shot loss, the best global scalar (on both matched
    groups and the gate) and the per-group optimum. The two groups are independent (disjoint parameters, additive
    loss), so B's per-group optimum is the gated group's own search at c2 = cA."""
    cA, lossA, okA = a_optimum()
    zero = gate_loss(cA, cA, c_g, True)
    scalar, scalar_loss, okS = log_search(lambda s: gate_loss(s * cA, s * cA, s * c_g, True), 0.05, 2.0)
    c1, pergroup_loss, ok1 = gated_optimum(c_g)
    return dict(cA=cA, lossA=lossA, zero_shot=zero, scalar=scalar, scalar_loss=scalar_loss, pergroup=(c1, cA),
                pergroup_loss=pergroup_loss, interior=(okA, okS, ok1))


def duration_alpha(alpha):
    """alpha estimated from the dense group's optimum at T and 2T: c*_T ~ T^(-alpha/(alpha+1)) (an A-side sweep)."""
    c1, c2 = best(alpha)[0], CS[risk(CS, alpha, T=2 * T_QUAD).argmin()]
    p = np.log(c1 / c2) / np.log(2)
    return p / (1 - p)


def exposure_conversion(alpha, frac):
    """Regrets (exact risk) of the exposed group's zero-shot and converted base constants, the conversion using the
    A-estimated alpha; the risk's argument is the effective rate c sqrt(B_g), so a base constant c maps to c sqrt(frac)."""
    c_dense = best(alpha)[0]
    rs = risk(CS, alpha, B=B_QUAD * frac)
    opt = rs.min()
    at = lambda rho: risk(np.array([rho]), alpha, B=B_QUAD * frac)[0]
    converted = c_dense * np.sqrt(frac) * exposure_law(duration_alpha(alpha), frac)
    return dict(zero_shot=at(c_dense * np.sqrt(frac)) - opt, converted=at(converted) - opt, optimum=opt)


def gate_conversion(c_g):
    """Gate toy: the shared-mode sum rule c1 = cA - c_g (both groups move an output coordinate by E|.| = 0.8 per unit
    constant: the matrix by E|x| through its aligned sign step, the gate by E|y1| at the fit) against the gated group's
    own optimum at c2 = cA."""
    cA, lossA, _ = a_optimum()
    converted = max(cA - c_g, 1e-4)
    c1, opt, ok = gated_optimum(c_g)
    return dict(cA=cA, converted=converted, c1=c1, interior=ok,
                zero_shot=gate_loss(cA, cA, c_g, True) - opt, converted_regret=gate_loss(converted, cA, c_g, True) - opt)


@lru_cache(maxsize=None)
def adam_alpha():
    """The Adam toy's alpha from the dense group's optimum at T = 400 and 800 (the A-side two-horizon sweep)."""
    cA = a_optimum()[0]
    c_long = log_search(lambda c: gate_loss(c, c, 0.0, False, T=800), cA / 8, cA, per_decade=8)[0]
    p = np.log(cA / c_long) / np.log(2)
    return float(p / (1 - p))


def exposure_adam(f2):
    """Adam toy with group 2 at exposure f2: zero-shot (cA), the conversion cA f2^(1/(alpha+1) - 1/2) with alpha from
    `adam_alpha`, and group 2's own optimum."""
    cA, lossA, _ = a_optimum()
    converted = cA * exposure_law(adam_alpha(), f2)
    c2, opt, ok = log_search(lambda c: gate_loss(cA, c, 0.0, False, f2=f2), 0.005, 1.0, per_decade=8)
    return dict(cA=cA, converted=converted, c2=c2, interior=ok,
                zero_shot=gate_loss(cA, cA, 0.0, False, f2=f2) - opt,
                converted_regret=gate_loss(cA, converted, 0.0, False, f2=f2) - opt)


if __name__ == "__main__":
    for alpha in (0.5, 9 / 16, 1.0, 2.0):
        print(f"alpha={alpha:.4f}: " + "  ".join(
            f"k/N={f:.4f}: {exposure_ratio(alpha, f):.4f} (law {exposure_law(alpha, f):.4f})" for f in (0.5, 1 / 8, 1 / 32)))
    for alpha in (0.5, 1.0, 2.0):
        print(f"alpha={alpha}: " + "  ".join(
            f"d={d:+.1f}: {regret_ratio(alpha, d):.4f} (phi {phi(alpha, d):.4f})" for d in (-1.0, -0.5, 0.5, 1.0)))
    for c_g in (0.1, 0.3):
        r = gate_toy(c_g)
        print(f"gate c_g={c_g}: A c*={r['cA']:.3f} loss {r['lossA']:.4f}; zero-shot {r['zero_shot']:.4f} "
              f"(regret {r['zero_shot'] - r['pergroup_loss']:+.4f}); scalar s={r['scalar']:.2f} loss {r['scalar_loss']:.4f} "
              f"(regret {r['scalar_loss'] - r['pergroup_loss']:+.4f}); per-group ({r['pergroup'][0]:.4f}, {r['pergroup'][1]:.4f}) "
              f"loss {r['pergroup_loss']:.4f}; interior {r['interior']}")
    print("alpha-hat from the dense two-horizon sweep:", {a: round(duration_alpha(a), 3) for a in (0.5, 1.0, 2.0)})
    for alpha in (0.5, 2.0):
        print(f"exposure conversion alpha={alpha}: " + "  ".join(
            f"k/N={f:.4f}: zero-shot {r['zero_shot'] / r['optimum']:.4f} converted {r['converted'] / r['optimum']:.5f} (x optimum)"
            for f in (1 / 8, 1 / 32) for r in [exposure_conversion(alpha, f)]))
    for c_g in (0.03, 0.1):
        r = gate_conversion(c_g)
        print(f"gate conversion c_g={c_g}: converted c1 {r['converted']:.4f} vs optimum {r['c1']:.4f} (interior {r['interior']}); "
              f"regret zero-shot {r['zero_shot']:.5f} converted {r['converted_regret']:.5f}")
    r = exposure_adam(0.25)
    print(f"Adam toy alpha-hat {adam_alpha():.2f}; exposure f=1/4: converted c2 {r['converted']:.4f} vs optimum {r['c2']:.4f} (interior {r['interior']}); "
          f"regret zero-shot {r['zero_shot']:.5f} converted {r['converted_regret']:.5f}")
