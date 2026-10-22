"""Deterministic numerical checks for cross_arch_constants.md (CPU, numpy, under a minute).

    python -m experiments.cross_arch_toys
"""
from __future__ import annotations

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


def gate_run(c1, c2, c_g, gated, seed, d=32, T=400, B=16, noise=0.5):
    """Terminal test loss of the two-group bilinear model; matrix lr c / d (fan-in rule), gate lr c_g."""
    rng = np.random.default_rng(seed)
    W1s, W2s = rng.standard_normal((d, d)) / np.sqrt(d), rng.standard_normal((d, d)) / np.sqrt(d)
    W1, W2, g = np.zeros((d, d)), np.zeros((d, d)), np.ones(d)
    s1, s2, sg = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    for t in range(1, T + 1):
        x = rng.standard_normal((B, d))
        y1 = x @ W1s.T + noise * rng.standard_normal((B, d))
        y2 = x @ W2s.T + noise * rng.standard_normal((B, d))
        h1 = x @ W1.T
        e1, e2 = h1 * g - y1, x @ W2.T - y2
        _adam(W1, (e1 * g).T @ x / B, s1, c1 / d, t)
        _adam(W2, e2.T @ x / B, s2, c2 / d, t)
        if gated:
            _adam(g, (e1 * h1).mean(0), sg, c_g, t)
    xt = rng.standard_normal((4096, d))
    return np.mean(((xt @ W1.T) * g - xt @ W1s.T) ** 2) + np.mean((xt @ W2.T - xt @ W2s.T) ** 2)


def gate_loss(c1, c2, c_g, gated):
    return float(np.mean([gate_run(c1, c2, c_g, gated, s) for s in SEEDS]))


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


def gate_toy(c_g):
    """A's shared optimum, then B with the gate at ``c_g``: zero-shot loss, the best global scalar (on both matched
    groups and the gate) and the per-group optimum. The two groups are independent (disjoint parameters, additive
    loss), so B's per-group optimum is the gated group's own search at c2 = cA."""
    cA, lossA, okA = log_search(lambda c: gate_loss(c, c, 0.0, False), 0.005, 1.0)
    zero = gate_loss(cA, cA, c_g, True)
    scalar, scalar_loss, okS = log_search(lambda s: gate_loss(s * cA, s * cA, s * c_g, True), 0.05, 2.0)
    c1, pergroup_loss, ok1 = log_search(lambda c: gate_loss(c, cA, c_g, True), 1e-4, 1.0)
    return dict(cA=cA, lossA=lossA, zero_shot=zero, scalar=scalar, scalar_loss=scalar_loss, pergroup=(c1, cA),
                pergroup_loss=pergroup_loss, interior=(okA, okS, ok1))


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
