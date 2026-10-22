"""Deterministic numerical checks for cross_arch_constants.md."""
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


def gate_runs(c1, c2, c_g, gated, seeds=SEEDS, d=32, T=400, B=16, noise=0.5, f2=1.0):
    """Terminal test losses of the two-group bilinear model y1 = diag(g) W1 x, y2 = W2 x, shape (grid, seeds): ``c1``,
    ``c2``, ``c_g`` broadcast to one leading grid axis (a seed's data stream does not depend on the constants, so the
    grid shares it exactly). Matrix lr c / d (fan-in rule), gate lr c_g; group 2 sees the first ``f2 * B`` samples."""
    c1, c2, c_g = np.broadcast_arrays(np.atleast_1d(np.asarray(c1, float)), np.asarray(c2, float),
                                      np.asarray(c_g, float))
    G, S = c1.shape[0], len(seeds)
    n2 = int(round(f2 * B))
    if not 1 <= n2 <= B:
        raise ValueError(f"exposure {f2} gives {n2} of {B} samples")
    rngs = [np.random.default_rng(seed) for seed in seeds]
    W1s = np.stack([rng.standard_normal((d, d)) / np.sqrt(d) for rng in rngs])
    W2s = np.stack([rng.standard_normal((d, d)) / np.sqrt(d) for rng in rngs])
    W1, W2, g = np.zeros((G, S, d, d)), np.zeros((G, S, d, d)), np.ones((G, S, d))
    s1, s2, sg = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    lr1, lr2, lrg = (c1 / d)[:, None, None, None], (c2 / d)[:, None, None, None], c_g[:, None, None]
    for t in range(1, T + 1):
        x = np.stack([rng.standard_normal((B, d)) for rng in rngs])                      # (S, B, d)
        y1 = x @ W1s.transpose(0, 2, 1) + noise * np.stack([rng.standard_normal((B, d)) for rng in rngs])
        y2 = x @ W2s.transpose(0, 2, 1) + noise * np.stack([rng.standard_normal((B, d)) for rng in rngs])
        xT, x2 = x.transpose(0, 2, 1)[None], x[:, :n2]                                 # (1, S, d, B), (S, n2, d)
        h1 = (W1 @ xT).transpose(0, 1, 3, 2)                                          # (G, S, B, d)
        e1 = h1 * g[:, :, None, :] - y1
        e2 = (W2 @ x2.transpose(0, 2, 1)[None]).transpose(0, 1, 3, 2) - y2[:, :n2]
        _adam(W1, (e1 * g[:, :, None, :]).transpose(0, 1, 3, 2) @ x[None] / B, s1, lr1, t)
        _adam(W2, e2.transpose(0, 1, 3, 2) @ x2[None] / n2, s2, lr2, t)
        if gated:
            _adam(g, (e1 * h1).mean(2), sg, lrg, t)
    xt = np.stack([rng.standard_normal((4096, d)) for rng in rngs])
    xtT = xt.transpose(0, 2, 1)[None]
    r1 = (W1 @ xtT).transpose(0, 1, 3, 2) * g[:, :, None, :] - xt @ W1s.transpose(0, 2, 1)
    r2 = (W2 @ xtT).transpose(0, 1, 3, 2) - xt @ W2s.transpose(0, 2, 1)
    return (r1 ** 2).mean((2, 3)) + (r2 ** 2).mean((2, 3))


def gate_losses(c1, c2, c_g, gated, f2=1.0, T=400):
    """Seed-averaged `gate_runs`."""
    return gate_runs(c1, c2, c_g, gated, f2=f2, T=T).mean(1)


def gate_loss(c1, c2, c_g, gated, f2=1.0, T=400):
    return float(gate_losses(c1, c2, c_g, gated, f2=f2, T=T)[0])


def log_search(f, lo, hi, per_decade=12, refine=9):
    """Two-stage logarithmic search of a grid-vectorised ``f``; the flag reports whether both argmins are interior."""
    coarse = np.exp(np.linspace(np.log(lo), np.log(hi), int(round(per_decade * np.log10(hi / lo))) + 1))
    fc = np.asarray(f(coarse))
    i = int(fc.argmin())
    step = np.log(coarse[1] / coarse[0])
    fine = np.exp(np.linspace(np.log(coarse[i]) - step, np.log(coarse[i]) + step, refine))
    ff = np.asarray(f(fine))
    j = int(ff.argmin())
    bracketed = 0 < i < len(coarse) - 1 and 0 < j < refine - 1
    return float(fine[j]), float(ff[j]), bracketed


@lru_cache(maxsize=None)
def a_optimum(per_decade=12):
    """A's shared optimum (both groups at one constant, no gate)."""
    return log_search(lambda c: gate_losses(c, c, 0.0, False), 0.005, 1.0, per_decade)


@lru_cache(maxsize=None)
def gated_optimum(c_g, per_decade=12):
    """The gated group's own optimum (c1, loss, bracketed) at c2 = cA."""
    return log_search(lambda c: gate_losses(c, a_optimum(per_decade)[0], c_g, True), 1e-4, 0.1, per_decade)


@lru_cache(maxsize=None)
def gate_toy(c_g, per_decade=12):
    """A's shared optimum, then B with the gate at ``c_g``: zero-shot loss, the best global scalar (on both matched
    groups and the gate) and the per-group optimum. The two groups are independent (disjoint parameters, additive
    loss), so B's per-group optimum is the gated group's own search at c2 = cA."""
    cA, lossA, a_bracketed = a_optimum(per_decade)
    zero = gate_loss(cA, cA, c_g, True)
    scalar, scalar_loss, s_bracketed = log_search(lambda s: gate_losses(s * cA, s * cA, s * c_g, True), 0.05, 2.0,
                                                  per_decade)
    c1, pergroup_loss, c1_bracketed = gated_optimum(c_g, per_decade)
    return dict(cA=cA, lossA=lossA, zero_shot=zero, scalar=scalar, scalar_loss=scalar_loss, pergroup=(c1, cA),
                pergroup_loss=pergroup_loss, bracketed=(a_bracketed, s_bracketed, c1_bracketed))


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
              f"loss {r['pergroup_loss']:.4f}; bracketed {r['bracketed']}")
