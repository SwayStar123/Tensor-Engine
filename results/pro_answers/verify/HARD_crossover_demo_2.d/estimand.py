"""Focus 3, parts A and B.
A: E[d'S^2 d / d'S d], d ~ N(0, Gamma) (answer T3.1) by my own quadrature, by PR #418's `effective_positions.gaussian`
   (P300 (9)), by Monte Carlo over d, and by a direct sign step U = sign(d X) on Gaussian inputs with Gram S.
   Controls that must miss: the ratio of expectations, and the same integral with Gamma = I.
B: two target laws with the same per-token collision beta_v and different cross-token matrix K (answer T3.3's claim).
PR #418's `collisions(..., targets=)` on each law's target marginal, beside it.
Usage: estimand.py A|B   (PR418 = path of a checkout of PR #418)"""
import os
import sys

import numpy as np
from scipy.integrate import quad


def integral(s, gamma):
    root = np.linalg.cholesky(gamma + 1e-14 * np.trace(gamma) * np.eye(len(gamma)))
    lam, w = np.linalg.eigh(root.T @ s @ root)
    lam = np.clip(lam, 0, None)
    a = np.einsum("ik,ij,jk->k", w, root.T @ s @ s @ root, w)
    f = lambda y: (lambda t: t * np.exp(-0.5 * np.log1p(2 * t * lam).sum()) * (a / (1 + 2 * t * lam)).sum())(np.exp(y))
    return quad(f, -40, 40, limit=400, epsabs=0, epsrel=1e-10)[0]


def monte_carlo(s, gamma, rng, draws=400_000):
    d = rng.multivariate_normal(np.zeros(len(s)), gamma, size=draws, method="eigh")
    sd = d @ s
    r = (sd * sd).sum(1) / (sd * d).sum(1)
    return r.mean(), r.std(ddof=1) / np.sqrt(draws)


def sign_step(s, gamma, rng, n=48, m=64, reps=600):
    """1/P_eff * tr S read off the executed action of U = sign(G), G = d X: A^2 = n<s>(1 + (2/pi)(n - 1) / P_eff)."""
    t = len(s)
    ls = np.linalg.cholesky(s + 1e-12 * np.trace(s) * np.eye(t))
    out = []
    for _ in range(reps):
        x = ls @ rng.standard_normal((t, n))
        d = rng.multivariate_normal(np.zeros(t), gamma, size=m, method="eigh")
        u = np.sign(d @ x)
        out.append(((u @ x.T) ** 2).mean())                     # the tested use is uniform over the batch's own uses
    a2 = np.mean(out)
    se = np.std(out, ddof=1) / np.sqrt(reps)
    mean_s = np.trace(s) / t
    scale = np.trace(s) / ((2 / np.pi) * (n - 1) * n * mean_s)
    return (a2 - n * mean_s) * scale, se * scale


def part_a():
    sys.path.insert(0, os.environ["PR418"])
    from tensor_engine import effective_positions
    print("case            quadrature   PR#418 gaussian   MC over d (z)        sign step, in-batch (z)    "
          "control: ratio of expectations (z)   control: Gamma = I (z)")
    for seed in range(4):
        rng = np.random.default_rng(seed)
        t = 12
        for label, rank_s, rank_g in (("full/full", t, t), ("rank3/full", 3, t), ("full/rank2", t, 2)):
            b = rng.standard_normal((t, rank_s)) * rng.gamma(1.0, size=rank_s)
            c = rng.standard_normal((t, rank_g)) + 0.8 * rng.standard_normal((1, rank_g))
            s, gamma = b @ b.T, c @ c.T
            exact = integral(s, gamma)
            pr = effective_positions.gaussian(s, gamma).inverse * np.trace(s)
            mc, se = monte_carlo(s, gamma, rng)
            roe = np.trace(s @ s @ gamma) / np.trace(s @ gamma)
            white = integral(s, np.eye(t))
            row = f"s{seed} {label:11s} {exact:10.5f}  {pr:10.5f}        {mc:9.5f} ({(mc - exact) / se:+.1f})"
            if rank_g == t:
                st, st_se = sign_step(s, gamma, rng)
                row += f"   {st:9.5f} ({(st - exact) / st_se:+.1f})"
            else:
                row += "   " + " " * 16
            print(row + f"          {roe:9.5f} ({(roe - exact) / se:+.0f})              {white:9.5f} ({(white - exact) / se:+.0f})",
                  flush=True)


def part_b():
    """Tokens Zipf(1.1) over V = 64; P = 65,536 uses. Law 'shared': every token has the same successor law q0. Law
    'rotated': token u's successor law is q0 cyclically shifted by u. beta_v = sum q0^2 for every v in both."""
    v, total = 64, 65_536
    p = 1 / np.arange(1, v + 1) ** 1.1
    p /= p.sum()
    q0 = 1 / np.arange(1, v + 1) ** 1.1
    q0 /= q0.sum()
    laws = {"shared": np.tile(q0, (v, 1)), "rotated": np.stack([np.roll(q0, u) for u in range(v)])}
    for name, q in laws.items():
        beta = (q * q).sum(1)
        k = q @ q.T
        vals = []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            r = []
            for _ in range(300):
                c = rng.multinomial(total, p)
                n = np.stack([rng.multinomial(cu, qu) for cu, qu in zip(c, q)])     # (input, target) counts
                g = rng.standard_normal((v, 200))                                    # Gaussian readout rows
                d = c[:, None] * g.mean(0) - n @ g                                   # summed cotangent per input id
                r.append(((c[:, None] * d * d).sum(0) / (d * d).sum(0)).mean())
            vals.append(total / np.mean(r))
        print(f"{name:8s} beta_v in [{beta.min():.6f}, {beta.max():.6f}]  mean off-diagonal K {(k.sum() - np.trace(k)) / (v * v - v):.5f}"
              f"  P_eff, seeds 0/1/2: " + " / ".join(f"{x:.3f}" for x in vals), flush=True)
    sys.path.insert(0, os.environ["PR418"])
    from tensor_engine import effective_positions
    for name, q in laws.items():                  # PR #418's shared-mean law reads only the targets' marginal
        e = effective_positions.collisions(64, 1024, tokens=p, targets=p @ q)
        print(f"PR #418 collisions(64, 1024, tokens, targets = marginal of '{name}'): P_eff {1 / e.inverse:.3f}", flush=True)


if __name__ == "__main__":
    {"A": part_a, "B": part_b}[sys.argv[1]]()
