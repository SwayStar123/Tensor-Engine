"""Focus 2: the answer's collapse laws, re-implemented from its text.
(i)  T2.6 closed form and T2.7 bound of the step-1 count with a shared input direction of share s, white cotangents,
     against Monte Carlo over the cotangents on real unigram counts; control: batch-centred cotangents (answer C3).
(ii) T2.3 onset recursion: Lambda*(s) and the collapse step k* under the demo's 10-step warmup, from declared inputs only.
Usage: collapse_laws.py   (REF_TOKENS)"""
import os

import numpy as np
from scipy.optimize import brentq
from scipy.special import erfcx

data = np.load(os.environ["REF_TOKENS"], mmap_mode="r")
psi = lambda c: c * np.sqrt(np.pi / 2) * erfcx(c / np.sqrt(2))


def closed(s, p0):
    return 1 / (s + 2 * (1 - s) / p0 - (s + (1 - s) / p0) * psi(np.sqrt((1 - s) / s)))


def ceiling(s):
    return 1 / (s * (1 - psi(np.sqrt((1 - s) / s))))


def monte_carlo(s, rng, total=1024, batches=40, rows=2000, centred=False):
    """Inputs x_p = sqrt(s) u + sqrt(1 - s) e(token_p), orthonormal token features: Gram S = s 11' + (1 - s) Z Z'."""
    ratios, counts = [], []
    for _ in range(batches):
        c = np.unique(np.asarray(data[rng.integers(0, len(data), total)]), return_counts=True)[1].astype(float)
        d = rng.standard_normal((rows, total))
        if centred:
            d -= d.mean(1, keepdims=True)
        edges = np.concatenate([[0], np.cumsum(c).astype(int)])
        tok = np.add.reduceat(d, edges[:-1], axis=1)                      # sum of cotangents per token
        sums = d.sum(1)
        quad = s * sums**2 + (1 - s) * (tok**2).sum(1)                    # d'Sd
        sd2 = (s**2 * total * sums**2 + 2 * s * (1 - s) * sums * (tok * c).sum(1)
               + (1 - s) ** 2 * (tok**2 * c).sum(1))                      # d'S^2 d
        ratios.append((sd2 / quad).mean() / total)
        counts.append(total**2 / (c**2).sum())
    return 1 / np.mean(ratios), np.mean(counts)


def recursion(lam, pi2, batch, seq, depth=4):
    c1, rho = np.sqrt(2 / np.pi), 1 / np.sqrt(3)
    harmonic = (1 / np.arange(1, seq + 1)).sum()
    sigma = pi2 / (pi2 + harmonic / seq)
    tau = 1 + batch * seq * pi2
    kappa = np.sqrt(1 - psi(np.sqrt((1 - sigma) / (sigma * tau))))
    gain = c1 * rho * (kappa + c1 * kappa) * lam + c1**2 * kappa**2 * lam**2
    mu = np.sqrt(pi2 / (1 - pi2))
    for _ in range(depth):
        mu = mu + gain * mu / np.sqrt(1 + mu**2)
    return mu**2 / (1 + mu**2), kappa


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("(i) step-1 count with a shared direction of share s (T = 1024 uses, real unigram counts)")
    print("  s     MC white   closed T2.6 (P_0 = in-batch collision count)   ceiling T2.7   h ceiling   control: centred cotangents")
    for s in (0.1, 0.31, 0.5, 0.64, 0.8, 0.97):
        mc, p0 = monte_carlo(s, rng)
        centred, _ = monte_carlo(s, rng, centred=True)
        print(f"  {s:4.2f}  {mc:7.2f}    {closed(s, p0):7.2f}  (P_0 {p0:5.1f})                          {ceiling(s):7.2f}      "
              f"{np.pi * ceiling(s) / 2 - 1:5.1f}       {centred:7.1f}", flush=True)
    counts = np.bincount(np.asarray(data, dtype=np.int64)).astype(float)
    pi2 = float(((counts / counts.sum()) ** 2).sum())
    print(f"(ii) T2.3 recursion, pi_2 = {pi2:.6f}")
    for label, batch, seq in (("demo 256 x 1024", 256, 1024), ("CPU 8 x 128", 8, 128), ("CPU 32 x 128", 32, 128), ("CPU 2 x 128", 2, 128)):
        star = {s: brentq(lambda lam: recursion(lam, pi2, batch, seq)[0] - s, 1e-6, 50) for s in (0.071, 0.169, 0.403, 0.5, 0.8)}
        line = f"  {label}: kappa {recursion(1.0, pi2, batch, seq)[1]:.3f}  Lambda*(s) " + " ".join(f"{s}: {v:.2f}" for s, v in star.items())
        steps = []
        for log2_lr in (-7, -8, -9, -10):
            lam = np.cumsum(2.0 ** (log2_lr + 8) * np.minimum(np.arange(1, 400) / 10, 1.0))     # Lambda after t updates
            steps.append(f"2^{log2_lr}: " + "/".join(str(int(np.argmax(lam >= star[s]) + 1)) for s in (0.403, 0.5, 0.8)))
        print(line + "\n      k* (first t with Lambda_t >= Lambda*(s), s = 0.403 / 0.5 / 0.8), warmup 10: " + "  ".join(steps))
