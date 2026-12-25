"""F200-T37: which 'beyond the sample' premises transfer from one sample by structure. Numpy only.

Two law-free transfer rules, each with a negative control where the same statistic depends on the law:
  (I)  invariance: the premise's statistic is constant in the input by an identity of the ops;
  (II) genericity: the premise is s(x, theta) != 0 with s real-analytic, the law absolutely continuous.
Run: python fleet/T37/check.py   (exit 0 iff every line is PASS)
"""
import sys

import numpy as np

RNG = np.random.default_rng(0)
FAILED = []


def report(name: str, ok: bool, detail: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILED.append(name)


def heavy(*shape):
    """A heavy-tailed absolutely continuous law (Cauchy): no moment the structural cases could lean on."""
    return RNG.standard_cauchy(shape)


# (II) dense gradient support: dL/dW[i, j] = v_i phi'(W x)_i x_j for L = v . phi(W x).
def support_zero_rate(dphi, inputs, w, v):
    grads = (v * dphi(inputs @ w.T))[:, :, None] * inputs[:, None, :]
    return (grads == 0).mean(axis=0)


def dense_support():
    n, samples = 6, 100_000
    w, v = RNG.standard_normal((n, n)), RNG.standard_normal(n)
    x = RNG.standard_normal((samples, n))
    analytic = support_zero_rate(lambda z: 1 - np.tanh(z) ** 2, x, w, v)
    witness = support_zero_rate(lambda z: 1 - np.tanh(z) ** 2, x[:1], w, v)
    report("II dense support, analytic ops, a.c. law", witness.max() == 0 and analytic.max() == 0,
           f"witness at sample 0 on every coordinate; zeros over {samples} further inputs: {analytic.max():.0f}")
    relu = support_zero_rate(lambda z: (z > 0).astype(float), x, w, v)
    seen = support_zero_rate(lambda z: (z > 0).astype(float), x[:64], w, v).min(axis=None) < 1
    report("II control: piecewise-analytic op (relu)", seen and 0.3 < relu.min() and relu.max() < 0.7,
           f"witnessed, yet zero on {relu.min():.2f}..{relu.max():.2f} of the inputs: positive probability, not a.s.")
    singular = x.copy()
    singular[:, 0] = 0          # the user's data has an always-zero coordinate the base build's sample did not
    dead = support_zero_rate(lambda z: 1 - np.tanh(z) ** 2, singular, w, v)
    report("II control: singular data law (always-zero input)", dead[:, 0].min() == 1 and dead[:, 1:].max() == 0,
           "column 0 never receives signal although the a.c. sample witnessed it: a data premise")


# (I) radial share of the output gradient g at y = sqrt(n) x / |x|: <g, y>^2 / (|g|^2 |y|^2).
def radial_share(g, y):
    return np.einsum("bi,bi->b", g, y) ** 2 / (np.einsum("bi,bi->b", g, g) * np.einsum("bi,bi->b", y, y))


def radial():
    worst = 0.0
    for n in (16, 256, 2048):
        x = heavy(2000, n)
        y = np.sqrt(n) * x / np.linalg.norm(x, axis=1, keepdims=True)
        a = 100 * heavy(n)      # any consumer weights, init or trained
        u = y / np.linalg.norm(y, axis=1, keepdims=True)
        g = (a - (u @ a)[:, None] * u) / np.linalg.norm(y, axis=1, keepdims=True)    # grad of <a, y / |y|>
        worst = max(worst, radial_share(g, y).max())
    report("I radial share, consumer 0-homogeneous in y (Euler)", worst < 1e-20,
           f"max share over Cauchy inputs, widths 16..2048, arbitrary consumer weights: {worst:.1e}")
    n = 256
    w = RNG.standard_normal((n, n)) / np.sqrt(n)
    gram = w.T @ w              # consumer L = |W y|^2 / 2, g = W^T W y: its backward built from its own forward
    iso = RNG.standard_normal((2000, n))
    top = np.linalg.eigh(gram)[1][:, -1]
    aligned = top + 0.02 * RNG.standard_normal((2000, n)) / np.sqrt(n)
    shares = [radial_share(z @ gram, z).mean() for z in (iso, aligned)]
    paper = 1 - 1 / (1 + 1.0)   # the stated on-paper bound 1 - prod (1 + fan_out / fan_in)^-1 at square W
    report("I control: same ops, two input laws", abs(shares[0] - paper) < 0.05 and shares[1] > 0.99,
           f"share {shares[0]:.3f} on isotropic inputs (paper bound {paper:.2f}), {shares[1]:.4f} on inputs along W's "
           "top direction: no c < 1 without a premise on the law")


# (I) spread attention: weights within [e^-2M / K, e^2M / K] when a bound kind caps |score| <= M for every input.
def weights(scores):
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def spread():
    n, m, ok, detail = 64, 1.5, True, []
    for keys in (16, 256, 4096):
        q, k = 100 * heavy(200, n), 100 * heavy(keys, n)       # any input law, any weight scale
        cosine = (q / np.linalg.norm(q, axis=1, keepdims=True)) @ (k / np.linalg.norm(k, axis=1, keepdims=True)).T
        p = weights(m * cosine)
        low, high = keys * p.min(), keys * p.max()
        ok &= np.exp(-2 * m) <= low and high <= np.exp(2 * m)
        detail.append(f"K={keys}: K p in [{low:.2f}, {high:.2f}]")
    report(f"I spread weights, scores bounded by M={m} (cosine times a fixed scale)", ok,
           f"{'; '.join(detail)} inside [{np.exp(-2 * m):.3f}, {np.exp(2 * m):.1f}]")
    grown = []
    for keys in (16, 256, 4096):
        q, k = RNG.standard_normal((200, n)), RNG.standard_normal((keys, n))
        rows = []
        for scale in (1.0, 4.0):    # the same op at two score scales: the data's, or a trained q.k sharpness
            p = weights(scale * q @ k.T / np.sqrt(n))
            rows.append((keys * p.max(), (1 / (p ** 2).sum(axis=1)).mean() / keys))
        grown.append(rows)
    report("I control: unbounded scores (q.k)", grown[-1][0][0] > np.exp(2 * m) and grown[-1][1][1] < 0.01
           and grown[-1][0][0] > grown[0][0][0],
           f"K max p {grown[0][0][0]:.1f} -> {grown[-1][0][0]:.1f} over K=16..4096 (no fixed b); at 4x the score scale "
           f"K_eff / K = {grown[-1][1][1]:.1e} at K=4096 against {grown[-1][0][1]:.2f}: the law's")


# (I) use-sum: g_u = (W x_u - t_u) x_u^T / T per use; coherence |sum_u g_u|^2 / sum_u |g_u|^2 lies in [0, T].
def coherence(x, t, w):
    g = np.einsum("uo,ui->uoi", x @ w.T - t, x)
    return (g.sum(axis=0) ** 2).sum() / (g ** 2).sum()


def use_sum():
    n, w, worst, cancelled, shared = 32, RNG.standard_normal((32, 32)) / np.sqrt(32), 0.0, [], []
    for uses in (16, 256, 4096):
        for _ in range(20):         # uses are broadcast copies read symmetrically: every g_u is the same tensor
            x, t = heavy(1, n).repeat(uses, axis=0), heavy(1, n).repeat(uses, axis=0)
            worst = max(worst, abs(coherence(x, t, w) / uses - 1))
        x = RNG.standard_normal((uses, n))
        cancelled.append(coherence(x, 3 * RNG.standard_normal((uses, n)), w) / uses)
        mean = RNG.standard_normal(n)
        shared.append(coherence(mean + x, np.zeros((uses, n)), w) / uses)
    report("I use-sum, uses are copies under a permutation-symmetric reader", worst < 1e-9,
           f"coherence / count = 1 to {worst:.1e} over Cauchy inputs, counts 16..4096")
    report("I control: uses with their own data", cancelled[-1] < 0.01 and cancelled[-1] < cancelled[0] / 20
           and min(shared) > 0.05,
           f"independent inputs and targets: coherence / count {cancelled[0]:.3f} -> {cancelled[-1]:.4f} (cancels as "
           f"1/count); inputs sharing a mean keep {min(shared):.2f}..{max(shared):.2f}: the joint law decides")


if __name__ == "__main__":
    for part in (dense_support, radial, spread, use_sum):
        part()
    print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
    sys.exit(bool(FAILED))
