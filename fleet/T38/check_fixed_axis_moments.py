"""F200-T38: numpy check of the init second moments along fixed axes that the unit gauge needs on DeepSeek.

    python fleet/T38/check_fixed_axis_moments.py        # exit 0: every claim within 5 SE, every control rejected

Claims (REPORT.md): A a `mix` over K fixed streams, B `hyper_residual`'s transport of the stream second-moment
matrix, C the indexer head (sum over a fixed head axis of w_h relu(q_h . k / sqrt(d)), keys shared across heads).
Theory values are closed form or Gauss-Hermite quadrature; simulation only tests them."""
import sys

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

rng = np.random.default_rng(0)
Z, W = hermegauss(80)
W = W / W.sum()
K, EPS = 4, 1e-6
failures = []


def gate_moments(alpha, tau, base):
    """(E a_k, E a_k^2) of a_k = sigmoid(alpha u + base_k) + EPS, u ~ N(0, tau^2): quadrature."""
    a = 1 / (1 + np.exp(-(alpha * tau * Z[:, None] + base))) + EPS
    return W @ a, W @ a ** 2


def gate_second(alpha, tau, base):
    """E[a a^T]: independent entries, so the outer product of means with the diagonal replaced."""
    m1, m2 = gate_moments(alpha, tau, base)
    second = np.outer(m1, m1)
    second[np.diag_indices(K)] = m2
    return second


def verdict(name, measured, se, theory, expect_pass=True):
    z = abs(measured - theory) / se
    ok = (z < 5) == expect_pass
    kind = "claim  " if expect_pass else "control"
    print(f"{kind} {name}: measured {measured:.5f} +- {se:.5f}, theory {theory:.5f}, z = {z:.1f} "
          f"-> {'ok' if ok else 'FAIL'}")
    if not ok:
        failures.append(name)


def streams(draws, n, chol):
    """Streams X (draws, K, n) with second-moment matrix chol chol^T along the stream axis, iid along n."""
    return np.einsum("jk,dkn->djn", chol, rng.standard_normal((draws, K, n)))


def gate(X, alpha, base):
    """sigmoid(alpha fn(rms_norm(flatten X)) + base) + EPS, fn a fresh Gaussian map of std 1/sqrt(K n) (tau = 1)."""
    flat = X.reshape(len(X), -1)
    unit = flat / np.sqrt((flat ** 2).mean(1, keepdims=True))
    fn = rng.standard_normal((len(X), K, flat.shape[1])) / np.sqrt(flat.shape[1])
    return 1 / (1 + np.exp(-(alpha * np.einsum("dkm,dm->dk", fn, unit) + base))) + EPS


def mean_se(v):
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


# ----- A: mix over K streams, E y^2 = tr(E[a a^T] S) -------------------------------------------------------------
draws, n = 20000, 32
base = np.array([0.3, -0.2, 0.0, 0.5])
for alpha in (0.01, 1.5):                                   # mHC's gate scale, and one where the gate's law matters
    A2 = gate_second(alpha, 1.0, base)
    copies = np.ones((K, K))                                # exact copies of one unit-RMS tensor (the embedding)
    X = np.repeat(rng.standard_normal((draws, 1, n)), K, axis=1)
    y = np.einsum("dk,dkn->dn", gate(X, alpha, base), X)
    m, se = mean_se((y ** 2).mean(1))
    verdict(f"A copies alpha={alpha}", m, se, np.sum(A2 * copies))
    verdict(f"A copies alpha={alpha}, streams read as uncorrelated (the refused reading)", m, se, np.trace(A2),
            expect_pass=False)
    chol = np.linalg.cholesky(0.6 * np.ones((K, K)) + np.diag([0.4, 0.9, 0.2, 1.4]))
    S = chol @ chol.T                                       # a general stream second-moment matrix
    X = streams(draws, n, chol)
    y = np.einsum("dk,dkn->dn", gate(X, alpha, base), X)
    m, se = mean_se((y ** 2).mean(1))
    verdict(f"A general S alpha={alpha}", m, se, np.sum(A2 * S))
    verdict(f"A general S alpha={alpha}, diagonal of S only", m, se, np.sum(np.diag(A2) * np.diag(S)),
            expect_pass=False)
A_lo, A_hi = gate_second(0.01, 1.0, base), gate_second(1.5, 1.0, base)
print(f"        quadrature sees the gate's law: sum E[a a^T] = {A_lo.sum():.5f} (alpha 0.01) vs {A_hi.sum():.5f} (1.5)")

# ----- B: hyper_residual, S' = E[M^T S M] + E[c c^T] E F^2 ----------------------------------------------------------
draws, n, alpha = 20000, 32, 1.5
X = np.repeat(rng.standard_normal((draws, 1, n)), K, axis=1)            # copies in: S = 1 1^T
pre, post = gate(X, alpha, base), gate(X, alpha, -base)                  # independent fresh maps of the normed stream
logits = alpha * np.stack([gate(X, 1.0, 0.0) for _ in range(K)], axis=1)     # the mixing's logits, rows fresh maps
M = np.exp(logits) / np.exp(logits).sum(2, keepdims=True)                # row-stochastic stand-in for the mixing
read = np.einsum("dk,dkn->dn", pre, X)
read /= np.sqrt((read ** 2).mean(1, keepdims=True))
branch = np.einsum("dmn,dn->dm", rng.standard_normal((draws, n, n)) / np.sqrt(n), read)     # F: fresh zero-mean map
out = np.einsum("djk,djn->dkn", M, X) + post[:, :, None] * branch[:, None, :]
# the laws of M and c alone (no stream): M's by its own Monte Carlo (the engine has `sinkhorn_moments`), c's quadrature
free = alpha * (1 / (1 + np.exp(-rng.standard_normal((400000, K, K)))) + EPS)
Mfree = np.exp(free) / np.exp(free).sum(2, keepdims=True)
colsum = Mfree.sum(1)                                                    # copies: (M^T 1 1^T M)_kl = colsum_k colsum_l
S_theory = colsum.T @ colsum / len(colsum) + gate_second(alpha, 1.0, -base) * 1.0
S_meas = np.einsum("dkn,dln->dkl", out, out) / n
for k, l in ((0, 0), (0, 1), (2, 3), (3, 3)):
    m, se = mean_se(S_meas[:, k, l])
    verdict(f"B S'[{k},{l}]", m, se, S_theory[k, l])
m, se = mean_se(S_meas[:, 0, 1])
verdict("B S'[0,1], write's shared mean dropped (c read as mean zero)", m, se,
        (colsum.T @ colsum / len(colsum))[0, 1], expect_pass=False)
# the next block's mix reads S': E y^2 = tr(E[a a^T] S')
y = np.einsum("dk,dkn->dn", gate(out, alpha, base), out)
m, se = mean_se((y ** 2).mean(1))
verdict("B then A (mix after hyper_residual)", m, se, np.sum(gate_second(alpha, 1.0, base) * S_theory))
verdict("B then A, streams read as uncorrelated (the refused reading)", m, se,
        np.sum(np.diag(gate_second(alpha, 1.0, base)) * np.diag(S_theory)), expect_pass=False)

# ----- C: indexer head, E I^2 = 1/2 sum_h E w_h^2 ---------------------------------------------------------------
draws, H, d, n = 400000, 4, 8, 16
x = rng.standard_normal((draws, n))
sw = np.array([0.5, 1.0, 1.5, 0.7]) / np.sqrt(n)                         # per-head std of the weights map
w = rng.standard_normal((draws, H)) * sw * np.sqrt((x ** 2).sum(1, keepdims=True))      # w = Wx given x, exactly
q = rng.standard_normal((draws, H, d))
q *= np.sqrt(d) / np.linalg.norm(q, axis=2, keepdims=True)               # rms_norm rows of independent Gaussian maps
k = x[:, :d] * 1.0                                                       # the shared key reads the same x
k *= np.sqrt(d) / np.linalg.norm(k, axis=1, keepdims=True)
r = np.maximum(np.einsum("dhe,de->dh", q, k) / np.sqrt(d), 0.0)
m, se = mean_se((w * r).sum(1) ** 2)
theory = 0.5 * np.sum(sw ** 2) * n
verdict("C indexer head", m, se, theory)
m1 = r.mean()                                                            # only for the control's size
verdict("C, relu read centred (variance, not second moment)", m, se, (0.5 - m1 ** 2) * np.sum(sw ** 2) * n,
        expect_pass=False)
shared = w + 0.5 * np.sqrt((x ** 2).mean(1, keepdims=True))             # premise broken: the weights share a mean
m, se = mean_se((shared * r).sum(1) ** 2)
verdict("C premise broken (weights with a shared mean): diagonal formula", m, se,
        0.5 * (np.sum(sw ** 2) * n + H * 0.25), expect_pass=False)
c = np.corrcoef(r[:, 0], r[:, 1])[0, 1]
print(f"        relu entries of two heads sharing the key: correlation {c:+.4f} +- {1 / np.sqrt(draws):.4f} "
      "(uncorrelated: the key's direction is uniform given either query)")

print("FAILED: " + ", ".join(failures) if failures else "ALL OK")
sys.exit(bool(failures))
