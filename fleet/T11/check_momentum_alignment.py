"""F200-T11: steady-state alignment of a momentum / EMA update with the current gradient. Numpy only.

Theory (REPORT.md): for a wide-sense stationary gradient sequence with autocorrelation rho(k) = E<G_t, G_{t-k}> / E|G|^2
and an update u_t = sum_k w_k G_{t-k} (transfer function W(z) = sum_k w_k z^k),
    E<G_t, u_t> / E|G|^2 = sum_k w_k rho(k) = int Re W(e^{i om}) dF(om),      E|u_t|^2 / E|G|^2 = int |W|^2 dF.
For the EMA m_t = (1 - b) sum_k b^k G_{t-k}, with A = sum_k b^k rho(k):   cos = sqrt(1 - b^2) A / sqrt(2 A - 1).
Every check prints PASS / FAIL; the exit code is the number of FAILs. Negative controls must be REJECTED.
"""
import sys

import numpy as np

RNG = np.random.default_rng(0)
FAILS = []
TOL = 0.03          # relative band of a simulated cosine at d = 4000, time-averaged (Monte Carlo error ~ 1e-2)


def report(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILS.append(name)


def agrees(pred, meas, tol=TOL):
    return abs(pred - meas) <= tol * max(abs(pred), 1e-12)


# ---------------------------------------------------------------------------------------------- theory
def ema_cos(b, A):
    return np.sqrt(1 - b * b) * A / np.sqrt(2 * A - 1)


def gen_fn(b, rho, K=200000):
    """A(b) = sum_k b^k rho(k), truncated where b^K is negligible."""
    K = min(K, int(60 / (1 - b)) + 10)
    k = np.arange(K)
    return float(np.sum(b ** k * rho(k)))


def filter_cos(w, rho):
    """Pairing and cosine of a finite filter u = sum_k w_k G_{t-k}: (sum w rho, sum w rho / sqrt(w' R w))."""
    k = np.arange(len(w))
    pair = float(w @ rho(k))
    R = rho(np.abs(k[:, None] - k[None, :]))
    return pair, pair / np.sqrt(float(w @ R @ w))


def lion_weights(b1, b2, K):
    """c_t = (1 - b1) g_t + b1 M_t,  M_t = (1 - b2) sum_{k>=1} b2^(k-1) g_{t-k}  (calculus' Lion order)."""
    w = b1 * (1 - b2) * b2 ** (np.arange(K) - 1.0)
    w[0] = 1 - b1
    return w


# ---------------------------------------------------------------------------------------------- processes
def ar1(r, d, T):
    """Stationary AR(1) per coordinate, unit variance: rho(k) = r^k."""
    G = np.empty((T, d))
    G[0] = RNG.standard_normal(d)
    for t in range(1, T):
        G[t] = r * G[t - 1] + np.sqrt(1 - r * r) * RNG.standard_normal(d)
    return G


def signal_noise(s, d, T):
    """Fixed mean (signal fraction s of E|G|^2) plus white noise: rho(k) = s + (1 - s) [k = 0]."""
    mu = RNG.standard_normal(d)
    mu *= np.sqrt(s * d) / np.linalg.norm(mu)
    return mu + np.sqrt(1 - s) * RNG.standard_normal((T, d))


def rotation(om, T):
    """A unit gradient rotating by om per step in a plane: rho(k) = cos(om k)."""
    t = np.arange(T)
    return np.stack([np.cos(om * t), np.sin(om * t)], axis=1)


def run_ema(G, b, burn):
    """Zero-initialised m_t = b m_{t-1} + (1 - b) G_t; per-step (cos, <G, m> / |G|^2) after burn-in."""
    m = np.zeros(G.shape[1])
    cos, pair = [], []
    for t, g in enumerate(G):
        m = b * m + (1 - b) * g
        if t >= burn:
            cos.append(g @ m / (np.linalg.norm(g) * np.linalg.norm(m)))
            pair.append(g @ m / (g @ g))
    return float(np.mean(cos)), float(np.mean(pair))


def burn_in(b):
    return int(12 / (1 - b))


# ---------------------------------------------------------------------------------------------- 1. the EMA formula
D = 4000
print("== 1. EMA cosine sqrt(1-b^2) A / sqrt(2A-1), and the SGD-buffer pairing <G, M>/|G|^2 = A (M = m/(1-b))")
for b, r in [(0.9, 0.0), (0.9, 0.9), (0.9, -0.9), (0.5, 0.5), (0.99, 0.95), (0.99, 0.0), (0.9, 0.99)]:
    A = 1 / (1 - b * r)
    pred = ema_cos(b, A)
    burn = burn_in(b) + int(5 / (1 - abs(r)))
    cos, pair = run_ema(ar1(r, D, burn + 600), b, burn)
    report(f"AR(1) b={b} r={r}", agrees(pred, cos) and agrees(A, pair / (1 - b)),
           f"cos pred {pred:.4f} meas {cos:.4f}; A pred {A:.3f} meas {pair / (1 - b):.3f}")
    if (b, r) == (0.9, 0.9):
        white = ema_cos(b, 1.0)
        report("NEGATIVE CONTROL white-noise formula on r=0.9 data is rejected", not agrees(white, cos),
               f"wrong pred {white:.4f} vs meas {cos:.4f}")
        report("NEGATIVE CONTROL first-step alignment (cos = 1) is rejected", not agrees(1.0, cos),
               f"wrong pred 1 vs meas {cos:.4f}")
        report("NEGATIVE CONTROL formula at the wrong beta (0.5) is rejected", not agrees(ema_cos(0.5, 1 / (1 - 0.5 * r)), cos),
               f"wrong pred {ema_cos(0.5, 1 / (1 - 0.5 * r)):.4f} vs meas {cos:.4f}")
for b, s in [(0.9, 0.1), (0.99, 0.1), (0.99, 0.01), (0.999, 0.1)]:
    A = s / (1 - b) + 1 - s
    pred = ema_cos(b, A)
    cos, _ = run_ema(signal_noise(s, D, burn_in(b) + 400), b, burn_in(b))
    report(f"signal+noise b={b} s={s}", agrees(pred, cos), f"cos pred {pred:.4f} meas {cos:.4f} (sqrt(s) = {np.sqrt(s):.4f})")
for b, om in [(0.9, 0.3), (0.9, 2.0), (0.9, np.pi), (0.99, 1.0)]:
    A = gen_fn(b, lambda k: np.cos(om * k))
    pred = ema_cos(b, A)
    cos, _ = run_ema(rotation(om, burn_in(b) + 50), b, burn_in(b))
    report(f"rotation b={b} om={om:.3f}", agrees(pred, cos, 1e-6), f"cos pred {pred:.6f} meas {cos:.6f}")

# ---------------------------------------------------------------------------------------------- 2. the bounds
print("== 2. bounds on random spectra (closed form): 1/(1+b) <= A <= 1/(1-b), sqrt(1-b^2) <= cos <= 1")
worst = {"A_lo": np.inf, "A_hi": -np.inf, "cos_lo": np.inf, "cos_hi": -np.inf}
for _ in range(20000):
    b = RNG.uniform(0.01, 0.995)
    om = RNG.uniform(0, np.pi, size=RNG.integers(1, 6))
    wt = RNG.dirichlet(np.ones(len(om)))
    poisson = (1 - b * b) / (1 - 2 * b * np.cos(om) + b * b)           # sum_{k in Z} b^|k| cos(om k)
    A = (1 + float(wt @ poisson)) / 2
    c = ema_cos(b, A)
    worst["A_lo"] = min(worst["A_lo"], A * (1 + b))
    worst["A_hi"] = max(worst["A_hi"], A * (1 - b))
    worst["cos_lo"] = min(worst["cos_lo"], c / np.sqrt(1 - b * b))
    worst["cos_hi"] = max(worst["cos_hi"], c)
ok = worst["A_lo"] >= 1 - 1e-9 and worst["A_hi"] <= 1 + 1e-9 and worst["cos_lo"] >= 1 - 1e-9 and worst["cos_hi"] <= 1 + 1e-9
report("bounds over 20000 random spectra", ok, ", ".join(f"{k}={v:.6f}" for k, v in worst.items()))
b = 0.9
fake = lambda k: np.where(k == 0, 1.0, -1.0)                           # rho(1) = rho(2) = -1: not positive semidefinite
A = gen_fn(b, fake)
report("NEGATIVE CONTROL a non-PSD 'autocorrelation' breaks A >= 1/(1+b)", A < 1 / (1 + b), f"A = {A:.3f} < {1 / (1 + b):.3f}")

# ---------------------------------------------------------------------------------------------- 3. Lion
print("== 3. Lion: E<g, sign(c)> = sqrt(2/pi) sigma cos(g, c) per Gaussian coordinate; positive-real iff "
      "b1 (1 - b2) <= (1 - b1)(1 + b2)")


def run_lion(G, b1, b2, burn):
    M = np.zeros(G.shape[1])
    out = []
    for t, g in enumerate(G):
        u = np.sign(b1 * M + (1 - b1) * g)
        M = b2 * M + (1 - b2) * g
        if t >= burn:
            out.append(g @ u / np.abs(g).sum())                        # <g, u> / |g|_1: 1 at step one
    return float(np.mean(out))


for b1, b2, r in [(0.9, 0.99, 0.0), (0.9, 0.99, 0.9), (0.9, 0.5, -0.8), (0.5, 0.9, 0.5)]:
    w = lion_weights(b1, b2, int(40 / (1 - b2)) + 5)
    _, c = filter_cos(w, lambda k: float(r) ** k)
    meas = run_lion(ar1(r, D, burn_in(b2) + 600), b1, b2, burn_in(b2))
    report(f"Lion AR(1) b1={b1} b2={b2} r={r}", agrees(c, meas), f"<g,u>/|g|_1 pred {c:.4f} meas {meas:.4f}")
alt = lambda k: (-1.0) ** k
for b1, b2 in [(0.9, 0.99), (0.9, 0.5)]:
    pr = b1 * (1 - b2) <= (1 - b1) * (1 + b2)
    pair, _ = filter_cos(lion_weights(b1, b2, 400), alt)
    G = np.outer((-1.0) ** np.arange(400), np.ones(3))
    meas = run_lion(G, b1, b2, 200)
    report(f"Lion alternating gradient b1={b1} b2={b2} (positive-real: {pr})", (pair > 0) == pr and (meas > 0) == pr,
           f"pairing weight {pair:+.4f}, executed <g,u>/|g|_1 = {meas:+.1f}")

# ---------------------------------------------------------------------------------------------- 4. Adam
print("== 4. Adam (b2 = 0.999, v read at its stationary value: an approximation): <G, u> / sum_i sigma_i = (1 - b1) A")
for b1, r in [(0.9, 0.0), (0.9, 0.9), (0.9, -0.9)]:
    b2, eps = 0.999, 1e-8
    G = ar1(r, D, 9000) * np.linspace(0.5, 2.0, D)                     # per-coordinate scales sigma_i
    m = np.zeros(D)
    v = np.zeros(D)
    out = []
    for t, g in enumerate(G, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        if t > 8500:
            u = (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
            out.append(g @ u / np.linspace(0.5, 2.0, D).sum())
    pred = (1 - b1) / (1 - b1 * r)
    report(f"Adam AR(1) b1={b1} r={r}", agrees(pred, np.mean(out), 0.05), f"pred {pred:.4f} meas {np.mean(out):.4f}")

# ---------------------------------------------------------------------------------------------- 5. counterexamples
print("== 5. counterexamples (each must show the loss of alignment the theory predicts)")
rows = []
for b in (0.9, 0.99, 0.999):
    cos, _ = run_ema(ar1(0.0, D, burn_in(b) + 300), b, burn_in(b))
    rows.append((b, cos, np.sqrt(1 - b * b)))
report("(a) beta -> 1 against white noise: cos = sqrt(1-b^2) -> 0", all(agrees(p, c) for _, c, p in rows) and rows[-1][1] < 0.05,
       "; ".join(f"b={b}: {c:.4f} (pred {p:.4f})" for b, c, p in rows))

b, gamma, T = 0.9, 0.5, 40                                             # |G_t| = gamma^t in fresh orthogonal directions
m = np.zeros(T)
cos = []
for t in range(T):
    g = np.zeros(T)
    g[t] = gamma ** t
    m = b * m + (1 - b) * g
    cos.append(g @ m / (np.linalg.norm(g) * np.linalg.norm(m)))
pred = 1 / np.sqrt(sum((b / gamma) ** (2 * k) for k in range(T)))
report("(b) non-stationary: fresh directions, norm decaying faster than the memory (gamma < b)",
       agrees(pred, cos[-1], 1e-6) and cos[-1] < 1e-8, f"cos at t=1: {cos[0]:.3f}, t=10: {cos[9]:.2e}, t={T}: {cos[-1]:.2e}")


def truncated_min(b, t):
    """min over rotation rates of the step-t zero-init pairing weight sum_{k<t} b^k cos(om k), and its argmin."""
    om = np.linspace(0, np.pi, 20001)
    val = sum(b ** k * np.cos(om * k) for k in range(t))
    return float(val.min()), float(om[val.argmin()])


val, om = truncated_min(0.95, 3)
G = rotation(om, 3)
M = np.zeros(2)
for g in G:
    M = 0.95 * M + g
report("(c) warm-up: a rotating gradient anti-pairs at step 3 for b > sqrt(7/8) (SGD momentum, executed)",
       val < 0 and G[-1] @ M < 0 and agrees(val, G[-1] @ M, 1e-9), f"b=0.95, om={om:.3f} rad/step: <G_3, M_3> = {G[-1] @ M:+.4f}")
rows = []
for b in (0.5, 0.8, 0.9, 0.95, 0.99):
    bound = np.log(1 - b * b) / (2 * np.log(b))                        # b^(2t) + b^2 < 1 from here on
    neg = [t for t in range(1, int(3 * bound) + 20) if truncated_min(b, t)[0] < 0]
    rows.append((b, bound, neg))
report("(c') the warm-up loss is a truncation effect: no step t > ln(1-b^2)/(2 ln b) anti-pairs, and none at all at b <= 0.8",
       all(not neg or max(neg) <= bound for _, bound, neg in rows) and not rows[0][2] and not rows[1][2] and rows[2][2] == [5, 6],
       "; ".join(f"b={b}: steps {'none' if not neg else f'{min(neg)}..{max(neg)}'} (bound {bound:.1f})" for b, bound, neg in rows))

g = RNG.standard_normal(200000)                                        # one coordinate: no concentration
m, neg = 0.0, 0
for x in g:
    m = 0.9 * m + 0.1 * x
    neg += x * m < 0
frac = neg / len(g)
report("(d) pathwise, one coordinate of white noise: the expectation is positive, the sample often is not",
       0.3 < frac < 0.5, f"P(g_t m_t < 0) = {frac:.3f} at b = 0.9 (E g m = (1-b) > 0)")

print(f"\n{len(FAILS)} FAIL" + (": " + "; ".join(FAILS) if FAILS else ""))
sys.exit(len(FAILS))
