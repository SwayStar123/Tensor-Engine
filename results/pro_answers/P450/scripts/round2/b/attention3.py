"""Goal 2(b): attention score change at k = 3 under sign / Lion / Adam (eps = 0).
P = 2 positions, query position t0 = 2, values = inputs, frozen W_K, trained W_Q (lr eta/n) and readout R (lr t),
H_sym (R ~ N(0,1)), H_ind, H_unif (score scale 1/n). Inputs x_s iid N(0, gamma_s) per column, gamma = (2, 0.5).
Every W_Q gradient is exactly rank one, d_l (kappa_1 - kappa_2) x_t0^T / n, so the optimizer's matrix step is
sign((kappa_1-kappa_2)_i x_t0,j) times a scalar Q(d_0..d_l); we execute that exactly (checked against the explicit
n x n matrix at n = 600). Statistic: Delta S = S(theta_2) - S(theta_0) at row t0."""
import numpy as np

gam = np.array([2.0, 0.5])


def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def run(n, rng, opt, eta=1.0, t=0.3, y=1.0, b1=0.9, b2=0.999, explicit=False):
    x = rng.standard_normal((2, n)) * np.sqrt(gam)[:, None]
    WQ = rng.standard_normal((n, n)) / np.sqrt(n)
    WK = rng.standard_normal((n, n)) / np.sqrt(n)
    R = rng.standard_normal(n)
    kap = x @ WK.T                       # kappa_s = W_K x_s, rows s
    q0 = WQ @ x[1]                       # query at t0
    w_i = np.sign(kap[0] - kap[1])
    w_j = np.sign(x[1])
    base = w_i * (w_j @ x[1]) / n        # (sign(w) x_t0)_i / n summed over j: sign pattern applied to x_t0
    hist_d, hist_R = [], []
    q, Rk = q0.copy(), R.copy()
    S_hist = []
    mR = np.zeros(n); vR = np.zeros(n)
    for step in range(2):
        S = kap @ q / n
        S_hist.append(S)
        P = softmax(S)
        O = P @ x
        f = Rk @ O / n
        chi = f - y
        u = x @ Rk / n
        d = chi * P[0] * P[1] * (u[0] - u[1])         # dS_1 = -dS_2 = d
        hist_d.append(d)
        gR = chi * O / n
        hist_R.append(gR)
        if opt == 'sign':
            cQ = np.sign(d)
            stepR = np.sign(gR)
        elif opt == 'lion':
            if step == 0:
                cQ, stepR = np.sign(d), np.sign(gR)
            else:
                cQ = np.sign(b1 * (1 - b2) * hist_d[0] + (1 - b1) * d)
                stepR = np.sign(b1 * (1 - b2) * hist_R[0] + (1 - b1) * gR)
        else:  # adam, eps = 0, bias correction 1 - beta^{t+1}
            k = step
            a = np.array([(1 - b1) * b1 ** (k - l) for l in range(k + 1)]) / (1 - b1 ** (k + 1))
            bb = np.array([(1 - b2) * b2 ** (k - l) for l in range(k + 1)]) / (1 - b2 ** (k + 1))
            D = np.array(hist_d)
            cQ = (a @ D) / np.sqrt(bb @ D ** 2)
            G = np.array(hist_R)
            stepR = (a @ G) / np.sqrt(bb @ G ** 2)
        if explicit:
            M = np.outer(w_i, w_j)
            WQ = WQ - (eta / n) * cQ * M
            q = WQ @ x[1]
        else:
            q = q - eta * cQ * base * n / n
        Rk = Rk - t * stepR
    S2 = kap @ q / n
    return S2 - S_hist[0], np.sign(hist_d[0]), np.sign(hist_d[1])


rng = np.random.default_rng(5)
for _ in range(3):
    s = rng.integers(1 << 30)
    a = run(600, np.random.default_rng(s), 'sign', explicit=True)[0]
    b = run(600, np.random.default_rng(s), 'sign')[0]
    print('explicit-matrix check, max diff %.2e' % np.abs(a - b).max())
for opt in ['sign', 'lion', 'adam']:
    for n in [1000, 4000]:
        res = [run(n, rng, opt) for _ in range(40)]
        dS = np.array([r[0] for r in res])
        s0 = np.array([r[1] for r in res]); s1 = np.array([r[2] for r in res])
        zero = np.abs(dS).max(1) < 1e-12
        print('%-4s n=%5d  P(Delta S_3 == 0)=%.3f  P(s0=+1)=%.3f  P(s1=-1)=%.3f  |dS| on cancel-branch (s0=+1): %s  other: %s' % (
            opt, n, zero.mean(), (s0 > 0).mean(), (s1 < 0).mean(),
            np.round(np.abs(dS[s0 > 0]).max(1)[:3], 4), np.round(np.abs(dS[s0 < 0]).max(1)[:3], 4)))
