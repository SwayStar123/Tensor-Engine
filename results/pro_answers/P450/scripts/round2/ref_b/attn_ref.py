"""Prop 6.2 re-check with more seeds. Exact-law factored execution: given x, (kappa_1, kappa_2)_i iid N(0, G_x),
G_x = x x^T / n (W_K Gaussian), q0 ~ N(0, |x_t0|^2/n I) (W_Q Gaussian); every W_Q update is the rank-one pattern
sign(kappa_1-kappa_2) sign(x_t0)^T times a scalar, so q changes by -eta*c*sign(kappa_1-kappa_2)*mean|x_t0|."""
import numpy as np
gam = np.array([2.0, 0.5])


def run(n, rng, opt, eta=1.0, t=0.3, y=1.0, b1=0.9, b2=0.999):
    x = rng.standard_normal((2, n)) * np.sqrt(gam)[:, None]
    G = x @ x.T / n
    kap = np.linalg.cholesky(G) @ rng.standard_normal((2, n))
    q = np.sqrt(G[1, 1]) * rng.standard_normal(n)
    R = rng.standard_normal(n)
    pat = np.sign(kap[0] - kap[1]) * np.abs(x[1]).mean()
    S0 = kap @ q / n
    ds, gs = [], []
    for step in range(2):
        S = kap @ q / n
        P = np.exp(S - S.max()); P /= P.sum()
        O = P @ x
        chi = R @ O / n - y
        u = x @ R / n
        d = chi * P[0] * P[1] * (u[0] - u[1])
        gR = chi * O / n
        ds.append(d); gs.append(gR)
        if opt == 'sign':
            cQ, sR = np.sign(d), np.sign(gR)
        elif opt == 'lion':
            cQ = np.sign(d) if step == 0 else np.sign(b1 * (1 - b2) * ds[0] + (1 - b1) * d)
            sR = np.sign(gR) if step == 0 else np.sign(b1 * (1 - b2) * gs[0] + (1 - b1) * gR)
        else:
            a = np.array([(1 - b1) * b1 ** (step - l) for l in range(step + 1)]) / (1 - b1 ** (step + 1))
            bb = np.array([(1 - b2) * b2 ** (step - l) for l in range(step + 1)]) / (1 - b2 ** (step + 1))
            D, Gr = np.array(ds), np.array(gs)
            cQ, sR = (a @ D) / np.sqrt(bb @ D ** 2), (a @ Gr) / np.sqrt(bb @ Gr ** 2)
        q = q - eta * cQ * pat
        R = R - t * sR
    dS = kap @ q / n - S0
    return np.abs(dS).max(), np.sign(ds[0]), np.sign(ds[1])


rng = np.random.default_rng(11)
c2 = np.sqrt(1.999) / 1.9
print('Adam limit ratio (1-c2)/(1+c2) = %.4f' % ((1 - c2) / (1 + c2)))
for opt in ['sign', 'lion', 'adam']:
    for n, reps in [(1000, 1000), (4000, 1000), (16000, 400)]:
        r = np.array([run(n, rng, opt) for _ in range(reps)])
        zero = r[:, 0] < 1e-12
        s0p = r[:, 1] > 0
        line = '%-4s n=%5d reps=%d P(dS==0)=%.3f P(s0=+1)=%.3f P(s1=-1)=%.3f agree(zero<->s0=+1)=%.3f' % (
            opt, n, reps, zero.mean(), s0p.mean(), (r[:, 2] < 0).mean(), (zero == s0p).mean())
        if opt == 'adam':
            line += '  median|dS| s0=+1: %.4f, s0=-1: %.4f, ratio %.4f' % (
                np.median(r[s0p, 0]), np.median(r[~s0p, 0]), np.median(r[s0p, 0]) / np.median(r[~s0p, 0]))
        print(line, flush=True)
