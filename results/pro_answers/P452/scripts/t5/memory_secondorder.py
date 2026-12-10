"""P452 T5: (1) Adam memory example (model T overshoot, t = 0.7, regime (c)): the step-3 gradient is CLT-scale
again but Adam's step 3 is undamped and deterministic; sign-with-eps is damped.
(2) Second-order source: target at the limit output, gradient n^-1 xi_x xi_u, P(g>0) -> 1/2 + arcsin(rho)/pi."""
import numpy as np
from scipy.stats import norm
from model_tf import adam_q, A, MU

t = 0.7


def run_mem(n, opt, eps, seed):
    rng = np.random.default_rng(seed)
    R0, u = rng.standard_normal(n), rng.random(n)
    R, c, alpha, hist = R0.copy(), np.zeros(n), 0.0, []
    out = {}
    for step in range(1, 4):
        y = 1 + alpha * u + c
        chi = np.mean(R * y) - 1
        g = chi * np.mean(R * u)
        hist.append(g)
        out[f"chi{step - 1}"], out[f"g{step - 1}"] = chi, g
        dR, dc = -t * np.sign(chi) * np.sign(y), -t * np.sign(chi) * np.sign(R)
        q = adam_q(hist, eps, *opt)
        out[f"dalpha{step}"] = -t * q
        alpha, c, R = alpha - t * q, c + dc, R + dR
        if step == 2:
            out["R2_eq_R0"] = np.max(np.abs(R - R0))
    out["xi"] = np.sum(R0 * u) / np.sqrt(n)
    return out


def memory(ns=(10 ** 4, 10 ** 5, 10 ** 6), seeds=6):
    chi1 = t * (1 + A) - 1
    g1 = chi1 * t * MU
    chi2 = 2 * t * (norm.pdf(0) - norm.pdf(t)) - 1
    b1, b2 = 0.9, 0.999
    a2 = (1 - b1) * b1 / (1 - b1 ** 3)
    bb2 = (1 - b2) * b2 / (1 - b2 ** 3)
    print(f"limits: chi1 = {chi1:.4f}, gamma1 = {g1:.4f}, chi2 = {chi2:.4f}; Adam step 3 -> -a2/sqrt(b2) = {-a2 / np.sqrt(bb2):.4f}")
    for n in ns:
        e = n ** -0.25
        ad = [run_mem(n, (b1, b2), e, 700 + s) for s in range(seeds)]
        sg = [run_mem(n, (0.0, 0.0), e, 700 + s) for s in range(seeds)]
        plug = -a2 * g1 / (np.sqrt(bb2) * g1 + e)
        print(f" n={n:>7d} e_n={e:.4f}: max|R2-R0|={max(o['R2_eq_R0'] for o in ad):.1e};"
              f" sqrt(n) g2/xi = {np.median([np.sqrt(n) * o['g2'] / o['xi'] for o in ad]):.4f} (chi2);"
              f" Adam dalpha3/t = {np.mean([o['dalpha3'] / t for o in ad]):.4f} (plug-in {plug:.4f});"
              f" sign sqrt(n) e dalpha3/(t xi) = {np.median([np.sqrt(n) * e * o['dalpha3'] / (t * o['xi']) for o in sg]):.4f} (pred {-chi2:.4f})")


def second_order(n=20000, seeds=4000, rho=0.6):
    pos, ng = 0, []
    for s in range(seeds):
        rng = np.random.default_rng(9000 + s)
        R, a, b = rng.standard_normal((3, n))
        u = rho * a + np.sqrt(1 - rho ** 2) * b
        f0 = np.mean(R * a)
        g = f0 * np.mean(R * u)
        pos += g > 0
        ng.append(n * g)
    ng = np.array(ng)
    print(f"second order: P(g>0) = {pos / seeds:.4f} (limit {0.5 + np.arcsin(rho) / np.pi:.4f}); "
          f"mean n g = {ng.mean():.4f} (limit E[x u] = {rho}); sd n g = {ng.std():.4f} (limit sqrt(1+rho^2) = {np.sqrt(1 + rho ** 2):.4f})")


if __name__ == "__main__":
    memory()
    second_order()
