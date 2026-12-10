"""T3 item 3: <y, dy> under fresh batches (B = 1 per step, p = 1 Euler, sign descent).

Model A (readout only): one-hot tokens, x = E[:, tok] (E n x V frozen iid N(0,1)), y = x / rms(x) (RMSNorm, no gain),
f = <R, y>/n, R trained (init N(0,1)), labels +-1, loss (f - lab)^2/2.  Statistic at step k on batch k:
rho_k = <y, dy>/(n rms y rms dy), dy = chi R (Euler: <y,dy>/n = chi f).
 - k = 2, tok2 != tok1: rho_2 = O_P(n^-1/2) at every t (C2 with token generators); tok2 == tok1: rho_2 -> nonzero.
 - k = 3, tok1 = tok2 = tok3, labels +1, -1: R_2 = R_0 exactly (sign), rho_3 = O_P(n^-1/2).
Model B (positivity class): y = RMSNorm(relu(W x)), W (n x n, N(0,1/n)) and R trained: distinct tokens give
rho_2 -> nonzero (kappa' > 0).
"""
import numpy as np


def model_a(n, toks, labs, t, seed):
    rng = np.random.default_rng(seed)
    V = max(toks) + 1
    E = rng.standard_normal((n, V))
    R = rng.standard_normal(n)
    feats = lambda tok: E[:, tok] / np.sqrt((E[:, tok] ** 2).mean())
    for tok, lab in zip(toks[:-1], labs[:-1]):
        y = feats(tok)
        chi = R @ y / n - lab
        R = R - t * np.sign(chi * y)
    y = feats(toks[-1])
    chi = R @ y / n - labs[-1]
    dy = chi * R
    return (y @ dy / n) / (np.sqrt((y ** 2).mean()) * np.sqrt((dy ** 2).mean()))


def model_b(n, toks, labs, t, seed, flip=1.0):
    rng = np.random.default_rng(seed)
    V = max(toks) + 1
    E = rng.standard_normal((n, V))
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    R = flip * rng.standard_normal(n)

    def fwd(tok):
        x = E[:, tok]
        h = W @ x
        a = np.maximum(h, 0)
        r = np.sqrt((a ** 2).mean())
        return x, h, a, r, a / r

    for tok, lab in zip(toks[:-1], labs[:-1]):
        x, h, a, r, y = fwd(tok)
        chi = R @ y / n - lab
        dy = chi * R                      # normalised: n * dL/dy
        da = (dy - y * (y @ dy) / n) / r  # RMSNorm backward
        dh = da * (h > 0)
        GW = np.outer(dh, x)              # normalised n * dL/dW
        R = R - t * np.sign(chi * y)
        W = W - (t / n) * np.sign(GW)
    x, h, a, r, y = fwd(toks[-1])
    chi = R @ y / n - labs[-1]
    dy = chi * R
    return (y @ dy / n) / (np.sqrt((y ** 2).mean()) * np.sqrt((dy ** 2).mean()))


if __name__ == "__main__":
    for n in [10_000, 1_000_000]:
        d = [model_a(n, [0, 1], [1, 1], 0.3, s) for s in range(3)]
        e = [model_a(n, [0, 0], [1, 1], 0.3, s) for s in range(3)]
        c = [model_a(n, [0, 0, 0], [1, -1, 1], 0.3, s) for s in range(3)]
        print(f"A n={n}: k=2 distinct tokens rho_2 = {np.round(d, 5)} | same token rho_2 = {np.round(e, 4)} | "
              f"k=3 same token labels (+1,-1) rho_3 = {np.round(c, 5)}")
    # antithetic R0 -> -R0 pairs cancel the O(n^-1/2) term <R0, y2>/n; prediction (t -> 0): rho_2/t -> -E[relu h]P(h>0)/rms = -0.2821
    for n in [1000, 3000]:
        for t in [0.1, 0.3]:
            d = [0.5 * (model_b(n, [0, 1], [1, 1], t, s) + model_b(n, [0, 1], [1, 1], t, s, -1.0)) for s in range(4)]
            print(f"B n={n} t={t}: k=2 distinct tokens, antithetic-pair rho_2/t = {np.round(np.array(d) / t, 4)}")
