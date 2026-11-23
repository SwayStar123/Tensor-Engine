"""MC of the collision-Gram formulas: tokens ~ Zipf(s, V), Gaussian embeddings at fan n, cotangents from the declared
target law, G = D'X, U = sign(G), A^2 = ||U X'||^2 / (m P) measured directly (not through the law's estimator).
P_eff_direct = (2/pi)(n - 1) / (A^2/(n s) - 1), against peff.collision (exact = Poissonised Laplace; roe)."""
import math, sys
import numpy as np
import peff

V, B, S, M = 50304, 2, 1024, 512
P = B * S


def cotangent(rng, tok, law, shares):
    uniq, inv = np.unique(tok, return_inverse=True)
    mu2, tau2, sig2 = shares
    eps = rng.standard_normal((P, M))
    if law == "white":
        return eps
    if law == "token":          # a per-token mean (ii) + residual (iii)
        return math.sqrt(tau2 + mu2) * rng.standard_normal((len(uniq), M))[inv] + math.sqrt(sig2) * eps
    if law == "global":         # a per-row mean shared by all positions (i) + per-token mean (ii) + residual (iii)
        return (math.sqrt(mu2) * rng.standard_normal((1, M)) + math.sqrt(tau2) * rng.standard_normal((len(uniq), M))[inv]
                + math.sqrt(sig2) * eps)
    if law == "w1":             # white residual times the token-determined factor silu'(a) b
        a, b = (rng.standard_normal((len(uniq), M)) / math.sqrt(3) for _ in range(2))
        sig = 1 / (1 + np.exp(-a))
        return (sig * (1 + a * (1 - sig)) * b)[inv] * eps
    raise ValueError(law)


def direct(X, D):
    n = X.shape[1]
    U = np.sign(D.T @ X)
    a2 = ((U @ X.T) ** 2).mean()
    s = (X ** 2).mean()
    return 1 / ((a2 / (n * s) - 1) / ((2 / math.pi) * (n - 1)))


def main(reps=6):
    for zs in (0.0, 1.0, 1.2):
        p = peff.zipf(zs, V)
        cdf = np.cumsum(p)
        pi2 = float((p ** 2).sum())
        real = peff.target_shares(p)                 # targets drawn independently from the unigram
        strong = peff.target_shares(p, b1=max(0.06, 2 * pi2))   # a declared bigram collision probability
        cases = [("white", real, None, None), ("token", real, pi2, None), ("global", real, pi2, None),
                 ("token", strong, max(0.06, 2 * pi2), None), ("w1", real, None, peff.modulation("w1"))]
        for law, shares, beta, f2 in cases:
            exact = peff.collision(p, B, S, beta=beta, f2=f2).p_eff
            roe = peff.collision(p, B, S, beta=beta, exact=False).p_eff
            line = f"zipf {zs} law {law:6s} shares(mu2,tau2,sig2)=({shares[0]:.4f},{shares[1]:.4f},{shares[2]:.4f}) | exact {exact:8.2f} roe {roe:8.2f} |"
            for n, normed in ((64, False), (256, False), (256, True), (1024, False)):
                vals = []
                for rep in range(reps):
                    rng = np.random.default_rng(1000 * rep + n + int(10 * zs))
                    tok = np.minimum(np.searchsorted(cdf, rng.random(P)), V - 1)
                    uniq, inv = np.unique(tok, return_inverse=True)
                    E = rng.standard_normal((len(uniq), n))
                    if normed:
                        E /= np.sqrt((E ** 2).mean(1, keepdims=True))
                    vals.append(1 / direct(E[inv], cotangent(rng, tok, law, shares)))
                vals = np.array(vals)
                line += f" n={n}{'N' if normed else ''}: {1/vals.mean():8.2f} (+-{100*vals.std(ddof=1)/math.sqrt(reps)/vals.mean():.1f}%)"
            print(line, flush=True)


if __name__ == "__main__":
    main()
