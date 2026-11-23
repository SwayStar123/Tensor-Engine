"""MC of the general-Gram formula: Gaussian coordinates with Gram alpha C + rho 11' + chi (I_B x K) exactly (token
embedding + one shared vector + a causal mean of per-sequence vectors with the attention kernel's diagonal), and
cotangents mu g + token mean + residual of covariance Gamma. Direct sign step against peff.mixed (ratio of
expectations) and the dense Laplace quadrature on the realised Gram (peff.expected_ratio)."""
import math
import numpy as np
import peff

V, B, S, M = 50304, 2, 512, 384
P = B * S


def coordinates(rng, tok, n, alpha, rho, chi, K0, kbar):
    uniq, inv = np.unique(tok, return_inverse=True)
    pos = np.arange(1, S + 1)
    ctx = np.empty((P, n))
    extra = np.sqrt(np.maximum(np.diag(K0) - 1 / pos, 0))
    for b in range(B):
        z = rng.standard_normal((S, n))
        ctx[b * S:(b + 1) * S] = np.cumsum(z, 0) / pos[:, None] + extra[:, None] * rng.standard_normal((S, n))
    return (math.sqrt(alpha) * rng.standard_normal((len(uniq), n))[inv] + math.sqrt(rho) * rng.standard_normal((1, n))
            + math.sqrt(chi / kbar) * ctx)


def direct(X, D):
    n = X.shape[1]
    U = np.sign(D.T @ X)
    return ((((U @ X.T) ** 2).mean() / (n * (X ** 2).mean())) - 1) / ((2 / math.pi) * (n - 1))


def main(reps=4):
    K0 = peff.attention_kernel(S)
    kbar = np.trace(K0) / S
    g, Gamma = peff.value_cotangent(S)
    Lg = np.linalg.cholesky(Gamma + 1e-12 * np.eye(S))
    cases = [("uniform ids, context 5%, white", 0.0, (0.95, 0.0, 0.05), dict()),
             ("uniform ids, context 5%, wv cotangent (Gamma)", 0.0, (0.95, 0.0, 0.05), dict(Gamma=True)),
             ("uniform ids, shared 0.2% + context 5%, global mean 0.02 (fixed rows)", 0.0, (0.948, 0.002, 0.05), dict(mu2=0.02)),
             ("zipf 1, context 5%, white", 1.0, (0.95, 0.0, 0.05), dict()),
             ("zipf 1, shared 1% + context 5%, global mean 0.0126 with wv profile and Gamma", 1.0, (0.94, 0.01, 0.05), dict(mu2=0.0126, Gamma=True, g=True)),
             ("zipf 1, wo-like (rho = pi2, chi = kbar), white", 1.0, (0.0, None, None), dict()),
             ("zipf 1, wo-like, global mean 0.0126 (row-dependent)", 1.0, (0.0, None, None), dict(mu2=0.0126, row_mean=True))]
    for label, zs, (alpha, rho, chi), kw in cases:
        p = peff.zipf(zs, V)
        cdf = np.cumsum(p)
        pi2 = float((p ** 2).sum())
        if rho is None:
            rho, chi = pi2, (1 - pi2) * kbar
        mu2, row_mean = kw.get("mu2", 0.0), kw.get("row_mean", False)
        gg, GG = (g if kw.get("g") else None), (Gamma if kw.get("Gamma") else None)
        roe = peff.mixed(p, B, S, alpha, rho, chi, K0 / kbar, mu2=mu2, g=gg, Gamma=GG, row_mean=row_mean).p_eff
        line = f"{label}: roe {roe:8.2f} |"
        exact = []
        for n in (64, 256, 1024):
            vals = []
            for rep in range(reps):
                rng = np.random.default_rng(31 * rep + n)
                tok = np.minimum(np.searchsorted(cdf, rng.random(P)), V - 1)
                X = coordinates(rng, tok, n, alpha, rho, chi, K0, kbar)
                eps = rng.standard_normal((P, M))
                if GG is not None:
                    eps = np.concatenate([Lg @ eps[b * S:(b + 1) * S] for b in range(B)])
                mean = np.tile(np.ones(S) if gg is None else gg, B)[:, None]
                amp = math.sqrt(mu2) * (rng.standard_normal((1, M)) if row_mean else np.ones((1, M)))
                vals.append(direct(X, amp * mean + eps))
                if n == 64 and rep < 2 and not row_mean:
                    C = (tok[:, None] == tok[None, :]).astype(float)
                    Sm = alpha * C + rho + chi / kbar * np.kron(np.eye(B), K0)
                    Gm = None if GG is None else np.kron(np.eye(B), Gamma)
                    exact.append(np.trace(Sm) / peff.expected_ratio(Sm, math.sqrt(mu2) * mean[:, 0], Gm, points=500))
            vals = np.array(vals)
            line += f" n={n}: {1/vals.mean():8.2f} (+-{100*vals.std(ddof=1)/math.sqrt(reps)/vals.mean():.1f}%)"
        print(line + (f" | dense Laplace on the realised Gram: {np.mean(exact):8.2f}" if exact else ""), flush=True)


if __name__ == "__main__":
    main()
