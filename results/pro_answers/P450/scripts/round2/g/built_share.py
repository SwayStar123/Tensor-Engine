"""Item 2: built-share liveness of W0 * Delta x_built for fan_in = kappa * fan_out.
W0 in R^{n_out x n_in}, iid N(0, 1/n_in). Backward g (independent of W0, or coupled through y0 = W0 x0).
b = Delta x (up to the lr) for one upstream step at batch 1: SGD b = W0^T g, sign b = sign(W0^T g),
relu-gated sign b = 1[h>0] sign(W0^T g) with h an independent forward preactivation.
Reports rho_op = |W0 b| / (|W0|_op |b|), the gain ratio G/G_CLT = rms(W0 b)/rms(b), the built share beta = <a,b>/(|a||b|),
a = W0^T g/|g|; and the predicted limits."""
import numpy as np
rng = np.random.default_rng(0)
def opnorm(W):
    return np.linalg.norm(W, 2)
print("kappa  n_out n_in | case | rho_op  pred | gain/G_CLT  pred | beta pred")
for kappa in [1, 4, 16, 64]:
    n_out = 256; n_in = kappa * n_out
    for coupled in [False, True]:
        W = rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)
        if coupled:
            x0 = rng.standard_normal(n_in); y0 = W @ x0
            g = np.tanh(y0) + 0.5 * rng.standard_normal(n_out)       # backward depends on W0 through W0 x0
        else:
            g = rng.standard_normal(n_out)
        a = W.T @ g / np.linalg.norm(g)
        h = rng.standard_normal(n_in)
        op = opnorm(W)
        for name, b, beta_pred, gain2_pred in [
            ("SGD ", W.T @ g, 1.0, 1 + kappa),
            ("sign", np.sign(W.T @ g), np.sqrt(2 / np.pi), 1 + 2 * kappa / np.pi),
            ("relu-gated sign", (h > 0) * np.sign(W.T @ g), np.sqrt(0.5) * np.sqrt(2 / np.pi), None)]:
            Wb = W @ b
            rho = np.linalg.norm(Wb) / (op * np.linalg.norm(b))
            gain = (np.linalg.norm(Wb) / np.sqrt(n_out)) / (np.linalg.norm(b) / np.sqrt(n_in))
            beta = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            # predicted |W0 b|^2/|b|^2 = beta^2 + (n_out - 1)/n_in  (|a| -> 1), |W0|_op -> 1 + kappa^{-1/2}
            rho_pred = np.sqrt(beta_pred**2 + 1 / kappa) / (1 + kappa**-0.5)
            gp = np.sqrt(kappa * beta_pred**2 + 1)
            print(f"{kappa:5d} {n_out:5d} {n_in:6d} {'coupled' if coupled else 'indep  '} | {name:15s} | "
                  f"{rho:.4f} {rho_pred:.4f} | {gain:.4f} {gp:.4f} | {beta:.4f} {beta_pred:.4f}")
