"""Referee check of G item 2 (W0 . Delta x_built). Own implementation: exact decomposition at finite n, rho_op limits,
gain vs the engine's coherent gain sqrt(kappa), the sec. 2.3 (Frobenius) statistic, and the coupled-case bounds."""
import numpy as np
rng = np.random.default_rng(11)
print("kappa coupled case | rho_op meas/pred | gain/sqrt(kappa) meas/pred | rho_2.3 meas | decomposition err | coupled LB")
for kappa in [1, 4, 16, 64]:
    n_out = 512; n_in = kappa * n_out
    for coupled in [False, True]:
        W = rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)
        x0 = rng.standard_normal(n_in)
        g = np.tanh(3 * (W @ x0)) + 0.3 * rng.standard_normal(n_out) if coupled else rng.standard_normal(n_out)
        gh = g / np.linalg.norm(g); a = W.T @ gh
        op = np.sqrt(np.linalg.eigvalsh(W @ W.T).max())
        for name, b, beta in [("SGD ", a, 1.0), ("sign", np.sign(a), np.sqrt(2 / np.pi))]:
            Wb = W @ b
            Wperp = W - np.outer(gh, gh @ W)
            err = abs(Wb @ Wb - (a @ b)**2 - np.sum((Wperp @ b)**2)) / (Wb @ Wb)
            rho = np.linalg.norm(Wb) / (op * np.linalg.norm(b))
            pred = np.sqrt(beta**2 + 1 / kappa) / (1 + kappa**-0.5)
            gain = (np.linalg.norm(Wb) / np.sqrt(n_out)) / (np.linalg.norm(b) / np.sqrt(n_in))
            rho23 = np.linalg.norm(Wb) / np.sqrt(n_out) / (n_in * np.sqrt(np.mean(W**2)) * np.linalg.norm(b) / np.sqrt(n_in))
            # coupled lower bound |<a,b>|/(|W|op |b|)
            lb = abs(a @ b) / (op * np.linalg.norm(b))
            print(f"{kappa:3d} {'coup' if coupled else 'ind '} {name} | {rho:.4f} {pred:.4f} | "
                  f"{gain/np.sqrt(kappa):.4f} {np.sqrt(beta**2+1/kappa):.4f} | {rho23:.4f} | {err:.1e} | {lb:.4f}")
