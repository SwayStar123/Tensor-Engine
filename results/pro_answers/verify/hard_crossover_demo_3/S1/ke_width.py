"""Finite-width term of a token read's in-batch ratio: raw = token form + 1/n? (numpy MC, Gaussian embedding, RMS-normed rows.)

raw_j = g_j C g_j^T / (|g_j|^2 tr C), g_j = sum_u D_uj x_u, C = sum_u c_u x_u x_u^T; token form = sum c_u D_u^2 / (P sum D_u^2).
Cotangent laws: white (D_u ~ N(0, c_u)); mean (D_u = c_u z_j, token-blind mean); profile (D_u ~ N(0, c_u / sqrt(1 + 2 Theta p_u))).
"""
import numpy as np, json
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy").astype(np.float64)
p /= p.sum()
P, m = 65536, 48
out = []
for n in (256, 512, 1024, 2048):
    for law in ("white", "mean", "profile"):
        rows = []
        for seed in range(6):
            rng = np.random.default_rng(1000 * n + seed)
            c = rng.multinomial(P, p)
            keep = c > 0
            cu, pu = c[keep].astype(np.float64), p[keep]
            X = rng.standard_normal((keep.sum(), n))
            X *= np.sqrt(n) / np.linalg.norm(X, axis=1, keepdims=True)
            if law == "white":
                D = rng.standard_normal((len(cu), m)) * np.sqrt(cu)[:, None]
            elif law == "mean":
                D = cu[:, None] * rng.standard_normal((1, m)) + 0 * cu[:, None]
            else:
                D = rng.standard_normal((len(cu), m)) * np.sqrt(cu / np.sqrt(1 + 2 * 3000 * pu))[:, None]
            G = D.T @ X                                   # m x n
            XG = X @ G.T                                  # tokens x m
            raw = ((XG ** 2) * cu[:, None]).sum(0) / ((G * G).sum(1) * n * P)
            tok = ((D ** 2) * cu[:, None]).sum(0) / (P * (D ** 2).sum(0))
            rows.append((raw.mean(), tok.mean()))
        r = np.array(rows)
        d = (r[:, 0] - r[:, 1]) * n
        corr = (r[:, 0] - 1 / n) / (1 + 1 / n)
        rec = {"n": n, "law": law, "P_tok": 1 / r[:, 1].mean(), "raw_inv": r[:, 0].mean(), "n_x_(raw-tok)": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)),
               "P_corr(probe)": 1 / corr.mean(), "h": np.pi / 2 / r[:, 1].mean() - 1, "h_over_n": (np.pi / 2 / r[:, 1].mean() - 1) / n}
        out.append(rec)
        print(f"n {n:5d} {law:8s} P_tok {rec['P_tok']:8.1f}  n(raw-tok) {rec['n_x_(raw-tok)']:.3f} +- {rec['se']:.3f}  probe-corrected P {rec['P_corr(probe)']:8.1f}  h/n {rec['h_over_n']:.3f}  sqrt(1+h/n) {np.sqrt(1+rec['h_over_n']):.3f}", flush=True)
json.dump(out, open("ke_width.json", "w"), indent=1)
