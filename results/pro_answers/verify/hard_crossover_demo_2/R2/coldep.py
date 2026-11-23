"""Cotangent-column dependence after step 1 (the premise T2.1 adds). Quadratic rows, Adam(0.9,0.95) sign-type steps.
Variants of the gradient G_t = G0_t + dW C_t  (C_t = X'X/P the batch covariance, G0_t the gradient at W_0):
  full : all of dW C_t      (real training: cotangents depend on the atoms' column values through dW x)
  off  : dW (C_t - diag C_t)  (own-column dependence removed, coherent feedback kept)
  diag : dW diag C_t          (own-column dependence only)
  none : G0_t                 (T2.1's premise holds)
Reports D = E dW_ij^2, C from the fresh action A^2 = n D + n(n-1) C, fan h = D/C - 1, at T = 1, 5, 20, 60."""
import sys, numpy as np
SP = "<scratch>"
p = np.load(SP + "/work/DATA/unigram.npy")
p = p / p.sum()
n, P, rows, eta0, snr = int(sys.argv[1]), int(sys.argv[2]), 48, float(sys.argv[3]), 0.3
b1, b2 = 0.9, 0.95
TS = (1, 5, 20, 60)
out = {v: {T: [] for T in TS} for v in ("full", "off", "diag", "none")}
for seed in range(6):
    r = np.random.default_rng(seed)
    E = r.standard_normal((len(p), n)).astype(np.float32)
    wstar = snr * r.standard_normal((rows, n)).astype(np.float32) / np.sqrt(n)
    Xf = E[r.choice(len(p), size=4096, p=p)]
    for v in out:
        rr = np.random.default_rng(1000 + seed)
        dW = np.zeros((rows, n), np.float32)
        m = np.zeros_like(dW)
        vv = np.zeros_like(dW)
        for t in range(1, max(TS) + 1):
            X = E[rr.choice(len(p), size=P, p=p)]
            y = X @ wstar.T + rr.standard_normal((P, rows)).astype(np.float32)
            G = -(y.T @ X) / P
            if v != "none":
                C = X.T @ X / P
                dg = np.diag(C).copy()
                if v == "full":
                    G = G + dW @ C
                elif v == "off":
                    G = G + dW @ C - dW * dg
                else:
                    G = G + dW * dg
            m = b1 * m + (1 - b1) * G
            vv = b2 * vv + (1 - b2) * G * G
            dW = dW - (eta0 / n) * (m / (1 - b1 ** t)) / (np.sqrt(vv / (1 - b2 ** t)) + 1e-12)
            if t in TS:
                D = float((dW ** 2).mean())
                A2 = float(((Xf @ dW.T) ** 2).mean())
                Cc = (A2 - n * D) / (n * (n - 1))
                out[v][t].append((D, Cc, D / Cc - 1))
print(f"# n={n} P={P} eta0={eta0} rows={rows} seeds=6  (eta = eta0/n)")
for T in TS:
    line = f"T={T:3d} "
    for v in out:
        a = np.array(out[v][T])
        line += f"| {v}: D/eta^2 {a[:,0].mean()/(eta0/n)**2:8.2f} h {a[:,2].mean():7.1f}({a[:,2].std()/np.sqrt(6):.1f}) "
    print(line)
