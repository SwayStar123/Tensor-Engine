"""Diagnostic for the embedding-path gain: Phi = n |W_T|_F^2 / m (the sign-step of an embedding row moves the read
output by eta * sqrt(2/pi) * sqrt(Phi) per coordinate-normalised residual). Evaluated at each width's measured
optimum eta* and at one fixed eta. Usage: python g1_phi.py law mode P eta_fixed opt64,opt128,opt256,opt512 [m loss]"""
import sys
import numpy as np
import g1

name, mode, P, fix = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
opts = [float(x) for x in sys.argv[5].split(",")]
M = int(sys.argv[6]) if len(sys.argv) > 6 else 8
g1.LOSS = sys.argv[7] if len(sys.argv) > 7 else "quad"
p = g1.law(name)
V, m = len(p), M
rows = []
for n, o in zip((64, 128, 256, 512), opts):   # zip stops at the optima given
    acc = []
    for sd in range(3):
        E0 = np.random.default_rng(sd).standard_normal((V, 512))
        W0 = np.random.default_rng(40_000 + sd).standard_normal((m, 512))
        A = g1.targets(V, m, sd)
        d = {}
        L = g1.losses(p, A, E0, W0, n, sd, [o, fix], mode, 128, P, 1.0, diag=d)
        acc.append(np.r_[d["Phi"], L])
    a = np.array(acc)
    mu, se = a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a))
    rows.append(mu)
    print(f"n={n}: at eta*=2^{o:+.2f}: Phi {mu[0]:.2f}({se[0]:.2f}) loss {mu[2]:.4f} | at eta=2^{fix}: Phi {mu[1]:.2f}({se[1]:.2f}) loss {mu[3]:.4f}", flush=True)
r = np.array(rows)
lo = np.array(opts)
print("dlog2 Phi*/doubling:", np.round(np.diff(np.log2(r[:, 0])), 3), " dlog2 Phi(fixed eta)/doubling:", np.round(np.diff(np.log2(r[:, 1])), 3))
print("log2(eta* sqrt(Phi*)):", np.round(lo + 0.5 * np.log2(r[:, 0]), 3))
