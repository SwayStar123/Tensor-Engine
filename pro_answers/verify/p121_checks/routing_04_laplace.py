"""Checks 5: eq (97) L(u,v), (98)-(99) E Q, E Q^2 by Laplace quadrature vs Monte Carlo; plus E sqrt(Q), E A4/A1^4."""
import numpy as np
from math import comb
from routing_common import *
from routing_laplace import Lap, mc_chunks

CASES = [(8, 2, 1.0, "softplus"), (16, 4, 0.5, "sigmoid"), (4, 1, 2.0, "sqrtsp"), (6, 6, 1.0, "softplus"), (8, 2, 0.5, "sqrtsp"), (16, 4, 1.0, "sigmoid"), (6, 3, 2.0, "softplus")]
UV = [(1.0, 0.5), (0.3, 2.0)]
M = 4_000_000
for ci, (N, k, sig, hn) in enumerate(CASES):
    print(f"\n=== N={N} k={k} sigma={sig} h={hn} ===")
    L = Lap(hn, sig, N, k)
    acc = {key: [] for key in ["Q", "sqQ", "Q2", "r4", "E0", "E1"]}
    for ch in mc_chunks(hn, sig, N, k, M, 100 + ci):
        A1, A2, A4 = ch["A1"], ch["A2"], ch["A4"]
        acc["Q"].append(A2 / A1 ** 2)
        acc["sqQ"].append(np.sqrt(A2) / A1)
        acc["Q2"].append(A2 ** 2 / A1 ** 4)
        acc["r4"].append(A4 / A1 ** 4)
        acc["E0"].append(np.exp(-UV[0][0] * A1 - UV[0][1] * A2))
        acc["E1"].append(np.exp(-UV[1][0] * A1 - UV[1][1] * A2))
    acc = {a: np.concatenate(b) for a, b in acc.items()}
    for key, (u, v) in zip(["E0", "E1"], UV):
        m, se = stat(acc[key])
        ctrl = [("C(N,k) instead of C_{N,k}", L.L(u, v, Ck=comb(N, k))[0])] if k > 1 else None
        if k == 1:
            print("     (k=1: C(N,k)=C_{N,k}=N, control not applicable)")
        report(f"(97) L(u={u},v={v})", L.L(u, v)[0], m, se, ctrl)
    m, se = stat(acc["Q"])
    f = L.inv(2, 2, 1)
    report("(99) E Q = int u (-dL/dv)(u,0) du", f, m, se, [("integrate u^0 (E A2/A1)", L.inv(1, 2, 1)), ("u^{q-1} w/ 1/Gamma dropped x2", 2 * f)])
    m, se = stat(acc["Q2"])
    f = L.inv(4, 2, 2)
    report("(99) E Q^2 = (1/6) int u^3 d2L/dv2 du", f, m, se, [("1/2 instead of 1/6", 3 * f), ("u^2 weight (1/2 int u^2..)", L.inv(3, 2, 2))])
    m, se = stat(acc["r4"])
    f = L.inv(4, 4, 1)
    report("(98) E A4/A1^4 (=(89) r=4 times N)", f, m, se, [("E Q^2 instead", L.inv(4, 2, 2))])
    m, se = stat(acc["sqQ"])
    f = L.Esqrt_Q()
    report("E sqrt(Q) via 2-D Laplace integral of (97)", f, m, se, [("E Q (sqrt omitted)", L.inv(2, 2, 1))])
    # direct nested scipy.quad cross-check of the grid engine at one (u,v)
    if ci in (0, 3):
        from scipy.integrate import quad
        from scipy.stats import norm
        from math import factorial
        u, v = UV[0]
        h = H[hn][0]
        Ck = factorial(N) / (factorial(k - 1) * factorial(N - k))
        Hq = lambda t: quad(lambda x: norm.pdf(x, scale=sig) * np.exp(-u * h(x) - v * h(x) ** 2), t, 12 * sig)[0]
        outer = quad(lambda t: norm.pdf(t, scale=sig) * norm.cdf(t, scale=sig) ** (N - k) * np.exp(-u * h(t) - v * h(t) ** 2) * Hq(t) ** (k - 1), -12 * sig - 10, 12 * sig, limit=200, epsabs=1e-12, epsrel=1e-11)[0]
        a, b = Ck * outer, L.L(u, v)[0]
        check("(97) nested scipy.quad vs grid engine agree", abs(a - b) < 1e-8, f"quad={a:.10g} grid={b:.10g}")
# identity h: (97) with v>0 (signed scores, positive-v convergence)
N, k, sig = 6, 2, 1.0
L = Lap("identity", sig, N, k)
rows = []
for ch in mc_chunks("identity", sig, N, k, M, 777):
    rows.append(np.exp(-0.3 * ch["A1"] - 0.5 * ch["A2"]))
m, se = stat(np.concatenate(rows))
report("(97) identity h, N=6 k=2, L(0.3,0.5)", L.L(0.3, 0.5)[0], m, se, [("C(N,k)", L.L(0.3, 0.5, Ck=comb(N, k))[0])])
finish()
