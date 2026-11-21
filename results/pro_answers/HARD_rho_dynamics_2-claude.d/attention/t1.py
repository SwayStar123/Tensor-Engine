import time, numpy as np, torch
from rec import rec, closed
from sim import run, embed
t0 = time.time()
S, rho_c = 4, 0.3
rb0 = rho_c + (1 - rho_c) / S
chi = (1.0, -0.5, 2.0, 1.0)
sV, sO, q0 = 1.1, 0.9, 1.0
n = 2000
print("A.3 check: closed form (L=inf) | exact recursion at L (n=inf) | recursion at L=2048 | torch finite n, 3 seeds; n =", n)
for (L, c0, eV, eO) in ((16, 1.5, 0.4 / 1.1, 0.5 / 0.9), (16, 6.0, 0.4 / 1.1, 0.5 / 0.9), (32, 3.0, 1.0, 1.0)):
    A = c0 ** 2 * (sV * sO) ** 2 / q0
    par = dict(sV=sV, sO=sO, etaV=eV * sV, etaO=eO * sO)
    fin = [run(n, ['a'] * L, c0 / L, embed(n, S, rho_c, q0, sd), chi, par, sd) for sd in (1, 2, 3)]
    R = rec(L, c0 / L, rb0, sV, sO, eV, eO, q0, full=True)
    print(f"L={L} c0={c0} A={A:.3f} e=({eV:.3f},{eO:.3f}): closed {closed(A, rb0, eV, eO):.5f} | rec(L) {R['rho']:.5f} | rec(2048) "
          f"{rec(2048, c0 / 2048, rb0, sV, sO, eV, eO, q0):.5f} | sim {[round(o['rho'], 4) for o in fin]} mean {np.mean([o['rho'] for o in fin]):.4f}"
          f" | makeup2 rec {R['makeup2']:.4f} sim {[round(o['makeup2'], 3) for o in fin]} | min normalised offdiag Gram (sim) {min(o['minoff'] for o in fin):.4f}", flush=True)
print("time", time.time() - t0)
