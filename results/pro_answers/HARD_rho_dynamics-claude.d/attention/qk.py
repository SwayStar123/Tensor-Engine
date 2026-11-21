import numpy as np
from attn import sim
S, rho_c, chi = 4, 0.3, (1.0, -0.5, 2.0, 1.0)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
for n in (300, 600, 1200, 2400):
    rows = []
    for sd in (1, 2, 3):
        o = sim(n, 4, 1.5 / 4, S, rho_c, chi, 1.1, 0.9, 0.4, 0.5, 1.0, sd, qk=(1.0, 1.0, 0.5, 0.5))
        A = o["logits1"][1]
        A = A - A.mean(1, keepdims=True)
        rows.append((np.mean(o["grad_rel"]), np.sqrt((A ** 2).mean()), o["rho"]))
    r0 = [sim(n, 4, 1.5 / 4, S, rho_c, chi, 1.1, 0.9, 0.4, 0.5, 1.0, sd)["rho"] for sd in (1, 2, 3)]
    print(f"n={n}: max|E_ij| (logit-gradient scalar) {np.mean([r[0] for r in rows]):.4f}  x sqrt(n) = {np.mean([r[0] for r in rows])*np.sqrt(n):.3f};"
          f" rms centred logit at time 1 (3 seeds) {[round(r[1],3) for r in rows]}; rho_1 with QK {[round(r[2],4) for r in rows]} frozen QK {[round(x,4) for x in r0]}")
o = sim(1200, 4, 1.5 / 4, S, rho_c, chi, 1.1, 0.9, 0.4, 0.5, 1.0, 1, qk=(1.0, 1.0, 0.5, 0.5))
print("time-1 logits, block 2, seed 1 (n=1200):\n", o["logits1"][1])
o = sim(1200, 4, 1.5 / 4, S, rho_c, chi, 1.1, 0.9, 0.4, 0.5, 1.0, 2, qk=(1.0, 1.0, 0.5, 0.5))
print("seed 2:\n", o["logits1"][1])
