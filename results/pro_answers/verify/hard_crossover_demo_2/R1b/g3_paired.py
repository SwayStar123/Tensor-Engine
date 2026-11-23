"""Paired A-B differences of the four step-1 statistics (same features, same batches; 12 seeds)."""
import numpy as np, g3
for n in g3.WID:
    d = np.array([np.array(g3.stats("A", n, s, nb=150)) - np.array(g3.stats("B", n, s, nb=150)) for s in range(12)])
    mu, se = d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d))
    print(f"n={n} A-B: rho2 {mu[0]:+.4f}({se[0]:.4f})  P_x {mu[1]:+.2f}({se[1]:.2f})  P_Gbar {mu[2]:+.2f}({se[2]:.2f})  h(1) {mu[3]:+.2f}({se[3]:.2f})", flush=True)
