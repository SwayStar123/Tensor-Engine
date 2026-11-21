import numpy as np
from mixed import sim
S, rho_c, chi, q0 = 4, 0.3, (1.0, -0.5, 2.0, 1.0), 1.0
par = (1.1, 0.9, 0.4, 0.5, 1.2, 1.3, 0.5, 0.7)
for L in (8, 32):
    fin = [sim(1200, ["am"] * L, 1.5 / L, S, rho_c, chi, par, q0, sd) for sd in (1, 2, 3)]
    print(f"interleaved L={L} n=1200: {[round(float(x), 4) for x in fin]} mean {np.mean(fin):.4f}", flush=True)
