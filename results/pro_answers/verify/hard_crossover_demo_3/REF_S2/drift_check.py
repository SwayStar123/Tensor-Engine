"""Recompute S2's drift-per-unit-weight table; add the registered gate's least-squares slope a = (-.3,-.1,.1,.3)."""
import numpy as np
TAU = 0.083
delta = lambda h, n: 0.5 * np.log2((1 + h / n) / (1 + h / 256))
ns = np.array([256, 512, 1024, 2048]); a = np.array([-.3, -.1, .1, .3])
print("h    | per doubling (256>512, 512>1k, 1k>2k) | secant | LS slope (gate) | w_max first | w_max secant | w_max LS | delta(2048)")
for h in (27, 40, 43, 100, 150, 300, 1000, 2600, 1e9):
    d = -np.array([delta(h, n) for n in ns])          # drift per unit w: -delta
    inc = np.diff(d); sec = (d[-1] - d[0]) / 3; ls = a @ d
    print(f"{h:6.0f} | {inc[0]:.4f} {inc[1]:.4f} {inc[2]:.4f} | {sec:.4f} | {ls:.4f} | {TAU/inc[0]:.2f} | {TAU/sec:.2f} | {TAU/ls:.2f} | {-d[-1]:+.3f}")
