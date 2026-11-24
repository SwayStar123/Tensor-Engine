"""Drift of the shared-lr optimum per unit weight from one group's crossover factor (premise F_g), and the largest |w_g| inside tau."""
import numpy as np
TAU = 0.083
d = lambda h, n: 0.5 * np.log2((1 + h / n) / (1 + h / (2 * n)))     # octaves per doubling n -> 2n, per unit w_g, positive = rises
print("h      | 256->512  512->1024  1024->2048 | secant 256->2048 | w_max first doubling | w_max secant | w_max worst doubling")
for h in (27, 40, 43, 100, 150, 300, 1000, 2600):
    ds = [d(h, n) for n in (256, 512, 1024)]
    sec = np.mean(ds)
    print(f"{h:6d} | {ds[0]:.4f}    {ds[1]:.4f}     {ds[2]:.4f}     | {sec:.4f}           | {TAU / ds[0]:.2f}                 | {TAU / sec:.2f}         | {TAU / max(ds):.2f}")
print("sup over h of the per-doubling factor = 0.5 (h -> inf): |w_g| <= 2 tau = %.3f is safe for every h" % (2 * TAU))
print("\nWith the remaining weight 1 - w_g on collapsed reads of fan h_c (all same sign, w in [0,1]): w_max = (tau - d(h_c)) / (d(h_g) - d(h_c))")
print("h_g    | h_c=0: first, secant | h_c=27: first, secant | h_c=43: first, secant")
for h in (100, 150, 300, 1000, 2600):
    row = []
    for hc in (0, 27, 43):
        f = lambda n: (TAU - d(hc, n)) / (d(h, n) - d(hc, n))
        sec = (TAU - np.mean([d(hc, n) for n in (256, 512, 1024)])) / (np.mean([d(h, n) for n in (256, 512, 1024)]) - np.mean([d(hc, n) for n in (256, 512, 1024)]))
        row.append(f"{f(256):.2f}, {sec:.2f}")
    print(f"{h:6d} | " + " | ".join(row))
