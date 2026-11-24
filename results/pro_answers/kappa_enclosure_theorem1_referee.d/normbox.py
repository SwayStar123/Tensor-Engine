# fix (ii): the clamped normaliser box contains N(K') for every entrywise-nonnegative K' in the box with K'_aa >= dmin;
# the unclamped corner formula (lower end (K^-E)/sqrt(Ku Ku)) is not the box's range when K^-E < 0 (shown by a case)
import numpy as np
rng = np.random.default_rng(5)
viol_fixed, viol_naive_lo, n = 0, 0, 0
for _ in range(20000):
    dmin = 1 + rng.integers(0, 4)*0.3557755
    Kh = np.array([[dmin + rng.uniform(0, 1), rng.uniform(0, 0.05)], [0, dmin + rng.uniform(0, 1)]]); Kh[1, 0] = Kh[0, 1]
    E = np.array([[rng.uniform(0, 0.5), rng.uniform(0, 0.1)], [0, rng.uniform(0, 0.5)]]); E[1, 0] = E[0, 1]
    Kl = np.maximum(Kh - E, 0)
    Kl[0, 0], Kl[1, 1] = max(Kh[0, 0] - E[0, 0], dmin), max(Kh[1, 1] - E[1, 1], dmin)
    Ku = Kh + E
    lo = Kl[0, 1]/np.sqrt(Ku[0, 0]*Ku[1, 1])
    hi = min(1, Ku[0, 1]/np.sqrt(Kl[0, 0]*Kl[1, 1]))
    naive_lo = (Kh[0, 1] - E[0, 1])/np.sqrt(Ku[0, 0]*Ku[1, 1])   # the swarm's corner formula, no clamp
    for _ in range(20):
        Kp = np.clip(Kh + E*rng.uniform(-1, 1, (2, 2)), 0, None)
        Kp[1, 0] = Kp[0, 1]
        Kp[0, 0], Kp[1, 1] = max(Kp[0, 0], dmin), max(Kp[1, 1], dmin)
        if np.any(np.abs(Kp - Kh) > E + 1e-15):
            continue
        c = Kp[0, 1]/np.sqrt(Kp[0, 0]*Kp[1, 1])
        n += 1
        viol_fixed += not (lo - 1e-15 <= c <= hi + 1e-15)
        Kq = Kh + E*rng.uniform(-1, 1, (2, 2)); Kq[1, 0] = Kq[0, 1]   # unconstrained box point (K_ab may be < 0)
        if min(Kq[0, 0], Kq[1, 1]) > 0:
            viol_naive_lo += Kq[0, 1]/np.sqrt(Kq[0, 0]*Kq[1, 1]) < naive_lo - 1e-15
print("points %d, fixed-box violations %d, naive-lower-end violations %d" % (n, viol_fixed, viol_naive_lo))
# explicit: K^ off-diag 0.004, E 0.01, diagonals 2 +- 0.5: naive lower end uses (K^-E)/sqrt((K^-E)(K^-E)) = -0.006/1.5
print("example K^_ab=0.004, E_ab=0.01, diag 2+-0.5: swarm corner %.4f, true inf over the unclamped box %.4f, fixed (K>=0) lower end 0" % (-0.006/2.5, -0.006/1.5))
