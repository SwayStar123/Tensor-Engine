# Referee: extrapolate the tanh ratio |b_j/b_{j-1}| (tanh_rate.out) to j -> inf by a fit R + a/j + b/j^2 (j >= 12).
import numpy as np
rows = [l.split() for l in open("tanh_rate.out") if "|b_j" in l and l.split()[-1] != "-"]
j = np.array([int(r[0]) for r in rows]); q = np.array([float(r[-1]) for r in rows])
m = j >= 12
for deg in [2, 3]:
    X = np.vstack([np.ones(m.sum())] + [1.0/j[m]**k for k in range(1, deg+1)]).T
    c = np.linalg.lstsq(X, q[m], rcond=None)[0]
    print(f"deg {deg}: R = {c[0]:.7f}  (pinch 1/|u*| = 0.684076; Prop 1.3 kappa = 0.6829)")
