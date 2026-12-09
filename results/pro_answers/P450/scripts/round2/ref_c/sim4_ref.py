# Referee: T1c sim4 (relu, B = 1, sign on W and R) mean_3 = m2 closed form (Thm M1 with outer c -> c0) and its local
# exponents; series check; then T1c's own sim4.run at n = 3000 with 24 seeds (shared across t) for the measured exponents.
import sys
from math import sqrt, pi, log, erf, exp
import numpy as np
sys.path.insert(0, "../../t1c") if False else None
phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
s, c, c0, b = 1 / sqrt(2), 1 / sqrt(2 * pi), 1.3 / (2 * sqrt(2 * pi)), 1.0
def chi1(t):  # f1 - 1, relu rows, closed form
    EVp, EVm = phi(0) + t * b / 2, -phi(0) + t * b / 2
    EGp = s * phi(0) + t * c / 2
    u = t * c / s
    EGm = s * phi(u) - t * c * (1 - Phi(u))
    return EVp * EGp + EVm * EGm - 1
def m2(t):
    br = 0.25 + (1 - Phi(t * c / s)) * (2 * Phi(t * b) - 1.5)
    return -np.sign(chi1(t)) * t * c0 * br
ts = (0.25, 0.5, 1.0)
v = [m2(t) for t in ts]
print("closed form m2/t^2:", [round(x / t**2, 5) for x, t in zip(v, ts)], "chi1:", [round(chi1(t), 4) for t in ts])
print("local exponents:", round(log(v[1] / v[0], 2), 4), round(log(v[2] / v[1], 2), 4))
ser = lambda t: c0 * (t**2 * (b + c / (2 * s)) * phi(0) - 2 * t**3 * (b * c / s) * phi(0) ** 2)
print("series (to t^3) m2/t^2:", [round(ser(t) / t**2, 5) for t in ts], " t->0 limit M =", round(c0 * (b + c / (2 * s)) * phi(0), 5))
for t in (1e-2, 1e-3):
    print(f"  t={t}: closed {m2(t)/t**2:.6f}  series {ser(t)/t**2:.6f}  (m2 - series)/t^4 = {(m2(t)-ser(t))/t**4:.4f}")
if len(sys.argv) > 1:
    sys.path.insert(0, "/home/user/Tensor-Engine/results/pro_answers/P450/scripts/t1c")
    import importlib.util
    spec = importlib.util.spec_from_file_location("sim4", "/home/user/Tensor-Engine/results/pro_answers/P450/scripts/t1c/sim4.py")
    src = open(spec.origin).read().split("for opt in")[0]
    ns = {}
    exec(src, ns)
    run = ns["run"]
    nseeds = int(sys.argv[1])
    for opt in ("sign", "adam"):
        M = np.array([[run(3000, opt, t, 3, sd) for t in ts] for sd in range(nseeds)])
        mean = M.mean(0)
        se = M.std(0) / sqrt(nseeds)
        e1 = np.log2(M[:, 1] / M[:, 0])
        e2 = np.log2(M[:, 2] / M[:, 1])
        print(opt, "n=3000 m2/t^2:", np.round(mean / np.array(ts) ** 2, 4), "+-", np.round(se / np.array(ts) ** 2, 4),
              " exponents of the mean:", round(log(mean[1] / mean[0], 2), 3), round(log(mean[2] / mean[1], 2), 3),
              " per-seed exps mean+-se:", round(e1.mean(), 3), round(e1.std() / sqrt(nseeds), 3), round(e2.mean(), 3), round(e2.std() / sqrt(nseeds), 3), flush=True)
