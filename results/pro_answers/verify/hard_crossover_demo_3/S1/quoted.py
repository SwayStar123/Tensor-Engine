"""Closed-form numbers quoted in DETAILS.md: schedule sums, the proved share bound, step ratios."""
import sys, math, json, numpy as np
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.release.train import _schedule
from profile_law import run as clock
sched = [_schedule(t, 512, 0.02, 0.1) for t in range(512)]
Lam = np.concatenate([[0], np.cumsum(sched)])
pi2, cA = 0.00773172, 1.165
print("Lambda_t:", {t: round(float(Lam[t]), 2) for t in (4, 8, 16, 19, 20, 32, 40, 64, 128, 512)})
print("proved share bound sqrt(s_t) <= (sqrt(pi2) + 2a)(1+a)/(1-a), a = cA * 2^-8 * Lambda_t:")
for t in (4, 8, 16, 20, 32, 40, 64):
    a = cA * Lam[t] / 256
    b = ((math.sqrt(pi2) + 2 * a) * (1 + a) / (1 - a)) ** 2 if a < 1 else float("inf")
    print(f"  t={t:3d} a={a:.4f} s <= {b:.4f}")
tstar = next(t for t in range(1, 512) if ((math.sqrt(pi2) + 2 * cA * Lam[t] / 256) * (1 + cA * Lam[t] / 256) / (1 - cA * Lam[t] / 256)) ** 2 > 0.071)
print("first t with bound > 0.071 (T2.6: h <= 128 needs s >= 0.071):", tstar)
print("heuristic coherent-phase share: pi2 + (F cA 2^-8 Lambda_k*)^2, F<=1:", {k: round(pi2 + (cA * Lam[k] / 256) ** 2, 5) for k in (4, 8, 11, 16)})
print("\nstep ratio sqrt(1 + h/n), h = pi P/2 - 1")
cases = {"floor 1/p_max 24.65": 24.65, "token-blind mean pi2/pi3 32.73": 32.73, "direct stage-0 35.8": 35.8, "white noise 1/pi2 129.3": 129.3,
         "stage-2 envelope max 352": 352.0}
for n in (256, 512, 1024, 2048):
    for t in (32, 128, 512):
        cases[f"clock N P_N t={t} n={n}"] = clock("N", n, t)[t]["P_N"]
for name, P in cases.items():
    h = math.pi * P / 2 - 1
    ns = [int(name.split("n=")[1])] if "n=" in name else (256, 512, 1024, 2048)
    print(f"  {name:34s} P {P:7.1f} h {h:7.1f}  " + "  ".join(f"n={n}: {math.sqrt(1 + h / n):.3f}" for n in ns))
