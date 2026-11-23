"""Placeholder evaluation at the demo's shape (V = 50304, B = 256, S = 1024, P = B S): block-0 P_eff under uniform ids
and an illustrative Zipf(1) law (NOT the real GPT-2/FineWeb table, which is a declared input not in hand), by the
trace form 1/(1/P + (1 - 1/P) sum p^2) and by the expectation of the ratio in the many-uses limit
(c_v = P p_v, 1/P_eff = 1/P + E[sum p_v^2 z_v^2 / sum p_v z_v^2], z ~ N(0,1), MC over z). Then h, slope onset at
tau = plan.TAU, and the first-step transfer 256 -> 2048 sqrt((1 + h/n1)/(1 + h/n0)) per the meeting law."""
import math
import numpy as np

V, B, S = 50304, 256, 1024
P = B * S
TAU = 0.083   # plan.TAU (verdicts.drift_tolerance over 3 doublings), as quoted in the brief

def report(name, inv):
    peff = 1 / inv
    h = math.pi * peff / 2 - 1
    onset = h * (1 / (2 * TAU) - 1)
    t = math.sqrt((1 + h / 2048) / (1 + h / 256))
    secant = math.log2(t) / 3
    print(f"{name:34s} P_eff {peff:10.1f}  h {h:10.1f}  slope onset {onset:10.0f}  transfer 2048/256 {t:.3f}  "
          f"secant {secant:+.3f}/doubling")

uniform_p2 = 1 / V
report("uniform, trace = ratio (equal c)", 1 / P + (1 - 1 / P) * uniform_p2)
p = 1 / np.arange(1, V + 1)
p /= p.sum()
p2 = float((p ** 2).sum())
report("Zipf(1), trace form", 1 / P + (1 - 1 / P) * p2)
rng = np.random.default_rng(0)
vals = []
for _ in range(400):
    z2 = rng.standard_normal(V) ** 2
    vals.append(float((p ** 2 * z2).sum() / (p * z2).sum()))
vals = np.array(vals)
print(f"  Zipf(1) E-ratio part {vals.mean():.5f} +- {vals.std(ddof=1)/math.sqrt(len(vals)):.5f} vs sum p^2 {p2:.5f}")
report("Zipf(1), expectation of the ratio", 1 / P + vals.mean())
