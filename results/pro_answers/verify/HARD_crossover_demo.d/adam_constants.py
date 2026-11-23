"""Section 3.3's scalar Adam constants by Monte Carlo (numpy): u_s = mhat_s / sqrt(vhat_s) on i.i.d. N(0,1) gradients.

Independent-history factor on P_eff at step s: F_s = (2/pi) E u_s^2 / (E[u_s g_s])^2 (Stein: the response to the
current gradient; the diagonal term over the coherent one, 1 for a sign step). Frozen-v control: (2/pi)/(1 - b1^2).
"""
import math

import numpy as np

B1, B2, CHAINS, STEPS = 0.9, 0.95, 2_000_000, 400
rng = np.random.default_rng(0)
m = np.zeros(CHAINS)
v = np.zeros(CHAINS)
claimed = {1: 1.0, 2: 1.484, 3: 1.883, 5: 2.469, 10: 3.179, 20: 3.469, 30: 3.478}
for step in range(1, STEPS + 1):
    g = rng.standard_normal(CHAINS)
    m = B1 * m + (1 - B1) * g
    v = B2 * v + (1 - B2) * g * g
    if step in claimed or step == STEPS:
        u = (m / (1 - B1 ** step)) / np.sqrt(v / (1 - B2 ** step))
        second, response = float((u * u).mean()), float((u * g).mean())
        se = float((u * g).std() / math.sqrt(CHAINS))
        factor = (2 / math.pi) * second / response ** 2
        print(f"s {step:3d}: E u^2 {second:.6f}  factor {factor:.4f} +- {2 * factor * se / response:.4f}"
              f"  claimed {claimed.get(step, 3.4464)}" + ("  (stationary: E u^2 claimed 0.051102)" if step == STEPS else ""))
print("frozen-v control (2/pi)/(1-b1^2) =", (2 / math.pi) / (1 - B1 ** 2), "(claimed 3.351; must differ from 3.4464)")
