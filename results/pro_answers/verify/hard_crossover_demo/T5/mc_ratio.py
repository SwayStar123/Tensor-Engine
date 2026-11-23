"""The same MC as mc_meeting.py against P_eff as the EXPECTATION of the ratio (P300 (8), P161 item 1):
1/P_eff = E_batch E_d [d^T S^2 d / (K d^T S d)] for the collision Gram S (blocks of ones per token: d^T S d =
sum_v c_v z_v^2, d^T S^2 d = sum_v c_v^2 z_v^2, z_v ~ N(0,1)), by MC over batches and d. Against the ratio of
expectations 1/K + (1 - 1/K) sum p^2 (the trace formula `use_kernels` computes today)."""
import math
import numpy as np
from mc_meeting import run, zipf, uniform

def inv_peff_ratio(law, K, batches=4000, rows=64, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(batches):
        c = np.bincount(rng.choice(len(law), size=K, p=law), minlength=len(law)).astype(float)
        c = c[c > 0]
        z2 = rng.standard_normal((rows, len(c))) ** 2
        out.append(((z2 * c ** 2).sum(1) / (K * (z2 * c).sum(1))).mean())
    out = np.array(out)
    return out.mean(), out.std(ddof=1) / math.sqrt(len(out))

for name, law in (("uniform", uniform), ("zipf1.1", zipf)):
    K = 256
    inv, inv_se = inv_peff_ratio(law, K)
    trace = 1 / K + (1 - 1 / K) * float((law ** 2).sum())
    print(f"{name}: 1/P_eff expectation-of-ratio {inv:.5f} +- {inv_se:.5f} (P_eff {1/inv:.2f}); trace {trace:.5f} "
          f"(P_eff {1/trace:.2f})")
    for n in (64, 256, 1024):
        mc, se = run(law, K, n)
        pred = n * (1 + 2 / math.pi * (n - 1) * inv)
        print(f"   n={n:5d} MC {mc:10.2f} +- {se:7.2f}  law(E ratio) {pred:10.2f} (z={(mc-pred)/se:+.2f})  "
              f"h={math.pi/(2*inv)-1:.2f}")
