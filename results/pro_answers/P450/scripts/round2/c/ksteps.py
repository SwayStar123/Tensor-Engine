# Sign descent, all k: m_k = C(k,2) M t^2 + O(t^3) (Prop M3).  Row form at n = 4e6, 12 seeds, with the exactly
# centred control variate k t c_n mean(sign v0 sign psi'(h0)) (expectation 0) subtracted; M from asym.predict.
import numpy as np
from math import sqrt, pi
from sim import ACT
from asym import predict


def run(n, name, t, seed, steps, y=1.0, b=1.0):
    rng = np.random.default_rng(seed)
    psi, dpsi = ACT[name]
    x = rng.standard_normal(n)
    cn = np.mean(np.abs(x))
    h0 = rng.standard_normal(n) * sqrt(np.mean(x * x))
    h, v = h0.copy(), rng.standard_normal(n)
    Z = np.mean(np.sign(v) * np.sign(dpsi(h0)))
    for step in range(steps):
        chi = v @ psi(h) / n - y
        h, v = h - t * cn * np.sign(chi * v * dpsi(h)), v - t * b * np.sign(chi * psi(h))
    return np.mean(h - h0) - steps * t * cn * Z


c = sqrt(2 / pi)
for name in ("relu", "silu"):
    L, M, _ = predict(name, "sign", c=c)
    for t in (0.05, 0.02):
        for k in (2, 3, 4):
            vals = [run(4000000, name, t, s, k) for s in range(12)]
            print(f"{name} t={t} m_{k}/t^2 = {np.mean(vals)/t**2:.4f} +- {np.std(vals)/sqrt(12)/t**2:.4f}"
                  f"   C(k,2) M = {k*(k-1)/2*M:.4f}", flush=True)
