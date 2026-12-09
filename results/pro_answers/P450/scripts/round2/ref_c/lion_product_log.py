# Referee: Lion step-2 kernel on a product kink argument (B = 1, e.g. a trained gain: g_l = dz_l * yhat_l).
# a = kappa' Z1 Z2 + (Z1 + t d)(Z2 + t e) = (1+kappa') Z1' Z2' + t^2 d e kappa'/(1+kappa'),  Zj' = Zj + t(.)/(1+kappa').
# First order factorises (no t log t), but sign(a) != sign(Z1' Z2') on a hyperbola layer |Z1' Z2'| < c t^2 of mass
# ~ t^2 log(1/t): Lion's sign kernel does carry a log, one order beyond the t^2 jet. Sign descent (kappa' = 0) has none.
import numpy as np
b1, b2 = 0.9, 0.99
kp = b1 * (1 - b2) / (1 - b1)
rng = np.random.default_rng(0)
N = 4 * 10 ** 7
for t in (0.1, 0.03, 0.01, 0.003):
    cnt = 0
    for _ in range(4):
        Z1, Z2, d, e = (rng.standard_normal(N // 4) for _ in range(4))
        a = kp * Z1 * Z2 + (Z1 + t * d) * (Z2 + t * e)
        f = (Z1 + t * d / (1 + kp)) * (Z2 + t * e / (1 + kp))
        cnt += np.count_nonzero(np.sign(a) != np.sign(f))
    P = cnt / N
    print(f"t={t}: P(mismatch)={P:.3e}  P/t^2={P/t**2:.4f}  P/(t^2 log(1/t))={P/(t*t*np.log(1/t)):.4f}  ({cnt} events)", flush=True)
