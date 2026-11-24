"""Focus 3: constants of the answer's `w2` scale-mixture law (T3.7). x = s b, s = silu(a), a, b ~ N(0, 1/3) independent.
Kurtosis of x and the one-dominant-token factor 1/P_eff = (E|s|)^2 / E s^2, by quadrature and by a direct sign step."""
import numpy as np
from scipy.integrate import quad

SD = np.sqrt(1 / 3)
silu = lambda a: a / (1 + np.exp(-a))
moment = lambda f: quad(lambda a: f(silu(a)) * np.exp(-a * a / (2 * SD**2)) / (SD * np.sqrt(2 * np.pi)), -12, 12, epsabs=1e-13)[0]
s1, s2, s4 = moment(abs), moment(lambda s: s * s), moment(lambda s: s**4)
print(f"kurtosis of x = 3 E s^4 / (E s^2)^2 = {3 * s4 / s2**2:.2f}   (E|s|)^2 / E s^2 = {s1**2 / s2:.4f}")
for seed in range(3):
    rng = np.random.default_rng(seed)
    n, rows = 256, 4000
    x = silu(SD * rng.standard_normal((rows, n))) * SD * rng.standard_normal((rows, n))    # one use per row's gradient
    action = (np.sign(x) * x).sum(1) ** 2                                                  # (sign(d x) . x)^2, d a scalar
    p_inverse = (action.mean() / (n * (x * x).mean()) - 1) / ((2 / np.pi) * (n - 1))
    print(f"  seed {seed}: direct sign step on one use, 1/P_eff = {p_inverse:.4f}  (a Gaussian coordinate gives 1)")
