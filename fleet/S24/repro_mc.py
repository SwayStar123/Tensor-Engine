"""F200-S24: Monte Carlo of the sign response after ReLU (not the engine): mu = E[x_q sign(G)] / sqrt(E x^2),
G = sum_u d_u x_u over T uses, x = relu(z), white cotangents; P_eff = (2/pi) / mu^2 (`SIGN_LAW`)."""
import math

import numpy as np

rng = np.random.default_rng(0)
T, draws = 64, 400_000
d = rng.standard_normal((draws, T))                 # one cotangent row per draw
x, y = (np.maximum(rng.standard_normal((draws, T)), 0) for _ in range(2))      # two independent input coordinates
# E[x_q sign(G_x) y_q sign(G_y) | d] = mu_d^2 E x^2: the n^2 term's constant, unbiased
mu2 = (x[:, 0] * np.sign((d * x).sum(1)) * y[:, 0] * np.sign((d * y).sum(1))).mean() / 0.5
print(f"ReLU inputs, T = {T}: measured P_eff = {(2 / math.pi) / mu2:.2f} (counted: {T}; engine `gaussian`: 11.40)")
