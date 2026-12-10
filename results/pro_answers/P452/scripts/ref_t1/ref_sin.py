"""Referee check of Ex 3.3 (sin overshoot): limit z_1 by Monte Carlo of (h, R) (independent of the closed form),
S_2 limit, and the exact identity x_1 = (-1)^j x_0 at t = j*pi at finite n. Seed 5."""
import numpy as np

V, lab = 5, 0
chir = np.full(V, 1 / V)
chir[lab] -= 1
rg = np.random.default_rng(5)
M = 4_000_000
h = rg.standard_normal(M)
R = rg.standard_normal((V, M))
G = chir @ R


def S2_mc(t):
    x1 = np.sin(h - t * np.sign(np.cos(h)) * np.sign(G))
    z = (R * x1).mean(1) / np.sqrt((x1 ** 2).mean())
    p = np.exp(z - z.max())
    p /= p.sum()
    return (p - np.eye(V)[lab]) @ z


for t in (0.5, 1.0, 2.0, 3.0, np.pi, 4.0, 6.0):
    print(f"t={t:.4f}: S_2 limit (MC, 4e6) = {S2_mc(t): .5f}")
n = 200000
hh = rg.standard_normal(n)
s = np.sign(rg.standard_normal(n))
for j in (1, 2, 3):
    x1 = np.sin(hh - j * np.pi * s)
    print(f"j={j}: max|x_1 - (-1)^j x_0| = {np.abs(x1 - (-1) ** j * np.sin(hh)).max():.2e}")
