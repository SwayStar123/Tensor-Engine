"""Referee check of Thm 1.2(c): zero-init readout, B*T = 1, k = 2, sign descent, frozen features.
rho_2 = <y, R_1^T chi_1>/(n... ) computed exactly at finite n, for Gaussian features y = RMSNorm(g) and relu
features y = RMSNorm(relu(g)). Thm 1.2(a)'s own finite-n formula gives -mean|y|/rms(sign y); the answer states
-1/sqrt(pi) = -0.5642 for relu features. Seeds fixed."""
import numpy as np


def rho2(y, V=5, lab=0, t=0.3):
    n = y.size
    chi0 = np.full(V, 1 / V)
    chi0[lab] -= 1
    R1 = -t * np.sign(np.outer(chi0, y))
    z1 = R1 @ y / n
    p = np.exp(z1 - z1.max())
    p /= p.sum()
    chi1 = p - np.eye(V)[lab]
    S = chi1 @ z1
    dy = R1.T @ chi1
    return S / (np.sqrt((y ** 2).mean()) * np.sqrt((dy ** 2).mean()))


for n in (10_000, 1_000_000):
    r = np.random.default_rng(3)
    g = r.standard_normal(n)
    yg = g / np.sqrt((g ** 2).mean())
    x = np.maximum(g, 0)
    yr = x / np.sqrt((x ** 2).mean())
    print(f"n={n}: Gaussian features rho_2 = {rho2(yg):.4f} (-sqrt(2/pi) = {-np.sqrt(2/np.pi):.4f});"
          f" relu features rho_2 = {rho2(yr):.4f}  [answer says -1/sqrt(pi) = {-1/np.sqrt(np.pi):.4f};"
          f" -E|Z|/P(Z!=0)^(1/2) = {-(1/np.sqrt(np.pi))/np.sqrt(0.5):.4f}]")
