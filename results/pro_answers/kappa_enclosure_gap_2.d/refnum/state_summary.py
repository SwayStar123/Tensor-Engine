"""Task 1 table: per-layer quantities of the saved states of one mode (ld | rope).
Usage: python3 .../refnum/state_summary.py <mode>."""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
mode = sys.argv[1]
P = 32
for layer in (1, 2, 3):
    st = torch.load(os.path.join(HERE, f"state_{mode}_l{layer}.pt"))
    e, r, C = st["e"], st["r"], st["C"]
    within = (e[:P, :P].pow(2).sum() + e[P:, P:].pow(2).sum()) / e.pow(2).sum()
    theta_lin = math.sqrt(160) * st["alpha"]
    print(f"{mode} l{layer}: lambda_min(C^) = {st['lam_min']:.4f}; rho = max e = {st['rho']:.4e}; |e|_F = {st['e_fro']:.4e}"
          f" (SS+HH share of |e|_F^2 = {within:.4f}); alpha = {st['alpha']:.4f}; theta = {st['theta']:.4f} "
          f"(sqrt(160) alpha = {theta_lin:.4f}); r max/mean = {r.max():.3e}/{r.mean():.3e}; z max/mean = "
          f"{st['z'].max():.3e}/{st['z'].mean():.3e}; E Z (ld functional, N_J = {st['nj']}) mean = {st['Z_mean'].mean():.3e}")
