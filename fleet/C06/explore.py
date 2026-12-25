"""Post hoc (after the frozen run, changes no verdict): 30 seeds on the cells whose P1 band the 3-seed mean missed."""
import itertools
import statistics

import torch

import run
import theory

torch.set_num_threads(4)
for arch, act, n, uses in itertools.product(("mlp", "block"), ("relu", "gelu", "silu"), (256, 1024), (400, 1600)):
    fresh = [run.cell(arch, act, n, uses, seed, "white")["fresh"] for seed in range(100, 130)]
    k, kappa = theory.moments(act)
    mean, error = statistics.mean(fresh), statistics.stdev(fresh) / len(fresh) ** 0.5
    print(f"{arch:5} {act:5} n={n:4} T={uses:4} 1/P_fresh = {mean:.5f} +- {error:.5f}  k asin k = "
          f"{theory.sign_fresh(k):.5f}  + kappa1^2/n_in = {theory.sign_fresh(k) + kappa ** 2 / (n if arch == 'mlp' else n // 4):.5f}"
          f"  P = {1 / mean:.2f}  1/khat^2 = {1 / k ** 2:.2f}", flush=True)
