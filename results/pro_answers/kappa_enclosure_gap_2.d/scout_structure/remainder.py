"""Size of the second-order remainder of the mean-value form against its first-order term, per layer, on the
trajectory of traj.pt. Continuation T_l (layer l's attention output -> a_out) is replaced by a common-random-number
surrogate (N_G pathwise groups per later attention layer, fixed seeds); xi = realistic kernel noise of an N-group
mean (difference of two independent 4000-group means, rescaled). Even part [T(x+xi) + T(x-xi) - 2T(x)]/2 = second
order (+ 4th), odd part [T(x+xi) - T(x-xi)]/2 = first order (+ 3rd).
Run from the repo root: python3 results/pro_answers/kappa_enclosure_gap_2.d/scout_structure/remainder.py"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../..")))
import ld
from traj_grad import functional, mlp, targets, weights

torch.set_num_threads(1)
N_G, N_S, DRAWS = 1000, 4000, 2
S = torch.load(os.path.join(HERE, "traj.pt"), weights_only=False)
traj = S["traj"]
TG = targets(torch.Generator().manual_seed(5), 100)


def cont(l, x):
    """Surrogate continuation from the output of attention layer l (CRN: same seeds on every call)."""
    k = mlp(x)
    for m in range(l + 1, 4):
        c = ld.normalise(k)
        a = weights(c, N_G, torch.Generator().manual_seed(500 + m), torch.float64, chol=True)
        k = mlp(k + (a @ c @ a.transpose(-1, -2)).mean((0, 1)))
    return functional(k, TG).item()


def main():
    t0 = time.time()
    gen = torch.Generator().manual_seed(77)
    for l in range(4):
        x, c = traj[l]["kmid"], traj[l]["c"]
        base = cont(l, x)
        for d in range(DRAWS):
            diff = ld.attention_kernel(c, N_S, gen)[0] - ld.attention_kernel(c, N_S, gen)[0]
            for n in (4e5, 4e3):
                xi = diff * math.sqrt(N_S / (2 * n))
                p, m = cont(l, x + xi), cont(l, x - xi)
                odd, even = (p - m) / 2, (p + m - 2 * base) / 2
                print(f"layer {l} draw {d} noise of N = {n:.0e}: first order {odd:+.3e}, second order {even:+.3e},"
                      f" ratio {abs(even / odd):.2e}  [{time.time() - t0:.0f} s]", flush=True)


main()
