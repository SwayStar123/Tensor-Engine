"""Repair candidate for matrix_coupling.py's n^-1 level rate: average the fine system over the sign flip of its
cross blocks (W[a,b], W[b,a]) -> (-W[a,b], -W[b,a]) (same law), cancelling the cross blocks' linear term. Also the
cost exponent: one LimitModel-like run is O(n^2) per layer."""
import math
import numpy as np
from common import check, summary
from matrix_coupling import net, D, L

rng = np.random.default_rng(1260)


def level(n, R, flip):
    U = rng.standard_normal((R, 2 * n, D))
    Ws = [rng.standard_normal((R, 2 * n, 2 * n)) / math.sqrt(2 * n) for _ in range(L)]
    v = rng.standard_normal((R, 2 * n))
    fine = net(U, Ws, v)
    if flip:
        sgn = np.ones((2 * n, 2 * n))
        sgn[:n, n:] = sgn[n:, :n] = -1
        fine = (fine + net(U, [W * sgn for W in Ws], v)) / 2
    A = net(U[:, :n], [math.sqrt(2) * W[:, :n, :n] for W in Ws], v[:, :n])
    B = net(U[:, n:], [math.sqrt(2) * W[:, n:, n:] for W in Ws], v[:, n:])
    return fine - (A + B) / 2


NS = [8, 16, 32, 64, 128]
for flip in (True, False):
    m2 = []
    for n in NS:
        R = int(min(20000, 1.5e6 / n))
        chunk = max(1, int(2e7 // (L * 4 * n * n)))
        d = np.concatenate([level(n, min(chunk, R - i), flip) for i in range(0, R, chunk)])
        m2.append((d ** 2).mean(0))
        print(f"   {'cross-flip antithetic' if flip else 'block (control)'} n={n}: E D^2 = {m2[-1][0]:.3e} (kernel), "
              f"{m2[-1][1]:.3e} (NTK); n^2 E D^2 = {n * n * m2[-1][0]:.3f}, {n * n * m2[-1][1]:.3f}", flush=True)
    for k, lab in enumerate(("kernel corr", "NTK corr")):
        sl = np.polyfit(np.log(NS[1:]), np.log([m[k] for m in m2[1:]]), 1)[0]
        print(f"   {lab}: slope {sl:.3f}")
        if flip:
            check(f"{lab}: cross-flip antithetic coupling restores the n^-2 level rate", abs(sl + 2) < 0.15, f"{sl:.3f}")
        else:
            check(f"{lab}: block coupling alone (control) n^-1", abs(sl + 1) < 0.15, f"{sl:.3f}")
summary()
