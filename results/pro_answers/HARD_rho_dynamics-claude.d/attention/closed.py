"""Closed form for the uniform-attention-only stack (alpha=1, T=1) vs the scalar ODE; a small table."""
import numpy as np
from math import sqrt, pi, asinh
from attn import closed_uniform
def closed(A, rb, eV, eO):
    xi = (4 / pi ** 2) * eV ** 2 + (8 / pi ** 2) * eV * eO + (2 / pi) * eO ** 2
    k1 = (2 / pi) * eV ** 2 + xi
    b = A * xi
    if b == 0: return xi / (1 + k1)
    f = lambda W: W * sqrt(1 + b * W * W) + asinh(sqrt(b) * W) / sqrt(b) - 2 * sqrt(rb)
    lo, hi = 0.0, sqrt(rb)
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    W = (lo + hi) / 2
    return xi * W * W / (1 + ((1 + k1) * rb - 1) * asinh(sqrt(b) * W) / sqrt(b * rb))
print("check:", closed(1.5 ** 2 * 1.1 ** 2 * .9 ** 2, .475, .4 / 1.1, .5 / .9), closed_uniform(1.5, .475, 1.1, .9, .4, .5, 1.0)[0])
print("rho_1^attn(inf)(eV,eO,A_A,rhobar):")
for eV, eO in ((.1, .1), (.3636, .5556), (1, 1), (4, 4)):
    for rb in (1.0, .475, .1):
        print(f"  e=({eV},{eO}) rhobar={rb}: " + "  ".join(f"A={A:g}: {closed(A, rb, eV, eO):.5f}" for A in (0, .25, 1, 4, 16, 100)))
