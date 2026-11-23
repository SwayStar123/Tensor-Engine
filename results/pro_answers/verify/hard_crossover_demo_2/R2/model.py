"""Onset recursion for the shared stream direction (mean channel of the attention branches), and k*.
mu_l = mean rms / token rms of the stream after block l; m = mu/sqrt(1+mu^2); s = mu^2/(1+mu^2).
A(Lam) = c1 k_o rho Lam + c1^2 k_v rho Lam + c1^2 k_o k_v Lam^2,  rho = 1/sqrt(3) (rendered init), c1 = sqrt(2/pi),
Lam_t = (base lr / 2^-8) sum_{t'<t} sched(t')   (hidden lr x fan-in = base x 256 at every width)."""
import math, json, sys
import numpy as np
PI2 = 0.0077317
C1, RHO = math.sqrt(2 / math.pi), 1 / math.sqrt(3)


def sched(step, steps, warmup=0.02, final=0.1):
    w = max(1, round(steps * warmup))
    if step < w:
        return (step + 1) / w
    pr = (step + 1 - w) / max(1, steps - w)
    return final + (1 - final) * (1 + math.cos(math.pi * pr)) / 2


def s_of(lam, k_o, k_v, depth=4):
    A = C1 * k_o * RHO * lam + C1 ** 2 * k_v * RHO * lam + C1 ** 2 * k_o * k_v * lam ** 2
    mu2_coh, mu2_inc = 0.0, PI2 / (1 - PI2)        # coherent (along d) amplitude^2 and incoherent mean energy
    mu_coh = 0.0
    for _ in range(depth):
        mu2 = mu_coh ** 2 + mu2_inc
        m = math.sqrt(mu2 / (1 + mu2))
        mu_coh += A * m
        mu2_inc += (RHO * RHO * m) ** 2             # the init branch's mean output, random direction
    mu2 = mu_coh ** 2 + mu2_inc
    return mu2 / (1 + mu2)


def lam_star(k_o, k_v, target=0.5):
    lo, hi = 0.0, 50.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if s_of(mid, k_o, k_v) < target else (lo, mid)
    return hi


def kstar(lam, steps, log2lr):
    cum, t = 0.0, 0
    while cum * 2 ** (log2lr + 8) < lam and t < steps:
        cum += sched(t, steps)
        t += 1
    return t


print("## s_final(t) of the onset model on the TRAIN schedule (256 steps, lr 2^-8) against the shipped path")
meas = {}
for name in ("p_w128_real", "p_w64_real"):
    try:
        meas[name] = {r["t"]: r["s_final"] for r in json.load(open(name + ".json"))["rows"]}
    except Exception:
        pass
cum = [0.0]
for t in range(12):
    cum.append(cum[-1] + sched(t, 256))
print(" t  Lam   kappa=1   0.5    0.31  | " + "  ".join(meas))
for t in range(0, 9):
    print(f" {t}  {cum[t]:.1f}   " + "  ".join(f"{s_of(cum[t], k, k):.3f}" for k in (1.0, 0.5, 0.31)) + "  | " + "  ".join(f"{m.get(t, float('nan')):.3f}" for m in meas.values()))
print("## Lam* (s = 1/2, and s = 0.1) and k* by schedule / base lr")
for k in (1.0, 0.5, 0.31):
    for target in (0.1, 0.5):
        L = lam_star(k, k, target)
        row = f" kappa={k:.2f} s>={target}: Lam*={L:.2f} | TRAIN(256 steps) k*: " + " ".join(f"2^{l}:{kstar(L, 256, l)}" for l in (-9, -8, -7))
        row += " | demo(512 steps) k*: " + " ".join(f"2^{l}:{kstar(L, 512, l)}" for l in (-9, -8, -7))
        print(row)
