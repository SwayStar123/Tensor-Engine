"""Referee check 3 (seed 4522): Thm B robustness. Random N=3 sum systems; exact L_i by vertex enumeration;
model (S) with a cap that wanders inside [eps0, K=3] after onset and coefficients that wander inside [0.4, 1.6].
Slope of ln T_i between n=1e6 and n=1e12 against L_i. Then the E3 cap ablation (necessity of x_j >= const after onset)."""
import math, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reflib import L_exact, onset_times

rng = random.Random(4522)
eps0, K = 0.5, 3.0
cap = lambda j, t: eps0 + (K - eps0) * (0.5 + 0.5 * math.sin(math.log(t) + 1.3 * j))
cf = lambda p, t: 1.0 + 0.6 * math.sin(0.7 * math.log(t) + p)
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
devs, outl, spread, kept = [], [], 0, 0
for it in range(NS):
    N = 3
    d = [rng.randint(1, 4) for _ in range(N)]
    terms = []
    for i in range(N):
        for _ in range(rng.choice([1, 2])):
            terms.append((i, [rng.choice([0, 0, 1, 2, 3]) for _ in range(N)], rng.choice([0, 0, 1, 2]), 1.0))
    L, _ = L_exact(d, terms)
    if max(L) > 6:
        continue
    kept += 1
    spread += max(L) - min(L) > 0.1
    T1 = onset_times(d, terms, 1e6, eps0=eps0, cap=cap, cfun=cf)
    T2 = onset_times(d, terms, 1e12, eps0=eps0, cap=cap, cfun=cf)
    for i in range(N):
        if math.isinf(T1[i]) or math.isinf(T2[i]):
            outl.append((it, i, "no onset", str(L[i])))
            continue
        sl = math.log(T2[i] / T1[i]) / math.log(1e6)
        devs.append(sl - float(L[i]))
        if abs(sl - float(L[i])) > 0.2:
            outl.append((it, i, round(sl, 3), str(L[i]), d, terms))
print(f"systems kept {kept}, quantities {len(devs)}, systems with max L > min L: {spread}")
print(f"max |slope - L_i| = {max(abs(x) for x in devs):.4f}, mean = {sum(abs(x) for x in devs)/len(devs):.4f}, outliers(>0.2) = {len(outl)}")
for o in outl:
    print("  ", o)

# E3 ablation: x1 drops back after onset to eps0 * n^-1 (violates (S)); T_2 exponent changes from 3 to 4
d, terms = [1, 2], [(0, [2, 0], 0, 1.0), (1, [1, 0], 3, 1.0)]
for name, cp in (("(S) cap = eps0", None), ("x1 -> eps0/n after onset", "drop")):
    Ts = []
    for n in (1e4, 1e6):
        c = (lambda j, t: eps0) if cp is None else (lambda j, t, n=n: eps0 / n)
        Ts.append(onset_times(d, terms, n, eps0=eps0, cap=c)[1])
    print(f"E3 {name}: slope of T_2 = {math.log(Ts[1]/Ts[0])/math.log(1e2):.4f}")
