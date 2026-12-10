"""Random N=3 sums-of-monomials systems: capped-ODE slopes of ln T_i vs ln n against L_i = max_{Z not containing i} sigma(Z).
seed 20260101. n in {1e6,1e12}. Reports deviations (slope - L_i); log-factor effects of size ~ k ln2/ln(1e6) ~ 0.05k are expected."""
import math, random, sys
from fractions import Fraction as Fr
from onsetlib import *

rng = random.Random(20260101)
NSYS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
n1, n2 = 1e6, 1e12
devs, big, tot, first, spread = [], [], 0, [], 0
for it in range(NSYS):
    N = 3
    d = [rng.choice([1, 2, 3, 4]) for _ in range(N)]
    terms = []
    for i in range(N):
        for _ in range(rng.choice([1, 2])):
            A = [rng.choice([0, 0, 1, 2, 3]) for _ in range(N)]
            e = rng.choice([0, 0, 1, 2])
            terms.append((i, A, e, rng.choice([1.0, 2.0, 0.5])))
    S = System(d, terms)
    L, cache = L_exponents(S)
    if max(L) > 7:
        continue
    t1, t2 = ode_times(S, n1), ode_times(S, n2)
    tot += 1
    spread += max(L) - min(L) > 0.1
    # first-onset exponent sigma* = min L
    f1, f2 = ode_times(S, n1, capped=False), ode_times(S, n2, capped=False)
    first.append(math.log(min(f2) / min(f1)) / math.log(n2 / n1) - min(L))
    for i in range(N):
        if math.isinf(t1[i]) or math.isinf(t2[i]):
            big.append((it, i, "no onset by s<400", L[i])); continue
        sl = math.log(t2[i] / t1[i]) / math.log(n2 / n1)
        devs.append(sl - L[i])
        if abs(sl - L[i]) > 0.2:
            big.append((it, i, round(sl, 3), round(L[i], 3), d, terms))
print("systems", tot, "quantities compared", len(devs))
print("max |slope-L_i| =", round(max(abs(x) for x in devs), 4), " mean abs =", round(sum(abs(x) for x in devs) / len(devs), 4))
print("first-onset (uncapped) slope - sigma*: max abs", round(max(abs(x) for x in first), 4))
print("systems with max L_i > min L_i + 0.1 (slowest quantity differs from sigma*):", spread)
print("outliers (>0.2):", len(big))
for b in big: print("  ", b)
