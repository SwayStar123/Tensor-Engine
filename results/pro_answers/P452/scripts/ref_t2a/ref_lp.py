"""Referee check 1 (seed 452): exact primal (vertex enumeration) == exact dual (vertex enumeration) for sigma(Z)
on random sum systems; agreement with the author's float LP; L_i; worked examples E1-E4, R4 at the answer's rays."""
import os, random, sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t2a"))
from reflib import sigma_exact, dual_exact, L_exact

rng = random.Random(452)
mism_dual = mism_author = tested = 0
try:
    from onsetlib import System, sigma_float
    have_author = True
except Exception:
    have_author = False
for it in range(300):
    N = rng.choice([1, 2, 3])
    d = [Fr(rng.randint(1, 8), rng.choice([1, 2, 3])) for _ in range(N)]
    terms = []
    for i in range(N):
        for _ in range(rng.choice([1, 2, 3])):
            terms.append((i, [rng.choice([0, 0, 1, 2, 3, Fr(1, 2)]) for _ in range(N)], rng.choice([0, 0, Fr(1, 2), 1, 2]), 1.0))
    for r in range(N):
        import itertools
        for Z in itertools.combinations(range(N), r):
            Z = frozenset(Z)
            sp, _ = sigma_exact(d, terms, Z)
            sd, _ = dual_exact(d, terms, Z)
            tested += 1
            mism_dual += sp != sd
            if have_author:
                sf = sigma_float(System(d, terms), Z)[0]
                mism_author += abs(float(sp) - sf) > 1e-7
print(f"random sigma(Z) LPs: {tested}; exact primal != exact dual: {mism_dual}; exact != author float: {mism_author}")

ex = {
    "E1 x'=x^2+n^-1, d=3": ([3], [(0, [2], 0, 1), (0, [0], 1, 1)]),
    "E2 no forcing": ([2, 2], [(0, [0, 2], 0, 1), (1, [1, 0], 0, 1)]),
    "E2 forcing": ([2, 2], [(0, [0, 2], 0, 1), (1, [1, 0], 0, 1), (1, [0, 0], 1, 1)]),
    "E3": ([1, 2], [(0, [2, 0], 0, 1), (1, [1, 0], 3, 1)]),
    "E4": ([1, 10, 10], [(0, [0, 0, 2], 0, 1), (1, [1, 0, 2], 0, 1), (2, [0, 1, 0], 0, 1), (2, [1, 0, 1], 2, 1)]),
    "E4 no sum": ([1, 10, 10], [(0, [0, 0, 2], 0, 1), (1, [1, 0, 2], 0, 1), (2, [0, 1, 0], 0, 1)]),
}
for name, (d, terms) in ex.items():
    L, sig = L_exact(d, terms)
    print(f"{name}: sigma* = {sig[frozenset()]}, L = {[str(x) for x in L]}")

print("R4 x1'=x1^2 (d1=r1), x2'=n^-r2 x1 (d2=r1+r2) at the answer's rays:")
for r in ((Fr(1), Fr(1, 10)), (Fr(1, 10), Fr(1)), (Fr(11, 20), Fr(11, 20))):
    d = [r[0], r[0] + r[1]]
    terms = [(0, [2, 0], 0, 1), (1, [1, 0], r[1], 1)]
    L, sig = L_exact(d, terms)
    print(f"   r = {[str(x) for x in r]}: sigma* = {sig[frozenset()]}, L = {[str(x) for x in L]}")
