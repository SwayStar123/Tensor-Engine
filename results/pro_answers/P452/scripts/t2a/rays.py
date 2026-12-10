"""Item 5: along a ray d = D r, e = E r.  sigma*(r) = min_k <a_k, r> over dual vertices (concave, PL, 1-homogeneous).
Exact checks on rational rays (seed 7): homogeneity, midpoint concavity, sigma*(r) = min_k a_k.r with a_k = E^T y_k + D^T w_k^+."""
import random
from fractions import Fraction as Fr
from onsetlib import *


class Ray:
    def __init__(self, N, terms, D):
        # terms: (i, A_row, E_row (len R), c); D: N x R
        self.N, self.terms, self.D = N, terms, [[Fr(x) for x in r] for r in D]
        self.R = len(D[0])

    def system(self, r):
        r = [Fr(x) for x in r]
        d = [sum(a * b for a, b in zip(row, r)) for row in self.D]
        T = [(i, A, sum(Fr(a) * b for a, b in zip(E, r)), c) for (i, A, E, c) in self.terms]
        return System(d, T)

    def linear_form(self, y, w, rows):
        a = [Fr(0)] * self.R
        for k, p in enumerate(rows):
            E = self.terms[p][2]
            a = [ak + y[k] * Fr(Ej) for ak, Ej in zip(a, E)]
        for j in range(self.N):
            if w[j] > 0:
                a = [ak + w[j] * Dj for ak, Dj in zip(a, self.D[j])]
        return tuple(a)


def run(name, ray, seed=7, ntrain=40, ntest=40):
    rng = random.Random(seed)
    rnd = lambda: [Fr(rng.randint(1, 9), rng.choice([1, 2, 3, 4])) for _ in range(ray.R)]
    forms = set()
    for _ in range(ntrain):
        r = rnd()
        s, dl, y, rows, w = exact_certificate(ray.system(r))
        a = ray.linear_form(y, w, rows)
        assert sum(ai * ri for ai, ri in zip(a, r)) == s
        forms.add(a)
    print(f"== {name}: {len(forms)} distinct dual-vertex linear forms a_k (sigma*(r) = min_k a_k . r):")
    for a in sorted(forms): print("   a =", [str(x) for x in a])
    ok_min = ok_hom = ok_conc = 0
    for _ in range(ntest):
        r, r2 = rnd(), rnd()
        s = exact_certificate(ray.system(r))[0]; s2 = exact_certificate(ray.system(r2))[0]
        mid = [(u + v) / 2 for u, v in zip(r, r2)]
        sm = exact_certificate(ray.system(mid))[0]
        lam = Fr(rng.randint(1, 7), rng.randint(1, 5))
        sl = exact_certificate(ray.system([lam * x for x in r]))[0]
        ok_hom += sl == lam * s
        ok_conc += sm >= (s + s2) / 2
        ok_min += s == min(sum(ai * ri for ai, ri in zip(a, r)) for a in forms)
    print(f"   exact checks over {ntest} random rational rays: homogeneity {ok_hom}/{ntest}, midpoint concavity {ok_conc}/{ntest}, sigma* = min_k a_k.r {ok_min}/{ntest}")


# R1: xdot = x^2 + n^{-r2}, d = 3 r1.   sigma* = min(r2/2, 3 r1)
R1 = Ray(1, [(0, [2], [0, 0], 1), (0, [0], [0, 1], 1)], [[3, 0]])
run("R1  xdot=x^2+n^-r2, d=3r1", R1)
# R2: x1'=x2^2, x2'=x1 + n^{-r3}, d=(r1, r2) -- ray (r1,r2,r3)
R2 = Ray(2, [(0, [0, 2], [0, 0, 0], 1), (1, [1, 0], [0, 0, 0], 1), (1, [0, 0], [0, 0, 1], 1)], [[1, 0, 0], [0, 1, 0]])
run("R2  x1'=x2^2, x2'=x1+n^-r3, d=(r1,r2)", R2)
# R3: P450 counterexample loop with a sum term, d=(r1, r2, r2), e of sum term = r1 + r3
R3 = Ray(3, [(0, [0, 0, 2], [0, 0, 0], 1), (1, [1, 0, 2], [0, 0, 0], 1), (2, [0, 1, 0], [0, 0, 0], 1), (2, [1, 0, 1], [1, 0, 1], 1)],
         [[1, 0, 0], [0, 1, 0], [0, 1, 0]])
run("R3  loop + sum term, d=(r1,r2,r2), e=r1+r3", R3)

# non-concavity of the per-quantity exponent L_2(r) = max(sigma*(r), e2) for x1'=x1^2 (d1=r1), x2'=n^{-r2} x1 (d2 = r1+r2)
print("== per-quantity exponent is NOT concave: x1'=x1^2 (d1=r1), x2'=n^-r2 x1 (d2=r1+r2); L_2(r)=max(r1, r2)")
R4 = Ray(2, [(0, [2, 0], [0, 0], 1), (1, [1, 0], [0, 1], 1)], [[1, 0], [1, 1]])
for r in ([1, Fr(1, 10)], [Fr(1, 10), 1], [Fr(11, 20), Fr(11, 20)]):
    r = [Fr(x) for x in r]
    L, _ = L_exponents(R4.system(r))
    print("   r =", [str(x) for x in r], " L =", [str(Fr(x).limit_denominator(100)) for x in L])

print("== ODE confirmation of R1 on two rays (slope of ln T vs ln n, n = 1e6..1e12; the ray is r, sizes n^r)")
import math
for r in ([Fr(1), Fr(1)], [Fr(1, 10), Fr(4)], [Fr(1), Fr(8)]):
    sig = exact_certificate(R1.system(r))[0]
    Ts = []
    for n in (1e6, 1e9, 1e12):
        S = R1.system(r)
        # scale: sizes are n^(exponent); ode_times takes n and the exponents d, e directly
        Ts.append(ode_times(S, n, capped=False)[0])
    print("   r =", [str(x) for x in r], " sigma*(r) =", sig, " slopes:", [round(math.log(Ts[k+1]/Ts[k])/math.log(1e3), 4) for k in range(2)], " T/n^sigma* (n=1e12):", round(Ts[-1] / 1e12 ** float(sig), 4))
