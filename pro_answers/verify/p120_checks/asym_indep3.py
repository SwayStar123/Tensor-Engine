# q = lambda exact case (86), middle line: Q_{n,q} / (1/2 n^{1-q+b2(q^2-q)}) at huge n using the independent evaluator.
from asym_indep2 import moment_indep
from math import sqrt, log, exp
import sys
for q, nlist in [(2, [10**6, 10**12, 10**20, 10**40, 10**80]), (3, [10**6, 10**12, 10**20, 10**40])]:
    b2 = 1 / (2 * q - 1); row = []
    for n in nlist:
        L = log(n); sig = sqrt(2 * b2 * L)
        v = float(n) * moment_indep(n, 0, sig, (q,), 0)
        row.append(f"1e{round(log(n,10))}:{v/(0.5*exp((1-q+b2*(q*q-q))*L)):.4f}")
    print(f"q={q} beta^2={b2:.4f}: ratio to (1/2)bulk: " + " ".join(row), flush=True)
# q=4 > lambda: ratio to B(q-lam,lam)/(sigma sqrt(2pi)) n^{-(1-b2)^2/(4 b2)}
from scipy.special import beta as Beta
from math import pi
for q, b2 in [(4, 0.3), (3, 0.3), (4, 0.16)]:
    lam = (1 + b2) / (2 * b2); row = []
    for n in [10**6, 10**12, 10**20, 10**40, 10**80]:
        L = log(n); sig = sqrt(2 * b2 * L)
        v = float(n) * moment_indep(n, 0, sig, (q,), 0)
        pred = Beta(q - lam, lam) / (sig * sqrt(2 * pi)) * exp(-(1 - b2) ** 2 / (4 * b2) * L)
        row.append(f"1e{round(log(n,10))}:{v/pred:.4f}")
    print(f"q={q} beta^2={b2} (lambda={lam:.3f}): ratio to (86) q>lambda formula: " + " ".join(row), flush=True)
