"""Referee check of T3 Prop 2.5 (two-step cancellation, opposite signs g2 = -lam g1).

Adam value V(lam) = 1 + (a1 - a2 lam)/sqrt(b1 + b2 lam^2), a = (b1_, 1)/(1+b1_), b = (b2_, 1)/(1+b2_).
Claims: zero exists iff b2_ > b1_(2+b1_); unique; root > 1 (author), value at lam=1 is 2b1_/(1+b1_).
Lion: cancellation iff (1-b1) lam > b1(1-b2); at lam = 1 iff b1(2-b2) < 1.
Independent: dense grid scan of V over lam in (0, 1e4] for random (b1, b2), and sympy for the algebra.
"""
import numpy as np
import sympy as sp

l, B1, B2 = sp.symbols("lam beta1 beta2", positive=True)
a1, a2 = B1 / (1 + B1), 1 / (1 + B1)
b1, b2 = B2 / (1 + B2), 1 / (1 + B2)
print("a2^2 - b2 > 0  <=>", sp.factor(sp.together((a2 ** 2 - b2) * (1 + B1) ** 2 * (1 + B2))), "> 0")
print("V(1) =", sp.simplify(1 + (a1 - a2) / sp.sqrt(b1 + b2)))
quad = (a2 ** 2 - b2) * l ** 2 - 2 * a1 * a2 * l + a1 ** 2 - b1
print("quadratic at lam=1:", sp.simplify(quad.subs(l, 1)), " = (a2-a1)^2-1:", sp.simplify((a2 - a1) ** 2 - 1 - quad.subs(l, 1)))

rng = np.random.default_rng(7)
lam = np.concatenate([np.linspace(1e-6, 10, 400001), np.geomspace(10, 1e5, 200001)])
bad = 0
roots_le1 = []
for _ in range(3000):
    be1, be2 = rng.uniform(0, 0.999, 2)
    A1, A2 = be1 / (1 + be1), 1 / (1 + be1)
    Bb1, Bb2 = be2 / (1 + be2), 1 / (1 + be2)
    V = 1 + (A1 - A2 * lam) / np.sqrt(Bb1 + Bb2 * lam ** 2)
    sc = np.where(np.sign(V[:-1]) != np.sign(V[1:]))[0]
    has = len(sc) > 0
    pred = be2 > be1 * (2 + be1)
    if has != pred:
        # allow near-boundary misses where the root is beyond the grid
        bad += 1
    if has:
        if len(sc) > 1:
            print("multiple sign changes", be1, be2)
        if lam[sc[0]] <= 1:
            roots_le1.append((be1, be2, lam[sc[0]]))
print("grid scan: mismatches with 'exists iff b2 > b1(2+b1)':", bad, "of 3000")
print("roots found at lam <= 1:", len(roots_le1))
# beta1 = 0: root is exactly 1 (author says 'root > 1' but also lambda* = 1 at beta1 = 0)
be2 = 0.999
V1 = 1 + (0 - 1 * 1) / np.sqrt(be2 / (1 + be2) + 1 / (1 + be2))
print("beta1=0: V(1) =", V1)
# Lion threshold at lam=1
for be1, be2 in [(0.9, 0.99), (0.99, 0.9), (0.95, 0.95)]:
    print(f"Lion ({be1},{be2}): step-2 coeff at lam=1: {be1 * (1 - be2) - (1 - be1):+.4f} -> cancel={be1 * (1 - be2) < (1 - be1)}; b1(2-b2)={be1 * (2 - be2):.4f}")
# Lion with continuous labels: P(cancel) for Gaussian labels, lam=|y2/y1|, threshold k = b1(1-b2)/(1-b1)
for be1, be2 in [(0.9, 0.99), (0.99, 0.9), (0.999, 0.5)]:
    k = be1 * (1 - be2) / (1 - be1)
    # P(opposite signs, |y2/y1| > k) = 1/2 * P(|C| > k), C standard Cauchy
    p = 0.5 * (1 - 2 / np.pi * np.arctan(k))
    print(f"Lion ({be1},{be2}) Gaussian labels: threshold {k:.4f}, P(first-order cancellation) = {p:.4f} (b1(2-b2)={be1*(2-be2):.3f})")
