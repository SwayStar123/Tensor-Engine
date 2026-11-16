"""Referee check for P89 Example 14 (mean gain moves on a limit-only tie with a sqrt(m)-normalised pooling register).

Direct finite-width simulation of the answer's model (width vectors theta, xi, Z; rows A (label 1), B (label 2), held
H (label 1); sign step -eta sign(g) on theta). Checks (6.3) E a_H -> -eta lam sqrt2 / (pi sqrt(1 + lam^2/2)),
(6.4) E b_H -> eta^2 lam^2 / pi, and that the finite-width zero-residual gradient is nonzero (a limit-only tie).
Exit code 1 on failure. Usage: python referee/p89/example14_mc.py [--quick]
"""
from __future__ import annotations

import math
import sys

import numpy as np

QUICK = "--quick" in sys.argv
ETA, LAM = 1.0, 1.0


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sim(m, n, rng):
    th, xi = rng.standard_normal((2, n, m))
    Z = rng.standard_normal((n, 2, m))
    Y = xi.sum(1) / math.sqrt(m)
    t = {"A": 1 - Y / math.sqrt(m), "B": 1 + Y / math.sqrt(m), "H": Y}
    R = LAM * Z / m
    base = np.einsum("nkm,nm->nk", R, th)  # logits of x = theta; x_i = t_i theta
    g = np.zeros((n, m))
    for row, y in (("A", 0), ("B", 1)):
        r = softmax(t[row][:, None] * base) - np.eye(2)[y]
        g += t[row][:, None] * np.einsum("nk,nkm->nm", r, R)  # d f_i / d theta_j = t_i R_{:,j}
    r0R = np.einsum("k,nkm->nm", np.array([-0.5, 0.5]), R)  # r0_A^T R; r0_B = -r0_A
    lead = (t["A"] - t["B"])[:, None] * r0R  # zero-residual gradient G_j
    fdot = t["H"][:, None] * np.einsum("nkm,nm->nk", R, -ETA * np.sign(g))
    p = softmax(t["H"][:, None] * base)
    a = -((p - np.eye(2)[0]) * fdot).sum(1)
    b = (p * fdot**2).sum(1) - (p * fdot).sum(1) ** 2
    return a, b, np.abs(lead).max(1)


def main():
    rng = np.random.default_rng(14)
    pa = -ETA * LAM * math.sqrt(2) / (math.pi * math.sqrt(1 + LAM**2 / 2))
    pb = ETA**2 * LAM**2 / math.pi
    fails = []
    widths = [256, 1024] if QUICK else [256, 1024, 4096, 16384]
    N = 20_000 if QUICK else 100_000
    print(f"Example 14: predicted E a_H {pa:.5f}, E b_H {pb:.5f}; conditional held gain (6.5) {pa / 2:.5f}")
    for m in widths:
        chunk = max(1, int(2e7 // m))
        parts = [sim(m, min(chunk, N - i), rng) for i in range(0, N, chunk)]
        a, b, lead = (np.concatenate([p[k] for p in parts]) for k in range(3))
        ea, sea = a.mean(), a.std(ddof=1) / math.sqrt(N)
        eb, seb = b.mean(), b.std(ddof=1) / math.sqrt(N)
        tol = 2 / math.sqrt(m)
        ok = abs(ea - pa) <= 4 * sea + tol and abs(eb - pb) <= 4 * seb + tol and lead.min() > 0
        print(f"  m={m}: E a_H {ea:.5f}±{sea:.5f}  E b_H {eb:.5f}±{seb:.5f}  min|G_j| > 0: {lead.min() > 0}  "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            fails.append(m)
    print("FAILED" if fails else "ALL PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
