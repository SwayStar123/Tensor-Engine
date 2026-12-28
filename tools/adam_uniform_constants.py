"""Magnitudes of the Adam uniform-in-time constants (`Proofs/UniformInTime/Adam/Defs.lean`), for the docs.

Mirrors Defs.lean term by term (mpmath): log₂ η₀, log₂(1 − λ) at η = η₀, and the width from which
`event_bad_le` is below 1; `written_proof=True` gives the looser
fractions of the paper proof the Lean one tightened. Run: `python -m tools.adam_uniform_constants`."""
from __future__ import annotations

import math
from fractions import Fraction

from mpmath import log, mp, mpf

mp.dps = 60


def constants(eps, beta1, Y, written_proof=False) -> dict:
    """ε, β₁, Y as exact decimals (int or str): m* is a ceiling, so it is computed in rationals."""
    e, y = Fraction(str(eps)), Fraction(str(Y))
    mstar = math.ceil((4 if written_proof else Fraction(9, 7)) * (e + y + 1) / e)
    eps, beta1, Y = mpf(e.numerator) / e.denominator, mpf(str(beta1)), mpf(y.numerator) / y.denominator
    b1, R = 1 - beta1, Y + 1
    Ds = eps + R
    alpha = mpf(2) ** (-40 if written_proof else -33) * eps / Ds
    M = 4 * (Y / alpha) ** mstar
    nu = alpha / M
    Sbar = eps + 4 * Ds * Y / nu ** 2
    L = 4 + 2 * Sbar / eps
    P = 16 + 2 * M * Sbar / eps
    B = (P + 2) * (M + 1)
    C = 2 * (P + 1) + M + 2 * M ** 2 + P * M * (M + P) + 4 * P ** 2 * M * L * (P + 1)
    sec, rd = (2, 1) if written_proof else (8, 8)     # fractions 1/sec, 1/rd of progress / readout budget spent on
                                                      # errors
    deltas = min(1, (eps * nu ** 2 / (sec * Ds * C)) ** 2, nu / (rd * (P + 1)))
    eta0 = min(eps * mpf(2) ** -25 / R, eps * b1 / (8 * B ** 2), eps * b1 * deltas / (4 * R * B))
    rate = (1 - mpf(1) / sec) * eta0 * nu ** 2 / Ds
    return dict(alpha=alpha, mstar=mstar, M=M, nu=nu, eta0=eta0, c=rate)


def event_width(alpha) -> float:
    """Least n (log₂) with (81e⁻⁸)ⁿ + 512/(81n) + 96/(169n) + 268500992/n + 16/(nα²) < 1 (`event_bad_le`)."""
    k = mpf(512) / 81 + mpf(96) / 169 + 268500992 + 16 / mpf(alpha) ** 2
    return float(log(k, 2))  # (81e⁻⁸)ⁿ is negligible there


def row(eps, beta1, Y, written_proof=False) -> tuple:
    k = constants(eps, beta1, Y, written_proof)
    return (eps, beta1, Y, k["mstar"], round(float(log(k["eta0"], 2))), round(float(log(k["c"], 2))),
            round(event_width(k["alpha"]), 1))


CASES = ((1, "0.9", 1), (1, "0.9", 4), ("0.1", "0.9", 1), ("0.001", "0.9", 1))


def main() -> None:
    print("ε β₁ Y | m* | log₂ η₀ | log₂(1 − λ) | log₂ n_event")
    for r in map(lambda c: row(*c), CASES):
        print(f"{r[0]} {r[1]} {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]}")


if __name__ == "__main__":
    main()
