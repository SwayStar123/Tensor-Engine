"""Numerically probe the all-step activation readout bracket.

For independent standard Gaussians ``s`` and ``u``, this computes

    B(c) = E[F'(s) F'(s - c F'(s) u)]

for SiLU and exact GELU.  Nested adaptive quadrature is run at two tolerances;
their difference is printed as an error check.  Both Gaussian integrals are
truncated at ten standard deviations (the omitted probability is below 2e-23).

    python -m experiments.activation_readout_bracket
    python -m experiments.activation_readout_bracket --tolerances 1e-9 1e-12
"""
from __future__ import annotations

import argparse
import math

from scipy.integrate import quad
from scipy.special import expit, ndtr


def silu_derivative(x: float) -> float:
    """Derivative of x sigmoid(x), evaluated without overflowing exp."""
    sigmoid = expit(x)
    return sigmoid + x * sigmoid * (1 - sigmoid)


def gelu_derivative(x: float) -> float:
    """Derivative of the exact GELU x Phi(x)."""
    density = math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)
    return ndtr(x) + x * density


DERIVATIVES = {"silu": silu_derivative, "gelu": gelu_derivative}


def bracket(c: float, activation: str, tolerance: float) -> float:
    """Return an adaptively integrated approximation of B(c)."""
    derivative = DERIVATIVES[activation]
    normalizer = math.sqrt(2 * math.pi)

    def density(x: float) -> float:
        return math.exp(-0.5 * x * x) / normalizer

    def outer_integrand(s: float) -> float:
        slope = derivative(s)
        inner = quad(
            lambda u: derivative(s - c * slope * u) * density(u),
            -10,
            10,
            epsabs=tolerance / 4,
            epsrel=tolerance / 4,
            limit=300,
            points=(0,),
        )[0]
        return slope * inner * density(s)

    return quad(
        outer_integrand,
        -10,
        10,
        epsabs=tolerance,
        epsrel=tolerance,
        limit=300,
        points=(0,),
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerances", type=float, nargs=2, default=(1e-9, 1e-12))
    parser.add_argument(
        "--c",
        type=float,
        nargs="*",
        default=(0, 1e-4, 1e-2, 0.1, 0.3, 1, 3, 10, 30, 100),
    )
    args = parser.parse_args()

    loose_tolerance, tight_tolerance = args.tolerances
    print(f"tolerances {loose_tolerance:g} and {tight_tolerance:g}; limiting prediction B(c) -> 1/4")
    print(f"{'activation':>10} {'c':>11} {'B(c)':>18} {'tolerance delta':>18} {'c*(B-1/4)':>18}")
    for activation in DERIVATIVES:
        for c in args.c:
            loose = bracket(c, activation, loose_tolerance)
            tight = bracket(c, activation, tight_tolerance)
            scaled = c * (tight - 0.25)
            print(f"{activation:>10} {c:11.4g} {tight:18.12g} {tight-loose:18.3g} {scaled:18.9g}")


if __name__ == "__main__":
    main()
