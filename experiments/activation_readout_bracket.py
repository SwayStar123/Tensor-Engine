"""Numerically probe the all-step activation readout bracket.

For independent standard Gaussians ``s`` and ``u``, this computes

    B(c) = E[F'(s) F'(s - c F'(s) u)]

for SiLU and exact GELU. Adaptive quadrature is run at two tolerances, with the
QUADPACK error estimates retained and printed. The exact GELU conditional
expectation is analytic. For large SiLU shifts, integration is performed as a
localized correction to the step-function limit, rather than asking QUADPACK
to find an increasingly narrow transition. The outer Gaussian integral is
truncated at ten standard deviations and its integrand-weighted tail bound is
included in the reported error estimate.

It also computes the different bracket needed by the first Adam step through
exact GELU.  After writing ``u = tau z``, ``a = k eta`` and
``rho = eps / (k tau)``, its sign is the sign of the two-variable integral

    A(a, rho) = -E[z (F(s - a F'(s) z / (|F'(s) z| + rho)) - F(s))].

The default probe uses the scale-limit ``rho = 0``.  In that case Adam takes
the sign of the gradient (with 0 / 0 = 0), and integration over ``z`` reduces
the displayed integral to a one-dimensional, but exactly equal, quadrature.

    python -m experiments.activation_readout_bracket
    python -m experiments.activation_readout_bracket --tolerances 1e-9 1e-12
"""
from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass

from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq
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


def gelu(x: float) -> float:
    return x * ndtr(x)


@dataclass(frozen=True)
class Estimate:
    value: float
    error: float


def _zeros(function) -> tuple[float, ...]:
    grid = tuple(-10 + i / 10 for i in range(201))
    return tuple(brentq(function, left, right) for left, right in zip(grid, grid[1:])
                 if function(left) * function(right) < 0)


def _quad_checked(function, left: float, right: float, **kwargs) -> tuple[float, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        return quad(function, left, right, **kwargs)


def bracket(c: float, activation: str, tolerance: float) -> Estimate:
    if c < 0:
        raise ValueError("shift scale must be nonnegative")
    derivative = DERIVATIVES[activation]
    normalizer = math.sqrt(2 * math.pi)

    def density(x: float) -> float:
        return math.exp(-0.5 * x * x) / normalizer

    def inner_estimate(s: float) -> tuple[float, float]:
        slope = derivative(s)
        scale = abs(c * slope)
        if scale == 0:
            return slope, 0.0
        if activation == "gelu":
            q = math.sqrt(1 + scale * scale)
            shifted_density = math.exp(-0.5 * (s / q) ** 2) / normalizer
            return ndtr(s / q) + s * shifted_density / q ** 3, 0.0
        if scale < 8:
            value, error = _quad_checked(
                lambda u: derivative(s - scale * u) * density(u),
                -math.inf,
                math.inf,
                epsabs=tolerance / 8,
                epsrel=tolerance / 8,
                limit=300,
                points=None,
            )
            return value, error

        # SiLU' approaches the unit step.  Its difference from that step is
        # localized on the activation scale even when the Gaussian is broad.
        def correction(x: float) -> float:
            step = 1.0 if x >= 0 else 0.0
            gaussian = math.exp(-0.5 * ((x - s) / scale) ** 2) / (scale * normalizer)
            return (derivative(x) - step) * gaussian

        negative, negative_error = _quad_checked(
            correction, -math.inf, 0, epsabs=tolerance / 16,
            epsrel=tolerance / 16, limit=300,
        )
        positive, positive_error = _quad_checked(
            correction, 0, math.inf, epsabs=tolerance / 16,
            epsrel=tolerance / 16, limit=300,
        )
        return ndtr(s / scale) + negative + positive, negative_error + positive_error

    def outer_integrand(s: float) -> float:
        return derivative(s) * inner_estimate(s)[0] * density(s)

    points = _zeros(derivative)
    boundaries = (-10, *points, 0.0, 10)
    intervals = tuple(zip(boundaries, boundaries[1:]))
    pieces = tuple(
        _quad_checked(
            outer_integrand, left, right, epsabs=tolerance / len(intervals),
            epsrel=tolerance, limit=300,
        )
        for left, right in intervals
        if left != right
    )
    value = sum(piece[0] for piece in pieces)
    outer_error = sum(piece[1] for piece in pieces)
    propagated_error = 0.0
    if activation == "silu":
        propagated_error = sum(
            _quad_checked(
                lambda s: abs(derivative(s)) * inner_estimate(s)[1] * density(s),
                left, right, epsabs=tolerance / (4 * len(intervals)),
                epsrel=tolerance / 4, limit=300,
            )[0]
            for left, right in intervals
            if left != right
        )
    # |F'| <= 5/4 for both activations, so the omitted product is at most 25/16.
    tail_bound = (25 / 16) * math.erfc(10 / math.sqrt(2))
    return Estimate(value, outer_error + propagated_error + tail_bound)


def adam_gelu_bracket(step: float, tolerance: float) -> Estimate:
    """The exact ``rho = 0`` Adam integral above, after integrating out ``z``."""
    if step < 0:
        raise ValueError("Adam step must be nonnegative")

    def integrand(s: float) -> float:
        direction = 1 if gelu_derivative(s) >= 0 else -1
        difference = gelu(s + step * direction) - gelu(s - step * direction)
        return difference * math.exp(-0.5 * s * s) / (2 * math.pi)

    zero = _zeros(gelu_derivative)
    value, error = _quad_checked(
        integrand,
        -10,
        10,
        epsabs=tolerance,
        epsrel=tolerance,
        limit=500,
        points=zero,
    )
    return Estimate(value, error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tolerances", type=float, nargs=2, default=(1e-9, 1e-12))
    parser.add_argument(
        "--c",
        type=float,
        nargs="*",
        default=(0, 1e-4, 1e-2, 0.1, 0.3, 1, 3, 10, 100, 1e3, 1e4, 1e6),
    )
    parser.add_argument("--adam", action="store_true", help="also probe the rho=0 exact-GELU Adam integral")
    args = parser.parse_args()

    loose_tolerance, tight_tolerance = args.tolerances
    print(f"tolerances {loose_tolerance:g} and {tight_tolerance:g}; limiting prediction B(c) -> 1/4")
    print(f"checked c range [{min(args.c):g}, {max(args.c):g}]")
    print(f"{'activation':>10} {'c':>11} {'B(c)':>18} {'error estimate':>14} "
          f"{'tolerance delta':>18} {'c*(B-1/4)':>18}")
    for activation in DERIVATIVES:
        for c in args.c:
            loose = bracket(c, activation, loose_tolerance)
            tight = bracket(c, activation, tight_tolerance)
            scaled = c * (tight.value - 0.25)
            print(f"{activation:>10} {c:11.4g} {tight.value:18.12g} {tight.error:14.3g} "
                  f"{tight.value-loose.value:18.3g} {scaled:18.9g}")
    if args.adam:
        print("\nAdam exact-GELU integral A(k eta, 0)")
        print(f"{'k eta':>11} {'A':>18} {'quad error':>12} {'tolerance delta':>18}")
        for step in args.c:
            loose = adam_gelu_bracket(step, loose_tolerance)
            tight = adam_gelu_bracket(step, tight_tolerance)
            print(f"{step:11.4g} {tight.value:18.12g} {tight.error:12.3g} "
                  f"{tight.value-loose.value:18.3g}")


if __name__ == "__main__":
    main()
