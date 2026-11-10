"""Positive integer base sizes satisfying simultaneous regroup equations."""
from collections import Counter
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def _factors(value: int) -> dict[int, int]:
    factors, prime = {}, 2
    while prime * prime <= value:
        while value % prime == 0:
            factors[prime] = factors.get(prime, 0) + 1
            value //= prime
        prime += 1
    if value > 1:
        factors[value] = 1
    return factors


def solve_bases(base: dict[str, int], fixed: set[str], regroups) -> dict[str, int]:
    """Preserve earlier dimensions' defaults where feasible; declared extents never move."""
    equations = []
    for op in regroups:
        equation = Counter(d.name for d in op.inputs[0].dims)
        equation.subtract(d.name for d in op.output.dims)
        equations.append({name: count for name, count in equation.items() if count})
    if all(math.prod(base[d.name] for d in op.inputs[0].dims) ==
           math.prod(base[d.name] for d in op.output.dims) for op in regroups):
        return base.copy()
    names = [name for name in base if name not in fixed and any(name in eq for eq in equations)]
    factors = {name: _factors(value) for name, value in base.items()}
    primes = sorted({p for fs in factors.values() for p in fs})
    n = len(names)
    matrix = np.array([[eq.get(name, 0) for name in names] for eq in equations], dtype=float)
    solved = {name: 1 for name in names}
    for prime in primes:
        rhs = np.array([-sum(count * factors[name].get(prime, 0) for name, count in eq.items() if name in fixed)
                        for eq in equations], dtype=float)
        if not names:
            if np.any(rhs):
                raise ValueError("inconsistent declared regroup extents")
            continue
        target = np.array([factors[name].get(prime, 0) for name in names])
        # Prime valuations turn products into integer linear equations; deviations keep fixture defaults.
        identity = np.eye(n)
        constraints = [LinearConstraint(np.hstack((matrix, np.zeros_like(matrix))), rhs, rhs),
                       LinearConstraint(np.block([[identity, -identity], [-identity, -identity]]),
                                        -np.inf, np.concatenate((target, -target)))]
        lower, upper = np.zeros(2 * n), np.full(2 * n, np.inf)
        for i in range(n):
            cost = np.zeros(2 * n)
            cost[n + i] = 1
            result = milp(cost, integrality=np.ones(2 * n), bounds=Bounds(lower, upper),
                          constraints=constraints, options={"mip_rel_gap": 0})
            if result.status == 2:
                raise ValueError("inconsistent integer regroup extents")
            if not result.success:
                raise RuntimeError(f"regroup base solver: {result.message}")
            deviation = round(result.x[n + i])
            lower[n + i] = upper[n + i] = deviation
        exponents = [round(value) for value in result.x[:n]]
        if any(sum(eq.get(name, 0) * exponent for name, exponent in zip(names, exponents)) != int(b)
               for eq, b in zip(equations, rhs)):
            raise RuntimeError("regroup base solver returned inexact prime valuations")
        for name, exponent in zip(names, exponents):
            solved[name] *= prime ** exponent
    out = {**base, **solved}
    for op in regroups:
        counts = [math.prod(out[d.name] for d in dims) for dims in (op.inputs[0].dims, op.output.dims)]
        if counts[0] != counts[1]:
            raise ValueError(f"{op.output.name}: inconsistent regroup extents ({counts})")
    return out
