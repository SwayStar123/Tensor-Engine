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
    """Keep defaults, shrinking none unless forced, then earlier dims first; declared extents never move."""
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
        # Prime valuations turn products into integer linear equations over [exponent, deviation, shrink]; no dim
        # shrinks below its default (a primitive may need it, e.g. an even rotary dim) unless the extents force it.
        identity, zeros = np.eye(n), np.zeros((n, n))
        equal = np.hstack((matrix, np.zeros((len(equations), 2 * n))))
        constraints = [LinearConstraint(equal, rhs, rhs),
                       LinearConstraint(np.block([[identity, -identity, zeros], [-identity, -identity, zeros],
                                                  [-identity, zeros, -identity]]),
                                        -np.inf, np.concatenate((target, -target, -target)))]
        lower, upper = np.zeros(3 * n), np.full(3 * n, np.inf)
        costs = [np.concatenate((np.zeros(2 * n), np.ones(n)))]
        costs += [np.eye(3 * n)[n + i] for i in range(n)]
        for k, cost in enumerate(costs):
            result = milp(cost, integrality=np.ones(3 * n), bounds=Bounds(lower, upper),
                          constraints=constraints, options={"mip_rel_gap": 0})
            if result.status == 2:
                raise ValueError("inconsistent integer regroup extents")
            if not result.success:
                raise RuntimeError(f"regroup base solver: {result.message}")
            if k == 0:
                upper[2 * n:] = np.round(result.x[2 * n:])
            else:
                lower[n + k - 1] = upper[n + k - 1] = round(result.x[n + k - 1])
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
