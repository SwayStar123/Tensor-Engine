"""A graph's rules derived on separate axes, read on a ray where several axes grow together, against the rules derived
on that ray (`Graph.along`). The separate point, with the coefficients it says are not checked jointly
(`parameterization.coefficient_premises`) taken from the ray, must be the ray's point up to a rescaling no read sees
(`uniqueness.rescaling_problems`: a gauge the priority order fixes per axis). Planted: `tests/plants/ray_restriction.py`.
"""
from __future__ import annotations

import itertools
from fractions import Fraction

from tensor_engine import Assumptions, Graph, derive_for, provenance, rule_memo, solve
from tensor_engine.checks import Record
from tensor_engine.graph import along_scale
from tensor_engine.parameterization import coefficient_premises
from tensor_engine.rules import ParamScales
from tensor_engine.uniqueness import rescaling_problems


def diagonals(graph: Graph) -> list[dict[str, Fraction]]:
    """Each pair of the graph's scaling axes growing together."""
    return [dict.fromkeys(pair, Fraction(1)) for pair in itertools.combinations(sorted(graph.scaling_axes), 2)]


def check_ray_restriction(graph: Graph, optimizer, rays: list[dict[str, Fraction]],
                          assumptions: Assumptions = Assumptions()) -> Record:
    """By ray, why the separate point is not the ray's up to a rescaling; empty: every separate rule restricts to the
    ray's or says why not."""
    d = derive_for(graph, optimizer, assumptions)
    unchecked = {name for name, premises in coefficient_premises(d).items() if premises}
    found = {}
    for rates in rays:
        along = graph.along(rates)
        mapped = solve._along_assumptions(assumptions, rates, graph, along)
        ray = derive_for(along, optimizer, mapped)
        separate = {name: ray.scales[name] if name in unchecked else
                    ParamScales(*(None if m is None else along_scale(m, rates) for m in (s.sigma, s.mu, s.grown)))
                    for name, s in d.scales.items()}
        factors = {name: ray.evaluated_factors[name] if name in unchecked else along_scale(m, rates)
                   for name, m in d.evaluated_factors.items()}
        with rule_memo.scope(), provenance.scoped(provenance.zero_set(ray)):
            runs = [(solve._evaluated(ray.graph, scales, ray.assumptions, f), scales, f)
                    for scales, f in ((ray.scales, ray.evaluated_factors), (separate, factors))]
            ray.degenerate()
            problems = rescaling_problems(ray.graph, ray.assumptions, [r.tensor for r in ray.reads], *runs)
        if problems:
            found[tuple(sorted(rates))] = problems
    return found
