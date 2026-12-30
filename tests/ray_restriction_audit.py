"""A graph's scales and multipliers derived on separate axes, read on a ray where several axes grow together
(`provenance.along_ray`), against those derived on that ray (`Graph.along`). The separate point, with every parameter
or multiplier it says is not checked jointly (`parameterization.coefficient_premises`: all its scales) taken from the
ray, must be the ray's point up to a rescaling no read sees (`uniqueness.rescaling_problems`: a gauge the priority
order fixes per axis); a conflict under per-axis pins or an open witness search on the ray is reported
before the problems, never in place of them. Rendered
coefficients (lr, eps, decay, clocks) follow from these. Blind spot: a zero-init parameter's update lazier on one side,
where another term dominates its output's change. Planted: `tests/plants/ray_restriction.py`."""
from __future__ import annotations

import itertools
from fractions import Fraction

from tensor_engine import Assumptions, Graph, derive_for, provenance, rule_memo, solve
from tensor_engine.checks import Record
from tensor_engine.exponents import ray_label
from tensor_engine.parameterization import coefficient_premises
from tensor_engine.uniqueness import rescaling_problems


def diagonals(graph: Graph) -> list[dict[str, Fraction]]:
    """Each pair of the graph's scaling axes growing together."""
    return [dict.fromkeys(pair, Fraction(1)) for pair in itertools.combinations(sorted(graph.scaling_axes), 2)]


OPEN = "the separate derivation leaves a witness open on the ray"


def stated_conflict(conflict) -> str:
    return f"the separate derivation states its desiderata conflict on the ray: {conflict}"


def check_ray_restriction(graph: Graph, optimizer, rays: list[dict[str, Fraction]],
                          assumptions: Assumptions = Assumptions()) -> Record:
    """By ray, why the separate point is not the ray's up to a rescaling (a ray outside the derivation's domain or
    with nothing left to compare is one); empty: every separate scale restricts to the ray's or says why not."""
    d = derive_for(graph, optimizer, assumptions)
    unchecked = {name for name, premises in coefficient_premises(d).items() if premises}
    found = {}
    for rates in rays:
        key = tuple(sorted(rates))
        if refusal := d.ray_refusal(rates):
            found[key] = [f"no reading on the ray: {refusal.reason}"]
            continue
        along = graph.along(rates)
        ray = derive_for(along, optimizer, solve._along_assumptions(assumptions, rates, graph, along))
        restricted = provenance.along_ray(d, rates)
        if not [name for name in (*restricted.scales, *restricted.evaluated_factors) if name not in unchecked]:
            found[key] = ["every scale and multiplier is stated unchecked: nothing compared"]
            continue
        scales = {name: ray.scales[name] if name in unchecked else s for name, s in restricted.scales.items()}
        factors = {name: ray.evaluated_factors[name] if name in unchecked else m
                   for name, m in restricted.evaluated_factors.items()}
        with rule_memo.scope(), provenance.scoped(provenance.zero_set(ray)):
            runs = [(solve._evaluated(ray.graph, s, ray.assumptions, f), s, f)
                    for s, f in ((ray.scales, ray.evaluated_factors), (scales, factors))]
            ray.degenerate()
            if problems := rescaling_problems(ray.graph, ray.assumptions, [r.tensor for r in ray.reads], *runs):
                label = ray_label(rates)
                conflict = d.desiderata_conflicts.get(label)
                if conflict is not None:
                    problems = [stated_conflict(conflict), *problems]
                elif label in d.open_rays:
                    problems = [OPEN, *problems]
                found[key] = problems
    return found
