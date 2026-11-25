"""Base counts declared on a built graph (`Dim.base_size`, `Graph.base_uses`): what `rank="auto"` reads."""
from __future__ import annotations

import copy


def with_base_counts(graph, sizes: dict[str, int], uses: int):
    """A copy of ``graph`` whose dims take their base sizes from ``sizes`` (by name) and whose every parameter use has
    the base use count ``uses``."""
    g = copy.deepcopy(graph)
    for name, size in sizes.items():
        object.__setattr__(g.dims[name], "base_size", size)     # shared by every tensor and param using it
    for op in g.ops:
        if op.param is not None:
            g.base_uses[op.output.name] = uses
    return g


def first_rank_crossed(d, optimizer, axis: str, ratios, tolerance: float) -> set[str]:
    """The stepped matrices of ``d`` whose first step reads its rank (`calculus.reads_rank`) and whose step-one rank
    reading (`calculus.step_one_rank`, no lag lift: min(rows, fans, distinct inputs)) changes exponent inside
    ``ratios`` along ``axis``: their first displacement has no one exponent there. It mirrors `validate._update_checks`'
    rank-crossover gate, from the calculus readings it is built of."""
    from tensor_engine.calculus import reads_rank, step_one_rank
    out = set()
    for name, r in d.params.items():
        if r.mu is None or not r.param.is_matrix or not reads_rank(optimizer.transform_for(r.param, r.geometry)):
            continue
        if (one := step_one_rank(r.geometry)) is not None and any(
                c.axis == axis and c.applies(1) and c.crossed_by(min(ratios), max(ratios), tolerance)
                for c in one.crossovers_at(name)):
            out.add(name)
    return out
