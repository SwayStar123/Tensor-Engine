"""Base counts declared on a built graph (`Dim.base_size`, `Graph.base_uses`): what `rank="auto"` reads; the first-step
rows a measurement's rank crossovers or unverifiable first-step counts leave undetermined."""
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


def first_step_crossed(d, optimizer, axis: str, ratios) -> set:
    """The update and own rows of ``d``'s stepped classes whose first step crosses a crossover over ``ratios``
    (`validate.first_step_crossings`): they have no one exponent there."""
    from tensor_engine import validate
    return {(q, n) for n, r in d.params.items() if r.mu is not None
            and validate.first_step_crossings(d, n, optimizer, axis, ratios) for q in ("update", "own")}


def damped_crossed(d, optimizer, axis: str, ratios) -> set:
    """The damped rows of ``d``'s eps-stepped parameters whose crossovers ``ratios`` cross (`validate.damped_crossings`):
    they have no one exponent there."""
    from tensor_engine import validate
    return {("damped", n) for n in validate.eps_params(d, optimizer)
            if validate.damped_crossings(d, n, optimizer, axis, ratios)}


def first_step_unverified(d, optimizer, graph) -> set:
    """The first-step rows of ``graph``'s measurement resting on a use count no one step shows (`validate.counted_uses`,
    `validate._unverified_rows`)."""
    from tensor_engine import validate
    rows = validate._unverified_rows(d, validate.counted_uses(d, optimizer, {}, first=True)[1])
    return rows.keys() & validate.expected_quantities(graph, first_step=True)
