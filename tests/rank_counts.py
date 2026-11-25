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


def _rank_setting(transform):
    """The rank setting ``transform`` or a transform it wraps carries (None: none)."""
    import dataclasses

    from tensor_engine.calculus import Transform
    if getattr(transform, "rank", None) is not None:
        return transform.rank
    return next((found for f in dataclasses.fields(transform)
                 if isinstance(value := getattr(transform, f.name), Transform)
                 and (found := _rank_setting(value)) is not None), None)


def first_rank_differs(d, optimizer) -> set[str]:
    """The stepped matrices of ``d`` whose first step's counted rank (`calculus.step_one_rank`) scales otherwise than
    the counted rank their rules read (their transform's setting, `calculus.counted_rank`), where their entry reads it
    (`calculus.reads_rank`)."""
    from tensor_engine.calculus import ONE, counted_rank, reads_rank, step_one_rank
    out = set()
    for name, r in d.params.items():
        transform = None if r.mu is None or not r.param.is_matrix else optimizer.transform_for(r.param, r.geometry)
        if transform is None or not reads_rank(transform):
            continue
        rank = _rank_setting(transform)
        cap = None if rank == "full" else ONE if rank == "one" else rank
        fans = (r.geometry.read_fan_in, r.param.fan_out)
        first = step_one_rank(r.geometry).rank
        first_cap = None if first == "full" else ONE if first == "one" else first
        if counted_rank(cap, *fans) != counted_rank(first_cap, *fans):
            out.add(name)
    return out
