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

