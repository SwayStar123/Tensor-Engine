"""A check's evidence bound to the effective build it executed: `validate._row_margins` mints it, and
`parameterization.crossings` admits with it only at a build of the same key."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from . import roles
from .exponents import ONE
from .graph import Graph
from .graph_text import graph_lines
from .primitives.base import default_eps, forward_eps

_MINT = object()        # `_read`'s alone


@dataclass(frozen=True)
class Build:
    """A build: its ``graph``, its sizes (``shape``, a `torch_model.Shape`) and the ``dtype`` it runs in (None: not
    known, refused where an epsilon is a dtype's default)."""
    graph: Graph
    shape: object
    dtype: object = None

    @classmethod
    def of(cls, graph: Graph, ratios: Mapping[str, float], dtype, base: Mapping[str, int] | None = None,
           base_depth: Mapping[str, int] | None = None) -> Build:
        """``graph`` built at ``ratios`` from its dims' base sizes updated by ``base`` and its base depths (or
        ``base_depth``)."""
        from .torch_model import AxisRatios, Shape
        sizes = {name: d.base_size for name, d in graph.dims.items() if d.base_size is not None} | dict(base or {})
        depths = graph.base_depths if base_depth is None else base_depth
        return cls(graph, Shape(sizes, AxisRatios(ratios), depths), dtype)


def build_key(build: Build) -> str:
    """What a check's rows depend on, digested: the graph (`graph_text.graph_lines`: ops and attributes), every dim's
    built size, every stack's depth, and each floored divisor's epsilon as traced (`forward_eps` at unit scales, no
    base value) and as its rows are read against (the larger of the traced one and the dtype's, where it is a dtype's
    default)."""
    graph, shape = build.graph, build.shape
    lines = graph_lines(graph)
    lines += [f"size {name}={shape.size(graph, name)}" for name in graph.dims]
    lines += [f"depth {stream}={shape.blocks(graph, stream)}" for stream in roles.blocks(graph)]
    for op in graph.ops:
        if (found := forward_eps(op, graph, lambda t: ONE)) is None:
            continue
        run = found[1]
        if (traced := default_eps(op)) is not None:
            if build.dtype is None:
                raise ValueError(f"{op.output.name}: its epsilon is its dtype's default; name the dtype the build "
                                 "runs in")
            run = max(traced, default_eps(op, build.dtype))
        lines.append(f"eps {op.output.name}: {found[1]!r} {run!r}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def run_dtype(params: Iterable) -> object:
    """The one floating dtype of ``params`` (None: none, or several)."""
    dtypes = {p.dtype for p in params if p.is_floating_point()}
    return next(iter(dtypes)) if len(dtypes) == 1 else None


@dataclass(frozen=True)
class Evidence:
    """The floored divisors whose rows an executed check held (``held``) at one effective build (``build``, its
    `build_key`). No public constructor: only `validate._row_margins` mints one, and names alone are refused."""
    held: frozenset[str]
    build: str
    mint: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.mint is not _MINT:
            raise ValueError("an Evidence is an executed check's reading (`validate.own_floor_rows(model).held_at`), "
                             "not built from names")

    def __reduce__(self):
        return _restored, (self.held, self.build)

    def at(self, build: Build) -> frozenset[str]:
        """What it holds at ``build``: its own where ``build`` has its key, else nothing."""
        return self.held if build_key(build) == self.build else frozenset()


def _read(held, build: Build) -> Evidence:
    """The `Evidence` of a check that held ``held``'s rows executing ``build``."""
    return Evidence(frozenset(held), build_key(build), _MINT)


def _restored(held: frozenset[str], key: str) -> Evidence:
    return Evidence(held, key, _MINT)
