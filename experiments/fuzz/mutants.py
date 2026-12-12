"""Planted wrong exponents: a mutant shifts one primitive kind's forward, backward or delta rule by a fixed exponent
along one axis, for every op of that kind."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction

from tensor_engine import primitives
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph, along_scale

RULES = ("forward", "backward", "delta")


@dataclass(frozen=True)
class Mutant:
    kind: str
    rule: str
    offset: Fraction
    axis: str = "width"

    def __str__(self) -> str:
        return f"{self.kind}.{self.rule}{'+' if self.offset > 0 else ''}{self.offset}@{self.axis}"


@contextmanager
def planted(mutant: Mutant) -> Iterator[None]:
    """Every term (forward, delta) or input gradient (backward) of ``mutant.kind``'s rule times axis^offset, on the
    registered primitive instance; restored on exit. On a `Graph.along` copy the shift is mapped as the copy's scales
    are, so the mutated rule commutes with it as a real rule does (`solve._reach` re-runs the sweep on a ray)."""
    if mutant.rule not in RULES:
        raise ValueError(f"unknown rule {mutant.rule!r} (one of {RULES})")
    primitive = primitives.PRIMITIVES[mutant.kind]
    if mutant.rule in vars(primitive):
        raise ValueError(f"{mutant.kind}.{mutant.rule} is already planted")
    original, original_along = getattr(primitive, mutant.rule), Graph.along
    shift = Mono.of(**{mutant.axis: mutant.offset})
    copies, mapped = [], {}         # the copies are kept alive, so their ops' ids stay unique

    def along(graph, rates, axis="t") -> Graph:
        g = original_along(graph, rates, axis)
        copies.append(g)
        mapped.update({id(op): along_scale(shift, rates, axis) for op in g.ops})
        return g

    def shifted(op, *args, **kwargs) -> list:
        s = mapped.get(id(op), shift)
        return [None if term is None else term + s for term in original(op, *args, **kwargs)]
    object.__setattr__(primitive, mutant.rule, shifted)
    Graph.along = along
    try:
        yield
    finally:
        object.__delattr__(primitive, mutant.rule)
        Graph.along = original_along
