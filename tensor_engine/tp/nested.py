"""Nested widths: a run's particles of a space as the leading ones of one wider draw (`tp.kappa`'s V/2, V, 2V).

Every random source indexed by particles is drawn at the nest width and restricted to this run's particles, the leading
ones of each growing dim: i.i.d. entries keep their law on any subset of them, so each width's run is an exact draw at
its own width, and the widths share their common particles' draws (common random numbers across widths)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Leading:
    """A flattened space's particles inside the draw: ``size`` its particles there, ``index`` (None: all) this run's."""
    size: int
    index: torch.Tensor | None = None

    @staticmethod
    def of(sizes, drawn) -> Leading:
        """The leading ``sizes`` of each of the dims ``drawn`` (row-major, as the arrays flatten them)."""
        index = torch.zeros(1, dtype=torch.long)
        for n, total in zip(sizes, drawn):
            index = (index[:, None] * total + torch.arange(n)[None]).reshape(-1)
        return Leading(math.prod(drawn), None if list(sizes) == list(drawn) else index)

    def normal(self, columns: int, gen: torch.Generator, dtype) -> torch.Tensor:
        """Standard normals (particles x ``columns``)."""
        noise = torch.randn(self.size, columns, generator=gen, dtype=dtype)
        return noise if self.index is None else noise[self.index]

    def permutation(self, gen: torch.Generator) -> torch.Tensor:
        """A uniform random order of this run's particles: the draw's order restricted to them."""
        order = torch.randperm(self.size, generator=gen)
        if self.index is None:
            return order
        position = torch.full((self.size,), -1, dtype=torch.long)
        position[self.index] = torch.arange(len(self.index))
        order = position[order]
        return order[order >= 0]
