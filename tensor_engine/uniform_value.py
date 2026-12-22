"""A tensor's one value at every entry at init (`Primitive.forward_value`), exactly and as executed in each float dtype:
the structural-zero analysis (`onset`) reads an activation's derivative there (`Primitive.flat_at`). Not
`Primitive.constants`, which reads one executed tape at concrete shapes in float64: this is graph-level, per step,
exact and in four dtypes."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterator

DTYPES = ("float64", "float32", "bfloat16", "float16")


@dataclass(frozen=True)
class Uniform:
    exact: Fraction
    executed: tuple[float, ...]         # per `DTYPES`

    @property
    def zero(self) -> bool:
        return self.exact == 0 and not any(self.executed)

    def points(self) -> Iterator[tuple[Fraction | float, str]]:
        """(value, dtype): the exact value (read in float64 at a breakpoint) and each executed one."""
        yield self.exact, DTYPES[0]
        yield from zip(self.executed, DTYPES)

    @staticmethod
    def through(fn: Callable, exact: Fraction, values) -> Uniform | None:
        """Execute a kernel on the bound scalar input points in each dtype, retaining only finite values."""
        import torch
        executed = []
        for i, d in enumerate(DTYPES):
            dtype = getattr(torch, d)
            xs = [None if v is None else torch.tensor(v.executed[i], dtype=dtype) for v in values]
            executed.append(float(fn(xs, dtype)))
        return Uniform(exact, tuple(executed)) if all(map(math.isfinite, executed)) else None


ZERO_VALUE = Uniform(Fraction(0), (0.0,) * len(DTYPES))
