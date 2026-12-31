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
    exact: Fraction | None              # None: not derived exactly (e.g. an irrational image of an activation)
    executed: tuple[float, ...]         # per `DTYPES`

    @property
    def zero(self) -> bool:
        return self.exact == 0 and not any(self.executed)

    def points(self) -> Iterator[tuple[Fraction | float, str]]:
        """(value, dtype): the exact value (read in float64 at a breakpoint) and each executed one."""
        yield self.exact, DTYPES[0]
        yield from zip(self.executed, DTYPES)

    @staticmethod
    def through(values: list[Uniform], fn: Callable, exact: Fraction | None) -> Uniform | None:
        """``fn`` (an op's executed function of 0-dim tensors, one per input) run in each dtype, with ``exact`` its exact
        value; None where an executed value is not finite."""
        import torch
        executed = tuple(float(fn(*(torch.tensor(v, dtype=getattr(torch, d)) for v in column)))
                         for d, column in zip(DTYPES, zip(*(u.executed for u in values))))
        return Uniform(exact, executed) if all(map(math.isfinite, executed)) else None


ZERO_VALUE = Uniform(Fraction(0), (0.0,) * len(DTYPES))
