"""Shared helpers of the structural-constants rules (`Primitive.constants`; `liveness`).

A rule sees one executed op (`Step`): its executed shapes and attributes and its inputs' structural constants (a float
tensor of each input's executed shape: the constant value of an entry that is one, 0 for an exact zero or -inf for a
masked score, NaN for an entry that varies). It never reads the model's values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Step:
    op: object
    ctx: object
    shapes: list            # the inputs' executed shapes
    out_shape: tuple
    w_shape: tuple | None   # the parameter's stored shape (None: no parameter)
    constants: list         # the inputs' structural constants (float64 tensors of their shapes; NaN: varies)
    run: Callable           # (inputs, parameter) -> the op's output, the executor's own function
    sources: tuple          # per input: the tape entry that computed its executed tensor (None: a graph input)

    def same(self, i: int, j: int) -> bool:
        """One tape producer identifies the same operand in a differential, not two unknown inputs."""
        return self.sources[i] is not None and self.sources[i] == self.sources[j]


def varying(shape) -> torch.Tensor:
    """Structural constants of a tensor none of whose entries is one."""
    import torch
    return torch.full(tuple(shape), float("nan"), dtype=torch.float64)


class Gather:
    """A parameter-free copy or insertion of entries."""
