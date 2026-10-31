"""The graph at init as a NETSOR program: the instructions the width theorems (`min_width`) are stated for.

Each primitive reads its op as one instruction (`Primitive.netsor`) or says why it is none (`Outside`); `program`
collects them upstream of a tensor. The vocabulary grows with the theorems: an instruction carries its own scale
(`MatMul.std`) and an identity for the random matrix it draws (`MatMul.matrix`, so a reused matrix is visible).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

from .graph import Dim, Op, Tensor


@dataclass(frozen=True)
class MatMul:
    """y = W x, W a fresh matrix of iid N(0, std²) entries, fan_in summed coordinates per output."""
    matrix: str
    std: float
    fan_in: int
    fan_in_dims: tuple[Dim, ...]
    out_dims: tuple[Dim, ...]


@dataclass(frozen=True)
class Nonlin:
    """y = φ(x) entrywise, φ ``lipschitz``-Lipschitz (a constant a ``claim`` proves for the executed function)."""
    fn: str
    lipschitz: Fraction
    claim: str
    phi0: float                 # |φ(0)|


@dataclass(frozen=True)
class Identity:
    """y = x at init (a zero-initialised bias)."""


@dataclass(frozen=True)
class Outside:
    reason: str


Instruction = MatMul | Nonlin | Identity


class Step(NamedTuple):
    op: Op
    instruction: Instruction
    scale: float                # the op's output multiplier (unit scaling's op constant)


def program(model, tensor: Tensor) -> list[Step] | Outside:
    """The steps of every op upstream of ``tensor``, inputs first. The nearest op with no instruction decides: its
    `Outside`. A matrix drawn by two ops (a tie) or an op of a repeated block (per-layer parameters) is outside."""
    from .primitives import of
    ctx, steps, seen = model.ctx, [], set()

    def visit(t: Tensor) -> Outside | None:
        op = t.producer
        if op is None or op in seen:
            return None
        seen.add(op)
        if op in model.in_block:
            return Outside(f"{op.output.name!r} is in the repeated block of stream {model.in_block[op]!r}")
        instruction = of(op).netsor(op, ctx)
        if isinstance(instruction, Outside):
            return instruction
        for x in op.inputs:
            problem = visit(x)
            if problem is not None:
                return problem
        steps.append(Step(op, instruction, model.op_scale.get((op, 0), 1.0)))
        return None

    problem = visit(tensor)
    if problem is not None:
        return problem
    drawn = [s.instruction.matrix for s in steps if isinstance(s.instruction, MatMul)]
    reused = sorted({m for m in drawn if drawn.count(m) > 1})
    return Outside(f"matrix {reused[0]!r} is drawn by more than one op (a tied weight)") if reused else steps
