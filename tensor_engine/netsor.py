"""The graph at init as a NETSOR program: the instructions the width theorems (`min_width`) are stated for.

Each primitive reads its op as one instruction (`Primitive.netsor`) or says why it is none (`Outside`);
`instructions` reads them all once and `program` collects them upstream of a tensor. The vocabulary grows with the
theorems: an instruction carries its own scale (`MatMul.std`) and an identity for the random matrix it draws
(`MatMul.matrix`, so a reused matrix is visible).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, NamedTuple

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
    phi0: float                 # |φ(0)|


@dataclass(frozen=True)
class Identity:
    """y = x at init (a zero-initialised bias)."""


@dataclass(frozen=True)
class Outside:
    """An op that is no NETSOR instruction: ``reason`` says why."""
    reason: str


Instruction = MatMul | Nonlin | Identity


class Step(NamedTuple):
    op: Op
    instruction: Instruction
    scale: float                # the op's output multiplier (unit scaling's op constant)


def instructions(model, outside: Mapping[str, str] | None = None) -> dict[Op, Instruction | Outside]:
    """Every op's instruction (or why it has none). An op of a repeated block (per-layer parameters) is outside, and so
    is an op of a pretrained parameter and of a parameter in ``outside`` (name -> reason: its init is not the draw the
    instruction assumes)."""
    from .primitives import of
    table = {}
    for op in model.graph.ops:
        if op in model.in_block:
            table[op] = Outside(f"{op.output.name!r} is in the repeated block of stream {model.in_block[op]!r}")
        elif op.param is not None and op.param.pretrained:
            table[op] = Outside(f"{op.output.name!r}: pretrained checkpoint state, not a Gaussian draw")
        elif op.param is not None and op.param.name in (outside or {}):
            table[op] = Outside(f"{op.output.name!r}: {outside[op.param.name]}")
        else:
            table[op] = of(op).netsor(op, model.ctx)
    return table


def program(model, tensor: Tensor, table: Mapping[Op, Instruction | Outside] | None = None) -> list[Step] | Outside:
    """The steps of every op upstream of ``tensor``, inputs first (``table``: `instructions`, read here if not
    given). The nearest op with no instruction decides: its `Outside`. A matrix drawn by two ops is outside."""
    table = instructions(model) if table is None else table
    steps, seen = [], set()
    pending = [(tensor.producer, False)]
    while pending:
        op, done = pending.pop()
        if op is None or (op in seen and not done):
            continue
        if done:
            steps.append(Step(op, table[op], model.op_scale.get((op, 0), 1.0)))
            continue
        seen.add(op)
        if isinstance(table[op], Outside):
            return table[op]
        pending.append((op, True))
        pending.extend((x.producer, False) for x in reversed(op.inputs))
    drawn = [s.instruction.matrix for s in steps if isinstance(s.instruction, MatMul)]
    reused = sorted({m for m in drawn if drawn.count(m) > 1})
    return Outside(f"matrix {reused[0]!r} is drawn by more than one op (a tied weight)") if reused else steps
