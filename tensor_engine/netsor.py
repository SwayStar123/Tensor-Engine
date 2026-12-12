"""The graph at init as a NETSOR program: the instructions the width theorems (`min_width`) are stated for.

Each primitive reads its op as one instruction (`Primitive.netsor`) or says why it is none (`Outside`);
`instructions` reads them all once and `program` collects them upstream of a tensor, a repeated block unrolled layer
by layer. The vocabulary grows with the theorems: an instruction carries its own scale (`MatMul.std`,
`Combine.coefficients`) and an identity for the random matrix it draws (`MatMul.matrix`, so a reused matrix is
visible).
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
    phi0: float                         # |φ(0)|
    homogeneity: str | None = None      # the claim proving φ(c y) = c φ(y) for c >= 0, if any


@dataclass(frozen=True)
class Combine:
    """y = Σ_i c_i x_i over the op's inputs (an add, a scaling, a residual update): the executed c_i."""
    coefficients: tuple[float, ...]


@dataclass(frozen=True)
class Identity:
    """y = x at init (a zero-initialised bias, the start of a residual stream)."""


@dataclass(frozen=True)
class Outside:
    """An op that is no NETSOR instruction: ``reason`` says why."""
    reason: str


Instruction = MatMul | Nonlin | Combine | Identity


def instruction(out, op, ctx):
    """Project one term onto the vocabulary of the width theorems at init."""
    from .defn import structure, term as t
    from .init_law import InitLaw
    from .primitives.act import _lipschitz_claim
    from .primitives.base import weight_std

    label = f"{op.kind} {op.output.name!r}"
    if act := structure.activation(out):
        fn = out.fn.partition("@")[0]
        claim = _lipschitz_claim(fn)
        slope = dict(claim.constants).get(f"lipschitz_{fn}")
        if slope is None:
            return Outside(f"{label}: claim {claim.name} states no Lipschitz constant for {fn!r}")
        return Nonlin(out.fn, slope, abs(float(act.numpy(0.0))), act.homogeneity_claim)
    match out:
        case t.Co(fn="mul", args=(t.Ein(args=(x, t.Param())) as mat, t.Fac())) if not op.param.group_dims:
            excluded = ((structure.transposed(mat), "a transposed use"), (isinstance(x, t.Move), "a convolution"),
                        ("embedding" in op.attrs, "an embedding lookup"),
                        (ctx.init_law != InitLaw.GAUSSIAN, f"initialised with the {ctx.init_law.value} law"),
                        (op.factor is None, "scaled by a factor the engine derives"))
            for present, why in excluded:
                if present:
                    return Outside(f"{label} is {why}, not a fresh Gaussian matrix")
            side = op.param.in_dims
            return MatMul(op.param.name, weight_std(op, ctx) * ctx.factor(op), ctx.numel(side), side, op.param.out_dims)
        case t.Fold(step=t.Input(index=0)):
            return Identity()
        case t.Fold(step=step) if structure.projection(step):
            return Outside(f"{label}: a normalised stream update is not a sum")
        case t.Co(fn="add", args=(t.Input(), t.Param() | t.Move(ix=t.Aff(), args=(t.Param(),))
                                  | t.Ein(args=(t.Pred(), t.Param())))):
            if not op.param.zero_init:
                return Outside(f"bias {op.output.name!r}: {op.param.name!r} is randomly initialised")
            return Identity()

    y = out.step if isinstance(out, t.Fold) else out
    parts = y.args if isinstance(y, t.Co) and y.fn == "add" else (y,)
    coefficients = []
    for i, part in enumerate(parts):
        match part:
            case t.Input(index=j) if j == i:
                coefficients.append(1.0)
            case t.Co(fn="mul", args=(t.Input(index=j), t.Fac())) if j == i:
                if op.factor is None:
                    branch = "branch " if len(parts) > 1 else ""
                    return Outside(f"{label}: a {branch}factor the engine derives, with no stated width law")
                coefficients.append(ctx.factor(op))
            case _:
                break
    if len(coefficients) == len(parts) == len(op.inputs) and isinstance(y, t.Co):
        return Combine(tuple(coefficients))
    return Outside(f"{label}: not a NETSOR instruction at init")



class Step(NamedTuple):
    op: Op
    instruction: Instruction
    scale: float                        # the op's output multiplier (unit scaling's op constant)
    layer: int                          # the layer of the op's block (0 outside a block)
    sources: tuple[int | None, ...]     # per input: the index of the step that produces it, None for a graph input


def instructions(model, outside: Mapping[str, str] | None = None) -> dict[Op, Instruction | Outside]:
    """Every op's instruction (or why it has none). An op of a pretrained parameter and of a parameter in ``outside``
    (name -> reason: its init is not the draw the instruction assumes) has none."""
    from .primitives import of
    table = {}
    for op in model.graph.ops:
        if op.param is not None and op.param.pretrained:
            table[op] = Outside(f"{op.output.name!r}: pretrained checkpoint state, not a Gaussian draw")
        elif op.param is not None and op.param.name in (outside or {}):
            table[op] = Outside(f"{op.output.name!r}: {outside[op.param.name]}")
        else:
            table[op] = of(op).netsor(op, model.ctx)
    return table


def _source(model, op: Op, layer: int, tensor: Tensor) -> tuple[Op, int] | Outside | None:
    """The (op, layer) whose output ``op`` reads as ``tensor`` at ``layer``: None for a graph input. A block reads its
    stream from the previous layer's block output (layer 0: from the stream's start); an op after the block reads the
    last layer's output (what the executed model leaves in its tensor)."""
    producer = tensor.producer
    if producer is None:
        return None
    blocks = model.blocks
    here, there = model.in_block.get(op), model.in_block.get(producer)
    for stream, block in blocks.items():
        if tensor is block.stream:
            last = model.shape.blocks(model.graph, stream) - 1
            if here != stream:
                return block.output.producer, last
            return (producer, 0) if layer == 0 else (block.output.producer, layer - 1)
    if there is None:
        return producer, 0
    if here is None:
        return producer, model.shape.blocks(model.graph, there) - 1
    if here != there:
        return Outside(f"{op.output.name!r} reads {tensor.name!r} of another stream's block")
    return producer, layer


def program(model, tensor: Tensor, table: Mapping[Op, Instruction | Outside] | None = None,
            layer: int | None = None) -> list[Step] | Outside:
    """The steps of every op upstream of ``tensor`` at ``layer`` (default: the last layer of its block), inputs first
    (``table``: `instructions`, read here if not given). The nearest op with no instruction decides: its `Outside`. A
    matrix drawn by two ops is outside, and so is a block's matrix tied across depth (`Graph.tie_depth`)."""
    table = instructions(model) if table is None else table
    stream = model.in_block.get(tensor.producer)
    if layer is None:
        layer = 0 if stream is None else model.shape.blocks(model.graph, stream) - 1
    index: dict[tuple[Op, int], int] = {}
    steps: list[Step] = []
    seen = set()
    pending = [((tensor.producer, layer if stream is not None else 0), False)]
    while pending:
        node, done = pending.pop()
        op, at = node
        if op is None:
            continue
        sources = [_source(model, op, at, t) for t in op.inputs]
        if done:
            steps.append(Step(op, table[op], model.op_scale.get((op, at), 1.0), at,
                              tuple(None if s is None else index[s] for s in sources)))
            index[node] = len(steps) - 1
            continue
        if node in seen:
            continue
        seen.add(node)
        if isinstance(table[op], Outside):
            return table[op]
        for s in sources:
            if isinstance(s, Outside):
                return s
        pending.append((node, True))
        pending.extend((s, False) for s in reversed(sources) if s is not None)
    tied = model.graph.depth_tied
    drawn = [(s.instruction.matrix, 0 if s.instruction.matrix in tied else s.layer)
             for s in steps if isinstance(s.instruction, MatMul)]
    reused = sorted({key[0] for key in drawn if drawn.count(key) > 1})
    return Outside(f"matrix {reused[0]!r} is drawn by more than one op (a tied weight)") if reused else steps
