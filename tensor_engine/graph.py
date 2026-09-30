"""A small computation-graph IR for scale analysis.

The graph records *what* each op does to scales, not its numerical values. A
`Dim` says how a feature dimension grows with the scaling axes (``width`` for
hidden sizes, nothing for fixed sizes such as vocabulary or input features).
Batch and sequence positions are treated as fixed-size and are not modelled yet.

Parameters get no roles or names that carry meaning: an "embedding", "hidden" or
"readout" matrix is just a linear op whose input and output dims happen to be
fixed or growing. All rules are derived from that structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .exponents import Mono, Number


@dataclass(frozen=True)
class Dim:
    name: str
    size: Mono  # how the dimension grows, e.g. Mono.of(width=1)

    def __str__(self) -> str:
        return self.name


@dataclass(eq=False)
class Param:
    name: str
    shape: tuple[Dim, ...]  # (out, in) for matrices, (out,) for vectors

    @property
    def is_matrix(self) -> bool:
        return len(self.shape) == 2

    @property
    def fan_out(self) -> Mono:
        return self.shape[0].size

    @property
    def fan_in(self) -> Mono:
        return self.shape[1].size if self.is_matrix else Mono()


@dataclass(eq=False)
class Tensor:
    name: str
    dim: Dim
    producer: "Op | None" = None

    def __repr__(self) -> str:
        return f"Tensor({self.name}: {self.dim})"


@dataclass(eq=False)
class Op:
    kind: str
    inputs: tuple[Tensor, ...]
    output: Tensor
    param: Param | None = None
    attrs: dict = field(default_factory=dict)


# Elementwise nonlinearities. Homogeneous ones pass any scale through; the others
# only behave as intended (neither saturated nor linearised) at O(1) inputs.
HOMOGENEOUS = {"identity", "relu"}
BOUNDED_INPUT = {"tanh", "gelu", "silu", "sigmoid"}


class Graph:
    def __init__(self) -> None:
        self.dims: dict[str, Dim] = {}
        self.params: dict[str, Param] = {}
        self.tensors: dict[str, Tensor] = {}
        self.ops: list[Op] = []
        self.loss_inputs: list[Tensor] = []

    # ----- declarations -------------------------------------------------------------
    def dim(self, name: str, **axes: Number) -> Dim:
        """A feature dimension; ``dim("hidden", width=1)`` grows with width, ``dim("vocab")`` is fixed."""
        if name in self.dims:
            raise ValueError(f"duplicate dim {name!r}")
        d = Dim(name, Mono.from_dict(axes))
        self.dims[name] = d
        return d

    def input(self, name: str, dim: Dim) -> Tensor:
        """A data input with O(1) entries (dense features, or one-hot token ids)."""
        return self._tensor(name, dim, None)

    # ----- ops ----------------------------------------------------------------------
    def linear(self, x: Tensor, out: Dim, name: str) -> Tensor:
        p = self._param(name, (out, x.dim))
        return self._op("linear", (x,), out, name, param=p)

    def bias(self, x: Tensor, name: str) -> Tensor:
        p = self._param(name, (x.dim,))
        return self._op("bias", (x,), x.dim, name, param=p)

    def act(self, x: Tensor, fn: str, name: str | None = None) -> Tensor:
        if fn not in HOMOGENEOUS | BOUNDED_INPUT:
            raise ValueError(f"unsupported activation {fn!r}")
        return self._op("act", (x,), x.dim, name or f"{fn}({x.name})", fn=fn)

    def norm(self, x: Tensor, name: str, gain: bool = True) -> Tensor:
        """RMSNorm (or LayerNorm: same scale behaviour), optionally with a learned gain vector."""
        p = self._param(name, (x.dim,)) if gain else None
        return self._op("norm", (x,), x.dim, name, param=p)

    def add(self, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        if a.dim != b.dim:
            raise ValueError(f"cannot add {a.dim} and {b.dim}")
        return self._op("add", (a, b), a.dim, name or f"{a.name}+{b.name}")

    def scale(self, x: Tensor, factor: Mono, name: str | None = None) -> Tensor:
        """Multiply by a fixed width-dependent constant, e.g. ``Mono.of(width=-1)``."""
        return self._op("scale", (x,), x.dim, name or f"{factor}*{x.name}", factor=factor)

    def loss(self, logits: Tensor) -> None:
        """Mark a tensor as feeding a loss (e.g. cross-entropy) with O(1) sensitivity."""
        self.loss_inputs.append(logits)

    # ----- internals ----------------------------------------------------------------
    def _tensor(self, name: str, dim: Dim, producer: Op | None) -> Tensor:
        if name in self.tensors:
            raise ValueError(f"duplicate tensor {name!r}")
        t = Tensor(name, dim, producer)
        self.tensors[name] = t
        return t

    def _param(self, name: str, shape: tuple[Dim, ...]) -> Param:
        if name in self.params:
            raise ValueError(f"duplicate parameter {name!r} (weight sharing is not supported yet)")
        p = Param(name, shape)
        self.params[name] = p
        return p

    def _op(self, kind: str, inputs: tuple[Tensor, ...], dim: Dim, name: str,
            param: Param | None = None, **attrs) -> Tensor:
        op = Op(kind, inputs, None, param, attrs)  # type: ignore[arg-type]
        op.output = self._tensor(name, dim, op)
        self.ops.append(op)
        return op.output

    def consumers(self) -> dict[Tensor, list[Op]]:
        result: dict[Tensor, list[Op]] = {t: [] for t in self.tensors.values()}
        for op in self.ops:
            for t in op.inputs:
                result[t].append(op)
        return result
