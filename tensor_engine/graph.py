"""A small computation-graph IR for scale analysis.

The graph records *what* each op does to scales, not its numerical values. A
`Dim` says how a feature dimension grows with the scaling axes (``width`` for
hidden sizes, nothing for fixed sizes such as vocabulary or input features). A
tensor has a tuple of feature dims, e.g. ``(heads, head_dim)``. Batch and
sequence positions are fixed-size and implicit.

Parameters get no roles or names that carry meaning: an "embedding", "hidden" or
"readout" matrix is just a linear op whose input and output dims happen to be
fixed or growing. All rules are derived from that structure.

Constant factors in the forward pass (attention's 1/d, residual branch weights)
can be declared *free* with ``graph.scale(x)``; the engine then derives them.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from fractions import Fraction

from .assumptions import Stated
from .activations import of_scale
from .exponents import ONE, Mono, Number


@dataclass(frozen=True)
class Dim:
    name: str
    size: Mono  # how the dimension grows, e.g. Mono.of(width=1)

    def __str__(self) -> str:
        return self.name


def total_size(dims: tuple[Dim, ...]) -> Mono:
    result = ONE
    for d in dims:
        result = result + d.size
    return result


@dataclass(frozen=True)
class Positions:
    """A reduced position axis: how its count scales and the exact count at a shape (`evaluate_position_count`'s
    expression; None: the sequence length)."""
    scale: Mono
    count: object = None


@dataclass(frozen=True)
class Reduction:
    """The entries a statistic sums over: one extent per reduced axis ("batch", a `Dim`, `Positions`, the graph's
    sequence `Mono` or a fixed count) and, for physical axes, the executed tensor's axes (None: its trailing dims or
    batch positions). ``clamp``: an l2 norm clamped below at its eps instead of eps added to its square."""
    extents: tuple
    execute_axes: tuple[int, ...] | None = None
    clamp: bool = False

    @staticmethod
    def of(graph: "Graph", extents: tuple, name: str, execute_axes: tuple[int, ...] | None = None,
           clamp: bool = False, rank: int | None = None) -> "Reduction":
        """A reduction whose every extent has a known count: the graph's sequence (``seq_len``) or exact `Positions`.
        ``execute_axes`` (one per extent, distinct, inside the executed tensor's ``rank``): where it stores them."""
        from .primitives.base import evaluate_position_count
        if execute_axes is not None:
            if rank is None or len(execute_axes) != len(extents) or len(set(execute_axes)) != len(execute_axes) \
                    or any(not 0 <= axis < rank for axis in execute_axes):
                raise ValueError(f"{name}: executed axes {execute_axes} of rank {rank} do not match the "
                                 f"{len(extents)} reduced axes")
        checked = []
        for extent in extents:
            if isinstance(extent, Mono) and extent == graph.seq:
                extent = Positions(extent)
            if isinstance(extent, Positions):
                try:
                    evaluate_position_count(extent.count, 1, graph.position_extents)
                except ValueError as error:
                    raise ValueError(f"{name}: {error}") from error
            elif not (extent == "batch" or isinstance(extent, Dim) or (isinstance(extent, int)
                                                                       and not isinstance(extent, bool))):
                raise ValueError(f"{name}: reduction extent {extent!r} is neither the batch, a feature, a fixed "
                                 f"count nor a position with a known count (the graph's sequence is {graph.seq})")
            checked.append(extent)
        return Reduction(tuple(checked), execute_axes, clamp)

    @property
    def size(self) -> Mono:
        result = ONE
        for extent in self.extents:
            if extent == "batch":
                result = result + Mono.of(batch=1)
            elif isinstance(extent, Dim):
                result = result + extent.size
            elif isinstance(extent, Positions):
                result = result + extent.scale
            elif not isinstance(extent, int):
                raise ValueError(f"reduction extent {extent!r} has no size")
        return result

    def mapped(self, scale) -> "Reduction":
        return replace(self, extents=tuple(replace(e, scale=scale(e.scale)) if isinstance(e, Positions) else e
                                           for e in self.extents))


def parameter_axes(x_dims: tuple[Dim, ...], dims: tuple[Dim, ...], name: str) -> tuple[int, ...]:
    """Match parameter dimensions to input axes from the right, consuming each occurrence."""
    cursor = len(x_dims)
    axes = []
    for dim in reversed(dims):
        matches = [axis for axis in range(cursor) if x_dims[axis] == dim]
        if not matches:
            raise ValueError(f"{name}: parameter dims {dims} do not occur in order in input dims {x_dims}")
        cursor = matches[-1]
        axes.append(cursor)
    return tuple(reversed(axes))


@dataclass(eq=False)
class Param:
    name: str
    out_dims: tuple[Dim, ...]
    in_dims: tuple[Dim, ...] = ()   # empty for vector parameters (bias, gain)
    zero_init: bool = False         # initialised at zero: the weight is built only from its updates
    trainable: bool = True          # False: frozen, never updated (e.g. a LoRA base weight); `Graph.freeze`
    pretrained: object = None       # frozen after training (`Graph.freeze`): True, or the optimizer it was trained with
    # a stack of independent matrices (`Graph.grouped`): each member of the group is its own (out x in) matrix, so the
    # fans (and every per-matrix rule: init, update geometry, Muon's orthogonalisation, a sphere) are a member's
    group_dims: tuple[Dim, ...] = ()

    @property
    def is_matrix(self) -> bool:
        return bool(self.in_dims)

    @property
    def shape(self) -> tuple[Dim, ...]:
        """The stored layout: group + out + in."""
        return self.group_dims + self.out_dims + self.in_dims

    @property
    def group(self) -> Mono:
        """How many independent members the parameter stacks (ONE: a single matrix or vector)."""
        return total_size(self.group_dims)

    @property
    def fan_out(self) -> Mono:
        return total_size(self.out_dims)

    @property
    def fan_in(self) -> Mono:
        return total_size(self.in_dims)


class _TensorSource:
    """Identity shared only by structural copies of one tensor."""

    def __deepcopy__(self, memo):
        return self


@dataclass(eq=False)
class Tensor:
    name: str
    dims: tuple[Dim, ...]
    producer: "Op | None" = None
    encoding: str | None = None     # a graph input's data encoding (`Graph.input`); None for computed tensors
    layout: tuple | None = None     # verified physical axes; None until established by the producer
    source: object = field(default_factory=_TensorSource, init=False, repr=False)

    @property
    def physical_layout(self):
        if self.producer is not None and "physical_shape" in self.producer.attrs:
            physical = tuple(self.producer.attrs["physical_shape"])
            # Verified fixed position roles can have concrete integer storage sizes.
            if (self.layout is not None and len(physical) == len(self.layout) and len(physical) >= 2
                    and physical[0] == self.layout[0] and physical[2:] == self.layout[2:]
                    and isinstance(physical[1], int) and isinstance(self.layout[1], Mono)
                    and not self.layout[1].powers):
                return self.layout
            return physical
        return self.layout

    @property
    def size(self) -> Mono:
        return total_size(self.dims)

    def __repr__(self) -> str:
        return f"Tensor({self.name}: {' x '.join(map(str, self.dims))})"


@dataclass(eq=False)
class Op:
    kind: str
    inputs: tuple[Tensor, ...]
    output: Tensor
    param: Param | None = None
    attrs: dict = field(default_factory=dict)

    # The multiplier convention (the ``factor`` / ``free_axes`` attrs): an op has it only if its builder set
    # ``factor``; a Mono is a fixed multiplier, None one the engine derives (`Graph.free_scales`).
    @property
    def has_factor(self) -> bool:
        return "factor" in self.attrs

    @property
    def factor(self):
        """The op's fixed multiplier (a Mono), or None for a free one; KeyError if the op has no convention."""
        return self.attrs["factor"]

    @property
    def is_free_scale(self) -> bool:
        """A multiplier the engine must derive: a ``factor`` that is None."""
        return self.has_factor and self.factor is None

    @property
    def free_axes(self):
        """The scaling axes a free multiplier may depend on (None: all of them)."""
        return self.attrs.get("free_axes")


# Elementwise nonlinearities by scale class (`activations.ACTIVATIONS`). Homogeneous ones pass any scale
# through; the others only behave as intended (neither saturated nor linearised) at O(1) inputs.
BOUNDED_INPUT = of_scale("bounded_input")

INPUT_ENCODINGS = ("one_hot", "position_index", "dense")    # `Graph.input`


def as_dims(d: Dim | tuple[Dim, ...]) -> tuple[Dim, ...]:
    return d if isinstance(d, tuple) else (d,)


def along_scale(m: Mono, rates: dict[str, Fraction], axis: str = "t") -> Mono:
    """A scale along a direction in which the given axes grow together at these rates, as the single axis ``axis``
    (`Graph.along`; also for exponent-valued settings outside the graph, e.g. `Assumptions.update_ranks`)."""
    return Mono.of(**{axis: m.at(rates)})


class Graph:
    """The IR: dims, parameters, tensors and ops. The op builders (``graph.linear(...)``, ``graph.norm(...)``, ...)
    are the primitives' (`Primitive.builders`, installed at the end of this module); the graph's ``seq`` and
    ``positions`` and ``uses`` are only their defaults, which a builder's corresponding argument overrides per op."""

    def __init__(self, seq: Mono = ONE, positions: Mono = ONE, uses: Mono = ONE) -> None:
        """``seq``: how the number of key positions attention mixes over grows, e.g.
        ``Mono.of(seq=1)`` to study sequence-length scaling (default: fixed).
        ``positions``: how P_eff, the effective number of independent positions a weight gradient
        sums over per step, grows (default: fixed). It dilutes directions shared through the
        gradient: how coherently sign-like updates (Adam) act; see `rules.update_gains`.
        ``uses``: hard per-step use count for rank caps (default ONE; no correlation discount)."""
        self.seq = seq
        self.positions = positions
        self.uses = uses
        self.dims: dict[str, Dim] = {}
        self.params: dict[str, Param] = {}
        self.tensors: dict[str, Tensor] = {}
        self.ops: list[Op] = []
        self.loss_inputs: list[Tensor] = []
        self.return_inputs: list[Tensor] = []
        self.unit_tensors: list[Tensor] = []
        self.depth_tied: set[str] = set()      # parameters shared by every layer of their stream's block (`tie_depth`)
        self.stated: list[Stated] = []
        self.position_extents: dict[tuple[str, int], int] = {}   # (graph input, axis) -> its traced position count

    # ----- declarations -------------------------------------------------------------
    def dim(self, name: str, **axes: Number) -> Dim:
        """A feature dimension; ``dim("hidden", width=1)`` grows with width, ``dim("vocab")`` is fixed."""
        if name in self.dims:
            raise ValueError(f"duplicate dim {name!r}")
        d = Dim(name, Mono.from_dict(axes))
        self.dims[name] = d
        return d

    def input(self, name: str, dims: Dim | tuple[Dim, ...], encoding: str = "one_hot") -> Tensor:
        """A data input with O(1) entries. ``encoding`` says what the data is: "one_hot" (ids, e.g. tokens,
        one-hot over the input dim), "position_index" (each position's own index, one-hot: e.g. the input
        of a learned position embedding) or "dense" (features). The derivation only needs O(1) entries;
        the executor (`GraphModel`) builds the input and its base constants from the encoding."""
        if encoding not in INPUT_ENCODINGS:
            raise ValueError(f"unknown input encoding {encoding!r}; one of {INPUT_ENCODINGS}")
        t = self._tensor(name, as_dims(dims), None)
        t.encoding = encoding
        t.layout = ("batch", self.seq, *t.dims)
        return t

    # ----- streams ------------------------------------------------------------------
    @staticmethod
    def stream_of(t: Tensor) -> Tensor:
        """The stream-start tensor that ``t`` is a (typical-layer) view of: the output of a stream-starting op,
        reached through the stream input (input 0) of the ops updating it (`Primitive.stream_role`)."""
        from .primitives import of
        role = of(t.producer).stream_role if t.producer is not None else None
        if role == "start":
            return t
        if role == "update":
            return Graph.stream_of(t.producer.inputs[0])
        raise ValueError(f"{t.name} is not a residual stream; start one with graph.stream()")

    def tie_depth(self, *names: str) -> None:
        """Share these parameters across the layers of the residual stream their block repeats in: one matrix used at every
        layer (a looped / universal transformer), instead of the default one independent matrix per layer. The layers'
        Jacobians then coincide, so the changes they propagate add coherently over depth
        (`roles.depth_tied_streams`, `rules.depth_coherence`)."""
        unknown = [n for n in names if n not in self.params]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        self.depth_tied |= set(names)

    def require_unit(self, t: Tensor) -> None:
        """Require ``t`` to be exactly unit scale at init, not merely O(1) or smaller: the
        unit-scaling desideratum (e.g. for low-precision formats)."""
        self.unit_tensors.append(t)

    def freeze(self, *names: str, pretrained: object = None) -> None:
        """Mark parameters as frozen: never updated (e.g. a LoRA base weight), and given no lr.

        ``pretrained`` None: kept at a fresh init; they act on changes only through their init part.
        ``pretrained`` True (or the optimizer descriptor they were trained with, if not the one being derived for):
        frozen after training, so each carries the grown part (accumulated updates) training gave it; the
        derivation reads its init and update scales from the same graph with these parameters trained
        (`solve.derive`).

        A name may also be the output tensor of a free multiplier (``graph.scale(x)`` without a factor): of a
        pretrained network it is part of the function, so it is pinned to the value the pretraining derivation gives it
        (same group as the parameters frozen with the same ``pretrained``), not re-derived for the fine-tuning graph.
        A multiplier has no fresh frozen state (it is derived either way), so this needs ``pretrained``."""
        multipliers = {op.output.name: op for op in self.free_scales}
        unknown = [n for n in names if n not in self.params and n not in multipliers]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        bare = [n for n in names if n not in self.params and not pretrained]
        if bare:
            raise ValueError(f"{bare} are free multipliers: freezing one pins it to its pretraining derivation, "
                             "so pass pretrained=")
        for n in names:
            if n in self.params:
                self.params[n].trainable = False
                self.params[n].pretrained = pretrained or None
            if n in multipliers and pretrained:
                multipliers[n].attrs["pretrained"] = pretrained

    def loss(self, logits: Tensor) -> None:
        """Mark a tensor as feeding a loss (e.g. cross-entropy) with O(1) sensitivity."""
        self.loss_inputs.append(logits)

    # ----- internals ----------------------------------------------------------------
    @staticmethod
    def _same(a: Tensor, b: Tensor) -> None:
        if a.dims != b.dims:
            raise ValueError(f"dims differ: {a} vs {b}")

    @staticmethod
    def _suffix(x: Tensor, dims: tuple[Dim, ...] | None) -> tuple[Dim, ...]:
        if dims is None:
            return x.dims
        if not dims or x.dims[len(x.dims) - len(dims):] != dims:
            raise ValueError(f"{dims} is not a suffix of {x.name}'s dims {x.dims}")
        return dims

    def _tensor(self, name: str, dims: tuple[Dim, ...], producer: Op | None) -> Tensor:
        if name in self.tensors:
            raise ValueError(f"duplicate tensor {name!r}")
        t = Tensor(name, dims, producer)
        self.tensors[name] = t
        return t

    def _param(self, name: str, out_dims: tuple[Dim, ...], in_dims: tuple[Dim, ...] = (),
               zero_init: bool = False, group_dims: tuple[Dim, ...] = ()) -> Param:
        if name in self.params:
            raise ValueError(f"duplicate parameter {name!r} (use linear(..., shared=name) to share weights)")
        p = Param(name, out_dims, in_dims, zero_init, group_dims=group_dims)
        self.params[name] = p
        return p

    def _op(self, kind: str, inputs: tuple[Tensor, ...], dims: tuple[Dim, ...], name: str,
            param: Param | None = None, **attrs) -> Tensor:
        from .primitives import of

        op = Op(kind, inputs, None, param, attrs)  # type: ignore[arg-type]
        op.output = self._tensor(name, dims, op)
        op.output.layout = of(op).output_layout(op)
        self.ops.append(op)
        return op.output

    def _parameter_uses(self, x: Tensor, dims: tuple[Dim, ...], uses: Mono | None = None,
                        name: str | None = None) -> Mono:
        """Hard uses: external axes times feature axes on which the parameter is broadcast."""
        count = self.uses if uses is None else uses
        indexed = set(parameter_axes(x.dims, dims, name or x.name))
        for axis, dim in enumerate(x.dims):
            if axis not in indexed:
                count += dim.size
        return count

    @staticmethod
    def fans(op: Op) -> tuple[Mono, Mono]:
        """(fan_in, fan_out) of an op's matrix parameter as used, i.e. accounting for a transposed shared weight
        (`Primitive.param_transposed`)."""
        from .primitives import of
        p = op.param
        return (p.fan_out, p.fan_in) if of(op).param_transposed(op) else (p.fan_in, p.fan_out)

    def along(self, rates: dict[str, Fraction], axis: str = "t") -> "Graph":
        """A copy in which the given axes grow together at these rates (log-sizes proportional to
        them) as a single axis: every scale m becomes axis^(sum of rate * m's exponents)."""
        def mapped(m: Mono) -> Mono:
            return along_scale(m, rates, axis)

        g = copy.deepcopy(self)
        g.seq, g.positions, g.uses = mapped(g.seq), mapped(g.positions), mapped(g.uses)
        for d in g.dims.values():
            object.__setattr__(d, "size", mapped(d.size))    # shared by every tensor and param using it
        for tensor in g.tensors.values():
            if tensor.layout is not None:
                tensor.layout = tuple(mapped(dim) if isinstance(dim, Mono) else dim for dim in tensor.layout)
        for op in g.ops:
            for key, value in op.attrs.items():
                if isinstance(value, Mono):
                    op.attrs[key] = mapped(value)
                elif isinstance(value, Reduction):
                    op.attrs[key] = value.mapped(mapped)
            if op.free_axes is not None:
                op.attrs["free_axes"] = (axis,) if set(rates) <= set(op.free_axes) else ()
        return g

    @property
    def scaling_axes(self) -> set[str]:
        """The scaling axes any scale of the graph (dims, sequence / position / use counts, op attributes) grows with."""
        scales = [self.seq, self.positions, self.uses, *(d.size for d in self.dims.values()),
                  *(v for op in self.ops for v in op.attrs.values() if isinstance(v, Mono))]
        return {axis for scale in scales for axis in scale.axes}

    @property
    def free_scales(self) -> list[Op]:
        """Ops carrying a multiplier the engine must derive (``factor=None``)."""
        return [op for op in self.ops if op.is_free_scale]


# The op builders (`Graph.linear`, `Graph.norm`, ...) are defined by the primitives (`tensor_engine.primitives`), one
# module per op kind, and installed here as `Graph` methods (`primitives.install`).
from .primitives import install as _install  # noqa: E402  (last: the primitives import this module)

_install(Graph)
