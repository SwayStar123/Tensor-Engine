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
from dataclasses import dataclass, field
from fractions import Fraction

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


@dataclass(eq=False)
class Param:
    name: str
    out_dims: tuple[Dim, ...]
    in_dims: tuple[Dim, ...] = ()   # empty for vector parameters (bias, gain)
    zero_init: bool = False         # initialised at zero: the weight is built only from its updates
    trainable: bool = True          # False: frozen, never updated (e.g. a LoRA base weight); `Graph.freeze`
    pretrained: object = None       # frozen after training (`Graph.freeze`): True, or the optimizer it was trained with

    @property
    def is_matrix(self) -> bool:
        return bool(self.in_dims)

    @property
    def shape(self) -> tuple[Dim, ...]:
        return self.out_dims + self.in_dims

    @property
    def fan_out(self) -> Mono:
        return total_size(self.out_dims)

    @property
    def fan_in(self) -> Mono:
        return total_size(self.in_dims)


@dataclass(eq=False)
class Tensor:
    name: str
    dims: tuple[Dim, ...]
    producer: "Op | None" = None
    encoding: str | None = None     # a graph input's data encoding (`Graph.input`); None for computed tensors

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


# Elementwise nonlinearities by scale class (`activations.ACTIVATIONS`). Homogeneous ones pass any scale
# through; the others only behave as intended (neither saturated nor linearised) at O(1) inputs.
HOMOGENEOUS = of_scale("homogeneous")
BOUNDED_INPUT = of_scale("bounded_input")

INPUT_ENCODINGS = ("one_hot", "position_index", "dense")    # `Graph.input`
SOFTMAX_MASKS = ("causal", "none")                          # `Graph.softmax`
NORM_STATS = ("features", "batch_positions")                # `Graph.norm`


def _dims(d: Dim | tuple[Dim, ...]) -> tuple[Dim, ...]:
    return d if isinstance(d, tuple) else (d,)


def along_scale(m: Mono, rates: dict[str, Fraction], axis: str = "t") -> Mono:
    """A scale along a direction in which the given axes grow together at these rates, as the single axis ``axis``
    (`Graph.along`; also for exponent-valued settings outside the graph, e.g. `Assumptions.update_ranks`)."""
    return Mono.of(**{axis: sum(r * m.get(a) for a, r in rates.items())})


class Graph:
    def __init__(self, seq: Mono = ONE, positions: Mono = ONE, depth_dilution: Mono = ONE) -> None:
        """``seq``: how the number of key positions attention mixes over grows, e.g.
        ``Mono.of(seq=1)`` to study sequence-length scaling (default: fixed).
        ``positions``: how P_eff, the effective number of independent positions a weight gradient
        sums over per step, grows (default: fixed). It dilutes directions shared through the
        gradient: how coherently sign-like updates (Adam) act; see `rules.sum_gains`.
        ``depth_dilution``: how K grows, where K^-1/2 is the relative size of the direction residual
        blocks' updates share (default: fixed, i.e. coherent over depth as L -> infinity)."""
        self.seq = seq
        self.positions = positions
        self.depth_dilution = depth_dilution
        self.dims: dict[str, Dim] = {}
        self.params: dict[str, Param] = {}
        self.tensors: dict[str, Tensor] = {}
        self.ops: list[Op] = []
        self.loss_inputs: list[Tensor] = []
        self.unit_tensors: list[Tensor] = []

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
        t = self._tensor(name, _dims(dims), None)
        t.encoding = encoding
        return t

    # ----- parameterised ops --------------------------------------------------------
    def linear(self, x: Tensor, out: Dim | tuple[Dim, ...], name: str, shared: str | None = None,
               scale: Mono | None = ONE, free_axes: tuple[str, ...] | None = None, zero_init: bool = False) -> Tensor:
        """Contract all of x's dims with a weight matrix of shape ``out + x.dims``.

        ``shared`` reuses an existing parameter (weight sharing / tying) instead of creating
        one; it may be used as declared or transposed (e.g. tied input/output embeddings).
        ``scale`` is a multiplier fused into this use; ``None`` lets the engine derive it (only
        meaningful for a shared parameter: otherwise it duplicates the weight's own scale).
        """
        out = _dims(out)
        if shared is None:
            p = self._param(name, out, x.dims, zero_init=zero_init)
            return self._op("linear", (x,), p.out_dims, name, param=p, transpose=False,
                            factor=scale, free_axes=free_axes, positions=self.positions)
        p = self.params[shared]
        if (p.out_dims, p.in_dims) == (out, x.dims):
            transpose = False
        elif (p.in_dims, p.out_dims) == (out, x.dims):
            transpose = True
        else:
            raise ValueError(f"shared parameter {shared} has shape {p.shape}, not usable as {x.dims} -> {out}")
        return self._op("linear", (x,), out, name, param=p, transpose=transpose,
                        factor=scale, free_axes=free_axes, positions=self.positions)

    def conv(self, x: Tensor, out: Dim | tuple[Dim, ...], kernel: Dim, name: str, zero_init: bool = False) -> Tensor:
        """Convolution: a linear map from (x's feature dims x a fixed-size kernel window) to ``out``,
        applied at every spatial position (positions are implicit, like token positions)."""
        p = self._param(name, _dims(out), x.dims + (kernel,), zero_init=zero_init)
        return self._op("linear", (x,), p.out_dims, name, param=p, transpose=False, factor=ONE, kernel=kernel,
                        positions=self.positions)

    def gain(self, x: Tensor, name: str, dims: tuple[Dim, ...], param_name: str | None = None) -> Tensor:
        """Multiply by a learned parameter broadcast over x (e.g. a per-head temperature); ``dims``
        are the dims of x the parameter varies along (any subset, possibly empty for a scalar)."""
        p = self.params.get(param_name) if param_name else None
        if p is None:
            p = self._param(param_name or name, dims)
        return self._op("gain", (x,), x.dims, name, param=p)

    def lerp(self, a: Tensor, b: Tensor, name: str, param_name: str, dims: tuple[Dim, ...] = ()) -> Tensor:
        """``a + w * (b - a)`` with a learned (O(1)) interpolation weight w, e.g. hourglass skips."""
        self._same(a, b)
        p = self.params.get(param_name) or self._param(param_name, dims)
        return self._op("lerp", (a, b), a.dims, name, param=p)

    def offset(self, x: Tensor, name: str, value: float | None = None, table: str | None = None) -> Tensor:
        """``x + c`` with a fixed nonzero constant c (e.g. the 1 in AdaNorm's ``1 + scale``, an eps). At the
        level of exponents any fixed nonzero constant is O(1), whatever its magnitude (a constant factor, like
        a fixed multiplier, is below the engine's resolution): the output is max(x, 1), the constant
        dominating once x is smaller. ``value`` records c, or ``table`` names a fixed table of O(1) entries
        added instead (e.g. a buffer), for an executor (not used by the derivation)."""
        attrs = {k: v for k, v in (("value", value), ("table", table)) if v is not None}
        return self._op("offset", (x,), x.dims, name, **attrs)

    def concat(self, xs: list[Tensor], dims: tuple[Dim, ...], name: str, along: str = "features") -> Tensor:
        """Concatenate tensors along features (e.g. the two halves in rotary embeddings), or with
        ``along="positions"`` along the implicit positions (e.g. a CLS token before the patches): every part
        then has the output's dims, and a fixed fraction of the positions comes from each. Either way the
        output's scale is the max of the parts' and each part's gradient is its slice of the output's."""
        if along not in ("features", "positions"):
            raise ValueError(f"unknown concat axis {along!r}")
        if along == "positions":
            if any(x.dims != dims for x in xs):
                raise ValueError(f"concat along positions of {name}: every part must have dims {dims}")
            return self._op("concat", tuple(xs), dims, name, along=along)
        return self._op("concat", tuple(xs), dims, name)

    def expand(self, x: Tensor, dims: tuple[Dim, ...], name: str) -> Tensor:
        """Repeat x's features into more copies (e.g. key/value heads shared by several query heads
        in grouped-query attention). The gradient then sums over the copies."""
        return self._op("expand", (x,), dims, name)

    def slice(self, x: Tensor, dims: tuple[Dim, ...], name: str) -> Tensor:
        """A part of x's features (e.g. q out of a fused qkv projection): same entry scale, new dims."""
        return self._op("reshape", (x,), dims, name, slice=True)

    def bias(self, x: Tensor, name: str, dims: tuple[Dim, ...] | None = None, zero_init: bool = True) -> Tensor:
        """Add a learned vector; ``dims`` (a suffix of x.dims) shares it across the other dims. Zero-init by
        default, as in practice (and as `GraphModel` executes it)."""
        p = self._param(name, self._suffix(x, dims), zero_init=zero_init)
        return self._op("bias", (x,), x.dims, name, param=p)

    def norm(self, x: Tensor, name: str, gain: bool = True, over: tuple[Dim, ...] | None = None,
             gain_dims: tuple[Dim, ...] | None = None, kind: str = "rms", stats: str = "features") -> Tensor:
        """RMSNorm/LayerNorm over ``over`` (default: all dims), optionally times a learned gain.

        ``gain_dims`` (a suffix of x.dims) shares the gain, e.g. QK-norm gains shared across heads.
        ``stats``: what each normalising statistic is computed over. "features" (default): each position's
        entries over ``over``. "batch_positions": each feature of ``over`` over the batch and the positions
        (BatchNorm, in training mode). The scale rules are the same for both (output entries O(1) times the
        gain, invariant to the input's scale, gradient g * gain / x, a change passed on relative to the
        input's scale): only the number of entries a statistic averages differs, and it is fixed for
        "batch_positions" (batch and positions do not scale), so its normaliser is an O(1)-relative noisy
        estimate rather than a law-of-large-numbers one. Recorded for the executor (default: not recorded).
        """
        over = self._suffix(x, over)
        if kind not in ("rms", "l2"):
            raise ValueError(f"unknown norm kind {kind!r}")
        if stats not in NORM_STATS:
            raise ValueError(f"unknown norm statistics {stats!r}; one of {NORM_STATS}")
        p = self._param(name, self._suffix(x, gain_dims)) if gain else None
        attrs = {} if stats == "features" else {"stats": stats}
        return self._op("norm", (x,), x.dims, name, param=p, over=over, norm_kind=kind, **attrs)

    # ----- parameter-free ops -------------------------------------------------------
    def act(self, x: Tensor, fn: str, name: str | None = None) -> Tensor:
        if fn not in HOMOGENEOUS | BOUNDED_INPUT:
            raise ValueError(f"unsupported activation {fn!r}")
        return self._op("act", (x,), x.dims, name or f"{fn}({x.name})", fn=fn)

    def add(self, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        self._same(a, b)
        return self._op("add", (a, b), a.dims, name or f"{a.name}+{b.name}")

    def mul(self, a: Tensor, b: Tensor, name: str | None = None) -> Tensor:
        """Elementwise product of two activations (e.g. a GLU gate)."""
        self._same(a, b)
        return self._op("mul", (a, b), a.dims, name or f"{a.name}*{b.name}")

    def scale(self, x: Tensor, factor: Mono | None = None, name: str | None = None,
              free_axes: tuple[str, ...] | None = None) -> Tensor:
        """Multiply by a constant. ``factor=None`` declares a free multiplier for the engine to
        derive, varying only along ``free_axes`` (default: all axes)."""
        name = name or (f"{factor}*{x.name}" if factor is not None else f"scale({x.name})")
        return self._op("scale", (x,), x.dims, name, factor=factor, free_axes=free_axes)

    def reshape(self, x: Tensor, dims: tuple[Dim, ...], name: str) -> Tensor:
        """Regroup feature dims, e.g. ``(heads, head_dim) -> (d_model,)``; sizes must match."""
        if total_size(dims) != x.size:
            raise ValueError(f"reshape of {x.name}: size {total_size(dims)} != {x.size}")
        return self._op("reshape", (x,), dims, name)

    def contract(self, a: Tensor, b: Tensor, over: Dim | tuple[Dim, ...], name: str,
                 scale: Mono | None = ONE, free_axes: tuple[str, ...] | None = None) -> Tensor:
        """Scaled inner product of two activations over ``over`` (a suffix of both), e.g. q . k per head.

        The scale is fused (as in attention kernels): the unscaled product is never a
        tensor of its own. ``scale=None`` makes it a free multiplier for the engine to
        derive, varying only along ``free_axes`` (default: all axes).
        """
        self._same(a, b)
        over = self._suffix(a, _dims(over))
        return self._op("contract", (a, b), a.dims[:len(a.dims) - len(over)], name, over=over,
                        factor=scale, free_axes=free_axes, keys=self.seq)

    def rope(self, x: Tensor, name: str, over: Dim) -> Tensor:
        """Rotary position embedding: rotate pairs of ``over`` (a suffix dim, e.g. head_dim) by
        position-dependent angles. Orthogonal at every position, so scales, changes and gradients
        pass through unchanged."""
        self._suffix(x, (over,))
        return self._op("rope", (x,), x.dims, name, over=over)

    def softmax(self, x: Tensor, name: str, mask: str = "causal") -> Tensor:
        """Softmax over the implicit key positions (``self.seq`` of them). ``mask``: "causal" (each query
        sees itself and earlier positions) or "none" (every query sees every key)."""
        if mask not in SOFTMAX_MASKS:
            raise ValueError(f"unknown softmax mask {mask!r}; one of {SOFTMAX_MASKS}")
        return self._op("softmax", (x,), x.dims, name, keys=self.seq, mask=mask)

    def attend(self, probs: Tensor, v: Tensor, name: str) -> Tensor:
        """Attention-weighted sum of values over key positions; probs broadcast over v's trailing dims."""
        if v.dims[:len(probs.dims)] != probs.dims:
            raise ValueError(f"attend: probs dims {probs.dims} must prefix value dims {v.dims}")
        return self._op("attend", (probs, v), v.dims, name, keys=self.seq)

    # ----- depth ---------------------------------------------------------------------
    def stream(self, x: Tensor, name: str, depth: Mono) -> Tensor:
        """Start a residual stream that runs through ``depth`` repeated blocks (e.g. ``Mono.of(depth=1)``).

        The graph describes ONE representative block: the residual adds that follow are
        each repeated ``depth`` times. The stream tensor stands for the stream at a typical
        layer; its change per step is the change accumulated over all layers.
        """
        return self._op("stream", (x,), x.dims, name, depth=depth)

    def residual(self, stream: Tensor, branch: Tensor, name: str, scale: Mono | None = None,
                 free_axes: tuple[str, ...] | None = None, normalized: str | None = None) -> Tensor:
        """``stream + scale * branch``, repeated in every block. ``scale=None`` lets the engine derive it.

        ``normalized=<param name>``: the nGPT update ``Norm(stream + a * (branch - stream))`` with a
        learned per-channel step ``a`` ("eigen learning rate"; shared if the name is reused), for a
        stream kept at unit RMS. The engine derives a's scale like a residual multiplier; ``scale``
        is then an extra fixed factor.
        """
        self._same(stream, branch)
        start = self.stream_of(stream)
        param = None
        if normalized is not None:
            param = self.params.get(normalized) or self._param(normalized, stream.dims)
            scale = ONE if scale is None else scale
        return self._op("residual", (stream, branch), stream.dims, name, param=param, factor=scale,
                        free_axes=free_axes, stream=start.name, depth=start.producer.attrs["depth"],
                        dilution=self.depth_dilution, normalized=normalized is not None)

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
        (`solve.derive`)."""
        unknown = [n for n in names if n not in self.params]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        for n in names:
            self.params[n].trainable = False
            self.params[n].pretrained = pretrained or None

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
               zero_init: bool = False) -> Param:
        if name in self.params:
            raise ValueError(f"duplicate parameter {name!r} (use linear(..., shared=name) to share weights)")
        p = Param(name, out_dims, in_dims, zero_init)
        self.params[name] = p
        return p

    def _op(self, kind: str, inputs: tuple[Tensor, ...], dims: tuple[Dim, ...], name: str,
            param: Param | None = None, **attrs) -> Tensor:
        op = Op(kind, inputs, None, param, attrs)  # type: ignore[arg-type]
        op.output = self._tensor(name, dims, op)
        self.ops.append(op)
        return op.output

    @staticmethod
    def fans(op: Op) -> tuple[Mono, Mono]:
        """(fan_in, fan_out) of a linear op as used, i.e. accounting for a transposed shared weight."""
        p = op.param
        return (p.fan_out, p.fan_in) if op.attrs.get("transpose") else (p.fan_in, p.fan_out)

    def along(self, rates: dict[str, Fraction], axis: str = "t") -> "Graph":
        """A copy in which the given axes grow together at these rates (log-sizes proportional to
        them) as a single axis: every scale m becomes axis^(sum of rate * m's exponents)."""
        def mapped(m: Mono) -> Mono:
            return along_scale(m, rates, axis)

        g = copy.deepcopy(self)
        g.seq, g.positions, g.depth_dilution = mapped(g.seq), mapped(g.positions), mapped(g.depth_dilution)
        for d in g.dims.values():
            object.__setattr__(d, "size", mapped(d.size))    # shared by every tensor and param using it
        for op in g.ops:
            for key, value in op.attrs.items():
                if isinstance(value, Mono):
                    op.attrs[key] = mapped(value)
            if "free_axes" in op.attrs and op.attrs["free_axes"] is not None:
                op.attrs["free_axes"] = (axis,) if set(rates) <= set(op.attrs["free_axes"]) else ()
        return g

    @property
    def free_scales(self) -> list[Op]:
        """Ops carrying a multiplier the engine must derive (``factor=None``)."""
        return [op for op in self.ops if "factor" in op.attrs and op.attrs["factor"] is None]
