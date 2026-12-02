"""Lipschitz certificates: per-primitive bounds composed over a model's executed (unrolled) graph.

A tensor is measured per slot (one example at one position; a (query, key) pair for a pairwise tensor) over its
feature coordinates (the executed axes `feature_axes` finds), then maximised over the slots, in one of ``NORMS``:

* "rms": the RMS of the slot's features (activations);
* "max": the largest absolute entry (scores, which softmax reads entrywise);
* "l1": the l1 norm of the slot's features (one-hot inputs, read by a lookup);
* "keys_l1": the l1 norm over the key positions of each (query, feature) entry (attention probabilities).

A masked score (-inf at every point, `keymask`) is absent from every norm. `convert` gives the exact factor between
them. Each primitive's rule (`Primitive.lipschitz`) returns an `OpBound`:
the norms it reads its inputs in, its output's norm and magnitude bound, and constants L_i (and L_W for its
parameter) with ||f(x) - f(x')|| <= sum_i L_i ||x_i - x'_i|| + L_W ||W - W'|| for inputs in the balls of their
magnitude bounds. A parameter is measured as the op uses it (multiplier x stored, after any parameter map) in the norm
its primitive names (`Primitive.weight_norm`). `certify` composes the rules over the graph by
`claims.LIPSCHITZ_COMPOSITION` (sequential composition multiplies, parallel branches add), giving each loss input's
magnitude and its Lipschitz constant in every graph input and every parameter. Constants are `Bound`s: nonnegative
expressions monotone in the weight-norm symbols and dense inputs' magnitudes, so evaluating them at upper bounds
of the norms (a projected weight's radius, `projected_norms`) is again a certificate. A rule with no finite bound
returns `unbounded(reason)`, which propagates with its reason. Bounds use real arithmetic and the model's mode
(in training, dropout's 1/(1 - p)). Norm and normalized-residual bounds use the represented epsilon and record
the rounding premise in `Certificate.stated`. If epsilon vanishes, they require positive group divisors at both
endpoints (`normaliser`, `measured_floors`). An op
reading heads (attention's scores and average) is bounded at worst by an input whose energy sits in one head, which
grows with the head count; a stated bound on every head's RMS to its slot's (`spread`; `measured_spreads` reads one
at a shape, it is not derived from the rules, and training can concentrate a head) replaces it.

A size factor is a `const` recording its monomial in the scaling axes (`extent`, `factor`), so the constants' growth
can be derived (`lipschitz_growth`). For growth along depth, `certify` also runs each stream's block once on a symbolic
input (a `Stack`) and composes the ops after it over symbols for the last layer (`Certificate.folded`), or says why it
cannot (`Certificate.unfolded`: a later op or loss reads inside the blocks).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Mapping

from .activations import ACTIVATIONS
from .assumptions import Stated
from .claims import LIPSCHITZ_COMPOSITION
from .errors import UnsupportedMeasurementError
from .norm_ball import applies_ball
from .exponents import Mono, Scale, is_mono
from .graph import DENSE
from .param_geometry import LOOKUP_ENCODINGS

if TYPE_CHECKING:
    import torch

NORMS = ("rms", "max", "l1", "keys_l1")
UNIT = Mono()


# ----- bounds: nonnegative expressions, monotone in their symbols -----------------------------------------------------

@dataclass(frozen=True, eq=False)
class Bound:
    """A node: "const" (``value``, growing like the monomial ``scale``; a str: why its growth is not derived), "symbol"
    (``name``), "sum" / "product" / "min" / "max" of ``args``, "exp" of its one arg, or "unbounded" (``reasons``). Build
    with `const`, `extent`, `factor`, `symbol`, `unbounded`, ``+``, ``*``, ``/``, ``**`` (of a constant), `exp`, `least`
    and `largest`; they simplify (constants of one scale fold), so a bound is either one unbounded node or has none
    inside."""
    kind: str
    value: float = 0.0
    name: str = ""
    args: tuple = ()
    reasons: frozenset = frozenset()
    scale: Scale | str = UNIT

    def __add__(self, other):
        return total(self, other)

    __radd__ = __add__

    def __mul__(self, other):
        return product(self, other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * _bound(other) ** -1

    def __rtruediv__(self, other):
        return _bound(other) * self ** -1

    def __pow__(self, k):
        """A power of an expression in constants (a size factor's square root): of a product factorwise, of a min or
        max argumentwise (a negative power swaps them)."""
        if self.kind == "const":
            return const(self.value ** k, self.scale if isinstance(self.scale, str) else self.scale * Fraction(k))
        if self.kind == "product":
            return product(*(a ** k for a in self.args))
        if self.kind in ("min", "max"):
            return (least if (self.kind == "min") == (k >= 0) else largest)(*(a ** k for a in self.args))
        raise ValueError(f"no power of a {self.kind} bound")

    def exp(self) -> Bound:
        """e^self, monotone like every node (an activation's bound on its input range, `Activation.on_range`)."""
        if not self.bounded:
            return self
        if self.kind == "const" and self.scale == UNIT:
            return const(_exp(self.value))
        return Bound("exp", args=(self,))

    @property
    def bounded(self) -> bool:
        return self.kind != "unbounded"

    def symbols(self) -> frozenset[str]:
        """The symbols below this node, memoised on each node (a bound is immutable)."""
        for node in postorder(self, expanded=lambda n: not n._memoised()):
            if not node._memoised():
                found = frozenset([node.name]) if node.kind == "symbol" else frozenset().union(
                    *(a._symbols for a in node.args))
                object.__setattr__(node, "_symbols", found)
        return self._symbols

    def _memoised(self) -> bool:
        return "_symbols" in self.__dict__

    def evaluate(self, values: Mapping[str, float]) -> float:
        """The bound at these symbol values (inf if unbounded)."""
        out: dict[int, float] = {}
        for node in postorder(self):
            args = [out[id(a)] for a in node.args]
            out[id(node)] = {"const": lambda: node.value, "symbol": lambda: float(values[node.name]),
                             "sum": lambda: math.fsum(args), "product": lambda: 0.0 if 0.0 in args else math.prod(args),
                             "min": lambda: min(args), "max": lambda: max(args), "exp": lambda: _exp(args[0]),
                             "unbounded": lambda: math.inf}[node.kind]()
        return out[id(self)]

    def __repr__(self) -> str:
        if self.kind == "const":
            return f"{self.value:g}" if self.scale == UNIT else f"{self.value:g}[{self.scale}]"
        if self.kind == "symbol":
            return self.name
        if self.kind == "unbounded":
            return f"unbounded({'; '.join(sorted(self.reasons))})"
        nodes = postorder(self)
        if len(nodes) < 40:
            return f"{self.kind}({', '.join(map(repr, self.args))})"
        return f"<{self.kind} bound in {sum(n.kind == 'symbol' for n in nodes)} symbols>"


def postorder(root: Bound, expanded=lambda node: True) -> list[Bound]:
    """The DAG's distinct nodes, children first (iterative: an unrolled network's bounds are deep); only the nodes for
    which ``expanded`` holds have their children visited."""
    seen, order, stack = set(), [], [(root, False)]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        if expanded(node):
            stack.extend((a, False) for a in node.args)
    return order


# where exp leaves the bounds' own float (Python's, float64) range: `Activation.overflow` at that dtype
_EXP_OVERFLOW = ACTIVATIONS["exp"].reaches(sys.float_info.max)


def _exp(x: float) -> float:
    return math.exp(x) if x < _EXP_OVERFLOW else math.inf


def _bound(x) -> Bound:
    return x if isinstance(x, Bound) else const(x)


def const(value: float, scale: Scale | str = UNIT) -> Bound:
    """A constant with growth ``scale`` (size-free by default, or a reason its growth is unresolved)."""
    if not value >= 0:
        raise ValueError(f"a bound is nonnegative, got {value}")
    return Bound("unbounded", reasons=frozenset({"infinite constant"})) if math.isinf(value) else \
        Bound("const", value=float(value), scale=scale)


def extent(ctx, dims) -> Bound:
    """The number of entries of ``dims`` at the context's shape, growing like their monomial."""
    from .graph import total_size
    dims = tuple(dims)
    return const(ctx.numel(dims), total_size(dims))


def factor(ctx, op) -> Bound:
    """|the op's fused multiplier| (`torch_model.GraphModel.factor`), growing like its fixed or derived exponent."""
    if ctx.factor_scale is None:
        raise ValueError(f"{op.output.name}: the context has no factor_scale (a `GraphModel`'s has)")
    return const(abs(ctx.factor(op)), ctx.factor_scale(op))


def key_count(op, ctx) -> Bound:
    """The key positions an attention op mixes over (`finite_keys`): fixed with the certificate's positions; a count
    read from a dim has no derived growth."""
    from .graph import Dim
    from .primitives.base import finite_keys

    def dims(expr):
        if isinstance(expr, Dim):
            return [expr]
        return [d for arg in expr[1:] for d in dims(arg)] if isinstance(expr, tuple) and expr[0] != "input" else []
    read = dims(op.attrs.get("position_count"))
    return const(finite_keys(op, ctx), f"{op.output.name}: a key count read from {', '.join(map(str, read))}"
                 if read else UNIT)


def symbol(name: str) -> Bound:
    return Bound("symbol", name=name)


def unbounded(reason: str) -> Bound:
    return Bound("unbounded", reasons=frozenset({reason}))


ZERO, UNIT_BOUND = const(0.0), const(1.0)


def _folded(consts: list[Bound], combine) -> list[Bound]:
    """Constants folded by ``combine`` within each scale (apart across scales, which growth reads)."""
    groups: dict = {}
    for c in consts:
        groups.setdefault(c.scale, []).append(c)
    return [const(combine([c.value for c in group]), scale) for scale, group in groups.items()]


def total(*xs) -> Bound:
    xs = [_bound(x) for x in xs]
    infinite = [x for x in xs if not x.bounded]
    if infinite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in infinite)))
    rest = [x for x in xs if x.kind != "const"] + [c for c in _folded([x for x in xs if x.kind == "const"], math.fsum)
                                                   if c.value]
    return ZERO if not rest else rest[0] if len(rest) == 1 else Bound("sum", args=tuple(rest))


def product(*xs) -> Bound:
    xs = [_bound(x) for x in xs]
    if any(x.kind == "const" and x.value == 0 for x in xs):
        return ZERO                               # the output does not depend on the factor that is unbounded
    infinite = [x for x in xs if not x.bounded]
    if infinite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in infinite)))
    consts = [x for x in xs if x.kind == "const"]
    rest = [x for x in xs if x.kind != "const"]
    if consts:
        open_ = sorted({c.scale for c in consts if isinstance(c.scale, str)})
        scale = "; ".join(open_) if open_ else sum((c.scale for c in consts), UNIT)
        c = const(math.prod(c.value for c in consts), scale)
        if c.value != 1 or c.scale != UNIT:
            rest.append(c)
    return UNIT_BOUND if not rest else rest[0] if len(rest) == 1 else Bound("product", args=tuple(rest))


def least(*xs) -> Bound:
    """The minimum of bounds that each hold: an unbounded one drops out."""
    xs = [_bound(x) for x in xs]
    finite = [x for x in xs if x.bounded]
    if not finite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in xs)))
    rest = [x for x in finite if x.kind != "const"] + _folded([x for x in finite if x.kind == "const"], min)
    return rest[0] if len(rest) == 1 else Bound("min", args=tuple(rest))


def largest(*xs) -> Bound:
    xs = [_bound(x) for x in xs]
    infinite = [x for x in xs if not x.bounded]
    if infinite:
        return Bound("unbounded", reasons=frozenset().union(*(x.reasons for x in infinite)))
    rest = [x for x in xs if x.kind != "const"] + _folded([x for x in xs if x.kind == "const"], max)
    return rest[0] if len(rest) == 1 else Bound("max", args=tuple(rest))


# ----- norms ------------------------------------------------------------------------------------------------------

# ||x||_target <= numel^p ||x||_source
_POWERS = {("rms", "max"): Fraction(1, 2), ("max", "rms"): 0, ("l1", "rms"): Fraction(-1, 2), ("rms", "l1"): 1,
           ("l1", "max"): 0, ("max", "l1"): 1, ("keys_l1", "max"): 0, ("keys_l1", "rms"): 0, ("keys_l1", "l1"): 1}


def convert(source: str, target: str, numel: Bound, keys: Bound | None = None) -> Bound:
    """c with ||x||_target <= c ||x||_source, for ``numel`` features per slot and ``keys`` key positions (`extent`s)."""
    if not isinstance(numel, Bound):
        raise TypeError("convert takes the feature count as a bound (`extent`)")
    if source == target:
        return UNIT_BOUND
    if (source, target) in _POWERS:
        return numel ** _POWERS[source, target]
    if target == "keys_l1":
        if keys is None:
            raise ValueError("converting to keys_l1 needs the key count")
        return convert(source, "max", numel) * keys
    raise ValueError(f"unknown norms {source!r} -> {target!r}")


def layout_of(tensor) -> tuple | None:
    """A tensor's physical layout: its own, or, for a producer recording none that handles layouts
    (`Primitive.lipschitz_layouts`) and keeps the number of feature dims, its first input's mapped through the
    producer's own rule (`Primitive.layout_map`); None for the default one (batch, positions, *features)."""
    from .primitives import of
    if (layout := tensor.physical_layout) is not None or tensor.producer is None or not tensor.producer.inputs:
        return layout
    op = tensor.producer
    if not of(op).lipschitz_layouts(op) or len(op.inputs[0].dims) != len(tensor.dims):
        return None
    inner = layout_of(op.inputs[0])
    return None if inner is None else of(op).layout_map(op, inner)


def feature_axes(tensor) -> tuple[int, ...]:
    """The executed axes of a tensor's features, counted from the end: where its layout (`layout_of`) places its
    dims, the trailing ones by default."""
    from .graph import Dim
    layout = layout_of(tensor)
    if layout is None:
        return trailing(tensor)
    axes = tuple(i - len(layout) for i, d in enumerate(layout) if isinstance(d, Dim))
    if len(axes) != len(tensor.dims):
        raise ValueError(f"{tensor.name}: layout {layout} does not place its {len(tensor.dims)} feature dims")
    return axes


def trailing(tensor) -> tuple[int, ...]:
    """The last len(dims) axes, counted from the end (where the executor's feature maps read features)."""
    return tuple(range(-len(tensor.dims), 0))


def features_last(x, tensor):
    """``x``, an executed ``tensor``, with its feature axes moved to the end (where `measure` reads them)."""
    axes = feature_axes(tensor)
    return x.movedim(tuple(x.dim() + a for a in axes), tuple(range(x.dim() - len(axes), x.dim())))


def measure(x, norm: str, n_features: int, key_axis: int | None = None) -> float:
    """``x`` (torch, (slots..., *features) with ``n_features`` trailing feature axes) in ``norm``; ``key_axis``: the
    key-position axis "keys_l1" sums over. A masked entry (-inf, `keymask`) is absent."""
    x = x.masked_fill(x.isneginf(), 0.0)
    flat = x.double().flatten(x.dim() - n_features) if n_features else x.double().unsqueeze(-1)
    if norm == "rms":
        return flat.pow(2).mean(-1).sqrt().max().item()
    if norm == "max":
        return flat.abs().max().item()
    if norm == "l1":
        return flat.abs().sum(-1).max().item()
    if norm == "keys_l1":
        return x.double().abs().sum(key_axis).max().item()
    raise ValueError(f"unknown norm {norm!r}")


# ----- per-op bounds and their composition -------------------------------------------------------------------------
@dataclass(frozen=True)
class Measured:
    """A tensor's state in the certificate: its ``norm``, magnitude bound ``size`` (and ``also``: bounds in other
    norms), features per slot ``numel`` and key count ``keys`` (pairwise tensors; both `extent`-like constants), and its
    Lipschitz constant in every perturbation source it depends on."""
    norm: str
    size: Bound
    numel: Bound
    keys: Bound | None = None
    sources: Mapping[str, Bound] = field(default_factory=dict)
    also: Mapping[str, Bound] = field(default_factory=dict)

    def size_in(self, norm: str) -> Bound:
        """The tightest magnitude bound in ``norm`` the tensor's bounds give."""
        return least(*(size * convert(own, norm, self.numel, self.keys)
                       for own, size in ((self.norm, self.size), *self.also.items())))

    def l2(self) -> Bound:
        """A bound on a slot's l2 norm: sqrt(numel) times its RMS, at most its l1 norm."""
        return least(self.numel ** 0.5 * self.size_in("rms"), self.size_in("l1"))


@dataclass(frozen=True)
class OpBound:
    """A rule's result: ``reads`` (the norm of each input its constants are in), ``inputs`` (L_i), ``weight`` (L_W, None
    without a parameter), ``norm`` / ``size`` (the output's norm and magnitude bound), ``also`` (magnitude bounds in
    other norms) and ``keys`` (a pairwise output's key count)."""
    reads: tuple[str, ...]
    inputs: tuple[Bound, ...]
    size: Bound
    norm: str = "rms"
    weight: Bound | None = None
    keys: Bound | None = None
    also: Mapping[str, Bound] = field(default_factory=dict)
    stated: tuple[Stated, ...] = ()


def scaled(x: Measured, k=1.0) -> OpBound:
    """The bound of a map scaling each entry of ``x`` by at most ``k`` (|f(x) - f(x')| <= k |x - x'| entrywise, f(0) =
    0): every norm, x's own included, scales by k."""
    return OpBound((x.norm,), (_bound(k),), k * x.size, x.norm, keys=x.keys,
                   also={n: k * b for n, b in x.also.items()})


def no_rule(op, reason: str) -> OpBound:
    """The bound of a variant without a finite rule: every constant unbounded, with the reason."""
    infinite = unbounded(f"{op.kind} {op.output.name}: {reason}")
    return OpBound(("rms",) * len(op.inputs), (infinite,) * len(op.inputs), infinite,
                   weight=None if op.param is None else infinite)


def op_bound(op, xs: list, weight, ctx) -> OpBound:
    """The op's rule (`Primitive.lipschitz`), or no bound where one of its tensors has its features off the trailing
    axes and the rule does not handle layouts (`Primitive.lipschitz_layouts`)."""
    from .primitives import of
    if of(op).lipschitz_layouts(op) or all(feature_axes(t) == trailing(t) for t in (*op.inputs, op.output)):
        return of(op).lipschitz(op, xs, weight, ctx)
    return no_rule(op, "no bound derived: its rule reads features on the trailing axes")


FLOOR = "1/rms|"     # a premise symbol's prefix: the reciprocal of a lower bound on a normaliser's input RMS
SPREAD = "spread|"   # a premise symbol's prefix: a bound on the ratio of a head's RMS to its slot's


def normaliser(op, eps: float, *, clamp: bool = False) -> Bound:
    """The RMS -> RMS Lipschitz constant of x -> x / sqrt(ms(x) + eps) over a normalised group: 1 / sqrt(eps), attained
    near 0, or r (1 + eps r^2) between inputs of RMS at least 1/r, with r the premise symbol ``1/rms|<op output>``.
    The premise: write f(x) = h(|x|) x / |x|, h(s) = s / sqrt(s^2 / n + eps); for |x| <= |y|, |f(x) - f(y)| <=
    h(|x|) |x/|x| - y/|y|| + |h(|y|) - h(|x|)| <= (h(|x|) / |x| + sup h') |x - y|, both terms at most the two factors
    of r (1 + eps r^2) (as l2 norms of the group, or with sum in place of mean). A clamp divides by max(||x||, eps):
    the global cap 1 / eps is the ball projection's Lipschitz constant after rescaling. For two exterior points,
    the angular distance identity bounds the ratio by the reciprocal of the smaller radius."""
    r = symbol(FLOOR + op.output.name)
    if clamp and eps > 0:
        return least(const(1 / eps), r)
    floor = r * (1 + eps * r * r) if eps > 0 else r
    return least(const(1 / math.sqrt(eps)) if eps > 0 else unbounded(f"{op.kind} {op.output.name}: eps = 0: x / |x| "
                                                                     "is not Lipschitz at 0"), floor)


def checked_norm_radius(op, x, wide, axes, eps, *, l2=False, clamp=False):
    """Measure a real group radius, refusing an observable rounding failure of the executed statistic."""
    import torch

    if clamp:
        measured = torch.linalg.vector_norm(x, dim=axes, keepdim=True).double()
        divisor_finite = measured.clamp_min(eps).isfinite()
    else:
        squares = x.pow(2)
        moment = (squares.sum if l2 else squares.mean)(axes, keepdim=True)
        measured = moment.double().sqrt()
        divisor_finite = (moment + eps).isfinite()
    peak = wide.abs().amax(axes, keepdim=True)
    unit = (wide / torch.where(peak == 0, 1, peak)).square()
    reference = peak * (unit.sum if l2 else unit.mean)(axes, keepdim=True).sqrt()
    # Allow rounding of the square, reduction and reference radius before treating the discrepancy as a failure.
    tol = 4 * torch.finfo(x.dtype).eps
    if not (divisor_finite & reference.isfinite() & torch.isclose(measured, reference, rtol=tol, atol=0)).all():
        raise UnsupportedMeasurementError(f"{op.kind} {op.output.name}: the normalising statistic in {x.dtype} "
                                          "differs from its real-valued reading beyond rounding")
    return reference


def spread(op) -> Bound:
    """The premise symbol ``spread|<op output>`` of an op reading its operands per head (`Primitive.spread_heads`): s
    with every head's RMS at most s times its slot's RMS, at both points compared and in their difference. s =
    sqrt(heads) always holds (one head holding the slot's energy), so the rules take the smaller."""
    from .primitives import of
    if not of(op).spread_heads(op):
        raise ValueError(f"{op.kind} {op.output.name} reads no heads (`Primitive.spread_heads`)")
    return symbol(SPREAD + op.output.name)


def spread_ratio(op, xs: list, ctx) -> float:
    """The smallest s the op's spread premise holds with at these executed input values (or changes): the largest ratio
    of a head's RMS to its slot's over its operands and slots (`Primitive.spread_heads`); 0 if every slot is 0."""
    from .graph import Dim
    from .primitives import of
    worst = 0.0
    for i, heads in of(op).spread_heads(op).items():
        t = op.inputs[i]
        x = features_last(xs[i], t).double().pow(2)
        layout = layout_of(t)
        dims = t.dims if layout is None else tuple(d for d in layout if isinstance(d, Dim))   # `feature_axes`' order
        if set(dims) != set(t.dims):
            raise ValueError(f"{t.name}: its layout {layout} does not name its dims, so its heads cannot be found")
        axes = tuple(range(x.dim() - len(dims), x.dim()))
        inner = tuple(a for a, d in zip(axes, dims) if d not in heads)
        slot, head = x.mean(axes), (x.mean(inner, keepdim=True) if inner else x).amax(axes)
        live = slot > 0
        if live.any():
            worst = max(worst, (head[live] / slot[live]).sqrt().max().item())
    return worst


def weight_symbol(key: str, op) -> str:
    """The symbol of a parameter as one op uses it (a tied parameter's uses may measure it in different norms)."""
    return f"{key}|{op.output.name}"


def _op_scale(model, op, layer: int) -> Bound:
    """Unit scaling's output scale of the op at a layer (`GraphModel.op_scale`): a theory constant whose growth is not
    derived here."""
    if (op, layer) not in model.op_scale:
        return UNIT_BOUND
    return const(model.op_scale[op, layer], f"{op.output.name}: unit scaling's op constant")


# ----- a stream's blocks as a recurrence (`lipschitz_growth`) ---------------------------------------------------------

STREAM, LAYER, _STACK = "S", "layer", "stack|"    # a block's symbolic stream input and the stacks' symbols' prefix


@dataclass(frozen=True)
class Stack:
    """A stream's ``blocks`` blocks (their count growing like ``depth``) as a recurrence: the stream's state before the
    first (``entry``) and one block's output (``exit``) on a symbolic input of magnitude ``STREAM`` carrying every
    source with constant ``LAYER``; ``own``: its block's parameters, a new source at every layer (layer
    0's symbols); ``symbols``: the symbols standing for the last layer's magnitude ("size") and constants (by
    source)."""
    name: str
    depth: Mono
    blocks: int
    entry: Measured
    exit: Measured
    own: frozenset
    symbols: Mapping[str, str]


def _collapse(model, run, states) -> tuple[dict[str, Stack], str]:
    """`GraphModel._walk` with each stream's block run once (as layer 0) on its symbolic input, and the ops after it
    reading its `Stack`'s symbols. Returns the stacks and why the outputs do not read only those ("" if they do): an
    op or a loss reads a tensor inside a stream's blocks, whose state here is its first layer's."""
    from .primitives import of
    stacks, done, inner = {}, set(), {}

    def refused(op) -> str:
        read = [t for t in op.inputs if t in inner]
        return f"{op.output.name} reads {read[0].name}, inside the blocks of stream {inner[read[0]]}" if read else ""

    for op in model.graph.ops:
        if op in done:
            continue
        if op not in model.in_block:
            if why := refused(op):
                return stacks, why
            run(op, 0)
            continue
        name = model.in_block[op]
        block, start = model.blocks[name], model.graph.tensors[name].producer
        entry = states[block.stream]
        states[block.stream] = Measured(entry.norm, symbol(STREAM), entry.numel, entry.keys, {LAYER: UNIT_BOUND})
        for block_op in block.ops:
            if why := refused(block_op):
                return stacks, why
            run(block_op, 0)
        exit = states[block.output]
        keys = sorted((set(entry.sources) | set(exit.sources)) - {LAYER})
        symbols = {"size": f"{_STACK}{name}|size", **{k: f"{_STACK}{name}|{k}" for k in keys}}
        own = frozenset(weight_symbol(model._key(o, 0), o) for o in block.ops
                        if o.param is not None and not o.param.depth_tied)
        stacks[name] = Stack(name, of(start).stream_depth(start), model.shape.blocks(model.graph, name), entry, exit,
                             own, symbols)
        states[block.stream] = states[block.output] = Measured(
            exit.norm, symbol(symbols["size"]), entry.numel, entry.keys, {k: symbol(symbols[k]) for k in keys})
        inner.update({o.output: name for o in block.ops if o.output is not block.output})
        done.update(block.ops)
    losses = [t for t in model.graph.loss_inputs if t in inner]
    return stacks, f"loss {losses[0].name} is inside the blocks of stream {inner[losses[0]]}" if losses else ""


# ----- the certificate ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Certificate:
    """``outputs``: each loss input (by tensor name) in "rms"; ``tensors``: every tensor's state (a block tensor's at
    the last layer); ``weights``: symbol -> (parameter key, op, layer) of every parameter use, for `weight_norms`;
    ``axes``: the graph's scaling axes, ``fixed`` those that grow the positions (which ``seq_len`` fixes here);
    ``stacks`` and ``folded``: each stream's `Stack` and the outputs over them, which
    growth along a depth axis reads, or ``unfolded``: why there are none. ``ranges``: each on-range activation's input
    range M (`Activation.on_range`; none on a nonpositive input, which reads no M), its input's max-norm bound: a
    constant where the graph caps it (1 after a tanh), else an expression in the weight and input symbols, finite only
    at measured ones and not uniform in size where the derivation reads the input sub-Gaussian
    (`assumptions.subgaussian_input`), which reads no M."""
    outputs: Mapping[str, Measured]
    tensors: Mapping[str, Measured]
    weights: Mapping[str, tuple]
    axes: tuple[str, ...] = ()
    fixed: frozenset = frozenset()
    stacks: Mapping[str, Stack] = field(default_factory=dict)
    folded: Mapping[str, Measured] = field(default_factory=dict)
    unfolded: str = ""
    ranges: Mapping[str, Bound] = field(default_factory=dict)
    dtype: torch.dtype = field(kw_only=True)
    stated: tuple[Stated, ...] = ()

    @property
    def premises(self) -> dict[str, str]:
        """Every premise symbol the outputs' bounds read (`normaliser`, `spread`), with what it states."""
        names = {s for m in self.outputs.values() for b in (m.size, *m.sources.values()) for s in b.symbols()
                 if s.startswith((FLOOR, SPREAD))}
        return {s: f"every group {s[len(FLOOR):]} normalises has RMS at least 1/{s} at both points compared"
                if s.startswith(FLOOR) else f"every head {s[len(SPREAD):]} reads has RMS at most {s} times its slot's, "
                                            "at both points compared and in their difference (a stated premise, "
                                            "measured at one shape by `measured_spreads`, not derived from the rules: "
                                            "training can concentrate a head)"
                for s in sorted(names)}

    def explain(self, bound: Bound, values: Mapping[str, float]) -> list[str]:
        """Why ``bound`` is infinite at ``values``: its reasons if it is unbounded, else the floors left at inf and the
        exps of a finite argument past float range."""
        if not bound.bounded:
            return sorted(bound.reasons)
        if bound.evaluate(values) < math.inf:
            return []
        overflows = [f"e^{x:.6g} overflows float range (an on-range activation's input bound)"
                     for node in postorder(bound) if node.kind == "exp"
                     if (x := node.args[0].evaluate(values)) < math.inf and _exp(x) == math.inf]
        return [f"premise {s} not stated: {self.premises[s]}" for s in sorted(bound.symbols())
                if s.startswith(FLOOR) and values[s] == math.inf] + overflows

    def input_lipschitz(self, output: str) -> dict[str, Bound]:
        return {k[len("input:"):]: v for k, v in self.outputs[output].sources.items() if k.startswith("input:")}

    def weight_lipschitz(self, output: str) -> dict[str, Bound]:
        return {k: v for k, v in self.outputs[output].sources.items() if not k.startswith("input:")}

    def label(self, source: str) -> str:
        """A source's name across layers: a weight use as ``<parameter>|<op output>``, an input as itself."""
        if source not in self.weights:
            return source
        _, op, _ = self.weights[source]
        return f"{op.param.name}|{op.output.name}"


def _losses(model, states) -> dict[str, Measured]:
    out = {}
    for t in model.graph.loss_inputs:
        s = states[t]
        c = convert(s.norm, "rms", s.numel, s.keys)
        out[t.name] = Measured("rms", s.size * c, s.numel, sources={k: v * c for k, v in s.sources.items()})
    return out


def _axes(graph) -> tuple[tuple[str, ...], frozenset]:
    """The graph's scaling axes, and those that grow its positions (key counts, traced extents)."""
    fixed = set(graph.seq.axes) | {a for _, scale in graph.position_extents.values() if scale is not None
                                   for a in scale.axes}
    fixed |= {a for op in graph.ops if is_mono(op.attrs.get("keys")) for a in op.attrs["keys"].axes}
    return tuple(sorted(graph.scaling_axes)), frozenset(fixed)


def certify(model, seq_len: int, inputs: Mapping[str, float] | None = None, dtype=None) -> Certificate:
    """The certificate of a `torch_model.GraphModel` at its shape, for ``seq_len`` positions. ``inputs``: magnitude
    bounds of dense graph inputs (in "rms"); a dense input not given is the symbol ``|name|``. One-hot and
    position-index inputs have l1 norm 1. ``dtype``: the execution dtype whose overflow an on-range activation's
    known range must stay below (default: the model's). Real normalisation bounds use that dtype's represented floor."""
    ctx = replace(model.ctx, seq_len=seq_len, **({} if dtype is None else {"dtype": dtype}))
    given = dict(inputs or {})
    weights = {}
    stated = {}

    def entry() -> dict:
        states = {}
        for t in model.graph.tensors.values():
            if t.producer is not None:
                continue
            if t.encoding == DENSE:
                norm, size = "rms", const(given[t.name]) if t.name in given else symbol(f"|{t.name}|")
            elif t.encoding in LOOKUP_ENCODINGS:
                norm, size = "l1", UNIT_BOUND
            else:
                raise ValueError(f"input {t.name}: no magnitude bound for encoding {t.encoding!r}")
            states[t] = Measured(norm, size, extent(ctx, t.dims), sources={f"input:{t.name}": UNIT_BOUND})
        return states

    def runner(states):
        def run(op, layer):
            operands = [states[t] for t in op.inputs]
            weight = None
            if op.param is not None:
                name = weight_symbol(model._key(op, layer), op)
                weights[name] = (model._key(op, layer), op, layer)
                weight = symbol(name)
            # fixed tables are per layer
            layer_ctx = replace(ctx, buffer=lambda name: model.fixed_buffer(name, layer))
            bound = op_bound(op, operands, weight, layer_ctx)
            stated.update(dict.fromkeys(bound.stated))
            scale = _op_scale(model, op, layer)
            terms = [(lip * convert(x.norm, read, x.numel, x.keys) * scale, x.sources)
                     for x, read, lip in zip(operands, bound.reads, bound.inputs)]
            if weight is not None:
                terms.append((bound.weight * scale, {weight.name: UNIT_BOUND}))
            also = {n: b * scale for n, b in bound.also.items()}
            states[op.output] = Measured(bound.norm, bound.size * scale, extent(ctx, op.output.dims), bound.keys,
                                         LIPSCHITZ_COMPOSITION.formula(terms), also)
        return run

    states = entry()
    model._walk(runner(states), states)
    collapsed = entry()
    stacks, unfolded = _collapse(model, runner(collapsed), collapsed)
    from .primitives.act import nonpositive_read
    ranges = {op.output.name: states[op.inputs[0]].size_in("max") for op in model.graph.ops
              if op.kind == "act" and ACTIVATIONS[op.attrs["fn"]].on_range is not None and not nonpositive_read(op)}
    return Certificate(_losses(model, states), {t.name: m for t, m in states.items()}, weights, *_axes(model.graph),
                       stacks, {} if unfolded else _losses(model, collapsed), unfolded, ranges, dtype=ctx.dtype,
                       stated=tuple(stated))


def certify_module(traced, model, scale: Mapping[str, float], seq_len: int,
                   inputs: Mapping[str, float] | None = None, dtype=None) -> tuple[Certificate, object]:
    """`certify` a traced torch module at ``scale`` and return its measurement model at the same dtype.
    The dtype defaults to the module's first floating parameter or buffer, then torch's default."""
    import torch

    from .frontend import _build_check_graph
    engine, _ = _build_check_graph(traced, model, traced.ratios(scale))
    if dtype is None:
        from itertools import chain
        state = chain(model.parameters(), model.buffers())
        dtype = next((t.dtype for t in state if t.is_floating_point()), torch.get_default_dtype())
    engine.to(dtype=dtype).train(model.training)
    engine.seq_len = seq_len
    return certify(engine, seq_len, inputs), engine


def weight_norms(certificate: Certificate, model) -> dict[str, float]:
    """Every weight symbol the outputs' bounds read, measured at the model's current parameters as the ops use them,
    and every premise symbol (`Certificate.premises`) at inf, i.e. none stated (`Certificate.explain` names the floors
    where a bound is then infinite): set ``1/rms|<op>`` to 1/rho to state that the op's normalised groups have RMS at
    least rho at both points compared, ``spread|<op>`` to s to state its heads' RMS ratio."""
    from .primitives import of
    ctx = model.ctx
    used = set().union(*(b.symbols() for m in certificate.outputs.values() for b in (m.size, *m.sources.values())))
    out = dict.fromkeys(certificate.premises, math.inf)
    for name, (key, op, layer) in certificate.weights.items():
        if name not in used:
            continue
        out[name] = of(op).weight_norm(op, model.used_parameter(op, layer).detach().double(), ctx)
    return out


def projected_norms(certificate: Certificate, model, optimizer) -> dict[str, float]:
    """`weight_norms` with every matrix an `torch_optim.EngineOptimizer` keeps on a sphere, Stiefel manifold or spectral
    ball bounded from its constraint's radius (`param_geometry.spectral_factor`) instead of measured: a bound that holds at
    every step of training (exact for a Stiefel matrix measured in RMS -> RMS, unless a score clip rescales it after
    the retraction). Parameters it has not stepped yet, frozen and mapped parameters stay measured, except for the
    ball below. A `certify_module` certificate's model holds copies of the module's parameters, so an optimizer of
    the module does not apply.

    A column lookup of a table with a `norm_ball.NormBall` (torch's ``max_norm``) is bounded, whatever the optimizer, by
    the column RMS the radius implies (`NormBall.column_rms`), also through a layout map. Only the columns a forward
    pass reads are bounded: the certificate holds for the table as the next forward renormalises it, not for the stored
    table after a step.
    The table's other uses stay measured."""
    from .param_geometry import block_shape, spectral_factor, use_norm
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    norms = weight_norms(certificate, model)
    for name in (n for n in norms if n in certificate.weights):
        key, op, _ = certificate.weights[name]
        p = model.params[key]
        group, state = groups.get(id(p)), optimizer.state.get(p)
        if applies_ball(op):
            norms[name] = op.param.ball.column_rms(model.ctx.numel(op.param.out_dims))
            continue
        if group is None and p.requires_grad:
            raise ValueError(f"parameter {key} is trained but not by this optimizer")
        if (group is None or not state or "parameter_map" in op.attrs or not op.param.is_matrix
                or not (group["sphere"] or group.get("constraint"))):
            continue
        norm, stack = use_norm(op), len(op.param.group_dims)
        blocks, block_rows, block_cols = block_shape(norm, stack, p.shape)
        members, rows = optimizer._members(group, p)
        cols = p.numel() // (members * rows)
        if (members, {rows, cols}) != (blocks, {block_rows, block_cols}):
            continue                # the constrained matrices are not the norm's blocks: stays measured
        factor = spectral_factor(norm, stack, p.shape)
        side = min(rows, cols)
        spectral = max(_spectral_radius(group, member, side) for member in state.get("members", [state]))
        norms[name] = factor * abs(model.use_multiplier(op)) * spectral
    return norms


def _spectral_radius(group, state, side: int) -> float:
    """An upper bound on the spectral norm a group's constraint keeps one member matrix (its smaller side ``side``)
    within."""
    radius = state["radius"]
    if group.get("constraint") == "spectral_ball":
        return float(radius)
    if group.get("constraint") == "stiefel":
        return float(radius) / math.sqrt(side)
    return float(radius.pow(2).sum().sqrt())      # the Frobenius norm (a row sphere: of its row radii)


def _operands(model, inputs: Mapping, names: set[str]) -> dict:
    """The executed inputs, per (op, layer), of every op whose output is named in ``names``, on ``inputs`` (as
    `GraphModel.forward` takes them) at the model's current parameters."""
    import torch
    values = {t: inputs[t.name] for t in model.graph.tensors.values() if t.producer is None}
    out = {}

    def run(op, layer):
        if op.output.name in names:
            out[op, layer] = [values[t].detach() for t in op.inputs]
        model._run(op, values, layer, None)

    with torch.no_grad():
        model(None, inputs=inputs)                     # sets the runtime extents `_run` reads
        model._walk(run, values)
    return out


def measured_floors(certificate: Certificate, model, inputs: Mapping) -> dict[str, float]:
    """The floor symbols from the smallest real group RMS on ``inputs`` at the certified execution dtype.
    Refuse a measured norm or normalized residual whose statistic disagrees beyond rounding."""
    from .primitives import of
    wanted = {s for s in certificate.premises if s.startswith(FLOOR)}
    if not wanted:
        return {}
    ctx = model.ctx
    if ctx.dtype != certificate.dtype:
        raise UnsupportedMeasurementError(f"floor measurements require the certified dtype {certificate.dtype}, "
                                          f"but the model executes in {ctx.dtype}")
    smallest = {}
    for (op, layer), xs in _operands(model, inputs, {s[len(FLOOR):] for s in wanted}).items():
        w = None if op.param is None else model.used_parameter(op, layer).detach()
        rms = of(op).normalised_rms(op, xs, w, ctx).min().item()
        key = FLOOR + op.output.name
        smallest[key] = min(smallest.get(key, math.inf), rms if math.isfinite(rms) else 0.0)
    return {name: 1 / smallest[name] if smallest.get(name, 0) > 0 else math.inf for name in wanted}


def spread_operands(certificate: Certificate, model, inputs: Mapping) -> dict:
    """The executed inputs of every op whose spread premise (`spread`) the outputs' bounds read, per (op, layer), on
    ``inputs`` at the model's current parameters, for `measured_spreads`."""
    operands = _operands(model, inputs, {s[len(SPREAD):] for s in certificate.premises if s.startswith(SPREAD)})
    return {key: [x.double() for x in xs] for key, xs in operands.items()}


def measured_spreads(certificate: Certificate, model, first: dict, second: dict) -> dict[str, float]:
    """The spread premises at the smallest ratio (`spread_ratio`) that holds at two points (their `spread_operands`)
    and in their difference: the premise then holds between these points, not beyond them."""
    change = {key: [a - b for a, b in zip(xs, second[key])] for key, xs in first.items()}
    out = dict.fromkeys((s for s in certificate.premises if s.startswith(SPREAD)), 0.0)
    for point in (first, second, change):
        for (op, _), xs in point.items():
            out[SPREAD + op.output.name] = max(out[SPREAD + op.output.name], spread_ratio(op, xs, model.ctx))
    return out
