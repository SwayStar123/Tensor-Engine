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
returns `unbounded(reason)`, which propagates with its reason. Bounds are for exact real arithmetic, not rounding, and
for the model's mode (in training, dropout's 1/(1 - p)). Premise symbols: a normalisation's global constant is
1/sqrt(eps), attained near a zero input; a floor on its input RMS (`normaliser`, `measured_floors`) replaces it. An op
reading heads (attention's scores and average) is bounded at worst by an input whose energy sits in one head, which
grows with the head count; a ratio bound on every head's RMS to its slot's (`spread`, `measured_spreads`) replaces it.

Growth (`Certificate.exponents`): a size factor is a `const` recording its monomial in the scaling axes (`extent`, and a
multiplier's derived exponent, `factor`), weight-norm symbols grow as `weight_scales` derives from the rules, premises
are Theta(1), and `growth` composes them by `claims.GROWTH_ALGEBRA` (products add exponents, sums and maxima take the
largest, minima the smallest). That needs an expression fixed along the axis; along an axis that changes a stream's
block count the certificate is a recurrence instead (`Stack`), whose product of the blocks' factors 1 + c is Theta(1) or
faster than every power by `claims.RESIDUAL_PRODUCT`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Mapping

from .claims import GROWTH_ALGEBRA, LIPSCHITZ_COMPOSITION, RESIDUAL_PRODUCT
from .exponents import Mono, Scale, mono_max

NORMS = ("rms", "max", "l1", "keys_l1")
UNIT = Mono()


# ----- bounds: nonnegative expressions, monotone in their symbols -----------------------------------------------------

@dataclass(frozen=True, eq=False)
class Bound:
    """A node: "const" (``value``, growing like the monomial ``scale``; a str: why its growth is not derived), "symbol"
    (``name``), "sum" / "product" / "min" / "max" of ``args``, or "unbounded" (``reasons``). Build with
    `const`, `extent`, `factor`, `symbol`, `unbounded`, ``+``, ``*``, ``/``, ``**`` (of a constant), `least` and
    `largest`; they simplify (constants of one scale fold), so a bound is either one unbounded node or has none inside."""
    kind: str
    value: float = 0.0
    name: str = ""
    args: tuple = ()
    reasons: frozenset = frozenset()
    scale: Mono | str = UNIT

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

    @property
    def bounded(self) -> bool:
        return self.kind != "unbounded"

    def symbols(self) -> set[str]:
        return {node.name for node in _postorder(self) if node.kind == "symbol"}

    def evaluate(self, values: Mapping[str, float]) -> float:
        """The bound at these symbol values (inf if unbounded)."""
        out: dict[int, float] = {}
        for node in _postorder(self):
            args = [out[id(a)] for a in node.args]
            out[id(node)] = {"const": lambda: node.value, "symbol": lambda: float(values[node.name]),
                             "sum": lambda: math.fsum(args), "product": lambda: 0.0 if 0.0 in args else math.prod(args),
                             "min": lambda: min(args), "max": lambda: max(args), "unbounded": lambda: math.inf}[node.kind]()
        return out[id(self)]

    def __repr__(self) -> str:
        if self.kind == "const":
            return f"{self.value:g}" if self.scale == UNIT else f"{self.value:g}[{self.scale}]"
        if self.kind == "symbol":
            return self.name
        if self.kind == "unbounded":
            return f"unbounded({'; '.join(sorted(self.reasons))})"
        nodes = _postorder(self)
        if len(nodes) < 40:
            return f"{self.kind}({', '.join(map(repr, self.args))})"
        return f"<{self.kind} bound in {sum(n.kind == 'symbol' for n in nodes)} symbols>"


def _postorder(root: Bound) -> list[Bound]:
    """The DAG's distinct nodes, children first (iterative: an unrolled network's bounds are deep)."""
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
        stack.extend((a, False) for a in node.args)
    return order


def _bound(x) -> Bound:
    return x if isinstance(x, Bound) else const(x)


def const(value: float, scale: Mono | str = UNIT) -> Bound:
    """A constant growing like ``scale`` (a size-free one by default; a str: why its growth is not derived)."""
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


ZERO, ONE = const(0.0), const(1.0)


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
        c = const(math.prod(c.value for c in consts), "; ".join(open_) if open_ else sum((c.scale for c in consts), UNIT))
        if c.value != 1 or c.scale != UNIT:
            rest.append(c)
    return ONE if not rest else rest[0] if len(rest) == 1 else Bound("product", args=tuple(rest))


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


# ----- growth: how a bound scales along one axis --------------------------------------------------------------------

@dataclass(frozen=True)
class Growth:
    """How a bound grows along one scaling axis n, the others at the certified shape: "power", the limit ``exponent``
    of log C / log n (log factors do not show); "faster" than every power; "open" (not derived); "infinite" (an
    unstated premise leaves it infinite at every shape), with ``why``; or "zero" at every shape."""
    kind: str
    exponent: Fraction = Fraction(0)
    why: str = ""

    def __str__(self) -> str:
        return f"n^{self.exponent}" if self.kind == "power" else f"{self.kind}: {self.why}"


def power(exponent) -> Growth:
    return Growth("power", Fraction(exponent))


# which non-power growth a combination takes first: a product with a not-derived factor is not derived (that factor
# may decay), a sum with a term faster than every power is too
_FIRST = {"product": ("infinite", "open", "faster"), "sum": ("infinite", "faster", "open"),
          "max": ("infinite", "faster", "open")}


def _combine(kind: str, gs: list[Growth]) -> Growth:
    """The growth of a sum / product / min / max of bounds with these growths (`claims.GROWTH_ALGEBRA` on powers)."""
    zero = [g for g in gs if g.kind == "zero"]
    if zero and (kind in ("product", "min") or len(zero) == len(gs)):
        return zero[0]
    gs = [g for g in gs if g.kind != "zero"]
    if kind == "min":
        held = [g for g in gs if g.kind != "infinite"]          # a bound that holds makes the min finite
        gs, order = (held, ("open",)) if held else (gs, ("infinite",))
    else:
        order = _FIRST[kind]
    for k in order:
        hit = sorted({g.why for g in gs if g.kind == k})
        if hit:
            return Growth(k, why="; ".join(hit))
    powers = [g.exponent for g in gs if g.kind == "power"]
    if powers:
        return power(GROWTH_ALGEBRA.formula(kind, powers))
    return Growth("faster", why="; ".join(sorted({g.why for g in gs})))


def _growths(bound: Bound, axis: str, leaf) -> dict[int, Growth]:
    """Every node's growth along ``axis``; ``leaf(name)``: a symbol's."""
    out: dict[int, Growth] = {}
    for node in _postorder(bound):
        if node.kind == "const":
            g = Growth("zero") if not node.value else Growth("open", why=node.scale) if isinstance(node.scale, str) \
                else power(node.scale.get(axis))
        elif node.kind == "symbol":
            g = leaf(node.name)
        elif node.kind == "unbounded":
            g = Growth("infinite", why="; ".join(sorted(node.reasons)))
        else:
            g = _combine(node.kind, [out[id(a)] for a in node.args])
        out[id(node)] = g
    return out


def growth(bound: Bound, axis: str, leaf) -> Growth:
    return _growths(bound, axis, leaf)[id(bound)]


# ----- norms ------------------------------------------------------------------------------------------------------

# ||x||_target <= numel^p ||x||_source
_POWERS = {("rms", "max"): Fraction(1, 2), ("max", "rms"): 0, ("l1", "rms"): Fraction(-1, 2), ("rms", "l1"): 1,
           ("l1", "max"): 0, ("max", "l1"): 1, ("keys_l1", "max"): 0, ("keys_l1", "rms"): 0, ("keys_l1", "l1"): 1}


def convert(source: str, target: str, numel: Bound, keys: Bound | None = None) -> Bound:
    """c with ||x||_target <= c ||x||_source, for ``numel`` features per slot and ``keys`` key positions (`extent`s)."""
    if not isinstance(numel, Bound):
        raise TypeError("convert takes the feature count as a bound (`extent`)")
    if source == target:
        return ONE
    if (source, target) in _POWERS:
        return numel ** _POWERS[source, target]
    if target == "keys_l1":
        if keys is None:
            raise ValueError("converting to keys_l1 needs the key count")
        return convert(source, "max", numel) * keys
    raise ValueError(f"unknown norms {source!r} -> {target!r}")


def layout_of(tensor) -> tuple | None:
    """A tensor's physical layout: its own, or, for a producer recording none that handles layouts
    (`Primitive.lipschitz_layouts`) and keeps the number of feature dims, its first input's; None for the default one
    (batch, positions, *features)."""
    from .primitives import of
    while ((layout := tensor.physical_layout) is None and tensor.producer is not None and tensor.producer.inputs
           and of(tensor.producer).lipschitz_layouts(tensor.producer)
           and len(tensor.producer.inputs[0].dims) == len(tensor.dims)):
        tensor = tensor.producer.inputs[0]
    return layout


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


def normaliser(op, eps: float) -> Bound:
    """The RMS -> RMS Lipschitz constant of x -> x / sqrt(ms(x) + eps) over a normalised group: 1 / sqrt(eps), attained
    near 0, or r (1 + eps r^2) between inputs of RMS at least 1/r, with r the premise symbol ``1/rms|<op output>``.
    The premise: write f(x) = h(|x|) x / |x|, h(s) = s / sqrt(s^2 / n + eps); for |x| <= |y|, |f(x) - f(y)| <=
    h(|x|) |x/|x| - y/|y|| + |h(|y|) - h(|x|)| <= (h(|x|) / |x| + sup h') |x - y|, both terms at most the two factors
    of r (1 + eps r^2) (as l2 norms of the group, or with sum in place of mean)."""
    r = symbol(FLOOR + op.output.name)
    floor = r * (1 + eps * r * r) if eps > 0 else r
    return least(const(1 / math.sqrt(eps)) if eps > 0 else unbounded(f"{op.kind} {op.output.name}: eps = 0: x / |x| "
                                                                     "is not Lipschitz at 0"), floor)


def spread(op) -> Bound:
    """The premise symbol ``spread|<op output>`` of an op reading its operands per head (`Primitive.spread_heads`): s
    with every head's RMS at most s times its slot's RMS, at both points compared and in their difference. s =
    sqrt(heads) always holds (one head holding the slot's energy), so the rules take the smaller."""
    return symbol(SPREAD + op.output.name)


def spread_ratio(op, xs: list, ctx) -> float:
    """The smallest s the op's spread premise holds with at these executed input values (or changes): the largest ratio
    of a head's RMS to its slot's over its operands and slots (`Primitive.spread_heads`); 0 if every slot is 0."""
    from .primitives import of
    worst = 0.0
    for i, heads in of(op).spread_heads(op).items():
        t = op.inputs[i]
        x = features_last(xs[i], t).double().pow(2)
        axes = tuple(range(x.dim() - len(t.dims), x.dim()))
        inner = tuple(a for a, d in zip(axes, t.dims) if d not in heads)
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
        return ONE
    return const(model.op_scale[op, layer], f"{op.output.name}: unit scaling's op constant")


# ----- the recurrence of a stream's blocks ----------------------------------------------------------------------------

STREAM, LAYER, STACK = "S", "layer", "stack|"     # a block's symbolic stream input and the stacks' symbols' prefix


@dataclass(frozen=True)
class Stack:
    """A stream's ``blocks`` blocks (their count growing like ``depth``) as a recurrence: the stream's state before the
    first (``entry``) and one block's output (``exit``) on a symbolic input of magnitude ``STREAM`` carrying every
    source with constant ``LAYER`` (`_collapse`); ``own``: its block's parameters, a new source at every layer (layer 0's
    symbols); ``symbols``: the symbols standing for the last layer's magnitude ("size") and constants (by source)."""
    name: str
    depth: Mono
    blocks: int
    entry: Measured
    exit: Measured
    own: frozenset
    symbols: Mapping[str, str]


def _collapse(model, run, states) -> tuple[dict[str, Stack], str]:
    """`GraphModel._walk` with each stream's block run once (as layer 0) on its symbolic input, and the ops after it
    reading its `Stack`'s symbols. Returns the stacks and why the outputs do not read only those ("" if they do)."""
    from .primitives import of
    stacks, done, inner = {}, set(), {}
    for op in model.graph.ops:
        if op in done:
            continue
        if op not in model.in_block:
            read = [t for t in op.inputs if t in inner]
            if read:
                return stacks, f"{op.output.name} reads {read[0].name}, inside the blocks of stream {inner[read[0]]}"
            run(op, 0)
            continue
        name = model.in_block[op]
        block, start = model.blocks[name], model.graph.tensors[name].producer
        entry = states[block.stream]
        states[block.stream] = Measured(entry.norm, symbol(STREAM), entry.numel, entry.keys, {LAYER: ONE})
        for block_op in block.ops:
            run(block_op, 0)
        exit = states[block.output]
        keys = sorted((set(entry.sources) | set(exit.sources)) - {LAYER})
        symbols = {"size": f"{STACK}{name}|size", **{k: f"{STACK}{name}|{k}" for k in keys}}
        own = frozenset(weight_symbol(model._key(o, 0), o) for o in block.ops
                        if o.param is not None and o.param.name not in model.graph.depth_tied)
        stacks[name] = Stack(name, of(start).stream_depth(start), model.shape.blocks(model.graph, name), entry, exit,
                             own, symbols)
        states[block.stream] = states[block.output] = Measured(
            exit.norm, symbol(symbols["size"]), entry.numel, entry.keys, {k: symbol(symbols[k]) for k in keys})
        inner.update({o.output: name for o in block.ops if o.output is not block.output})
        done.update(block.ops)
    return stacks, ""


class _NotDerived(Exception):
    """A stack whose blocks are not a recurrence of the form `_stack_growths` reads."""


def _is_zero(b: Bound) -> bool:
    return b.kind == "const" and b.value == 0


def _affine(bound: Bound) -> tuple[Bound, Bound]:
    """(a, b) with ``bound`` = a S + b in the symbolic stream input's magnitude S (``STREAM``)."""
    out: dict[int, tuple[Bound, Bound]] = {}
    for node in _postorder(bound):
        parts = [out[id(a)] for a in node.args]
        linear = [i for i, (a, _) in enumerate(parts) if not _is_zero(a)]
        if node.kind == "symbol" and node.name == STREAM:
            part = (ONE, ZERO)
        elif not linear:
            part = (ZERO, node)
        elif node.kind == "sum":
            part = (total(*(a for a, _ in parts)), total(*(b for _, b in parts)))
        elif node.kind == "product" and len(linear) == 1:
            (i,) = linear
            others = [b for j, (_, b) in enumerate(parts) if j != i]
            part = (product(parts[i][0], *others), product(parts[i][1], *others))
        else:
            raise _NotDerived(f"its bounds are not affine in its stream input's magnitude (it enters a {node.kind}"
                              f"{' twice' if node.kind == 'product' else ''})")
        out[id(node)] = part
    return out[id(bound)]


def _part(bound: Bound, axis: str, leaf) -> tuple[float | None, Growth | None]:
    """(c, R) with ``bound`` = c + R along ``axis``: c its exact part constant along the axis (None: a Theta(1) part of
    undetermined constant, as a weight norm), R's growth (None: no other part)."""
    gs = _growths(bound, axis, leaf)
    out: dict[int, tuple] = {}
    for node in _postorder(bound):
        parts, g = [out[id(a)] for a in node.args], gs[id(node)]
        cs, rests = [c for c, _ in parts], [r for _, r in parts]
        if node.kind == "const" and not isinstance(node.scale, str) and node.scale.get(axis) == 0:
            part = (node.value, None)
        elif node.kind == "sum":
            kept = [r for r in rests if r is not None]
            part = (None if None in cs else math.fsum(cs), _combine("sum", kept) if kept else None)
        elif node.kind == "product":
            whole = [gs[id(a)] for a in node.args]
            kept = [_combine("product", [r, *whole[:i], *whole[i + 1:]]) for i, r in enumerate(rests) if r is not None]
            part = (0.0 if 0.0 in cs else None if None in cs else math.prod(cs),
                    _combine("sum", kept) if kept else None)
        elif node.kind in ("min", "max") and all(r is None for r in rests):
            part = (None if None in cs else (min if node.kind == "min" else max)(cs), None)
        elif (g.kind == "power" and g.exponent == 0) or g.kind == "open":
            part = (None, None if g.kind == "power" else g)      # Theta(1), its constant undetermined
        else:
            part = (0.0, g)
        out[id(node)] = part
    return out[id(bound)]


def _blocks_product(factor: Bound, stack: Stack, axis: str, leaf) -> Growth:
    """The growth of the product of the blocks' factors (each ``factor``, one block's): fixed in number along an axis
    that does not grow the stack, else by `claims.RESIDUAL_PRODUCT` from factor = 1 + c."""
    d = stack.depth.get(axis)
    if not d:
        return _combine("product", [growth(factor, axis, leaf)] * stack.blocks)
    c, rest = _part(factor, axis, leaf)
    if c is None:
        return Growth("open", why=f"{stack.name}: a block multiplies by a factor of undetermined Theta(1) constant, "
                                  "whose product over the blocks is polynomial only if it is at most 1")
    if c > 1:
        return Growth("faster", why=f"{stack.name}: every block multiplies by more than {c:g}")
    if c < 1:
        return Growth("open", why=f"{stack.name}: the blocks contract (factor {c:g} < 1): their decay is not derived")
    if rest is None or rest.kind != "power":
        return rest or power(0)
    total_exponent = d + rest.exponent
    e = RESIDUAL_PRODUCT.formula(total_exponent)
    return power(e) if e is not None else Growth(
        "faster", why=f"{stack.name}: the blocks' factors 1 + c multiply to exp(Theta(sum c)), sum c ~ {axis}^"
                      f"{total_exponent}")


def _stack_growths(stack: Stack, axis: str, leaf) -> dict[str, Growth]:
    """Growth along ``axis`` of the symbols standing for the stack's last layer. With x_l the magnitude (or a source's
    constant), x_(l+1) = a x_l + b (a, b: one block's, free of x): x_L is a^L x_0 + sum_j a^j b, Theta of the product
    of the blocks' a's times (x_0 + L b) when a = 1 + c; a block parameter's constant is the largest layer's, b a^(L-1)."""
    try:
        if stack.entry.also or stack.exit.also or stack.entry.norm != stack.exit.norm:
            raise _NotDerived("its block's output is not in its stream input's norm and bounds")
        a, b = _affine(stack.exit.size)
        sources = dict(stack.exit.sources)
        lipschitz = sources.pop(LAYER, ZERO)
        for what, x in (("Lipschitz constant", lipschitz), *((f"constant in {k}", v) for k, v in sources.items())):
            if not _is_zero(_affine(x)[0]):
                raise _NotDerived(f"its {what} depends on its stream input's magnitude")
    except _NotDerived as e:
        return {s: Growth("open", why=f"{stack.name}: {e}") for s in stack.symbols.values()}
    d = stack.depth.get(axis)

    def g(x):
        return growth(x, axis, leaf)

    def through(factor, start, per_block):
        if _is_zero(factor):
            return g(per_block)                  # a block's output forgets its input
        if d:
            return _combine("product", [_blocks_product(factor, stack, axis, leaf),
                                        _combine("sum", [g(start), _combine("product", [power(d), g(per_block)])])])
        gf = g(factor)
        return _combine("sum", [_combine("product", [gf] * stack.blocks + [g(start)]),
                                *(_combine("product", [gf] * j + [g(per_block)]) for j in range(stack.blocks))])

    def last(per_block):         # a block parameter: its largest layer's, through the blocks after it
        if _is_zero(lipschitz):
            return g(per_block)
        if d:                        # the factors are at least 1: the first layer's
            return _combine("product", [_blocks_product(lipschitz, stack, axis, leaf), g(per_block)])
        gl = g(lipschitz)
        return _combine("max", [_combine("product", [gl] * j + [g(per_block)]) for j in range(stack.blocks)])

    out = {stack.symbols["size"]: through(a, stack.entry.size, b)}
    for k, s in stack.symbols.items():
        if k != "size":
            out[s] = last(sources[k]) if k in stack.own else \
                through(lipschitz, stack.entry.sources.get(k, ZERO), sources.get(k, ZERO))
    return out


# ----- the certificate ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Certificate:
    """``outputs``: each loss input (by tensor name) in "rms"; ``tensors``: every tensor's state (a block tensor's at
    the last layer); ``weights``: symbol -> (parameter key, op, layer) of every parameter use, for `weight_norms`;
    ``axes``: the graph's scaling axes, ``fixed`` those that grow the positions (which ``seq_len`` fixes here);
    ``stacks`` and ``folded``: each stream's `Stack` and the outputs over them (`_collapse`), which growth along a
    depth axis reads, or ``unfolded``: why there are none."""
    outputs: Mapping[str, Measured]
    tensors: Mapping[str, Measured]
    weights: Mapping[str, tuple]
    axes: tuple[str, ...] = ()
    fixed: frozenset = frozenset()
    stacks: Mapping[str, Stack] = field(default_factory=dict)
    folded: Mapping[str, Measured] = field(default_factory=dict)
    unfolded: str = ""

    @property
    def premises(self) -> dict[str, str]:
        """Every premise symbol the outputs' bounds read (`normaliser`, `spread`), with what it states."""
        names = {s for m in self.outputs.values() for b in (m.size, *m.sources.values()) for s in b.symbols()
                 if s.startswith((FLOOR, SPREAD))}
        return {s: f"every group {s[len(FLOOR):]} normalises has RMS at least 1/{s} at both points compared"
                if s.startswith(FLOOR) else f"every head {s[len(SPREAD):]} reads has RMS at most {s} times its slot's, "
                                            "at both points compared and in their difference"
                for s in sorted(names)}

    def explain(self, bound: Bound, values: Mapping[str, float]) -> list[str]:
        """Why ``bound`` is infinite at ``values``: its reasons if it is unbounded, else the floors left at inf."""
        if not bound.bounded:
            return sorted(bound.reasons)
        if bound.evaluate(values) < math.inf:
            return []
        return [f"premise {s} not stated: {self.premises[s]}" for s in sorted(bound.symbols())
                if s.startswith(FLOOR) and values[s] == math.inf]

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

    def exponents(self, scales: Mapping[str, Scale | str | None], typical: bool = False) -> dict[str, dict]:
        """Per loss input, {"size" or a source's `label`: {axis: `Growth`}}: how its magnitude and its constant in each
        source (a block parameter's: its largest layer's) grow along each scaling axis alone, the others at the
        certified shape. ``scales``: each weight symbol's growth (`weight_scales`; a str: why there is none; None: zero).
        Dense inputs' magnitudes and the normalisers' floors are stated Theta(1); so are the spread premises if
        ``typical``, else they are unstated (the worst case). Along a depth axis (one that grows a stream's block count)
        it reads the recurrence (`Stack`) instead of the unrolled outputs."""
        out: dict[str, dict] = {name: {} for name in self.outputs}
        for axis in self.axes:
            depth = any(s.depth.get(axis) for s in self.stacks.values())
            outputs = self.folded if depth and not self.unfolded else self.outputs
            for name, m in outputs.items():
                bounds = {"size": [m.size]}
                for k, b in m.sources.items():
                    bounds.setdefault(self.label(k), []).append(b)
                if axis in self.fixed or (depth and self.unfolded):
                    why = self.unfolded or "the positions are fixed by the certificate's seq_len"
                    grown = {label: Growth("open", why=why) for label in bounds}
                else:
                    gs = _growths(Bound("sum", args=tuple(b for bs in bounds.values() for b in bs)), axis,
                                  self._leaf(axis, scales, typical, depth))
                    grown = {label: _combine("max", [gs[id(b)] for b in bs]) for label, bs in bounds.items()}
                for label, g in grown.items():
                    out[name].setdefault(label, {})[axis] = g
        return out

    def _leaf(self, axis: str, scales, typical: bool, depth: bool):
        """A symbol's growth along ``axis``: weights by ``scales``, premises and inputs Theta(1) (spreads only if
        ``typical``), a stack's by its recurrence (`_stack_growths`, on a depth axis)."""
        known: dict[str, Growth] = {}

        def leaf(name: str) -> Growth:
            if name in known:
                return known[name]
            if name in self.weights:
                if name not in scales:
                    raise ValueError(f"no growth given for weight symbol {name}")
                spec = scales[name]
                return Growth("zero") if spec is None else Growth("open", why=spec) if isinstance(spec, str) else \
                    power(spec.get(axis))
            if name.startswith(SPREAD):
                return power(0) if typical else Growth("infinite", why=f"premise {name} not stated")
            if name.startswith((FLOOR, "|")):
                return power(0)
            raise ValueError(f"no growth for symbol {name}")
        if depth:
            for stack in self.stacks.values():
                known.update(_stack_growths(stack, axis, leaf))
        return leaf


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
    fixed |= {a for op in graph.ops if isinstance(op.attrs.get("keys"), Mono) for a in op.attrs["keys"].axes}
    return tuple(sorted(graph.scaling_axes)), frozenset(fixed)


def certify(model, seq_len: int, inputs: Mapping[str, float] | None = None) -> Certificate:
    """The certificate of a `torch_model.GraphModel` at its shape, for ``seq_len`` positions. ``inputs``: magnitude
    bounds of dense graph inputs (in "rms"); a dense input not given is the symbol ``|name|``. One-hot and
    position-index inputs have l1 norm 1."""
    ctx = replace(model.ctx, seq_len=seq_len)
    given = dict(inputs or {})
    weights = {}

    def entry() -> dict:
        states = {}
        for t in model.graph.tensors.values():
            if t.producer is not None:
                continue
            if t.encoding == "dense":
                norm, size = "rms", const(given[t.name]) if t.name in given else symbol(f"|{t.name}|")
            elif t.encoding in ("one_hot", "position_index"):
                norm, size = "l1", ONE
            else:
                raise ValueError(f"input {t.name}: no magnitude bound for encoding {t.encoding!r}")
            states[t] = Measured(norm, size, extent(ctx, t.dims), sources={f"input:{t.name}": ONE})
        return states

    def runner(states):
        def run(op, layer):
            operands = [states[t] for t in op.inputs]
            weight = None
            if op.param is not None:
                name = weight_symbol(model._key(op, layer), op)
                weights[name] = (model._key(op, layer), op, layer)
                weight = symbol(name)
            layer_ctx = replace(ctx, buffer=lambda name: model.fixed_buffer(name, layer))     # fixed tables are per layer
            bound = op_bound(op, operands, weight, layer_ctx)
            scale = _op_scale(model, op, layer)
            terms = [(lip * convert(x.norm, read, x.numel, x.keys) * scale, x.sources)
                     for x, read, lip in zip(operands, bound.reads, bound.inputs)]
            if weight is not None:
                terms.append((bound.weight * scale, {weight.name: ONE}))
            states[op.output] = Measured(bound.norm, bound.size * scale, extent(ctx, op.output.dims), bound.keys,
                                         LIPSCHITZ_COMPOSITION.formula(terms), {n: b * scale for n, b in bound.also.items()})
        return run

    states = entry()
    model._walk(runner(states), states)
    collapsed = entry()
    stacks, unfolded = _collapse(model, runner(collapsed), collapsed)
    return Certificate(_losses(model, states), {t.name: m for t, m in states.items()}, weights, *_axes(model.graph),
                       stacks, {} if unfolded else _losses(model, collapsed), unfolded)


def certify_module(traced, model, scale: Mapping[str, float], seq_len: int,
                   inputs: Mapping[str, float] | None = None) -> tuple[Certificate, object]:
    """`certify` for a traced torch module (`frontend.trace`) at ``scale``: on the graph model the trace's graph check
    builds from the module's current parameters (float64), which executes the module. Returns it with the certificate,
    for `weight_norms`; weight symbols are named by the module's parameter names."""
    from .frontend import _build_check_graph
    engine, _ = _build_check_graph(traced, model, traced.ratios(scale))
    return certify(engine, seq_len, inputs), engine


def weight_scales(certificate: Certificate, derivation, init: bool = True, steps: bool = True
                  ) -> dict[str, Scale | str | None]:
    """How every weight symbol grows under the derived rules (a `solve.Derivation`), or why that is not derived (a str);
    None: zero. Its use's norm (`param_geometry.use_norm`) of a parameter with effective init entries of scale sigma and
    steps of entry scale mu (`solve.ParamResult`): the larger of the ``init`` part, sigma times a random block's gain
    (spectral: sqrt(fan_in / fan_out) (sqrt(fan_in) + sqrt(fan_out)); rows: fan_in; columns and entries: 1), and the
    ``steps`` part, mu times a step's (spectral and rows: at most fan_in, attained by an aligned rank-one step; else 1).
    Stated: i.i.d. centred (sub-)Gaussian init entries (a block's operator norm Theta(sqrt(rows) + sqrt(cols)) with
    high probability; a column's RMS and the largest entry Theta(sigma) up to log factors, which exponents do not see);
    a fixed number of steps with entries O(mu); no cancellation between the init and the trained part."""
    from .param_geometry import use_norm

    def scale(op):
        result = derivation.params.get(op.param.name)
        if result is None:
            return f"{op.param.name}: no derived rule"
        if "parameter_map" in op.attrs:
            return f"{op.param.name}: used through a parameter map, whose norm's growth is not derived"
        norm = use_norm(op)
        if norm.kind is None:
            return f"{op.param.name}: {norm.reason}"
        fan_in, fan_out = norm.fan_in, norm.fan_out
        random = {"spectral": (fan_in - fan_out / 2).max(fan_in / 2), "rows": fan_in}.get(norm.kind, UNIT)
        step = fan_in if norm.kind in ("spectral", "rows") else UNIT
        parts = [s + gain for s, gain in ((result.sigma if init else None, random), (result.mu if steps else None, step))
                 if s is not None]
        return mono_max(parts) if parts else None
    return {name: scale(op) for name, (_, op, _) in certificate.weights.items()}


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
    the retraction). Parameters it has not stepped yet, frozen and mapped parameters stay measured. A `certify_module`
    certificate's model holds copies of the module's parameters, so an optimizer of the module does not apply."""
    from .param_geometry import block_shape, spectral_factor, use_norm
    groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
    norms = weight_norms(certificate, model)
    for name in (n for n in norms if n in certificate.weights):
        key, op, _ = certificate.weights[name]
        p = model.params[key]
        group, state = groups.get(id(p)), optimizer.state.get(p)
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


def measured_floors(certificate: Certificate, model, inputs: Mapping) -> dict[str, float]:
    """The premise symbols (`normaliser`) at the smallest normalised-group RMS each op meets on ``inputs`` (as
    `GraphModel.forward` takes them), over its layers: the premise then holds between these inputs, not beyond them."""
    import torch

    from .primitives import of
    wanted = {s for s in certificate.premises if s.startswith(FLOOR)}
    smallest = dict.fromkeys(wanted, math.inf)
    values = {t: inputs[t.name] for t in model.graph.tensors.values() if t.producer is None}

    def run(op, layer):
        name = FLOOR + op.output.name
        if name in wanted:
            w = None if op.param is None else model.used_parameter(op, layer)
            rms = of(op).normalised_rms(op, [values[t] for t in op.inputs], w, model.ctx)
            smallest[name] = min(smallest[name], rms.min().item())
        model._run(op, values, layer, None)

    with torch.no_grad():
        model(None, inputs=inputs)                     # sets the runtime extents `_run` reads
        model._walk(run, values)
    return {name: 1 / rms if rms > 0 else math.inf for name, rms in smallest.items()}


def spread_operands(certificate: Certificate, model, inputs: Mapping) -> dict:
    """The executed inputs of every op whose spread premise (`spread`) the outputs' bounds read, per (op, layer), on
    ``inputs`` (as `GraphModel.forward` takes them) at the model's current parameters, for `measured_spreads`."""
    import torch
    wanted = {s[len(SPREAD):] for s in certificate.premises if s.startswith(SPREAD)}
    values = {t: inputs[t.name] for t in model.graph.tensors.values() if t.producer is None}
    out = {}

    def run(op, layer):
        if op.output.name in wanted:
            out[op, layer] = [values[t].detach().double() for t in op.inputs]
        model._run(op, values, layer, None)

    with torch.no_grad():
        model(None, inputs=inputs)                     # sets the runtime extents `_run` reads
        model._walk(run, values)
    return out


def measured_spreads(certificate: Certificate, model, *operands: dict) -> dict[str, float]:
    """The spread premises at the smallest ratio (`spread_ratio`) that holds at every point (`spread_operands`) and
    in the change between the first two: the premise then holds between these points, not beyond them."""
    changes = [] if len(operands) < 2 else [{key: [a - b for a, b in zip(xs, operands[1][key])]
                                              for key, xs in operands[0].items()}]
    out = dict.fromkeys((s for s in certificate.premises if s.startswith(SPREAD)), 0.0)
    for point in (*operands, *changes):
        for (op, _), xs in point.items():
            out[SPREAD + op.output.name] = max(out[SPREAD + op.output.name], spread_ratio(op, xs, model.ctx))
    return out
