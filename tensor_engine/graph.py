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
import itertools
import math
import weakref
from collections import Counter
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from collections.abc import Callable
from typing import Any, Union

from .attributes import Editable
from .assumptions import Stated
from .errors import DerivationError
from .exponents import ONE, RESERVED_AXIS_PREFIXES, Mono, Number, is_mono
from .norm_ball import NormBall, is_column_lookup
from .objectives import Objective


@dataclass(frozen=True)
class Dim:
    name: str
    size: Mono  # how the dimension grows, e.g. Mono.of(width=1)
    base_size: int | None = None  # exact size at the reference point (frontend traces record this)
    built_gcd: int | None = field(default=None, repr=False, compare=False)    # a growing dim's extents' gcd over builds

    @property
    def extent(self) -> int | None:
        """The exact extent at every shape: a fixed dimension's base size."""
        return None if self.size.powers else self.base_size

    def __str__(self) -> str:
        return self.name

    def validate_extent(self, value: int) -> None:
        if self.extent is not None and value != self.extent:
            raise ValueError(
                f"dimension {self.name!r} has exact extent {self.extent}, not base size {value}"
            )


COUNT = "#"                         # a count's dim name starts with it (`Primitive.count_dims`); no feature dim's does
AVERAGED = COUNT + "averaged"       # the count an op averages over (`Dependence.averaged`)
SUMMED = COUNT + "summed"           # a count an op sums over, one of its summed coordinates


def total_size(dims: tuple[Dim, ...]) -> Mono:
    result = ONE
    for d in dims:
        result = result + d.size
    return result


# an exact count at a shape (`torch_ops.Context.position_count`): None (the sequence length), an int, "batch", or a
# tuple expression over graph-input axes ("input", name, axis) and feature `Dim`s (`count_value`)
CountExpr = Union[None, int, str, tuple, Dim]


class ExtentTuple(tuple):
    """Immutable count terms can be shared by attribute owners. Cache the tuple hash per node."""

    def __new__(cls, parts):
        node = super().__new__(cls, parts)
        node._hash = tuple.__hash__(node)
        return node

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        seen, pending = set(), [(self, other)]
        while pending:
            x, y = pending.pop()
            if x is y:
                continue
            if isinstance(x, tuple) and isinstance(y, tuple):
                pair = id(x), id(y)
                if pair in seen:
                    continue
                if len(x) != len(y):
                    return False
                seen.add(pair)
                pending.extend(zip(x, y))
            elif not x == y:
                return False
        return True

    def __ne__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return not self == other

    def __repr__(self):
        # Even diagnostics must not print a shared expression once per path.
        ids, nodes, pending = {}, [], [(self, False)]
        while pending:
            x, done = pending.pop()
            if id(x) in ids:
                continue
            if not done:
                pending.append((x, True))
                pending.extend((a, False) for a in x if isinstance(a, ExtentTuple))
                continue
            ids[id(x)] = len(nodes)
            nodes.append(tuple(f"@{ids[id(a)]}" if isinstance(a, ExtentTuple) else a for a in x))
        return f"CountDAG({nodes!r})"

    def __deepcopy__(self, memo):
        pending = [(self, False)]
        while pending:
            node, done = pending.pop()
            if id(node) in memo:
                continue
            if not done:
                pending.append((node, True))
                pending.extend((a, False) for a in node if isinstance(a, ExtentTuple))
                continue
            memo[id(node)] = type(node)(copy.deepcopy(x, memo) for x in node)
        return memo[id(self)]

    def __reduce__(self):
        return type(self), (tuple(self),)


class _CountTuple(ExtentTuple):
    def __new__(cls, parts):
        node = super().__new__(cls, parts)
        # Reuse children's fixed-size evidence. A dynamic child is not an omitted slice argument.
        if any(isinstance(x, cls) and x.fixed is None for x in node[1:]):
            node.fixed = None
        else:
            node.fixed = exact_count(tuple(x.fixed if isinstance(x, cls) else x for x in node))
        return node


class CountDAG:
    """Intern finite counts by constructor and child addresses, never by hashing a nested expression."""

    def __init__(self):
        self._sources = {}
        self._ids = {}
        self._expressions = {}
        self._multiples = {}

    def join(self, parts):
        """One step per join: retain shared subexpressions, folding repeated copies by multiplicity."""
        key = ("add", parts)
        if key in self._ids:
            return self._ids[key]
        node = self._ids[key] = len(self._ids)
        terms = []
        for child, copies in Counter(parts).items():
            factor, base = self._multiples.get(child, (1, self._expressions[child]))
            factor *= copies
            terms.append(base if factor == 1 else _CountTuple(("mul", factor, base)))
            if len(parts) == copies:
                self._multiples[node] = factor, base
        # A unary sum is explicit: a bare None would mean an omitted bound inside a slice.
        self._expressions[node] = (terms[0] if len(terms) == 1 and len(parts) > 1
                                   else _CountTuple(("add", *terms)))
        return node

    def read(self, expr):
        pending = [(expr, False)]
        while pending:
            x, done = pending.pop()
            if id(x) in self._sources:
                continue
            if isinstance(x, tuple):
                op, *args = x
                if not done:
                    pending.append((x, True))
                    pending.extend((a, False) for a in args)
                    continue
                parts = tuple(self._sources[id(a)][1] for a in args)
                if op == "add":
                    node = self.join(parts)
                else:
                    key = (op, parts)
                    node = self._ids.setdefault(key, len(self._ids))
                    if node not in self._expressions:
                        self._expressions[node] = _CountTuple((op, *(self._expressions[a] for a in parts)))
            else:
                node = self._ids.setdefault((None, type(x), x), len(self._ids))
                self._expressions[node] = x
            self._sources[id(x)] = x, node
        return self._sources[id(expr)][1]

    def emit(self, root):
        expr = self._expressions[root]
        self._sources[id(expr)] = expr, root
        return expr


def count_tree(expr):
    """The tree-only size wires must not unroll a shared count. Evaluation itself stays exact."""
    from .counts import MAX_COUNT_TERMS
    seen, pending = set(), [expr]
    while pending:
        node = pending.pop()
        if len(seen) >= MAX_COUNT_TERMS:
            return False
        if not isinstance(node, tuple) or not node or node[0] == "input":
            continue
        if id(node) in seen:
            return False
        seen.add(id(node))
        pending.extend(node[1:])
    return True


_COUNT_TERMS = weakref.WeakKeyDictionary()


def physical_count(graph, expr):
    """Keep immutable prefixes shared across distinct consumers in the same graph."""
    if not isinstance(expr, tuple) or isinstance(expr, _CountTuple):
        return expr
    lengths = _COUNT_TERMS.setdefault(graph, CountDAG())
    return lengths.emit(lengths.read(expr))


def conv_extent(source, kernel: int, stride: int, padding: int, dilation: int) -> tuple:
    """A convolution's output extent over ``source`` positions, as an add / floordiv expression."""
    return ("add", ("floordiv", ("add", source, 2 * padding - dilation * (kernel - 1) - 1), stride), 1)


_MAX_COUNT_BITS = 4096  # decline before a shared product creates an exponentially large integer


def count_value(expr: CountExpr, leaf, *, _memo=None, _special=None, _fixed=False) -> int:
    """The value of a count or traced extent expression; ``leaf`` gives that of a graph input's axis
    ``("input", name, axis)``, of a `Dim` (its size), of None (the sequence length) and of "batch"."""
    if isinstance(expr, int):
        return expr
    if not isinstance(expr, tuple) or expr[0] == "input":
        return leaf(expr)
    # Index maps share subexpressions. Hashing a nested tuple would itself expand every shared path.
    memo = {} if _memo is None else _memo

    stack = [(expr, False)]
    while stack:
        node, done = stack.pop()
        if id(node) in memo:
            continue
        if isinstance(node, int):
            value = node
        elif not isinstance(node, tuple) or node[0] == "input":
            value = leaf(node)
        else:
            kind, *args = node
            # Rounding and resize take a literal ratio, not another count.
            children = args[:1] if kind in ("round", "resize") else args
            if not done:
                stack.append((node, True))
                stack.extend((children[i], False) for i in reversed(range(len(children)))
                             if not (kind == "slice" and i and children[i] is None))
                continue
            values = [None if kind == "slice" and i and a is None else memo[id(a)][1]
                      for i, a in enumerate(children)]
            oversized = kind == "mul" and sum(abs(int(x)).bit_length() for x in values) > _MAX_COUNT_BITS
            if oversized and _fixed:
                return None
            value = NotImplemented if oversized else _count_step(node, values, _special)
            if value is NotImplemented:
                raise ValueError(f"unsupported or oversized count operation {kind!r}")
        memo[id(node)] = node, value
    return memo[id(expr)][1]


def _count_step(expr, values, special):
    kind = expr[0]
    if kind == "slice":
        return len(range(values[0])[slice(*values[1:])])
    if kind == "resize":
        return math.floor(values[0] * expr[2])
    if special is not None and kind in ("broadcast", "round"):
        return special(expr, values)
    if kind == "add":
        return sum(values)
    if kind == "mul":
        return math.prod(values)
    if kind == "floordiv":
        return values[0] // values[1]
    if kind == "mod":
        return values[0] % values[1]
    if kind == "conv":
        return count_value(conv_extent(*values), None)  # fixed expansion on already evaluated integers
    if kind == "pool":
        source, kernel, stride, padding, dilation, ceil_mode = values
        output = (source + 2 * padding - dilation * (kernel - 1) - 1 + (stride - 1 if ceil_mode else 0)) // stride + 1
        return output - 1 if ceil_mode and (output - 1) * stride >= source + padding else output
    return NotImplemented


class _Unfixed(Exception):
    """A count expression's leaf with no value at every shape."""


def exact_count(expr: CountExpr, *, positions=None, undeclared=None) -> int | None:
    """The count at every shape. Optional fixed position bindings and a trial extent for
    fixed dimensions lacking a declared size let a statistic distinguish those unknowns."""
    if isinstance(expr, _CountTuple) and positions is None and undeclared is None:
        return expr.fixed

    def leaf(value):
        if isinstance(value, Dim) and not value.size.powers:
            if value.extent is not None:
                return value.extent
            if undeclared is not None:
                return undeclared
        if isinstance(value, tuple) and positions is not None:
            base, scale = positions.get(value[1:], (None, None))
            if base is not None and scale == ONE:
                return base
        raise _Unfixed
    try:
        return count_value(expr, leaf, _fixed=True)
    except _Unfixed:
        return None


@dataclass(frozen=True)
class Count:
    """A reduced batch or position axis: how its count scales and its exact count ``expr`` at a shape."""
    scale: Mono
    expr: CountExpr = None

    def __post_init__(self):
        if "batch" in self.scale.axes and self.expr != "batch":
            raise ValueError(f"a count scaling as {self.scale} with expression {self.expr!r}: the batch's count is the "
                             "expression 'batch'")


@dataclass(frozen=True)
class Reduction:
    """The entries a norm's statistic sums over: one extent per reduced axis (a feature `Dim` or a `Count`) and the
    executed tensor's axes holding them (None: the trailing feature dims, the extents). ``groups``: the entries of the
    one feature dim fall in that many contiguous groups, one statistic each (GroupNorm); a fixed count, so the
    statistic's size scales as the whole reduction's."""
    extents: tuple[Dim | Count, ...]
    axes: tuple[int, ...] | None = None
    groups: int = 1
    rank: int | None = None         # the executed tensor's rank (required where ``axes`` name its axes)

    def __post_init__(self):
        if self.axes is None:
            if self.rank is not None and self.rank < len(self.extents):
                raise ValueError(f"a trailing reduction over {len(self.extents)} dims in a tensor of rank {self.rank}")
            return
        if self.rank is None:
            raise ValueError(f"reduction axes {self.axes} name the axes of a tensor of no recorded rank")
        if (len(self.axes) != len(self.extents) or len(set(self.axes)) != len(self.axes)
                or any(not 0 <= a < self.rank for a in self.axes)):
            raise ValueError(f"reduction axes {self.axes} of rank {self.rank} do not match the {len(self.extents)} "
                             "reduced axes")

    @staticmethod
    def of(graph: "Graph", extents: tuple[Dim | Count, ...], name: str,
           executed: tuple[tuple[int, ...], int] | None = None, groups: int = 1, rank: int | None = None) -> "Reduction":
        """A checked reduction: every count evaluable from ``graph``'s recorded input extents; ``executed``: the
        (axes, rank) of the executed tensor holding the extents, one distinct axis per extent (None: the extents are
        the trailing feature dims of a tensor of ``rank`` axes, where known)."""
        if any(not isinstance(extent, (Dim, Count)) for extent in extents):
            raise ValueError(f"{name}: reduction extents {extents} are neither feature dims nor counts")
        if type(groups) is not int or groups < 1:
            raise ValueError(f"{name}: a group count is a positive int, not {groups!r}")
        if groups != 1 and sum(isinstance(extent, Dim) for extent in extents) != 1:
            raise ValueError(f"{name}: {groups} groups split one reduced feature dim, not those of {extents}")

        def base(expr):
            if isinstance(expr, tuple) and expr[1:] not in graph.counts.position_extents:
                raise ValueError(f"{name}: position count requires concrete extent for input {expr[1]!r} axis "
                                 f"{expr[2]}")
            return graph.counts.position_extents[expr[1:]][0] if isinstance(expr, tuple) else 1     # evaluability only
        for extent in extents:
            if isinstance(extent, Count):
                count_value(extent.expr, base)
        if executed is None:
            if any(not isinstance(extent, Dim) for extent in extents):
                raise ValueError(f"{name}: a reduction over the trailing dims reduces feature dims only")
            return Reduction(tuple(extents), groups=groups, rank=rank)
        return Reduction(tuple(extents), tuple(executed[0]), groups, executed[1])

    def executed(self, rank: int) -> tuple[int, ...]:
        """The executed axes of a rank-``rank`` tensor that hold the extents."""
        return tuple(range(rank - len(self.extents), rank)) if self.axes is None else self.axes

    def split(self, rank: int) -> tuple[int, int] | None:
        """(the executed axis of the grouped feature dim, the group count), None without groups."""
        if self.groups == 1:
            return None
        return self.executed(rank)[next(k for k, e in enumerate(self.extents) if isinstance(e, Dim))], self.groups

    @property
    def size(self) -> Mono:
        result = ONE
        for extent in self.extents:
            result = result + (extent.size if isinstance(extent, Dim) else extent.scale)
        return result

    @property
    def couples_examples(self) -> bool:
        """Whether a statistic sums over the batch (`sde.B`), so each example's output reads the others."""
        return any(isinstance(extent, Count) and "batch" in extent.scale.axes for extent in self.extents)

    def mapped(self, scale) -> "Reduction":
        return replace(self, extents=tuple(replace(e, scale=scale(e.scale)) if isinstance(e, Count) else e
                                           for e in self.extents))

    def __str__(self) -> str:
        names = ",".join(e.name if isinstance(e, Dim) else f"{e.expr}~{e.scale}" for e in self.extents)
        return (f"({names})" + ("" if self.axes is None else "@" + ",".join(map(str, self.axes)))
                + ("" if self.groups == 1 else f"/{self.groups}"))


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
class Param(Editable):
    name: str
    out_dims: tuple[Dim, ...]
    in_dims: tuple[Dim, ...] = ()   # empty for vector parameters (bias, gain)
    zero_init: bool = False         # initialised at zero: the weight is built only from its updates
    trainable: bool = True          # False: frozen, never updated (e.g. a LoRA base weight); `Graph.freeze`
    pretrained: object = None       # frozen after training (`Graph.freeze`): True, or the optimizer it was trained with
    # a stack of independent matrices (`Graph.grouped`): each member of the group is its own (out x in) matrix, so the
    # fans (and every per-matrix rule: init, update geometry, Muon's orthogonalisation, a sphere) are a member's
    group_dims: tuple[Dim, ...] = ()
    ball: NormBall | None = None    # the columns' norm ball (`Graph.limit_columns`)
    # a traced module's base init ("const", "normal" or "rescaled": `init_law.base_law`); None: its primitive's `init`
    init_law: str | None = None
    init_constant: float | None = None      # its entries' value under a traced "const" init (`Primitive.init`)
    tied: bool = False              # read by more than one op, or depth-tied
    depth_tied: bool = False        # shared by every layer of its stream's block (`Graph.tie_depth`)
    # the use its entries are drawn at (`base_std`): its first as built, kept through a reorder, a pruning (`reaching`,
    # possibly then an op outside the graph) and a rebuild; read without the graph (`Linear.base_value`)
    init_use: "Op | None" = field(default=None, compare=False, repr=False)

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


@dataclass(frozen=True, eq=False)
class IdMap:
    """Computed ids of a lookup input (`frontend._Builder.reach_rows`): a parameter-free map of each position's token
    id, the tokens below the rows of ``domain`` (the dim of a table reading them directly). ``count``: how the rows it
    reaches grow (``offset``: a fixed term), exact at the traced builds, ``rows`` at the base build; ``positions``,
    ``time_first`` and ``dtype``: a traced example's (batch, positions) token ids' length, axis order and dtype;
    ``traced``: each traced build's (domain, table) rows; ``maps``: the replayable map per traced build, or one map
    (key None) where its constants are the same in every build."""
    domain: Dim
    count: Mono
    offset: int
    rows: int
    positions: int
    time_first: bool
    dtype: Any
    traced: tuple[tuple[int, int], ...]
    maps: tuple[tuple[tuple[int, int] | None, Callable], ...]

    def at(self, domain: int, table: int) -> Callable:
        """The map of a build with ``domain`` token ids and ``table`` rows."""
        found = [m for key, m in self.maps if key in (None, (domain, table))]
        if not found:
            raise ValueError(f"computed ids at {domain} token ids and {table} rows: their map's constants follow the "
                             f"traced builds {[key for key, _ in self.maps]} only")
        return found[0]


@dataclass(eq=False)
class Tensor(Editable):
    name: str
    dims: tuple[Dim, ...]
    producer: "Op | None" = None
    encoding: str | None = None     # a graph input's data encoding (`Graph.input`); None for computed tensors
    layout: tuple | None = None     # verified physical axes; None until established by the producer
    origin: str | None = None       # a graph input's origin (`INPUT_ORIGINS`); None for computed tensors
    ids: IdMap | None = None            # a lookup input's computed ids, enumerated; None: token ids or not enumerated
    source: object = field(default_factory=_TensorSource, init=False, repr=False)
    placement: tuple | None = field(default=None, init=False, repr=False)  # axis links only, never extents

    @property
    def physical_layout(self):
        if self.producer is not None and "physical_shape" in self.producer.attrs:
            physical = tuple(self.producer.attrs["physical_shape"])
            # Verified fixed position roles can have concrete integer storage sizes.
            if (self.layout is not None and len(physical) == len(self.layout) and len(physical) >= 2
                    and physical[0] == self.layout[0] and physical[2:] == self.layout[2:]
                    and isinstance(physical[1], int) and is_mono(self.layout[1])
                    and not self.layout[1].powers):
                return self.layout
            return physical
        return self.layout

    @property
    def size(self) -> Mono:
        return total_size(self.dims)

    def __repr__(self) -> str:
        return f"Tensor({self.name}: {' x '.join(map(str, self.dims))})"


@dataclass
class CountContext(Editable):
    """The graph's extent leaves, shared by its ops without keeping the whole graph alive."""
    seq: Mono
    position_extents: dict[tuple[str, int], tuple[int, Mono | None]] = field(default_factory=dict)
    multiples: dict[str, int] = field(default_factory=dict)

    def check_multiple(self, dim: Dim, n: int) -> None:
        """A traced proportional split must still have integral boundaries at execution."""
        unit = self.multiples.get(dim.name, 1)
        if n % unit:
            raise ValueError(f"{dim.name}: extent {n} is not a multiple of {unit} required by its traced cuts")


@dataclass(eq=False)
class Op(Editable):
    kind: str
    inputs: tuple[Tensor, ...]
    output: Tensor
    param: Param | None = None
    attrs: dict = field(default_factory=dict)
    own_pairs: Any = None       # a contraction's pair counts before its readers narrowed them (`base.read_pairs`)
    counts: CountContext | None = field(default=None, repr=False)

    stream_input: int | None = None
    stream_role: str | None = None     # invariant of the term, checked against the trace declaration at binding

    @property
    def has_copies(self) -> bool:
        """A parameter use whose output is larger than the extent of the parameter it uses (a bias slice is only
        part of it), so its gradient sums over broadcast copies."""
        if self.param is None:
            return False
        return self.output.size != total_size(self.attrs.get("bias_dims", self.param.out_dims))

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

    @property
    def value_mapped(self) -> bool:
        """It reads its parameter through a value-changing map (e.g. exp, 1 + w; the ``parameter_map`` attr)."""
        mapped = self.attrs.get("parameter_map")
        return mapped is not None and mapped.value_changing




def position_pick(attrs) -> tuple | None:
    """A position selection's (axis, index), None without one."""
    return attrs.get("position_index")


ONE_HOT, POSITION_INDEX, DENSE = "one_hot", "position_index", "dense"     # input encodings (`torch_ops.ENCODINGS`)
INPUT_ENCODINGS = (ONE_HOT, POSITION_INDEX, DENSE)    # `Graph.input`
LAW_RHO = frozenset({ONE_HOT, POSITION_INDEX})    # encodings whose law gives their position correlation (DENSE: assumed)
# what a graph input is: the model's data, or one the frontend made from fixed tables (a feature map, a fixed
# projection) whose entries a map with a cap bounds ("capped_map") or nothing derived bounds ("fixed_map")
INPUT_ORIGINS = ("data", "capped_map", "fixed_map")


def as_dims(d: Dim | tuple[Dim, ...]) -> tuple[Dim, ...]:
    return d if isinstance(d, tuple) else (d,)


def along_scale(m: Mono, rates: dict[str, Fraction], axis: str = "t") -> Mono:
    """A scale along a direction in which the given axes grow together at these rates, as the single axis ``axis``
    (`Graph.along`; also for exponent-valued settings outside the graph, e.g. `Assumptions.update_ranks`)."""
    return Mono.of(**{axis: m.at(rates)})


def _unreserved(what: str, axes) -> None:
    """Refuse user axes named with a prefix the engine mints its own axes with (they would alias them)."""
    if reserved := [a for a in axes if a.startswith(RESERVED_AXIS_PREFIXES)]:
        raise ValueError(f"{what}: axes {reserved} use a prefix the engine reserves for its own axes")


def batch_factor(count: Mono, recorded: Mono | None, where: str) -> Mono:
    """The batch factor of a hard use count: ``recorded`` where `Graph.along` merged the batch into another axis (it
    cannot be told apart after), else the count's batch^0 (a builder's per-example count) or batch^1 (a trace's)."""
    if recorded is not None:
        return recorded
    if count.get("batch") not in (0, 1):
        raise DerivationError(f"{where}: uses {count} scales with batch^{count.get('batch')}, not as the batch")
    return Mono.of(batch=count.get("batch"))


def use_batch(op: Op) -> Mono:
    """The batch factor of a parameter use's hard count (`batch_factor`, recorded by `Graph.along` as ``use_batch``)."""
    return batch_factor(op.attrs.get("uses", ONE), op.attrs.get("use_batch"), op.output.name)


_CANONICAL = weakref.WeakKeyDictionary()      # graph -> (its content key, its `Graph.canonical_classes`)
_LATE = weakref.WeakKeyDictionary()           # graph -> (its content key, whether `Graph.executed` copies)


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
        It is a declared growth: `sde` batch scaling refuses positions grown with B. P_eff itself need not be a
        power of B: a target mean shared across uses makes it fall with B toward that mean's limit
        (`effective_positions.collisions`).
        ``uses``: hard per-step use count for rank caps (default ONE; no correlation discount)."""
        # first, so a copy or pickle reaches each op in order before a `Param.init_use` names it (no producer recursion)
        self.ops: list[Op] = []
        self.counts = CountContext(seq)
        self.positions = positions
        self.uses = uses
        self.batch = Mono.of(batch=1)       # the batch's scale in the graph's axes (`along` maps it)
        # the training step's batch over the traced example's at the base build (`frontend.trace`'s ``scale_bases``
        # batch; 1: the example is the step): a use's per-step count is its traced one times it
        # (`param_geometry.step_uses`)
        self.step_batch = Fraction(1)
        # axes with a recorded base whose use counts no trace read (`frontend.trace`'s runtime-only ``scale_bases``)
        self.blind_axes: frozenset[str] = frozenset()
        self.dims: dict[str, Dim] = {}
        self.params: dict[str, Param] = {}
        self.tensors: dict[str, Tensor] = {}
        self.loss_inputs: list[Tensor] = []
        self.objectives: dict[Tensor, Objective] = {}  # loss input -> its objective (`loss`)
        self.return_inputs: list[Tensor] = []
        self.unit_tensors: list[Tensor] = []
        self.stated: list[Stated] = []
        # count leaf (("input", name, axis), a growing dim's name, "batch") -> its least size over the traced builds
        # (base, probes, targets), checked against `index_maps.uncertified_builds`
        self.least_built: dict[object, int] = {}
        # parameter use (its output's name) -> its hard use count (`_parameter_uses`) at the traced base build; residual
        # stream (its start tensor's name) -> its blocks there
        self.base_uses: dict[str, int] = {}
        self.base_depths: dict[str, int] = {}
        self.init_laws: dict[str, str] = {}     # a traced parameter's base init, given at creation (`Param.init_law`)
        self.init_constants: dict[str, float] = {}      # a traced "const" base init's value (`Param.init_constant`)

    # ----- declarations -------------------------------------------------------------
    def dim(self, name: str, *, base_size: int | None = None, built_gcd: int | None = None, **axes: Number) -> Dim:
        """A feature dimension; ``dim("hidden", width=1)`` grows with width, ``dim("vocab")`` is fixed."""
        if name in self.dims:
            raise ValueError(f"duplicate dim {name!r}")
        if name.startswith(COUNT):
            raise ValueError(f"dim {name!r}: names starting with {COUNT!r} are counts' (`Primitive.count_dims`)")
        if base_size is not None and (isinstance(base_size, bool) or not isinstance(base_size, int) or base_size <= 0):
            raise ValueError(f"dimension {name!r}: base_size must be a positive integer")
        _unreserved(f"dimension {name!r}", axes)
        d = Dim(name, Mono.from_dict(axes), base_size, built_gcd)
        self.dims[name] = d
        return d

    def input(self, name: str, dims: Dim | tuple[Dim, ...], encoding: str = ONE_HOT, origin: str = "data") -> Tensor:
        """A graph input with O(1) entries. ``encoding`` says what the data is: "one_hot" (ids, e.g. tokens,
        one-hot over the input dim), "position_index" (each position's own index, one-hot: e.g. the input
        of a learned position embedding) or "dense" (features); ``origin`` where it comes from (`INPUT_ORIGINS`). The
        derivation only needs O(1) entries; the executor (`GraphModel`) builds the input and its base constants from
        the encoding."""
        if encoding not in INPUT_ENCODINGS:
            raise ValueError(f"unknown input encoding {encoding!r}; one of {INPUT_ENCODINGS}")
        if origin not in INPUT_ORIGINS:
            raise ValueError(f"unknown input origin {origin!r}; one of {INPUT_ORIGINS}")
        t = self._tensor(name, as_dims(dims), None)
        t.encoding = encoding
        t.origin = origin
        t.layout = ("batch", self.counts.seq, *t.dims)
        return t

    # ----- streams ------------------------------------------------------------------
    def define(self, definition, inputs, name: str, *, factor: Mono | None = ONE) -> Tensor:
        """Register a labelled Defn by expansion. Each instruction runs through its ordinary graph rules and kernel.

        Input indices address ``inputs``; a Param declares a fresh weight, Fac uses ``factor``. Shared subterms
        are shared. The result is ``name``, intermediate outputs are ``name_0``, ``name_1``, ... in operand order.
        """
        from .defn.rules import read
        from .defn.program import require
        require(definition.executes_as is None, definition.out, "a correspondence proof for an external kernel")
        return read(definition.out).bind(self, inputs, name, factor)

    def downstream_tensors(self, tensors) -> list[Tensor]:
        """``tensors`` and every tensor computed from them, each once; a stream block's update also reaches its stream
        start (whose change accumulates all the blocks') and what reads it."""
        consumers: dict[int, list[Op]] = {}
        for op in self.ops:
            for t in op.inputs:
                consumers.setdefault(id(t), []).append(op)
        found: dict[int, Tensor] = {}
        todo = list(tensors)
        while todo:
            t = todo.pop()
            if id(t) in found:
                continue
            found[id(t)] = t
            todo.extend(op.output for op in consumers.get(id(t), ()))
            if t.producer is not None and t.producer.stream_role == "update":
                todo.append(Graph.stream_of(t))
        return list(found.values())

    @staticmethod
    def stream_of(t: Tensor) -> Tensor:
        """The stream-start tensor that ``t`` is a (typical-layer) view of: the output of a stream-starting op,
        reached through the stream input of the ops updating it (`Primitive.stream_role`)."""
        role = t.producer.stream_role if t.producer is not None else None
        if role == "start":
            return t
        if role == "update":
            return Graph.stream_of(t.producer.inputs[t.producer.stream_input])
        raise ValueError(f"{t.name} is not a residual stream; start one with graph.stream()")

    def tie_depth(self, *names: str) -> None:
        """Share these parameters across the layers of the residual stream their block repeats in: one matrix used at every
        layer (a looped / universal transformer), instead of the default one independent matrix per layer. The layers'
        Jacobians then coincide, so the changes they propagate add coherently over depth
        (`roles.depth_tied_streams`, `rules.depth_coherence`)."""
        unknown = [n for n in names if n not in self.params]
        if unknown:
            raise ValueError(f"unknown parameters {unknown}")
        for name in names:
            self.params[name].tied = self.params[name].depth_tied = True

    @property
    def depth_tied(self) -> set[str]:
        """The parameters shared by every layer of their stream's block (`tie_depth`)."""
        return {name for name, p in self.params.items() if p.depth_tied}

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

    def limit_columns(self, y: Tensor, ball: NormBall) -> None:
        """The column lookup ``y`` renormalises the columns it reads into ``ball`` before reading them, in place on
        the parameter (`norm_ball.renorm`); the parameter's other uses read the clipped table. A column is a row of
        torch's ``(vocab, dim)`` embedding table."""
        op = y.producer
        if op is None or not is_column_lookup(op):
            raise ValueError(f"{y.name}: a norm ball constrains the columns of an untransposed lookup (one-hot or "
                             "position-index input) of a matrix with one fan-in dim")
        if op.param.ball not in (None, ball):
            raise ValueError(f"parameter {op.param.name!r} already has the norm ball {op.param.ball}, not {ball}")
        op.param.ball = ball

    def loss(self, logits: Tensor, objective: Objective | None = None) -> None:
        """Mark ``logits`` as a loss boundary, read under ``objective`` (`objectives.Objective`: its law and its
        reductions over features, positions and batch; None: nothing declared, refused wherever a reader needs a
        field). Each reader checks the law against the boundary's dims (a cross-entropy reads one class dim)."""
        from .primitives.base import read_pairs
        objective = Objective() if objective is None else objective
        if not isinstance(objective, Objective):
            raise ValueError(f"{logits.name}: a loss objective is an `Objective`, not {objective!r}")
        if logits in self.objectives:
            raise ValueError(f"{logits.name} is already a loss boundary: one objective per tensor")
        if not logits.dims and objective.features == "mean":
            raise ValueError(f"{logits.name} has no feature entries to mean over (a traced mean's twin)")
        self.loss_inputs.append(logits)
        self.objectives[logits] = objective
        read_pairs(logits)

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
               zero_init: bool = False, group_dims: tuple[Dim, ...] = (), shared: bool = False) -> Param:
        """A new parameter, or with ``shared`` the declared one of that name (a tied use: its group, output and input
        dims, which fix its stored shape and per-member fans, must all match)."""
        if shared and name in self.params:
            p = self.params[name]
            declared, used = (p.group_dims, p.out_dims, p.in_dims), (group_dims, out_dims, in_dims)
            if declared != used:
                shown = [tuple(tuple(d.name for d in part) for part in dims) for dims in (declared, used)]
                raise ValueError(f"shared parameter {name!r} is declared with (group, out, in) dims {shown[0]}, "
                                 f"but this use reads it as {shown[1]}")
            return p
        if name in self.params:
            raise ValueError(f"duplicate parameter {name!r} (share it with linear's shared= or a builder's param_name=)")
        if self.init_laws.get(name) == "const" and name not in self.init_constants:
            raise ValueError(f"parameter {name!r}: a traced constant init law without its value (`init_constants`)")
        p = Param(name, out_dims, in_dims, zero_init, group_dims=group_dims, init_law=self.init_laws.get(name),
                  init_constant=self.init_constants.get(name))
        self.params[name] = p
        return p

    def _op(self, kind: str, inputs: tuple[Tensor, ...], dims: tuple[Dim, ...], name: str,
            param: Param | None = None, **attrs) -> Tensor:
        from .primitives import of
        from .primitives.base import read_by, term_for
        from .defn.fold import role

        reductions = self._untracked_position_reductions(inputs) if param is not None and param.trainable else ()
        if reductions:
            if not any(op.param is param for op in self.ops):
                del self.params[param.name]
            reduced = ", ".join(reductions)
            raise DerivationError(
                f"{name}: parameter {param.name} follows growing position reduction {reduced}; "
                "downstream parameter-gradient position counts are not represented"
            )
        if param is not None and any(o.param is param for o in self.ops):
            param.tied = True
        op = Op(kind, inputs, None, param, attrs, counts=self.counts)  # type: ignore[arg-type]
        if param is not None and param.init_use is None:
            param.init_use = op
        op.output = self._tensor(name, dims, op)
        primitive = of(op)
        op.output.layout = primitive.output_layout(op)
        definition = term_for(primitive, op)
        op.stream_role, op.stream_input = role(definition)
        if op.stream_role != primitive.stream_role:
            raise AssertionError(f"{name}: declared stream role {primitive.stream_role} but term gives {op.stream_role}")
        if op.output.layout is None or any(x.placement is not None for x in inputs):
            from .defn.layout import result_placement
            op.output.placement = result_placement(op, definition)
        self.ops.append(op)
        read_by(op)
        return op.output

    @staticmethod
    def _untracked_position_reductions(inputs: tuple[Tensor, ...]) -> tuple[str, ...]:
        """Growing position reductions upstream of inputs, whose remaining use count is not yet represented."""
        reductions = [op.output.name for op in Graph.upstream_ops(inputs)
                      if (count := op.attrs.get("untracked_position_count")) is not None and count.powers]
        return tuple(sorted(reductions))

    @staticmethod
    def upstream_ops(inputs: tuple[Tensor, ...]):
        """The ops ``inputs`` are computed from, each once."""
        pending = list(inputs)
        seen = set()
        while pending:
            tensor = pending.pop()
            if tensor in seen:
                continue
            seen.add(tensor)
            op = tensor.producer
            if op is None:
                continue
            yield op
            pending.extend(op.inputs)

    @staticmethod
    def _upstream_trainable_parameters(inputs: tuple[Tensor, ...]) -> tuple[str, ...]:
        parameters = {op.param.name for op in Graph.upstream_ops(inputs)
                      if op.param is not None and op.param.trainable}
        return tuple(sorted(parameters))

    def _parameter_uses(self, x: Tensor, dims: tuple[Dim, ...], uses: Mono | None = None,
                        name: str | None = None, base: int | None = None) -> Mono:
        """Hard uses: external axes times feature axes on which the parameter is broadcast. ``base``: the external
        part's traced value at the base build, recorded with the broadcast axes' as use ``name``'s (`base_uses`)."""
        count = self.uses if uses is None else uses
        indexed = set(parameter_axes(x.dims, dims, name or x.name))
        broadcast = [dim for axis, dim in enumerate(x.dims) if axis not in indexed]
        for dim in broadcast:
            count += dim.size
        sizes = [dim.base_size for dim in broadcast]
        if base is not None and None not in sizes:
            if name is None:
                raise ValueError("a base use count is recorded under the parameter use's name")
            self.base_uses[name] = base * math.prod(sizes)
        return count

    def along(self, rates: dict[str, Fraction], axis: str = "t") -> "Graph":
        """A copy in which the given axes grow together at these rates (log-sizes proportional to
        them) as a single axis: every scale m becomes axis^(sum of rate * m's exponents)."""
        from .primitives.base import rederive_positions
        _unreserved("along", (axis,))

        def mapped(m: Mono) -> Mono:
            return along_scale(m, rates, axis)

        layouts = {}

        def mapped_entry(entry):
            # Share remapped layout/count prefixes across the graph.
            pending = [(entry, False)]
            while pending:
                x, done = pending.pop()
                if id(x) in layouts:
                    continue
                if not isinstance(x, tuple):
                    result = mapped(x) if is_mono(x) else x
                elif done:
                    result = tuple(layouts[id(arg)][1] for arg in x)
                else:
                    pending.append((x, True))
                    pending.extend((arg, False) for arg in x)
                    continue
                layouts[id(x)] = x, result
            return layouts[id(entry)][1]

        g = copy.deepcopy(self)
        g.counts.seq = mapped(g.counts.seq)
        g.positions, g.uses, g.batch = mapped(g.positions), mapped(g.uses), mapped(g.batch)
        g.blind_axes = (frozenset({axis}) if any(rates.get(a) for a in g.blind_axes) else frozenset()) | (
            g.blind_axes - set(rates))
        g.counts.position_extents = {key: (base, None if scale is None else mapped(scale))
                                     for key, (base, scale) in g.counts.position_extents.items()}
        for d in g.dims.values():
            object.__setattr__(d, "size", mapped(d.size))    # shared by every tensor and param using it
        for tensor in g.tensors.values():
            if tensor.layout is not None:
                tensor.layout = mapped_entry(tensor.layout)
            if tensor.ids is not None:
                tensor.ids = replace(tensor.ids, count=mapped(tensor.ids.count))
        for op in g.ops:
            if is_mono(op.attrs.get("uses")):
                op.attrs["use_batch"] = use_batch(op)       # mapped below with the uses it is a factor of
            for key, value in op.attrs.items():
                if is_mono(value):
                    op.attrs[key] = mapped(value)
                elif isinstance(value, Reduction):
                    op.attrs[key] = value.mapped(mapped)
                elif isinstance(value, _CountTuple):
                    # Dim hashes changed after deepcopy. Intern afresh from the mapped dimensions.
                    op.attrs[key] = physical_count(g, tuple(value))
            if op.free_axes is not None:
                op.attrs["free_axes"] = (axis,) if any(rates.get(a) for a in op.free_axes) else ()
            if op.own_pairs is not None:
                own = op.own_pairs
                op.own_pairs = own._replace(keys=mapped(own.keys),
                                            queries=None if own.queries is None else mapped(own.queries))
        rederive_positions(g)
        return g

    def executed(self) -> "Graph":
        """The graph itself, or a fresh copy whose reads of a stream's start outside its block (an op's operand, a loss
        or a returned tensor) read the block's output: executed (`GraphModel._walk` runs every layer of a block first,
        then sets the start's value to the last layer's), that read is the stream after the last layer, so every
        analysis reads it as such. Whether there is such a read is cached on the graph's content (`_content_key`)."""
        key = self._content_key()
        cached = _LATE.get(self)
        if cached is None or cached[0] != key:
            _, late, ends = self._late_reads()
            cached = _LATE[self] = key, bool(late or ends)
        return self._executed() if cached[1] else self

    def _late_reads(self) -> tuple[dict, list, list]:
        """The streams' blocks (`roles.blocks`), each (op index, operand index, block output) reading a start outside
        its block, and the loss or returned starts."""
        from .roles import blocks
        found = blocks(self)
        inside = {name: {id(op) for op in block.ops} for name, block in found.items()}
        late = [(i, j, found[t.name].output.name) for i, op in enumerate(self.ops) for j, t in enumerate(op.inputs)
                if t.name in found and id(op) not in inside[t.name]]
        return found, late, [t for t in (*self.loss_inputs, *self.return_inputs) if t.name in found]

    def _executed(self) -> "Graph":
        found, late, _ = self._late_reads()
        g = copy.deepcopy(self)
        for i, j, final in late:
            op = g.ops[i]
            op.inputs = (*op.inputs[:j], g.tensors[final], *op.inputs[j + 1:])
        final = {name: g.tensors[block.output.name] for name, block in found.items()}
        for t in g.loss_inputs:
            if t.name in final and final[t.name] in g.objectives:
                raise ValueError(f"a loss on stream {t.name}'s start executes as its block's output "
                                 f"{final[t.name].name}, which is a loss too")
        g.objectives = {final.get(t.name, t): objective for t, objective in g.objectives.items()}
        g.loss_inputs = [final.get(t.name, t) for t in g.loss_inputs]
        g.return_inputs = [final.get(t.name, t) for t in g.return_inputs]
        return g

    def reaching(self) -> "Graph":
        """The `executed` graph, or a copy of it without the ops (and the parameters only they use) no loss or returned
        tensor is computed from: they contribute nothing to a derivation. A block any live op is in runs all its
        layers, each reading the last one's updates, so its updates are live."""
        from .roles import blocks
        source = self.executed()
        roots = (*source.loss_inputs, *source.return_inputs)
        live = {id(op) for op in Graph.upstream_ops(roots)} if roots else {id(op) for op in source.ops}
        found = blocks(source).values()
        while extra := [u.output for block in found if any(id(op) in live for op in block.ops)
                        for u in block.updates if id(u) not in live]:
            roots = (*roots, *extra)
            live = {id(op) for op in Graph.upstream_ops(roots)}
        if len(live) == len(source.ops):
            return source
        g = copy.deepcopy(source)
        for original, op in zip(source.ops, g.ops):
            if id(original) not in live:
                del g.tensors[op.output.name]
        g.ops = [op for original, op in zip(source.ops, g.ops) if id(original) in live]
        used = {op.param.name for op in g.ops if op.param is not None}
        g.params = {name: p for name, p in g.params.items() if name in used}     # each keeps its `init_use`
        g.unit_tensors = [t for t in g.unit_tensors if t.name in g.tensors]
        g.base_uses = {name: uses for name, uses in g.base_uses.items() if name in g.tensors}
        return g

    @property
    def scaling_axes(self) -> set[str]:
        """The scaling axes any scale of the graph (dims, sequence / position / use counts, op attributes, traced input
        extents) grows with."""
        scales = [self.counts.seq, self.positions, self.uses, *(d.size for d in self.dims.values()),
                  *(v for op in self.ops for v in op.attrs.values() if is_mono(v)),
                  *(v.size for op in self.ops for v in op.attrs.values() if isinstance(v, Reduction)),
                  *(scale for _, scale in self.counts.position_extents.values() if scale is not None)]
        return {axis for scale in scales for axis in scale.axes}

    @property
    def fixed_inits(self) -> set[str]:
        """Parameters some use reads through a value-changing map (`Op.value_mapped`): their init is held at one."""
        return {op.param.name for op in self.ops if op.param is not None and op.value_mapped}

    def canonical_ops(self) -> list[Op]:
        """`canonical_classes`, flattened."""
        return [op for level in self.canonical_classes() for tied in level for op in tied]

    def canonical_classes(self) -> list[list[list[Op]]]:
        """The ops in a topological order, grouped by depth (longest path from the graph's inputs), then within a depth
        (no op upstream of another) by a structural key: the one whose scale more regime reads need first, then the one
        read more (`_scale_reads`), so a scale a read would vanish without, or read twice, is not sacrificed to a
        sibling. Ops sharing a key (a tie class) are ordered by a post-order walk from the loss, then returned, then
        unread tensors (deepest first, then the graph's insertion order) through each op's operands in order: a
        spelling, which `solve._order_choices` checks decides nothing. Cached on the graph's content (`_content_key`)."""
        key = self._content_key()
        cached = _CANONICAL.get(self)
        if cached is None or cached[0] != key:
            cached = _CANONICAL[self] = key, self._classes()
        return [[list(tied) for tied in level] for level in cached[1]]

    def _content_key(self) -> tuple:
        """The graph's whole content (ops, their wiring, names, dims, attributes, pair counts and parameter
        declarations; the loss, returned and unit-scale tensors; the depth ties): ops are mutated in place."""
        return (tuple((id(op), op.kind, op.output.name, op.output.dims, tuple((id(t), t.dims) for t in op.inputs),
                       repr(op.param), tuple((k, v if isinstance(v, _CountTuple) else repr(v))
                                             for k, v in op.attrs.items()), repr(op.own_pairs)) for op in self.ops),
                tuple(map(id, self.loss_inputs)), tuple(map(id, self.return_inputs)), tuple(map(id, self.unit_tensors)),
                tuple(sorted(self.depth_tied)))

    def _classes(self) -> list[list[list[Op]]]:
        """`canonical_classes`, computed."""
        depth: dict[int, int] = {}
        for op in self.ops:
            depth[id(op)] = 1 + max((depth[id(t.producer)] for t in op.inputs if t.producer is not None), default=0)
        reads = self._scale_reads()
        shared: dict[str, frozenset] = {}
        for op in self.ops:
            if op.param is not None:
                shared[op.param.name] = shared.get(op.param.name, frozenset()) | reads[id(op.output)]
        found = {id(op): reads[id(op.output)] if op.param is None else shared[op.param.name] for op in self.ops}
        count = {key: (sum(regime for *_, regime in found[key]), len(found[key])) for key in found}
        read = {id(t) for op in self.ops for t in op.inputs}
        unread = sorted((op.output for op in self.ops if id(op.output) not in read),
                        key=lambda t: -depth[id(t.producer)])
        walk: dict[int, int] = {}
        for root in (*self.loss_inputs, *self.return_inputs, *unread):
            todo = [(root, False)]
            while todo:
                t, done = todo.pop()
                op = t.producer
                if op is None or id(op) in walk:
                    continue
                if done:
                    walk[id(op)] = len(walk)
                    continue
                todo.append((t, True))
                todo.extend((x, False) for x in reversed(op.inputs))
        key = {id(op): (depth[id(op)], -count[id(op)][0], -count[id(op)][1]) for op in self.ops}
        ordered = sorted(self.ops, key=lambda op: (key[id(op)], walk[id(op)]))
        return [[list(tied) for _, tied in itertools.groupby(level, key=lambda op: key[id(op)])]
                for _, level in itertools.groupby(ordered, key=lambda op: depth[id(op)])]

    def automorphism(self, mapping: dict[str, str]) -> dict[str, str] | None:
        """The graph's automorphism renaming the parameters by ``mapping`` (a permutation of some of them; the rest
        fixed), as a map of parameter and tensor names, or None if there is none: an op bijection preserving kinds,
        attributes, parameter declarations and wiring, up to the operands an op's rules read alike
        (`Primitive.exchangeable_inputs`), that fixes the graph's inputs, its loss, returned and unit-scale tensors and
        its depth-tied parameters, and renames a name a tensor and a parameter share alike. What the derivation reads
        beside the graph (the optimizer, given inits) is the caller's to check (`solve._order_choices`)."""
        from .primitives import of
        from .defn.slots import permits
        if any(any(getattr(self.params[a], f.name) != getattr(self.params[b], f.name) for f in fields(Param)
                   if f.name != "name" and f.compare) for a, b in mapping.items()):
            return None
        image = {id(t): t for t in self.tensors.values() if t.producer is None}
        matched: dict[int, Op] = {}
        free = list(self.ops)
        for op in self.ops:
            inputs = [image[id(t)] for t in op.inputs]
            name = None if op.param is None else mapping.get(op.param.name, op.param.name)
            slots = of(op).exchangeable_inputs(op)

            def wired(other: Op) -> bool:
                fixed = [i for i in range(len(inputs)) if i not in slots]
                return (len(other.inputs) == len(inputs) and all(other.inputs[i] is inputs[i] for i in fixed)
                        and sorted(id(other.inputs[i]) for i in slots) == sorted(id(inputs[i]) for i in slots))
            match = next((o for o in free if o.kind == op.kind and o.attrs == op.attrs
                          and o.own_pairs == op.own_pairs and wired(o)
                          and (o.param.name if o.param is not None else None) == name), None)
            if match is None or (list(match.inputs) != inputs and not permits(self, op)):
                return None
            free.remove(match)
            matched[id(op)] = match
            image[id(op.output)] = match.output
        if not all(sorted(id(image[id(t)]) for t in ends) == sorted(id(t) for t in ends)
                   for ends in (self.loss_inputs, self.return_inputs, self.unit_tensors)):
            return None
        if any(matched.get(id(p.init_use), p.init_use) is not self.params[mapping.get(name, name)].init_use
               for name, p in self.params.items()):
            return None         # a parameter's entries drawn at a use the map sends elsewhere (`Param.init_use`)
        names = {t.name: image.get(id(t), t).name for t in self.tensors.values()}
        if any(names.get(a, b) != b for a, b in mapping.items()):
            return None         # a tensor named as a parameter but renamed otherwise: no one map of names
        return {**names, **mapping}

    def _scale_reads(self) -> dict[int, frozenset]:
        """By tensor id, the reads of its scale, each (op id, operand, is a regime read): the operands its rule set
        reads against an O(1) reference (a `Regime`; declared diagnostic reads are never applied), every operand of an
        op that does not carry it, and the loss / returned tensors. A single-input op carries its input's scale where its
        `Primitive.rescaling` scales the output as a positive power of that input (a multiplier, reshape, homogeneous
        act, linear map); the default, every slot pinned, carries nothing."""
        from .primitives import of
        from .rulelang import semantics
        ends = {id(t) for t in (*self.loss_inputs, *self.return_inputs)}
        consumers: dict[int, list[tuple[Op, int]]] = {}
        for op in self.ops:
            for i, t in enumerate(op.inputs):
                consumers.setdefault(id(t), []).append((op, i))
        reads: dict[int, frozenset] = {}
        for op in reversed(self.ops):
            found = {(id(op.output), None, False)} if id(op.output) in ends else set()
            for c, i in consumers.get(id(op.output), ()):
                p = of(c)
                regime = p.rule_set is not None and any(r.input_index == i
                                                        for r in semantics.regime_reads(p.rule_set, c))
                rescaling = p.rescaling(c)
                carries = (len(c.inputs) == 1 and not regime and rescaling.degrees.get(0, 0) > 0
                           and not any(tie.get(0) for tie in rescaling.ties))
                found |= reads[id(c.output)] if carries else {(id(c), i, regime)}
            reads[id(op.output)] = frozenset(found)
        return reads

    @property
    def free_scales(self) -> list[Op]:
        """Ops carrying a multiplier the engine must derive (``factor=None``)."""
        return [op for op in self.ops if op.is_free_scale]


def graph_inputs(ts) -> list[Tensor]:
    """The graph inputs ``ts`` are computed from."""
    seen, stack, found = set(), list(ts), []
    while stack:
        t = stack.pop()
        if t.name in seen:
            continue
        seen.add(t.name)
        if t.producer is None:
            found.append(t)
        else:
            stack.extend(t.producer.inputs)
    return found


# The op builders (`Graph.linear`, `Graph.norm`, ...) are defined by the primitives (`tensor_engine.primitives`), one
# module per op kind, and installed here as `Graph` methods (`primitives.install`).
from .primitives import install as _install  # noqa: E402  (last: the primitives import this module)

_install(Graph)
