"""Top-k dispatch written with index ops (e.g. transformers' sort / grouped-matmul and gathered-matrix experts),
rewritten to dense member evaluations (`grouped_linear`) and the `route` primitive.

A top-k over the scores' last axis (the members) gives each token t (a position of the scores) k slots s = t k + j,
with token t(s) = s // k, member e(s) = indices[t, j] and weight w(s) = values[t, j] (over the selected values' sum:
normalize; times a constant: scale). Each tensor the region derives from the selection is certified as a slot tensor:
row r holds a slot quantity at slot p(r), p a composition of sort permutations and their inverses (a sort's indices,
gathers by them, scatters into a fresh tensor, the argsort of a permutation); member-sorted rows let a grouped matmul's
segments (cumulative member counts) read each row's own member. Rows gathered from tokens, x[t(p(r))], through row-wise
ops and member matrices (W[e(p(r))], or a grouped matmul) hold f(x_t; theta_e) at slot p(r); weighted by w(p(r)) and
summed over each token's k slots they are route(scores, f(x; theta) for every member, k). The rewrite evaluates every
member densely: the same function, executed against the module by the trace's graph check. A region the index algebra
cannot certify rejects.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass, replace

import torch
import torch.fx as fx
import torch.nn.functional as F

from .frontend import ACTIVATION_FUNCTIONS, ACTIVATION_METHODS, IDENTITY_METHODS, FrontendError, _identity_root, _op_key
from .primitives.grouped import grouped_linear
from .primitives.route import route

SLOT, TOKEN, MEMBER = "slot index", "token", "member"
FACTORIES = {"empty", "empty_like", "new_empty", "zeros", "zeros_like", "new_zeros", "ones", "ones_like", "new_ones",
             "full", "full_like", "new_full"}
ZEROS = {"zeros", "zeros_like", "new_zeros"}
RESHAPES = {"reshape", "view", "flatten"}
SHAPES = RESHAPES | {"unsqueeze"}
ARITHMETIC = {"add", "iadd", "sub", "isub", "mul", "imul", "truediv", "itruediv", "div"}
ROW_WISE = {F.linear, F.rms_norm, F.layer_norm, operator.neg, torch.neg, "neg"}
SHAPE_QUERIES = {"size", "dim", "numel", "sym_size.int", "sym_size"}        # read a shape, not the values


@dataclass(frozen=True)
class Weight:
    """A slot's routing weight: its top-k value, over the selected values' sum (``normalize``), times ``scale``."""
    normalize: bool = False
    scale: float = 1.0


@dataclass(frozen=True)
class Dense:
    """A tensor (tokens[, members], *features) a slot reads at (t(s)[, e(s)]): an outside tensor (``input``), the
    members' matrices (``node``, (members, out, in)) applied to one (``grouped``), or ``node`` re-executed on its slot
    operands' dense tensors (``op``; ``inputs`` pairs each operand with its Dense)."""
    kind: str
    node: fx.Node
    inputs: tuple = ()
    members: bool = False


@dataclass(frozen=True)
class Slots:
    """Row r holds ``quantity`` (SLOT, TOKEN, MEMBER, a `Weight`, a `Dense`, or a ("param", node) member matrix) at
    slot order(r); ``order`` is a word of (sort node, +-1) permutations, composed left to right. ``tokens``: the
    (*tokens, k) layout of the selection (slot order only), else one flat slot axis. Dense rows may carry their
    slot's routing ``weight`` as a factor."""
    quantity: object
    order: tuple = ()
    tokens: tuple | None = None
    weight: Weight | None = None


@dataclass(frozen=True)
class Other:
    """A region value that is not a slot tensor: ``kind`` topk, sort, weight_sum, counts, offsets, fresh, chunks (a
    tuple of row-wise slices, ``of`` their Slots) or bmm (``of`` the Slots its squeeze gives)."""
    kind: str
    of: object = None


def _compose(*words: tuple) -> tuple:
    out: list = []
    for item in (item for word in words for item in word):
        if out and out[-1] == (item[0], -item[1]):
            out.pop()
        else:
            out.append(item)
    return tuple(out)


def _inverse(word: tuple) -> tuple:
    return tuple((node, -sign) for node, sign in reversed(word))


def _grouped_mm(target) -> bool:
    """transformers' registered grouped matmul (the op its default experts dispatch exports): out[r] = a[r] @ b[g]
    on row segment g = [offs[g-1], offs[g]). The graph check cannot execute either (torch's grouped_mm has no float64
    kernel, the fallback's backward no double backward): such a trace stops at the check."""
    return getattr(getattr(target, "overloadpacket", target), "_qualified_op_name", None) == \
        "transformers::grouped_mm_fallback"


def _argument(node: fx.Node, index: int, key: str, default=None):
    if key in node.kwargs:
        return node.kwargs[key]
    return node.args[index] if len(node.args) > index else default


class _Region:
    """The slot tensors a top-k node's selection reaches (`Slots` per node), its weighted slot sums (``sinks``) and
    the nodes the rewrite replaces."""

    def __init__(self, gm: fx.GraphModule, record, topk: fx.Node):
        self.gm, self.record, self.topk = gm, record, topk
        scores = topk.args[0]
        shape = record[scores.name].shape
        rank = len(shape)
        self.position = {node: i for i, node in enumerate(gm.graph.nodes)}
        self.k = self.number(topk, 1, "k")
        if self.number(topk, 2, "dim", -1) % rank != rank - 1 or not self.number(topk, 3, "largest", True):
            raise FrontendError(f"{topk.name}: a dispatch selects the largest scores over their last axis (the "
                                "members)")
        self.scores, self.members, self.token_shape = scores, shape[-1], tuple(shape[:-1])
        self.tokens = shape[:-1].numel()
        self.slots = self.tokens * self.k
        self.values: dict[fx.Node, object] = {topk: Other("topk")}
        self.sinks: list[tuple[fx.Node, fx.Node | None, Dense, Weight]] = []    # (sum, mutated target, rows, weight)

    def number(self, node: fx.Node, index: int, key: str, default=None):
        """A non-tensor argument as this build executed it (a size read from a shape is a node)."""
        value = _argument(node, index, key, default)
        return self.record[value.name] if isinstance(value, fx.Node) else value

    def shape(self, node) -> tuple:
        return tuple(self.record[node.name].shape)

    def lead(self, value: Slots) -> tuple:
        return (self.slots,) if value.tokens is None else value.tokens + (self.k,)

    def reject(self, node: fx.Node, reason: str):
        return FrontendError(f"{node.name}: top-k dispatch from {self.topk.name}: {reason}")

    def parameter(self, node) -> bool:
        if not isinstance(node, fx.Node) or node.op != "get_attr":
            return False
        try:
            self.gm.get_parameter(node.target)
        except AttributeError:
            return False
        return True

    def run(self) -> None:
        for node in list(self.gm.graph.nodes):
            if node is self.topk or _op_key(node) in SHAPE_QUERIES or \
                    _op_key(node) == "getattr" and node.args[1] == "shape":
                continue
            if any(arg in self.values for arg in node.all_input_nodes):
                value = self.transfer(node)
                if value is not None:                   # None: a weighted slot sum, read as the routed output
                    self.values[node] = value
            elif self.repeated(node):
                self.values[node] = Slots(Dense("input", node.args[0]))
        if not self.sinks:
            raise self.reject(self.topk, "the selection reaches no weighted sum over each token's k selected members")

    def repeated(self, node) -> bool:
        """``x.repeat_interleave(k, dim=0)`` of a tensor with one row per token: row s holds x[t(s)]."""
        if _op_key(node) != "repeat_interleave" or not isinstance(node.args[0], fx.Node):
            return False
        repeats = self.number(node, 1, "repeats")
        return isinstance(repeats, int) and repeats == self.k and self.number(node, 2, "dim") == 0 \
            and self.shape(node.args[0])[0] == self.tokens and node.args[0] not in self.values

    # ----- transfer: each node reading a region value ----------------------------------------------------------------
    def transfer(self, node: fx.Node):
        key = _op_key(node) or str(node.target)
        source = next(arg for arg in node.all_input_nodes if arg in self.values)
        first = self.values.get(node.args[0]) if node.args and isinstance(node.args[0], fx.Node) else None
        if node.op == "output":
            raise self.reject(node, "the module returns a value of the dispatch itself")
        if _grouped_mm(node.target):
            return self.grouped_mm(node)
        if key in ("getitem", "getattr") and isinstance(first, Other):
            return self.item(node, first)
        if node.op == "call_method" and key in IDENTITY_METHODS:
            if self.record[node.args[0].name].is_floating_point() and not self.record[node.name].is_floating_point():
                raise self.reject(node, "a cast of floating slot values to integers")
            return first
        if key in FACTORIES:
            return Other("fresh")
        if key == "setitem":
            return self.scatter(node)
        if key in ("index_add", "index_add_"):
            return self.index_add(node)
        if key == "index_select" or key == "getitem" and self.indexed(node.args[1]):
            return self.gather(node)
        if key in ("sort", "argsort"):
            return self.sort(node, key)
        if key in ("floordiv", "floor_divide") or key == "div" and node.kwargs.get("rounding_mode") == "floor":
            return self.token_of(node)
        if key == "histc":
            return self.counts(node)
        if key == "cumsum" and first == Other("counts") and self.number(node, 1, "dim") in (0, -1):
            return Other("offsets")
        if key in ("bmm", "matmul"):
            return self.bmm(node)
        if key == "squeeze" and isinstance(first, Other) and first.kind == "bmm" \
                and self.number(node, 1, "dim") in (-1, 2):
            return first.of
        if key == "sum":
            return self.sum(node, first)
        if key == "gather":
            return self.gathered_weights(node)
        if isinstance(first, Slots) and (key in RESHAPES or key in SHAPES and not isinstance(first.quantity, Dense)):
            layout = self.layout(node, first)
            if layout is not None:
                return layout
        weights = [arg for arg in node.all_input_nodes if isinstance(self.values.get(arg), Slots)
                   and isinstance(self.values[arg].quantity, Weight)]
        if weights:
            return self.weight_op(node, key, weights[0])
        value = self.values[source]
        if isinstance(value, Slots) and isinstance(value.quantity, Dense):
            return self.row_wise(node, key, value)
        raise self.reject(node, f"{key} of the {self.describe(node)} is not certified by the index algebra")

    def describe(self, node: fx.Node) -> str:
        """The region values ``node`` reads."""
        def one(value) -> str:
            if isinstance(value, Other):
                return value.kind
            if isinstance(value.quantity, str):
                return {SLOT: "slot indices", TOKEN: "tokens", MEMBER: "member ids"}[value.quantity]
            if isinstance(value.quantity, Weight):
                return "routing weights"
            if isinstance(value.quantity, tuple):
                return "gathered member matrices"
            return "weighted slot rows" if value.weight is not None else "slot rows"
        return " and ".join(dict.fromkeys(one(self.values[arg]) for arg in node.all_input_nodes if arg in self.values))

    def item(self, node, value: Other):
        index = {"values": 0, "indices": 1}.get(node.args[1], node.args[1])
        if value.kind == "topk" and index in (0, 1):
            return Slots(Weight() if index == 0 else MEMBER, tokens=self.token_shape)
        if value.kind == "sort" and index in (0, 1):
            return Slots(MEMBER if index == 0 else SLOT, ((value.of, 1),))
        if value.kind == "chunks" and isinstance(index, int):
            dense = Dense("op", node, ((node.args[0], value.of.quantity),), value.of.quantity.members)
            return replace(value.of, quantity=dense)
        raise self.reject(node, f"item {index!r} of a {value.kind} is not certified")

    def sort(self, node, key: str):
        value = self.values.get(node.args[0])
        if self.number(node, 2, "descending", False):
            raise self.reject(node, "a descending sort")
        if self.shape(node.args[0]) != (self.slots,) or not isinstance(value, Slots) or value.weight is not None:
            raise self.reject(node, "a sort of something other than the flat slot quantities")
        if value.quantity == MEMBER and value.order == () and value.tokens is None:
            return Other("sort", node) if key == "sort" else Slots(SLOT, ((node, 1),))
        if value.quantity == SLOT and key == "argsort":          # a permutation's argsort is its inverse
            return Slots(SLOT, _inverse(value.order))
        raise self.reject(node, f"a {key} of the {self.describe(node)} in a permuted order")

    def token_of(self, node):
        value = self.values.get(node.args[0])
        if not (isinstance(value, Slots) and value.quantity == SLOT and self.number(node, 1, "other") == self.k):
            raise self.reject(node, f"only slot indices floor-divided by k = {self.k} are tokens")
        return Slots(TOKEN, value.order)

    def indexed(self, index) -> bool:
        """``index`` reads a region tensor (alone or as a one-element index tuple)."""
        if isinstance(index, (tuple, list)) and len(index) == 1:
            index = index[0]
        return isinstance(index, fx.Node) and index in self.values

    def index(self, node: fx.Node, index):
        """The Slots a gather or scatter indexes axis 0 by."""
        if isinstance(index, (tuple, list)) and len(index) == 1:
            index = index[0]
        value = self.values.get(index) if isinstance(index, fx.Node) else None
        if not isinstance(value, Slots) or value.tokens is not None or not isinstance(value.quantity, str):
            raise self.reject(node, "an index into a region tensor that is not a flat slot index, token or member")
        return value

    def gathered_weights(self, node):
        """``scores.gather(-1, indices)`` of the tensor top-k selected from: its top-k values."""
        index = self.values.get(_argument(node, 2, "index"))
        rank = len(self.token_shape) + 1
        if index != Slots(MEMBER, tokens=self.token_shape) or self.number(node, 1, "dim") % rank != rank - 1:
            raise self.reject(node, "a gather that is not of each token's scores at its selected members")
        if _identity_root(node.args[0]) is not _identity_root(self.scores):
            raise self.reject(node, "routing weights gathered from a tensor other than the scores top-k selected "
                                    "from (a selection bias has no traced rule)")
        return Slots(Weight(), tokens=self.token_shape)

    def gather(self, node):
        source = node.args[0]
        if _op_key(node) == "index_select" and self.number(node, 1, "dim") != 0:
            raise self.reject(node, "index_select along an axis other than the rows")
        index = self.index(node, node.args[1] if _op_key(node) == "getitem" else _argument(node, 2, "index"))
        value = self.values.get(source)
        if isinstance(value, Slots) and index.quantity == SLOT and value.tokens is None:
            return replace(value, order=_compose(value.order, index.order))
        if value is None and index.quantity == TOKEN and self.shape(source)[0] == self.tokens:
            return Slots(Dense("input", source), index.order)
        if value is None and index.quantity == MEMBER and self.parameter(source) and \
                len(self.shape(source)) == 3 and self.shape(source)[0] == self.members:
            return Slots(("param", source), index.order)
        if value is None and index.quantity == MEMBER:
            raise self.reject(node, "a tensor gathered by member is not a (members, out, in) parameter (per-member "
                                    "biases and computed member tensors have no grouped rule)")
        raise self.reject(node, f"rows gathered by {index.quantity} do not read a tensor with one row per "
                                f"{'token' if index.quantity == TOKEN else 'slot'}")

    def scatter(self, node):
        target, index, source = node.args
        order = self.index(node, index).order
        value = self.values.get(source) if isinstance(source, fx.Node) else None
        if value is None and isinstance(source, fx.Node) and _op_key(source) == "arange" and \
                torch.equal(self.record[source.name], torch.arange(self.slots)):
            value = Slots(SLOT)
        if not isinstance(value, Slots) or value.tokens is not None:
            raise self.reject(node, "a scatter of something other than flat slot rows")
        if _op_key(target) not in FACTORIES or self.shape(target) != self.shape(source):
            raise self.reject(node, "a scatter into a tensor that is not a fresh one of the scattered shape")
        self.fresh_target(node, target)
        self.values[target] = replace(value, order=_compose(value.order, _inverse(order)))
        return Other("fresh")

    def fresh_target(self, node, target):
        """The mutated tensor is read only after ``node``, its one mutation."""
        if any(user is not node and self.position[user] < self.position[node] for user in target.users):
            raise self.reject(node, f"{target.name} is read before every entry is written")

    def index_add(self, node):
        target, index, source = node.args[0], node.args[2], node.args[3]
        dim = self.number(node, 1, "dim")
        tokens = self.index(node, index)
        value = self.values.get(source)
        if dim != 0 or tokens.quantity != TOKEN or node.kwargs.get("alpha", 1) != 1 or \
                isinstance(value, Slots) and value.tokens is not None:
            raise self.reject(node, "an index_add that is not of flat slot rows at each slot's token")
        self.sink(node, value, order=tokens.order)
        if _op_key(target) not in ZEROS or self.shape(target) != (self.tokens,) + self.shape(source)[1:]:
            raise self.reject(node, "an index_add into a tensor that is not fresh zeros with one row per token")
        in_place = _op_key(node) == "index_add_"
        if in_place:
            self.fresh_target(node, target)
        self.sinks.append((node, target if in_place else None, value.quantity, value.weight))

    def sink(self, node, value, order=()):
        if not (isinstance(value, Slots) and isinstance(value.quantity, Dense) and value.weight is not None):
            raise self.reject(node, "the sum over each token's selected members is not of rows weighted by the "
                                    "top-k values")
        if value.order != order:
            raise self.reject(node, "rows summed over each token's slots in a permuted order (a missing inverse "
                                    "permutation)" if order == () else "rows added at the tokens of another slot order")
        if not value.quantity.members:
            raise self.reject(node, "the routed rows do not depend on the member")

    def counts(self, node):
        value = self.values.get(node.args[0])
        bins, low, high = (self.number(node, i, key, default) for i, key, default in
                           ((1, "bins", 100), (2, "min", 0), (3, "max", 0)))
        exact = low < high and torch.equal(torch.histc(torch.arange(self.members, dtype=torch.float64), bins, low,
                                                       high), torch.ones(self.members, dtype=torch.float64))
        if not (isinstance(value, Slots) and value.quantity == MEMBER and value.tokens is None) or not exact:
            raise self.reject(node, f"a histogram that does not count each of the {self.members} members' slots "
                                    "in its own bin")
        return Other("counts")

    def grouped_mm(self, node):
        rows, matrices = node.args[:2]
        value = self.values.get(rows)
        offsets = self.values.get(_argument(node, 2, "offs"))
        if offsets != Other("offsets"):
            raise self.reject(node, "grouped matmul segments that are not the cumulative member counts")
        if not (isinstance(value, Slots) and isinstance(value.quantity, Dense) and value.weight is None
                and value.tokens is None):
            raise self.reject(node, "a grouped matmul of something other than unweighted slot rows")
        if len(value.order) != 1 or value.order[0][1] != 1:
            raise self.reject(node, "grouped matmul rows that are not in member-sorted order")
        weight = matrices.args[0] if _op_key(matrices) == "transpose" and \
            {d % 3 for d in matrices.args[1:]} == {1, 2} else None
        if not self.parameter(weight) or len(self.shape(weight)) != 3 or self.shape(weight)[0] != self.members:
            raise self.reject(node, "the grouped matmul's matrices are not a (members, out, in) parameter read "
                                    "transposed")
        return Slots(Dense("grouped", weight, (value.quantity,), True), value.order)

    def bmm(self, node):
        matrices, columns = (self.values.get(arg) for arg in node.args[:2])
        if not (isinstance(matrices, Slots) and isinstance(matrices.quantity, tuple)):
            raise self.reject(node, "a batched matmul that does not apply gathered member matrices to slot rows "
                                    "(members stored (members, in, out) have no grouped rule)")
        column = columns.quantity if isinstance(columns, Slots) else None
        if not (isinstance(column, Dense) and column.kind == "op" and _op_key(column.node) == "unsqueeze"
                and self.number(column.node, 1, "dim") in (-1, 2) and columns.weight is None):
            raise self.reject(node, "gathered member matrices applied to something other than slot row columns")
        if columns.order != matrices.order or len(self.shape(node.args[1])) != 3:
            raise self.reject(node, "gathered member matrices applied to rows of another slot order or rank")
        (rows,) = (dense for _, dense in column.inputs)
        return Other("bmm", Slots(Dense("grouped", matrices.quantity[1], (rows,), True), matrices.order))

    def sum(self, node, value):
        dim, keepdim = self.number(node, 1, "dim"), self.number(node, 2, "keepdim", False)
        if not isinstance(value, Slots) or value.tokens is None or not isinstance(dim, int):
            raise self.reject(node, "a sum that is not over each token's k selected members")
        rank = len(self.shape(node.args[0]))
        if dim % rank != len(value.tokens):
            raise self.reject(node, "a sum over an axis other than each token's k selected members")
        if isinstance(value.quantity, Weight) and keepdim and rank == len(value.tokens) + 1:
            return Other("weight_sum", value)
        if keepdim:
            raise self.reject(node, "a slot sum keeping its axis")
        self.sink(node, value)
        self.sinks.append((node, None, value.quantity, value.weight))

    # ----- weights and rows ------------------------------------------------------------------------------------------
    def weight_op(self, node, key: str, source: fx.Node):
        value = self.values[source]
        weight = value.quantity
        other = next(iter(arg for arg in node.args if arg is not source), None) if len(node.args) == 2 else None
        if key in ("mul", "imul") and isinstance(other, (int, float)) and not isinstance(other, bool):
            return replace(value, quantity=replace(weight, scale=weight.scale * other))
        if key in ("mul", "imul") and isinstance(self.values.get(other), Slots):
            return self.weighted(node, other, source)
        divides = key in ("truediv", "itruediv", "div") and node.args[0] is source and not node.kwargs
        if divides and isinstance(other, (int, float)) and not isinstance(other, bool):
            return replace(value, quantity=replace(weight, scale=weight.scale / other))
        if divides and self.values.get(other) == Other("weight_sum", value):
            return replace(value, quantity=Weight(normalize=True))
        raise self.reject(node, f"{key} of the routing weights: they must be the top-k values, optionally over "
                                "their sum over the selected members and times a constant")

    def weighted(self, node, rows_node: fx.Node, weights_node: fx.Node):
        """Slot rows times their routing weights (one per row, broadcast over its features)."""
        rows, weights = self.values[rows_node], self.values[weights_node]
        if not (isinstance(rows.quantity, Dense) and rows.weight is None):
            raise self.reject(node, "routing weights multiply something other than unweighted slot rows")
        if (rows.order, rows.tokens) != (weights.order, weights.tokens):
            raise self.reject(node, "routing weights multiply rows of another slot order or layout")
        lead = self.lead(rows)
        if self.shape(node) != self.shape(rows_node) or \
                self.shape(weights_node)[len(lead):] != (1,) * (len(self.shape(node)) - len(lead)):
            raise self.reject(node, "routing weights broadcast over more than each slot's row")
        return replace(rows, weight=weights.quantity)

    def layout(self, node, value: Slots) -> Slots | None:
        """``value`` after a row-major reshape: its lead kept, (*tokens, k) flattened to slots, or slots in slot
        order split into (*tokens, k). Rows keep their features; other slot quantities have only unit trailing axes."""
        shape, before = self.shape(node), self.shape(node.args[0])
        rest = before[len(self.lead(value)):]

        def fits(candidate: Slots) -> bool:
            lead = self.lead(candidate)
            trailing = shape[len(lead):]
            return shape[:len(lead)] == lead and (trailing == rest if isinstance(value.quantity, Dense)
                                                  else all(size == 1 for size in trailing))
        if value.tokens is not None:
            return next((c for c in (value, replace(value, tokens=None)) if fits(c)), None)
        if fits(value):
            return value
        split = next((c for c in (replace(value, tokens=shape[:k]) for k in range(1, len(shape))
                                  if torch.Size(shape[:k]).numel() == self.tokens) if fits(c)), None)
        if split is not None and value.order != ():
            raise self.reject(node, "slot rows in a permuted order reshaped to (tokens, k): a missing inverse "
                                    "permutation")
        return split

    def row_wise(self, node, key: str, value: Slots):
        """A Dense slot tensor through an op that acts on each row alone: the op on the dense tensor."""
        if value.weight is not None:
            raise self.reject(node, f"{key} of weighted rows before their sum over each token's selected members")
        operands = [arg for arg in node.all_input_nodes if arg in self.values]
        if not self.certified_row_op(node, key, value):
            raise self.reject(node, f"{key} on slot rows is not certified to act on each row alone")
        values = [self.values[arg] for arg in operands]
        if any(not isinstance(other, Slots) or not isinstance(other.quantity, Dense) or other.weight is not None
               or (other.order, other.tokens) != (value.order, value.tokens) for other in values):
            raise self.reject(node, f"{key} mixes slot rows with other region values or another slot order")
        dense = [other.quantity for other in values]
        if len({d.members for d in dense}) > 1:
            raise self.reject(node, f"{key} mixes member rows with token rows")
        rank = len(self.shape(node.args[0])) - len(self.lead(value))
        outside = [arg for arg in node.all_input_nodes if arg not in self.values]
        if key in ARITHMETIC and any(len(self.shape(arg)) > rank for arg in outside):
            raise self.reject(node, f"{key} broadcasts a tensor over the slot rows")
        result = Dense("op", node, tuple(zip(operands, dense)), dense[0].members)
        if key in ("chunk", "split", "unbind"):
            return Other("chunks", replace(value, quantity=result))
        return replace(value, quantity=result)

    def certified_row_op(self, node, key: str, value: Slots) -> bool:
        """Entrywise ops, arithmetic, row maps and norms over the trailing features, splits and slices of trailing
        feature axes addressed from the end: each row alone, whatever the leading axes."""
        if node.target in ACTIVATION_FUNCTIONS or node.op == "call_method" and key in ACTIVATION_METHODS \
                or key in ARITHMETIC or node.target in ROW_WISE or key in ROW_WISE:
            return node.args[0] in self.values or key in ARITHMETIC
        if key in ("chunk", "split", "unbind", "unsqueeze"):
            dim = self.number(node, 1 if key in ("unbind", "unsqueeze") else 2, "dim", 0)
            return isinstance(dim, int) and dim < 0
        if key == "getitem":
            index = node.args[1]
            return isinstance(index, tuple) and index[:1] == (Ellipsis,) and not any(
                isinstance(item, fx.Node) for item in index)
        return False

    # ----- rewrite ---------------------------------------------------------------------------------------------------
    def rewrite(self) -> None:
        graph = self.gm.graph
        pending = list(self.values)
        for sink, target, dense, weight in self.sinks:
            with graph.inserting_before(sink):
                values = self.emit(dense, {})                     # (tokens, members, *features)
                scores = self.scores
                if self.token_shape != (self.tokens,):
                    scores = graph.call_method("reshape", (scores, self.tokens, self.members))
                routed = graph.call_function(route, (scores, values, self.k),
                                             {"normalize": weight.normalize, "scale": weight.scale})
                if self.shape(sink)[0] != self.tokens:              # a sum in the (*tokens, k) layout
                    routed = graph.call_method("reshape", (routed, *self.shape(sink)))
            sink.replace_all_uses_with(routed)
            pending += sink.all_input_nodes
            graph.erase_node(sink)
            if target is not None:
                target.replace_all_uses_with(routed)
        self.erase_dead(pending)

    def emit(self, dense: Dense, emitted: dict) -> fx.Node:
        if dense not in emitted:
            if dense.kind == "input":
                emitted[dense] = dense.node
            elif dense.kind == "grouped":
                (rows,) = dense.inputs
                emitted[dense] = self.gm.graph.call_function(
                    grouped_linear, (self.emit(rows, emitted), dense.node), {"batched": rows.members})
            else:
                inputs = {node: self.emit(operand, emitted) for node, operand in dense.inputs}
                emitted[dense] = self.gm.graph.node_copy(dense.node, lambda node: inputs.get(node, node))
        return emitted[dense]

    def erase_dead(self, pending: list[fx.Node]) -> None:
        """Erase the region's nodes (and the inputs only they read) once nothing reads them."""
        erased = set()
        while pending:
            node = pending.pop()
            if node in erased or node.users or node.op in ("placeholder", "output") or \
                    node.is_impure() and node not in self.values:
                continue
            pending += node.all_input_nodes
            self.gm.graph.erase_node(node)
            erased.add(node)


def canonical_routes(gm: fx.GraphModule, record) -> bool:
    """Rewrite each top-k dispatch to `route` over dense member evaluations (module docstring). Returns whether it
    rewrote."""
    regions = [_Region(gm, record, node) for node in gm.graph.nodes if _op_key(node) == "topk"]
    for region in regions:
        region.run()
    for region in regions:
        region.rewrite()
    if regions:
        gm.recompile()
    return bool(regions)
