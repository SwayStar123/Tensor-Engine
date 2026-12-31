"""Top-k dispatch written with index ops (e.g. transformers' gathered-matrix experts), rewritten to dense member
evaluations (`grouped_linear`) and the `route` primitive.

A top-k over the scores' last axis (the members) gives each token t k slots s = t k + j: token t(s) = s // k, member
e(s) = indices[t, j], weight w(s) = values[t, j] or the scores gathered there (over eps plus the selected weights' sum:
normalize; times a constant: scale). The ranked tensor may be the scores plus a fixed selection bias, masked by a mask
certified empty (`_Region.empty`, e.g. a group-limited selection over one group). Each tensor derived from the
selection is certified as a slot tensor: row r holds a slot quantity at slot p(r), p a composition of sort permutations
and their inverses. Rows gathered from tokens through row-wise ops and member matrices W[e(p(r))] hold f(x_t; theta_e);
weighted by w and summed over each token's k slots they are route(scores, f(x; theta) for every member, k), which the
rewrite evaluates densely (checked against the module by the trace's graph check). A region the index algebra cannot
certify rejects, an op with no known semantics on slot rows (e.g. a library's grouped matmul) included.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from .errors import FrontendError
from .fx_rewrites import inherit_meta
from .fx_ops import (ACTIVATION_FUNCTIONS, ACTIVATION_METHODS, ARITHMETIC, IDENTITY_METHODS, VALUE_FREE, decided_on,
                     fixed_extent, identity_root, node_argument, op_key, size_read)
from .primitives.grouped import grouped_linear
from .primitives.route import route

SLOT, TOKEN, MEMBER = "slot index", "token", "member"
NEW_TENSORS = VALUE_FREE | {"empty", "empty_like", "new_empty", "zeros", "ones", "full"}
ZEROS = {"zeros", "zeros_like", "new_zeros"}
RESHAPES = {"reshape", "view", "flatten"}
SHAPES = RESHAPES | {"unsqueeze"}
ROW_ARITHMETIC = ARITHMETIC | {"iadd", "sub", "isub", "imul", "itruediv"}
EXPERT_CHOICE = ("expert-choice routing (a top-k over the token axis per expert: each expert selects its tokens) "
                 "needs a routing rule the engine does not have; its dispatch rule (`route`) covers token choice only "
                 "(a top-k over each token's experts, the router's output axis)")
NOT_ROUTING = ("a top-k off a linear map's output axis is no token-choice dispatch (the largest scores over a router's "
               "members) and is not recognised as expert-choice routing (looked for: a selection over a token axis "
               "whose result, through ops that keep its entries, gates or gathers a parameterised map of the router's "
               "input); no primitive models it (e.g. k-max pooling, token pruning)")


@dataclass(frozen=True)
class Weight:
    """A slot's routing weight: its score, over ``eps`` plus the selected scores' sum (``normalize``), times
    ``scale``."""
    normalize: bool = False
    scale: float = 1.0
    eps: float = 0.0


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
    """A region value that is not a slot tensor: ``kind`` topk, sort, weight_sum (``of`` the summed weights' Slots, plus
    ``eps``), fresh, chunks (a tuple of row-wise slices, ``of`` their Slots) or bmm (``of`` the Slots its squeeze
    gives)."""
    kind: str
    of: object = None
    eps: float = 0.0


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


def tensor_input(node):
    """The tensor a call reads (a method's ``self``, a function's first positional or ``input`` keyword)."""
    return node_argument(node, "input", 0)


def matmul_operands(node) -> tuple:
    """A ``bmm`` or ``matmul`` call's operands, whichever way they are passed."""
    return tensor_input(node), node_argument(node, "mat2" if op_key(node) == "bmm" else "other", 1)


def _single(index):
    """An index, unwrapped from a one-element index tuple."""
    return index[0] if isinstance(index, (tuple, list)) and len(index) == 1 else index


def router_axis(node: fx.Node, dim: int, rank: int) -> tuple[fx.Node, bool] | None:
    """The linear map ``node`` (of ``rank`` axes) follows back to through axis permutations and ops that keep every
    axis (softmax, activations, casts), and whether axis ``dim`` is its output axis (the members); None where they
    reach none."""
    while isinstance(node, fx.Node):
        key = op_key(node)
        if key == "linear" or node.op == "call_module" and isinstance(
                node.graph.owning_module.get_submodule(node.target), nn.Linear):
            return node, dim == rank - 1
        if key in ("t", "transpose", "swapaxes"):
            a, b = (0, 1) if key == "t" else (node_argument(node, f"dim{k}", k + 1) % rank for k in (0, 1))
            dim = b if dim == a else a if dim == b else dim
        elif key == "permute":
            order = node_argument(node, "dims", 1)
            dim = (order if isinstance(order, (tuple, list)) else node.args[1:])[dim] % rank
        elif not (key in ("softmax", "log_softmax") or node.target in ACTIVATION_FUNCTIONS
                  or node.op == "call_method" and (key in ACTIVATION_METHODS or key in IDENTITY_METHODS)):
            return None
        node = tensor_input(node)
    return None


def off_members(selection: fx.Node, record) -> tuple[fx.Node, int] | None:
    """``(linear, dim)`` where a top-k, sort or argsort selects over axis ``dim`` of a linear map's output that is not
    its output axis (`router_axis`): no token-choice dispatch."""
    source = tensor_input(selection)
    rank = record[source.name].dim()
    dim = node_argument(selection, "dim", 2 if op_key(selection) == "topk" else 1, -1)
    dim = (decided_on(dim, record) if isinstance(dim, fx.Node) else dim) % rank
    found = router_axis(source, dim, rank)
    return (found[0], dim) if found and not found[1] else None


# ops through which a selection's result keeps its selected entries aligned (per-entry maps, axis moves, slices,
# broadcasts; no reduction), and those by which it gates or gathers another tensor
SELECTION_KEEPS = IDENTITY_METHODS | SHAPES | ROW_ARITHMETIC | {
    "getitem", "getattr", "t", "transpose", "permute", "expand", "expand_as", "squeeze", "narrow", "select",
    "ge", "gt", "le", "lt", "eq", "ne", "where", "masked_fill", "scatter", "gather", "one_hot", "neg", "log",
    "rsqrt", "pow", "softmax", "log_softmax"}
GATES = {"mul", "getitem", "gather", "index_select", "index_add", "index_add_", "scatter_add", "scatter_add_",
         "matmul", "bmm", "mm"}


def _forward(starts, stop) -> set:
    """The nodes reachable from ``starts`` through users, ``stop``'s nodes excluded."""
    reached, pending = set(), list(starts)
    while pending:
        node = pending.pop()
        if node not in reached and not stop(node):
            reached.add(node)
            pending += node.users
    return reached


def routes_experts(selection: fx.Node, router: fx.Node) -> bool:
    """Whether ``selection``'s result, through ops that keep its entries (`SELECTION_KEEPS`), gates or gathers
    (`GATES`) an expert computation: a parameterised map of the router's input (not the input itself) that does not
    read the router, or a computation on its result. Routing evidence."""
    gm = router.graph.owning_module
    parameters = dict(gm.named_parameters())
    source = tensor_input(router)
    data = _forward([source], lambda node: node is router or size_read(node) or op_key(node) in VALUE_FREE)
    weights = _forward([node for node in gm.graph.nodes if node.op == "get_attr" and node.target in parameters],
                       lambda node: node in data)
    experts = _forward([node for node in data - {source} if set(node.all_input_nodes) & weights
                        or node.op == "call_module" and any(True for _ in gm.get_submodule(node.target).parameters())],
                       lambda node: node not in data)
    pending, seen = [selection], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        for user in node.users:
            if op_key(user) in GATES and experts & set(user.all_input_nodes) - {node}:
                return True
            if op_key(user) in SELECTION_KEEPS or user.target in ACTIVATION_FUNCTIONS or \
                    user.op == "call_method" and op_key(user) in ACTIVATION_METHODS:
                pending.append(user)
    return False


class _Region:
    """The slot tensors a top-k node's selection reaches (`Slots` per node), its weighted slot sums (``sinks``) and
    the nodes the rewrite replaces."""

    def __init__(self, gm: fx.GraphModule, record, topk: fx.Node):
        self.gm, self.record, self.topk = gm, record, topk
        scores = tensor_input(topk)
        shape = record[scores.name].shape
        rank = len(shape)
        self.position = {node: i for i, node in enumerate(gm.graph.nodes)}
        self.k = self.number(topk, 1, "k")
        if self.number(topk, 2, "dim", -1) % rank != rank - 1 or not self.number(topk, 3, "largest", True):
            raise FrontendError(f"{topk.name}: a dispatch selects the largest scores over their last axis (the "
                                "members)")
        self.members, self.token_shape = shape[-1], tuple(shape[:-1])
        self.tokens = shape[:-1].numel()
        self.slots = self.tokens * self.k
        self.owned: set[fx.Node] = set()        # selection nodes the rewrite removes with the region (`selection`)
        self.scores, self.bias = self.selection(scores)
        self.values: dict[fx.Node, object] = {topk: Other("topk")}
        self.adopted: set[fx.Node] = set()             # repeated token rows (`adopt`)
        # (sum, mutated target, rows, weight, the sum's token layout)
        self.sinks: list[tuple[fx.Node, fx.Node | None, Dense, Weight, tuple]] = []

    def number(self, node: fx.Node, index: int, key: str, default=None):
        """A non-tensor argument as this build executed it (a size read from a shape is a node)."""
        value = node_argument(node, key, index, default)
        return decided_on(value, self.record) if isinstance(value, fx.Node) else value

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

    # ----- the selection: what the top-k ranks ----------------------------------------------------------------------
    def selection(self, ranked: fx.Node) -> tuple[fx.Node, fx.Node | None]:
        """The scores the top-k ranks and their selection bias (None: none), through a mask certified empty (it fills
        nothing, whatever the fill) and, where only the indices are read, a ``detach`` (`ranking`)."""
        ranked = self.ranking(ranked, self.topk)
        if op_key(ranked) == "masked_fill":
            if not self.empty(node_argument(ranked, "mask", 1)):
                raise self.reject(ranked, "a selection restricted to the members a mask allows has no route rule; a "
                                          "mask is read as allowing every member only where it is a top-k of literal "
                                          "k over an axis of that fixed extent, scattered into zeros (e.g. a "
                                          "group-limited top-k over every group)")
            self.owned.add(ranked)
            ranked = self.ranking(tensor_input(ranked), ranked)
        if op_key(ranked) != "add" or ranked.kwargs or len(ranked.args) != 2:
            return ranked, None
        for scores, bias in (ranked.args, ranked.args[::-1]):
            root = identity_root(bias)
            if isinstance(root, fx.Node) and root.op == "get_attr" and isinstance(scores, fx.Node) \
                    and self.shape(scores) == self.shape(ranked) and set(self.shape(bias)[:-1]) <= {1} \
                    and self.shape(bias)[-1:] == (self.members,):
                if self.parameter(root):
                    raise self.reject(ranked, "a selection bias that is a module parameter: the route's bias is a "
                                              "buffer it loads and never trains")
                self.owned.add(ranked)
                return self.ranking(scores, ranked), bias
        return ranked, None

    def ranking(self, node: fx.Node, reader: fx.Node) -> fx.Node:
        """``node`` past each ``detach`` only ``reader`` reads, where nothing reads the top-k values: indices carry no
        gradient. Read values, or a detached tensor read elsewhere, keep the gradient-free router."""
        values = any(user.users and op_key(user) in ("getitem", "getattr") and user.args[1] in (0, "values")
                     for user in self.topk.users)
        while not values and op_key(node) == "detach" and set(node.users) == {reader}:
            self.owned.add(node)
            node, reader = tensor_input(node), node
        return node

    def empty(self, mask) -> bool:
        """Whether ``mask`` is false everywhere whatever the input and its shape: the negation of a `full` one, false
        everywhere as recorded (a cast or the target's dtype may zero the scattered constant)."""
        if op_key(mask) in ("invert", "logical_not", "bitwise_not") and self.full(tensor_input(mask)) \
                and not decided_on(mask, self.record).any():
            self.owned.add(mask)
            return True
        return False

    def full(self, node) -> bool:
        """Whether ``node`` is nonzero everywhere whatever the input, through casts and views: fresh zeros whose one
        write scatters a nonzero constant at the indices of a top-k selecting every entry along the scattered axis."""
        key = op_key(node)
        if key in IDENTITY_METHODS | SHAPES | {"bool", "expand"}:
            ok = self.full(tensor_input(node))
        elif key in ZEROS:              # every write to its storage, through any view (`frontend._Recorder`)
            held = self.record.held(node.name)
            writes = [other for other in self.gm.graph.nodes if other.meta.get("writes", frozenset()) & held]
            ok = len(writes) == 1 and self.scatters_everywhere(writes[0], node)
        else:
            ok = False
        if ok:
            self.owned.add(node)
        return ok

    def scatters_everywhere(self, write: fx.Node, target: fx.Node) -> bool:
        """Whether ``write`` is ``target.scatter_(dim, topk(..., k).indices, c)``, c a nonzero constant, k a literal
        equal to the axis' extent at every input shape (`fixed_extent`), the indices (a permutation of the axis)
        unwritten."""
        index, value = node_argument(write, "index", 2), node_argument(write, "value", 3)
        if op_key(write) != "scatter_" or tensor_input(write) is not target or "reduce" in write.kwargs \
                or not isinstance(value, (int, float)) or isinstance(value, bool) or value == 0 \
                or op_key(index) not in ("getitem", "getattr") or index.args[1] not in (1, "indices"):
            return False
        selector, rank, dim = index.args[0], len(self.shape(target)), node_argument(write, "dim", 1)
        if op_key(selector) != "topk" or self.shape(tensor_input(selector)) != self.shape(target):
            return False
        over, k = node_argument(selector, "dim", 2, -1), node_argument(selector, "k", 1)
        if any(type(number) is not int for number in (dim, over, k)) or over % rank != dim % rank \
                or k != self.shape(target)[dim] or not fixed_extent(target, dim, self.record) \
                or any(node.meta.get("writes", frozenset()) & self.record.held(index.name)
                       for node in self.gm.graph.nodes):
            return False
        self.fresh_target(write, target)
        self.owned |= {write, index}
        return True

    def unread_write(self, node, gone) -> bool:
        """Whether ``node`` is a certified in-place write (`full`) whose target nothing but ``gone`` reads."""
        return node in self.owned and op_key(node) == "scatter_" and not node.users and all(
            user is node or user in gone for user in tensor_input(node).users)

    def helpers(self) -> set[fx.Node]:
        """The other top-k nodes nothing reads once this region's selection is removed (e.g. a group selection's)."""
        dead = {self.topk}
        for node in reversed(self.gm.graph.nodes):
            if node.users and all(user in dead for user in node.users) or self.unread_write(node, dead):
                dead.add(node)
        return {node for node in dead if op_key(node) == "topk"} - {self.topk}

    def run(self) -> None:
        for node in list(self.gm.graph.nodes):
            if node is self.topk or size_read(node):
                continue
            region = [arg for arg in node.all_input_nodes if arg in self.values]
            if region and node not in self.adopted and all(arg in self.adopted for arg in region):
                raise self.reject(node, "rows repeated for this dispatch are also read without its selection (e.g. "
                                        "shared with another top-k's dispatch)")
            if region:
                for arg in node.all_input_nodes:
                    self.adopt(arg)
                value = self.transfer(node)
                if value is not None:                   # None: a weighted slot sum, read as the routed output
                    self.values[node] = value
        if not self.sinks:
            raise self.reject(self.topk, "the selection reaches no weighted sum over each token's k selected members")

    def adopt(self, node) -> bool:
        """Whether ``node``, read with this selection's slot tensors, is one too: ``x.repeat_interleave(k, dim=0)`` of
        a tensor with one row per token (row s holds x[t(s)]), possibly cast or unsqueezed."""
        if node in self.values:
            return True
        key = op_key(node)
        if key == "repeat_interleave":
            repeats = self.number(node, 1, "repeats")
            if isinstance(repeats, int) and repeats == self.k and self.number(node, 2, "dim") == 0 \
                    and self.shape(tensor_input(node))[0] == self.tokens:
                self.values[node] = Slots(Dense("input", tensor_input(node)))
                self.adopted.add(node)
                return True
        if node.op == "call_method" and key in IDENTITY_METHODS | {"unsqueeze"} and self.adopt(node.args[0]):
            self.values[node] = self.transfer(node)
            self.adopted.add(node)
            return True
        return False

    # ----- transfer: each node reading a region value ----------------------------------------------------------------
    def transfer(self, node: fx.Node):
        if node.op == "output":
            raise self.reject(node, "the module returns a value of the dispatch itself")
        key = op_key(node) or str(node.target)
        source = next(arg for arg in node.all_input_nodes if arg in self.values)
        first = self.values.get(tensor_input(node))
        if key in ("getitem", "getattr") and isinstance(first, Other):
            return self.item(node, first)
        if node.op == "call_method" and key in IDENTITY_METHODS:
            if first is None:
                raise self.reject(node, f"{key} reads a value of the dispatch only as its argument (its dtype or "
                                        "device), which the rewrite does not track")
            if self.record[node.args[0].name].is_floating_point() and not self.record[node.name].is_floating_point():
                raise self.reject(node, "a cast of floating slot values to integers")
            return first
        if key in NEW_TENSORS:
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
        if key in ("bmm", "matmul"):
            return self.bmm(node)
        if key == "squeeze" and isinstance(first, Other) and first.kind == "bmm" \
                and self.number(node, 1, "dim") in (-1, 2):
            return first.of
        if key == "sum":
            return self.sum(node, first)
        if key == "add" and isinstance(first, Other) and first.kind == "weight_sum":
            return self.offset_sum(node, first)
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
            return self.row_wise(node, key, source)
        raise self.reject(node, f"{key} of the {self.describe(node)} has no known semantics in the index algebra")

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
        if value.kind == "topk" and index == 0 and self.bias is not None:
            raise self.reject(node, "the top-k values of scores plus a selection bias weigh the members (route weighs "
                                    "them by the scores)")
        if value.kind == "topk" and index in (0, 1):
            return Slots(Weight() if index == 0 else MEMBER, tokens=self.token_shape)
        if value.kind == "sort" and index in (0, 1):
            return Slots(MEMBER if index == 0 else SLOT, ((value.of, 1),))
        if value.kind == "chunks" and isinstance(index, int):
            dense = Dense("op", node, ((node.args[0], value.of.quantity),), value.of.quantity.members)
            return replace(value.of, quantity=dense)
        raise self.reject(node, f"item {index!r} of a {value.kind} is not certified")

    def sort(self, node, key: str):
        value = self.values.get(tensor_input(node))
        if self.number(node, 2, "descending", False):
            raise self.reject(node, "a descending sort")
        if self.shape(tensor_input(node)) != (self.slots,) or not isinstance(value, Slots) or value.weight is not None:
            raise self.reject(node, "a sort of something other than the flat slot quantities")
        if value.quantity == MEMBER and value.order == () and value.tokens is None:
            return Other("sort", node) if key == "sort" else Slots(SLOT, ((node, 1),))
        if value.quantity == SLOT and key == "argsort":          # a permutation's argsort is its inverse
            return Slots(SLOT, _inverse(value.order))
        raise self.reject(node, f"a {key} of the {self.describe(node)} in a permuted order")

    def token_of(self, node):
        value = self.values.get(tensor_input(node))
        if not (isinstance(value, Slots) and value.quantity == SLOT and self.number(node, 1, "other") == self.k):
            raise self.reject(node, f"only slot indices floor-divided by k = {self.k} are tokens")
        return replace(value, quantity=TOKEN)

    def indexed(self, index) -> bool:
        """``index`` reads a region tensor (alone or as a one-element index tuple)."""
        index = _single(index)
        return isinstance(index, fx.Node) and index in self.values

    def index(self, node: fx.Node, index):
        """The Slots a gather or scatter indexes axis 0 by."""
        index = _single(index)
        value = self.values.get(index) if isinstance(index, fx.Node) else None
        if not isinstance(value, Slots) or value.tokens is not None or not isinstance(value.quantity, str):
            raise self.reject(node, "an index into a region tensor that is not a flat slot index, token or member")
        return value

    def gathered_weights(self, node):
        """``scores.gather(-1, indices)`` of the tensor top-k selected from: its top-k values."""
        index = self.values.get(node_argument(node, "index", 2))
        rank = len(self.token_shape) + 1
        if index != Slots(MEMBER, tokens=self.token_shape) or self.number(node, 1, "dim") % rank != rank - 1:
            raise self.reject(node, "a gather that is not of each token's scores at its selected members")
        if identity_root(tensor_input(node)) is not identity_root(self.scores):
            raise self.reject(node, "routing weights gathered from a tensor other than the scores top-k ranks (up to "
                                    "a fixed selection bias)")
        return Slots(Weight(), tokens=self.token_shape)

    def gather(self, node):
        source = tensor_input(node)
        if op_key(node) == "index_select" and self.number(node, 1, "dim") != 0:
            raise self.reject(node, "index_select along an axis other than the rows")
        index = self.index(node, node.args[1] if op_key(node) == "getitem" else node_argument(node, "index", 2))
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
        index = self.index(node, index)
        if index.quantity != SLOT:
            raise self.reject(node, f"a scatter at {index.quantity} indices, not a slot permutation")
        order = index.order
        value = self.values.get(source) if isinstance(source, fx.Node) else None
        if value is None and isinstance(source, fx.Node) and op_key(source) == "arange" and \
                torch.equal(decided_on(source, self.record), torch.arange(self.slots)):
            value = Slots(SLOT)
        if not isinstance(value, Slots) or value.tokens is not None:
            raise self.reject(node, "a scatter of something other than flat slot rows")
        if op_key(target) not in NEW_TENSORS or self.shape(target) != self.shape(source):
            raise self.reject(node, "a scatter into a tensor that is not a fresh one of the scattered shape")
        self.fresh_target(node, target)
        self.values[target] = replace(value, order=_compose(value.order, _inverse(order)))
        return Other("fresh")

    def fresh_target(self, node, target):
        """The mutated tensor is read only after ``node``, its one mutation."""
        if any(user is not node and self.position[user] < self.position[node] for user in target.users):
            raise self.reject(node, f"{target.name} is read before every entry is written")

    def index_add(self, node):
        target, index, source = tensor_input(node), node_argument(node, "index", 2), node_argument(node, "source", 3)
        dim = self.number(node, 1, "dim")
        tokens = self.index(node, index)
        value = self.values.get(source)
        if dim != 0 or tokens.quantity != TOKEN or node.kwargs.get("alpha", 1) != 1 or \
                isinstance(value, Slots) and value.tokens is not None:
            raise self.reject(node, "an index_add that is not of flat slot rows at each slot's token")
        self.sink(node, value, order=tokens.order)
        if op_key(target) not in ZEROS or self.shape(target) != (self.tokens,) + self.shape(source)[1:]:
            raise self.reject(node, "an index_add into a tensor that is not fresh zeros with one row per token")
        self.fresh_target(node, target)
        self.sinks.append((node, target if op_key(node) == "index_add_" else None, value.quantity, value.weight,
                           (self.tokens,)))

    def sink(self, node, value, order=()):
        if not (isinstance(value, Slots) and isinstance(value.quantity, Dense) and value.weight is not None):
            raise self.reject(node, "the sum over each token's selected members is not of rows weighted by the "
                                    "top-k values")
        if value.order != order:
            raise self.reject(node, "rows summed over each token's slots in a permuted order (a missing inverse "
                                    "permutation)" if order == () else "rows added at the tokens of another slot order")
        if not value.quantity.members:
            raise self.reject(node, "the routed rows do not depend on the member")

    def bmm(self, node):
        operands = matmul_operands(node)
        matrices, columns = (self.values.get(arg) for arg in operands)
        if not (isinstance(matrices, Slots) and isinstance(matrices.quantity, tuple)):
            raise self.reject(node, "a batched matmul that does not apply gathered member matrices to slot rows "
                                    "(members stored (members, in, out) have no grouped rule)")
        column = columns.quantity if isinstance(columns, Slots) else None
        if not (isinstance(column, Dense) and column.kind == "op" and op_key(column.node) == "unsqueeze"
                and self.number(column.node, 1, "dim") in (-1, 2) and columns.weight is None):
            raise self.reject(node, "gathered member matrices applied to something other than slot row columns")
        if columns.order != matrices.order or len(self.shape(operands[1])) != 3:
            raise self.reject(node, "gathered member matrices applied to rows of another slot order or rank")
        (rows,) = (dense for _, dense in column.inputs)
        return Other("bmm", Slots(Dense("grouped", matrices.quantity[1], (rows,), True), matrices.order))

    def sum(self, node, value):
        dim, keepdim = self.number(node, 1, "dim"), self.number(node, 2, "keepdim", False)
        if not isinstance(value, Slots) or value.tokens is None or not isinstance(dim, int):
            raise self.reject(node, "a sum that is not over each token's k selected members")
        rank = len(self.shape(tensor_input(node)))
        if dim % rank != len(value.tokens):
            raise self.reject(node, "a sum over an axis other than each token's k selected members")
        if isinstance(value.quantity, Weight) and keepdim and rank == len(value.tokens) + 1:
            return Other("weight_sum", value)
        if keepdim:
            raise self.reject(node, "a slot sum keeping its axis")
        if value.tokens not in ((self.tokens,), self.token_shape):
            raise self.reject(node, f"a slot sum in the token layout {value.tokens}, neither the scores' "
                                    f"{self.token_shape} nor flat")
        self.sink(node, value)
        self.sinks.append((node, None, value.quantity, value.weight, value.tokens))
        return None

    def offset_sum(self, node, total: Other):
        """The selected weights' sum plus a constant eps >= 0 (a normaliser's guard)."""
        eps = node_argument(node, "other", 1)
        if node.kwargs.keys() - {"input", "other"} or not isinstance(eps, (int, float)) or isinstance(eps, bool) \
                or eps < 0:
            raise self.reject(node, "the selected weights' sum plus something other than a constant eps >= 0")
        return replace(total, eps=total.eps + eps)

    # ----- weights and rows ------------------------------------------------------------------------------------------
    def weight_op(self, node, key: str, source: fx.Node):
        value = self.values[source]
        weight = value.quantity
        left, right = tensor_input(node), node_argument(node, "other", 1)
        other = right if left is source else left if right is source else None
        plain = node.kwargs.keys() <= {"input", "other"}                  # no rounding mode
        number = isinstance(other, (int, float)) and not isinstance(other, bool)
        if plain and key in ("mul", "imul") and number:
            return replace(value, quantity=replace(weight, scale=weight.scale * other))
        if plain and key in ("mul", "imul") and isinstance(self.values.get(other), Slots):
            return self.weighted(node, other, source)
        divides = plain and key in ("truediv", "itruediv", "div") and left is source
        if divides and number and other == 0:
            raise self.reject(node, "a division of the routing weights by zero")
        if divides and number:
            return replace(value, quantity=replace(weight, scale=weight.scale / other))
        total = self.values.get(other)
        if divides and isinstance(total, Other) and total.kind == "weight_sum" and total.of == value:
            if weight.scale == 0 or total.eps and weight.scale < 0:        # 0 / 0, or an eps of the wrong sign
                raise self.reject(node, "routing weights scaled by zero, or by a negative constant under an eps, "
                                        "before their normaliser")
            if not weight.normalize:                    # (c s) / (c S + eps) = s / (S + eps / c)
                return replace(value, quantity=Weight(normalize=True, eps=total.eps / weight.scale))
            # w = c s / (S + d) sums to c S / (S + d): w / (sum + eps) = c / (c + eps) s / (S + d eps / (c + eps))
            shrunk = weight.scale + total.eps
            return replace(value, quantity=Weight(normalize=True, scale=weight.scale / shrunk,
                                                  eps=weight.eps * total.eps / shrunk))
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
        shape, before = self.shape(node), self.shape(tensor_input(node))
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

    def row_wise(self, node, key: str, source: fx.Node):
        """A Dense slot tensor through an op that acts on each row alone: the op on the dense tensor."""
        value = self.values[source]
        if value.weight is not None:
            raise self.reject(node, f"{key} of weighted rows before their sum over each token's selected members")
        if key == "unsqueeze" and self.applied_from_the_left(node):
            raise self.reject(node, "gathered member matrices applied to the rows from the right (rows @ matrix): the "
                                    "experts are stored (members, in, out) (transformers' is_transposed), which has "
                                    "no grouped rule")
        operands = [arg for arg in node.all_input_nodes if arg in self.values]
        rank = len(self.shape(source)) - len(self.lead(value))          # the rows' feature axes
        if not self.certified_row_op(node, key, rank):
            raise self.reject(node, f"{key} has no known per-row semantics on slot rows")
        values = [self.values[arg] for arg in operands]
        if any(not isinstance(other, Slots) or not isinstance(other.quantity, Dense) or other.weight is not None
               or (other.order, other.tokens) != (value.order, value.tokens) for other in values):
            raise self.reject(node, f"{key} mixes slot rows with other region values or another slot order")
        if any(len(self.shape(arg)) != len(self.shape(source)) for arg in operands):
            raise self.reject(node, f"{key} broadcasts slot rows of different ranks against each other")
        dense = [other.quantity for other in values]
        if len({d.members for d in dense}) > 1:
            raise self.reject(node, f"{key} mixes member rows with token rows")
        outside = [arg for arg in node.all_input_nodes if arg not in self.values]
        if key in ROW_ARITHMETIC and any(len(self.shape(arg)) > rank for arg in outside):
            raise self.reject(node, f"{key} broadcasts a tensor over the slot rows")
        result = Dense("op", node, tuple(zip(operands, dense)), dense[0].members)
        if key in ("chunk", "split", "unbind"):
            return Other("chunks", replace(value, quantity=result))
        return replace(value, quantity=result)

    def applied_from_the_left(self, node) -> bool:
        """Whether every use of ``node`` is a batched matmul with gathered member matrices as its right operand."""
        def gathered(user) -> bool:
            matrices = self.values.get(matmul_operands(user)[1])
            return isinstance(matrices, Slots) and isinstance(matrices.quantity, tuple)
        return bool(node.users) and all(
            op_key(user) in ("bmm", "matmul") and tensor_input(user) is node and gathered(user)
            for user in node.users)

    def certified_row_op(self, node, key: str, rank: int) -> bool:
        """Entrywise ops, arithmetic, row maps of the rows alone and norms over at most their ``rank`` feature axes,
        splits and slices of feature axes addressed from the end: each row alone, whatever the leading axes."""
        if key in ROW_ARITHMETIC:
            return True
        operands = []
        fx.map_arg((node.args, node.kwargs), operands.append)
        alone = [arg for arg in operands if arg in self.values] == [tensor_input(node)]
        if node.target in ACTIVATION_FUNCTIONS or node.op == "call_method" and key in ACTIVATION_METHODS \
                or node.target is F.linear or key == "neg":
            return alone
        if node.target in (F.rms_norm, F.layer_norm):
            return alone and len(self.number(node, 1, "normalized_shape")) <= rank
        if key in ("chunk", "split", "unbind", "unsqueeze"):
            dim = self.number(node, 1 if key in ("unbind", "unsqueeze") else 2, "dim", 0)
            return isinstance(dim, int) and -(rank + (key == "unsqueeze")) <= dim < 0
        if key == "getitem":
            index = node.args[1]
            items = [item for item in index[1:] if item is not None] if isinstance(index, tuple) else []
            return isinstance(index, tuple) and index[:1] == (Ellipsis,) and len(items) <= rank and not any(
                isinstance(item, fx.Node) or item is Ellipsis for item in items)
        return False

    # ----- rewrite ---------------------------------------------------------------------------------------------------
    def rewrite(self, replaced: dict) -> None:
        """Replace each weighted slot sum by its route; ``replaced`` maps an earlier region's sums (and mutated
        targets) to their routes, which this region's recorded inputs may still name."""
        graph = self.gm.graph
        pending = [*self.values, *self.owned]
        for sink, target, dense, weight, layout in self.sinks:
            existing = set(graph.nodes)
            with graph.inserting_before(sink):
                emitted = {}
                values = self.emit(dense, emitted, replaced)      # (tokens, members, *features)
                scores = replaced.get(self.scores, self.scores)
                if self.token_shape != (self.tokens,):
                    scores = graph.call_method("reshape", (scores, self.tokens, self.members))
                options = {"normalize": weight.normalize, "scale": weight.scale}
                if self.bias is not None:       # broadcast over the tokens as written, e.g. (1, 1, members)
                    options["bias"] = graph.call_method("reshape", (self.bias, self.members))
                options |= {"eps": weight.eps} if weight.eps else {}
                routed = graph.call_function(route, (scores, values, self.k), options)
                if layout != (self.tokens,):                       # a sum in another (*tokens, k) layout
                    routed = graph.call_method("reshape", (routed, *self.shape(sink)))
            copies = {node for part, node in emitted.items() if part.kind not in ("input", "grouped")}
            inherit_meta(sink, [n for n in graph.nodes if n not in existing | copies])   # a copy keeps its original's
            sink.replace_all_uses_with(routed)
            pending += sink.all_input_nodes
            graph.erase_node(sink)
            replaced[sink] = routed
            if target is not None:
                target.replace_all_uses_with(routed)
                replaced[target] = routed
        erased = self.erase_dead(pending)
        survivor = next((node for node in self.values if node not in erased), None)
        if survivor is not None:
            raise self.reject(survivor, f"{survivor.name} is also read outside the dispatch (e.g. by a shape query), "
                                        "which the rewrite to a route removes")

    def emit(self, dense: Dense, emitted: dict, replaced: dict) -> fx.Node:
        if dense not in emitted:
            if dense.kind == "input":
                emitted[dense] = replaced.get(dense.node, dense.node)
            elif dense.kind == "grouped":
                (rows,) = dense.inputs
                emitted[dense] = self.gm.graph.call_function(
                    grouped_linear, (self.emit(rows, emitted, replaced), dense.node), {"batched": rows.members})
            else:
                inputs = {node: self.emit(operand, emitted, replaced) for node, operand in dense.inputs}
                emitted[dense] = self.gm.graph.node_copy(dense.node, lambda node: inputs.get(node, node))
        return emitted[dense]

    def erase_dead(self, pending: list[fx.Node]) -> set[fx.Node]:
        """Erase the region's nodes (and the inputs only they read) once nothing reads them; returns the erased."""
        erased = set()
        while pending:
            node = pending.pop()
            if node in erased or node.users or node.op in ("placeholder", "output") or \
                    node.is_impure() and node not in self.values and not self.unread_write(node, ()):
                continue
            pending += [*node.all_input_nodes, *(user for arg in node.all_input_nodes for user in arg.users
                                                 if user in self.owned)]
            self.gm.graph.erase_node(node)
            erased.add(node)
        return erased


def canonical_routes(gm: fx.GraphModule, record) -> bool:
    """Rewrite each top-k dispatch to `route` over dense member evaluations (module docstring). Returns whether it
    rewrote."""
    regions: list[_Region] = []
    helpers: set[fx.Node] = set()           # a later selection's (`_Region.helpers`), visited first
    for node in reversed([node for node in gm.graph.nodes if op_key(node) == "topk"]):
        if node not in helpers and not off_members(node, record):          # the frontend refuses the others
            regions.insert(0, _Region(gm, record, node))
            helpers |= regions[0].helpers()
    for region in regions:
        region.run()
    replaced: dict = {}
    for region in regions:
        region.rewrite(replaced)
    if regions:
        gm.recompile()
    return bool(regions)
