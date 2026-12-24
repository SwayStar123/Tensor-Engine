"""Reading fx nodes: an op's name whatever its spelling, its arguments by keyword or position, the in-place writes a
recorded run makes, and the op sets the frontend and the top-k dispatch rewrite share."""
from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.fx as fx
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

from .activations import traced_functions, traced_methods

ACTIVATION_FUNCTIONS = traced_functions()
ACTIVATION_METHODS = traced_methods()
VALUE_FREE = {"new_ones", "new_zeros", "new_full", "ones_like", "zeros_like", "full_like"}
SUBTRACTIONS = {"sub", "subtract", "rsub"}
ARITHMETIC = {"add", "mul", "truediv", "div", *SUBTRACTIONS}
IDENTITY_METHODS = {"contiguous", "float", "to", "type", "type_as", "clone"}
SHAPE_READS = {"size", "dim", "numel", "sym_size", "sym_size.int"}       # metadata reads: no values flow through
METADATA_ATTRIBUTES = {"shape", "dtype", "device", "ndim", "layout"}
# augmented assignment (``v += 1``), as Dynamo export and the frontend's tracer record it (`fx_rewrites.AugmentedProxy`)
IN_PLACE_OPERATORS = {"iadd", "isub", "imul", "itruediv", "ifloordiv", "imod", "ipow", "imatmul", "iand", "ior", "ixor",
                      "ilshift", "irshift"}


def op_key(node) -> str | None:
    """An op's name whatever its spelling (``torch.mul``, ``operator.mul``, ``Tensor.mul``); a function of the user's
    (a wrapped ``sort``) keeps its module, so it is never read as torch's."""
    return call_key(node.op, node.target)


def call_key(op: str, target) -> str | None:
    """`op_key` of a call ``op`` (an fx node's kind) of ``target``."""
    if op == "call_method":
        return target
    if op != "call_function":
        return None
    name, module = getattr(target, "__name__", str(target)), getattr(target, "__module__", None)
    if module is None or module in ("builtins", "_operator", "operator", "math") or module.split(".")[0] == "torch":
        return name
    return f"{module}.{name}"


def node_argument(n, name: str, index: int, default=None):
    """A call's argument, by keyword or position."""
    return n.kwargs.get(name, n.args[index] if len(n.args) > index else default)


def size_read(node) -> bool:
    """Whether ``node`` reads only a tensor's metadata (shape, dtype, device)."""
    key = op_key(node)
    return key in SHAPE_READS or key == "getattr" and node.args[1] in METADATA_ATTRIBUTES


VARYING_READS = "tensor_engine_varying_reads"     # a graph's ``meta`` key: the nodes `decided_on` noted


def _metadata(value):
    """A recorded tensor as a stand-in on the meta device (shape, strides, dtype, grad flag; no entries)."""
    if not isinstance(value, torch.Tensor):
        return value
    if value.layout != torch.strided:
        return torch.empty(value.shape, dtype=value.dtype, layout=value.layout, device="meta")
    return torch.empty_strided(value.shape, value.stride(), dtype=value.dtype, device="meta",
                               requires_grad=value.requires_grad)


class Recorded(Mapping):
    """A run's node values as a rewrite reads them: each tensor's metadata (`_metadata`), its storages (`held`), and
    its entries only through `decided_on`; numbers as they are (`frontend.record_form` compares them)."""

    def __init__(self, values: Mapping):
        self._entries, self._metadata = values, {}

    def __getitem__(self, name: str):
        if name not in self._metadata:
            self._metadata[name] = tree_map(_metadata, self._entries[name], is_leaf=lambda v: isinstance(v, torch.Size))
        return self._metadata[name]

    def __iter__(self):
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def held(self, name: str) -> set:
        """The storages of ``name``'s value (`storages`; none for an unrecorded name)."""
        return storages(self._entries.get(name))


def attribute(root, target: str, *default):
    """``root``'s attribute at the dotted path ``target``: ``default`` where unset, if given."""
    for atom in target.split("."):
        root = getattr(root, atom, *default)
        if default and root is default[0]:
            break
    return root


def decided_on(node: fx.Node, record: Recorded):
    """``node``'s recorded value, read to decide a rewrite. Where an input or a parameter (a module's too) computes it
    beyond a shape read, its name is noted in its graph module's ``meta[VARYING_READS]``: the graph rewritten on it
    holds for these values alone (`validate._Carrier`)."""
    gm, seen, stack = node.graph.owning_module, set(), [node]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "placeholder" \
                or n.op == "get_attr" and isinstance(attribute(gm, n.target, None), torch.nn.Parameter) \
                or n.op == "call_module" and next(gm.get_submodule(n.target).parameters(), None) is not None:
            gm.meta.setdefault(VARYING_READS, set()).add(node.name)
            break
        if not size_read(n):
            stack.extend(n.all_input_nodes)
    return record._entries[node.name]


ALLOCATIONS = {"zeros", "ones", "empty", "full", "new_zeros", "new_ones", "new_empty", "new_full"}
RESHAPES = {"reshape", "view"}
SHAPE_KEEPING = IDENTITY_METHODS | {"zeros_like", "ones_like", "empty_like", "full_like", "bool"}
REDUCTIONS = {"sum", "mean", "amax", "amin", "max", "min"}


def _specialised_inputs(node) -> bool:
    """Whether Dynamo kept an input extent past 1 as an integer (a static dim): an integer in the graph may then be
    that extent's arithmetic, not a literal of the module."""
    return any(type(extent) is int and extent > 1 for holder in node.graph.nodes if holder.op == "placeholder"
               for extent in getattr(holder.meta.get("example_value"), "shape", ()))


def fixed_extent(node, axis: int, record) -> bool:
    """Whether ``node``'s extent along ``axis`` is the same whatever the inputs' shapes: a stored tensor's, a literal
    size of its own allocation or reshape, a literal top-k count, or the extent of the operand a shape-keeping op, a
    reduction or a top-k over another axis takes it from. False where this does not prove it."""
    while isinstance(node, fx.Node):
        if node.op == "get_attr":
            return True
        key, source = op_key(node), node_argument(node, "input", 0)
        if key in ALLOCATIONS | RESHAPES:
            first = 0 if node.op == "call_function" and key in ALLOCATIONS else 1
            sizes = node_argument(node, "shape" if key in RESHAPES else "size", first)
            sizes = sizes if isinstance(sizes, (tuple, list)) else node.args[first:]
            size = sizes[axis % len(sizes)]
            return type(size) is int and size >= 0 and not _specialised_inputs(node)
        if not isinstance(source, fx.Node):
            return False
        value = record[source.name]
        if not isinstance(value, torch.Tensor):         # an item of a top-k's or reduction's (values, indices)
            if key not in ("getitem", "getattr") or node.args[1] not in (0, 1, "values", "indices"):
                return False
        elif key in REDUCTIONS | {"topk"}:
            dim = node_argument(node, "dim", 2 if key == "topk" else 1, -1 if key == "topk" else None)
            kept = key == "topk" or node_argument(node, "keepdim", 2, False)
            if type(dim) is not int or type(kept) is not bool:
                return False
            dim %= value.dim()
            axis %= value.dim() - (not kept)
            if kept and axis == dim:
                return key != "topk" or type(node_argument(node, "k", 1)) is int
            axis += not kept and axis >= dim
        elif key not in SHAPE_KEEPING:
            return False
        node = source
    return False


def _traced_extent(node, axis: int):
    """The extent of ``axis`` of Dynamo's symbolic shape of ``node``: its symbol (as text), or an integer past 1 while
    no input extent is fixed (`_specialised_inputs`; Dynamo specialises a size of 0 or 1 to the traced input, and
    sizes it keeps symbolic come from the inputs); else None."""
    shape = getattr(node.meta.get("example_value"), "shape", None)
    extent = None if shape is None else shape[axis]
    if isinstance(extent, torch.SymInt):
        return str(extent.node.expr)
    return extent if type(extent) is int and extent > 1 and not _specialised_inputs(node) else None


def _scalar_extent(value, record):
    """The `extent_term` of a size argument: a literal, a Dynamo symbol, or a read of a tensor's extent."""
    if type(value) is int:
        return value if value >= 0 else None
    if not isinstance(value, fx.Node):
        return None
    if isinstance(value.meta.get("example_value"), torch.SymInt):
        return str(value.meta["example_value"].node.expr)
    key = op_key(value)
    if key in SHAPE_READS and len(value.args) == 2:
        tensor, axis = value.args
    elif key == "getitem" and isinstance(value.args[0], fx.Node) and op_key(value.args[0]) == "getattr" \
            and value.args[0].args[1] == "shape":
        tensor, axis = value.args[0].args[0], value.args[1]
    else:
        return None
    return extent_term(tensor, axis, record) if isinstance(tensor, fx.Node) and type(axis) is int else None


def extent_term(node, axis: int, record):
    """``node``'s extent along ``axis`` as a term that is the same at every input shape wherever two extents have equal
    terms: the integer `fixed_extent` proves, the Dynamo symbol it carries, or the input extent it is read from through
    shape-keeping ops, linear maps (their output features: the weight's rows), broadcasting arithmetic and reductions;
    None where none of these proves one (nor for a Dynamo node's extent of 0 or 1, which may be the traced input's)."""
    value = record[node.name]
    if not isinstance(value, torch.Tensor) or value.dim() == 0:
        return None
    axis %= value.dim()
    if "example_value" in node.meta and value.shape[axis] <= 1:      # Dynamo specialises sizes 0 and 1
        return None
    if fixed_extent(node, axis, record):
        return value.shape[axis]
    traced = _traced_extent(node, axis)
    if traced is not None:
        return traced
    if node.op == "placeholder":
        return ("input", node.name, axis)
    key, source = op_key(node), node_argument(node, "input", 0)
    if key in ALLOCATIONS | RESHAPES:
        first = 0 if node.op == "call_function" and key in ALLOCATIONS else 1
        sizes = node_argument(node, "shape" if key in RESHAPES else "size", first)
        sizes = sizes if isinstance(sizes, (tuple, list)) else node.args[first:]
        if type(sizes[axis]) is int and _specialised_inputs(node):
            return None
        return _scalar_extent(sizes[axis], record)
    module = node.graph.owning_module.get_submodule(node.target) if node.op == "call_module" else None
    if type(module) is torch.nn.Linear:
        linear, rows = True, module.out_features
    elif key == "linear" and isinstance(weight := node_argument(node, "weight", 1), fx.Node) \
            and record[weight.name].dim() == 2:
        linear, rows = True, extent_term(weight, 0, record)
    else:
        linear, rows = False, None                  # no linear map of a matrix weight
    if linear and axis == value.dim() - 1:          # the weight's rows replace the last axis
        return rows
    if (key in SHAPE_KEEPING or linear) and isinstance(source, fx.Node):
        return extent_term(source, axis, record)
    if key in ARITHMETIC:
        terms = set()
        for operand in node.args[:2]:
            held = record[operand.name] if isinstance(operand, fx.Node) else None
            if isinstance(held, torch.Tensor) and held.dim() >= value.dim() - axis:       # reaches this axis
                terms.add(extent_term(operand, axis - value.dim() + held.dim(), record))
        terms.discard(1)
        return None if None in terms or len(terms) > 1 else terms.pop() if terms else 1
    if key in REDUCTIONS and isinstance(source, fx.Node):
        dim, kept = node_argument(node, "dim", 1), node_argument(node, "keepdim", 2, False)
        if type(dim) is int and type(kept) is bool:
            dim %= record[source.name].dim()
            return extent_term(source, axis if kept else axis + (axis >= dim), record)
    return None


def returns_input(module) -> bool:
    """Whether ``module`` returns its input unchanged: nn.Identity, or a dropout that drops nothing."""
    idle = isinstance(module, torch.nn.Dropout) and (module.p == 0 or not module.training)
    return type(module) is torch.nn.Identity or idle


def identity_root(node):
    """The node whose value ``node`` passes on unchanged: through identity methods (dtype casts, contiguous), modules
    returning their input (`returns_input`), a literal zero added (``sum([a, b])``'s start) and a literal one multiplied."""
    while isinstance(node, fx.Node) and node.args:
        if node.op == "call_module" and node.graph.owning_module is not None:
            passes = returns_input(node.graph.owning_module.get_submodule(node.target))
        else:
            passes = node.op == "call_method" and node.target in IDENTITY_METHODS
        if passes:
            node = node.args[0]
        elif (operand := _neutral(node)) is not None:
            node = operand
        else:
            break
    return node


NEUTRAL = {"add": 0, "iadd": 0, "mul": 1, "imul": 1}     # each op's literal identity element


def _neutral(node):
    """The tensor operand of an add of a literal zero or a multiply by a literal one (exact no-ops, as
    `_Builder.add_constant` and `_Builder.multiply` read them), else None."""
    if op_key(node) not in NEUTRAL or node.kwargs or len(node.args) != 2:
        return None
    tensors = [a for a in node.args if isinstance(a, fx.Node)]
    neutral = any(type(a) in (int, float) and a == NEUTRAL[op_key(node)] for a in node.args)
    return tensors[0] if len(tensors) == 1 and neutral else None


def storages(value) -> set:
    """The keys of the storages a recorded value's tensors read (none for a number, or a tensor with no entries)."""
    return {(t.device, t.untyped_storage().data_ptr()) for t in tree_leaves(value)
            if isinstance(t, torch.Tensor) and t.layout == torch.strided and not t.is_meta
            and t.untyped_storage().nbytes()}


class Written(TorchDispatchMode):
    """The storages the aten ops run under it write in place (schema arguments marked ``a!``: ``add_``'s self,
    ``out=``)."""

    def __init__(self):
        super().__init__()
        self.storages = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for i, argument in enumerate(func._schema.arguments):
            if argument.alias_info is not None and argument.alias_info.is_write:
                self.storages |= storages(args[i] if i < len(args) else kwargs.get(argument.name))
        return func(*args, **kwargs)


def _written(nodes, record):
    """(write, the nodes outside its downstream holding a storage it writes) for each in-place write of ``nodes``."""
    held = {m: record.held(m.name) for m in nodes}
    for n in nodes:
        written = n.meta.get("writes")
        if not written:
            continue
        downstream, stack = {n}, [n]
        while stack:
            for user in stack.pop().users:
                if user not in downstream:
                    downstream.add(user)
                    stack.append(user)
        yield n, [m for m in nodes if m not in downstream and held[m] & written]


def overwritten(nodes, record) -> dict:
    """node -> an in-place write that may change its value while another node reads it (``meta["writes"]`` names the
    storages written); it is unseen only when every holder has one user and the write is made inside the forward."""
    changed = {}
    for n, holders in _written(nodes, record):
        if any(len(m.users) != 1 or not set(m.users) <= {*holders, n} or m.op in ("placeholder", "get_attr")
               for m in holders):
            for m in holders:
                changed.setdefault(m, n)
    return changed


def written_later(nodes, record) -> set:
    """The nodes whose storage a later in-place write changes, seen or not (`overwritten`): their record is not the
    value they were made with."""
    return {m for _, holders in _written(nodes, record) for m in holders}
