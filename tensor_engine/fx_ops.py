"""Reading fx nodes: an op's name whatever its spelling, its arguments by keyword or position, the in-place writes a
recorded run makes, and the op sets the frontend and the top-k dispatch rewrite share."""
from __future__ import annotations

import torch
import torch.fx as fx
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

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


ALLOCATIONS = {"zeros", "ones", "empty", "full", "new_zeros", "new_ones", "new_empty", "new_full"}
RESHAPES = {"reshape", "view"}
SHAPE_KEEPING = IDENTITY_METHODS | {"zeros_like", "ones_like", "empty_like", "full_like", "bool"}
REDUCTIONS = {"sum", "mean", "amax", "amin", "max", "min"}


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
            return type(size) is int and size >= 0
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


def returns_input(module) -> bool:
    """Whether ``module`` returns its input unchanged: nn.Identity, or a dropout that drops nothing."""
    idle = isinstance(module, torch.nn.Dropout) and (module.p == 0 or not module.training)
    return type(module) is torch.nn.Identity or idle


def identity_root(node):
    """The node whose value ``node`` passes on unchanged: through identity methods (dtype casts, contiguous) and
    modules returning their input (`returns_input`)."""
    while isinstance(node, fx.Node) and node.args:
        if node.op == "call_module" and node.graph.owning_module is not None:
            passes = returns_input(node.graph.owning_module.get_submodule(node.target))
        else:
            passes = node.op == "call_method" and node.target in IDENTITY_METHODS
        if not passes:
            break
        node = node.args[0]
    return node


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


def overwritten(nodes, record) -> dict:
    """node -> an in-place write that may change its value while another node reads it (``meta["writes"]`` names the
    storages written); it is unseen only when every holder has one user and the write is made inside the forward."""
    held = {m: storages(record.get(m.name)) for m in nodes}
    changed = {}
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
        holders = [m for m in nodes if m not in downstream and held[m] & written]
        if any(len(m.users) != 1 or not set(m.users) <= {*holders, n} or m.op in ("placeholder", "get_attr")
               for m in holders):
            for m in holders:
                changed.setdefault(m, n)
    return changed
