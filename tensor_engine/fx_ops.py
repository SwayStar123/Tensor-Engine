"""Reading fx nodes: an op's name whatever its spelling, its arguments by keyword or position, and the op sets the
frontend and the top-k dispatch rewrite share."""
from __future__ import annotations

import torch
import torch.fx as fx
from torch.utils._pytree import tree_leaves

from .activations import traced_functions, traced_methods

ACTIVATION_FUNCTIONS = traced_functions()
ACTIVATION_METHODS = traced_methods()
VALUE_FREE = {"new_ones", "new_zeros", "new_full", "ones_like", "zeros_like", "full_like"}
ARITHMETIC = {"add", "mul", "truediv", "div"}
IDENTITY_METHODS = {"contiguous", "float", "to", "type_as", "clone"}
SHAPE_READS = {"size", "dim", "numel", "sym_size", "sym_size.int"}       # metadata reads: no values flow through
METADATA_ATTRIBUTES = {"shape", "dtype", "device", "ndim", "layout"}
# augmented assignment (``v += 1``), as Dynamo export and the frontend's tracer record it (`frontend._AugmentedProxy`)
IN_PLACE_OPERATORS = {"iadd", "isub", "imul", "itruediv", "ifloordiv", "imod", "ipow", "imatmul", "iand", "ior", "ixor",
                      "ilshift", "irshift"}


def op_key(node) -> str | None:
    """An op's name whatever its spelling (``torch.mul``, ``operator.mul``, ``Tensor.mul``); a function of the user's
    (a wrapped ``sort``) keeps its module, so it is never read as torch's."""
    if node.op == "call_method":
        return node.target
    if node.op != "call_function":
        return None
    target = node.target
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


def identity_root(node):
    """The node an identity-method chain (dtype casts, contiguous) reads."""
    while isinstance(node, fx.Node) and node.op == "call_method" and node.target in IDENTITY_METHODS:
        node = node.args[0]
    return node


def storages(value) -> set:
    """The keys of the storages a recorded value's tensors read (none for a number, or a tensor with no entries)."""
    return {(t.device, t.untyped_storage().data_ptr()) for t in tree_leaves(value)
            if isinstance(t, torch.Tensor) and t.layout == torch.strided and not t.is_meta
            and t.untyped_storage().nbytes()}


def overwritten(nodes, record) -> dict:
    """node -> an in-place write that may change its value while another node reads it: fx records the write as a node
    of its own, so the other readers' edges carry the old value. A node's writes are the storages of earlier nodes'
    values it writes in place, which the recording run notes (`frontend._Recorder`: ``meta["writes"]``), whatever op
    or alias (a view, ``.data``, ``.detach()``, an op returning its input) made them shared. Its holders are the other
    nodes not downstream of it whose values read a written storage. A write is unseen only when every holder has one
    user, a holder or the write, and is made inside the forward (not an input or a module attribute)."""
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
