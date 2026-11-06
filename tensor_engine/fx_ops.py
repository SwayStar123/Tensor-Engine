"""Reading fx nodes: an op's name whatever its spelling, its arguments by keyword or position, and the op sets the
frontend and the top-k dispatch rewrite share."""
from __future__ import annotations

import inspect

import torch.fx as fx

from .activations import traced_functions, traced_methods

ACTIVATION_FUNCTIONS = traced_functions()
ACTIVATION_METHODS = traced_methods()
VALUE_FREE = {"new_ones", "new_zeros", "new_full", "ones_like", "zeros_like", "full_like"}
ARITHMETIC = {"add", "mul", "truediv", "div"}
IDENTITY_METHODS = {"contiguous", "float", "to", "type_as", "clone"}
SHAPE_READS = {"size", "dim", "numel", "sym_size", "sym_size.int"}       # metadata reads: no values flow through
METADATA_ATTRIBUTES = {"shape", "dtype", "device", "ndim", "layout"}
# ops whose output may share its first argument's storage (a view, or a cast that returns its input unchanged)
ALIASING = {"getitem", "view", "reshape", "flatten", "unflatten", "unsqueeze", "squeeze", "expand", "expand_as",
            "view_as", "reshape_as", "narrow", "select", "permute", "transpose", "t", "movedim", "swapaxes", "swapdims",
            "diagonal", "unfold", "as_strided", "detach", "split", "chunk", "unbind", "tensor_split", "real", "imag",
            "type", "half", "double", "_get_data_attr", *(IDENTITY_METHODS - {"clone"})}    # Dynamo's ``x.data``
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


def written(node, modules: dict):
    """The node ``node`` writes in place (setitem, an in-place method or operator, ``inplace=True``, ``out=``)."""
    out = node.kwargs.get("out")
    if isinstance(out, fx.Node):
        return out
    key = op_key(node)
    if node.op == "call_module":
        inplace = getattr(modules[node.target], "inplace", False) is True
    elif node.op == "call_function" and inspect.isfunction(node.target) and \
            "inplace" in inspect.signature(node.target).parameters:      # e.g. F.relu(x, True)
        inplace = inspect.signature(node.target).bind(*node.args, **node.kwargs).arguments.get("inplace") is True
    else:
        inplace = key is not None and (key.strip("_") in IN_PLACE_OPERATORS | {"setitem"}      # also __setitem__
                                       or key.endswith("_") and not key.startswith("__"))
    return node.args[0] if inplace and node.args and isinstance(node.args[0], fx.Node) else None


def aliased(node, modules: dict):
    """The node whose storage ``node``'s output may share: a view's or cast's input, an in-place write's target."""
    if op_key(node) in ALIASING or op_key(node) == "getattr" and node.args[1] in ("T", "mT", "H", "mH", "data"):
        return node.args[0]
    return written(node, modules)


def overwritten(nodes, modules: dict, is_tensor) -> dict:
    """node -> an in-place write that may change its value while another node reads it: fx records the write as a node
    of its own, so the other readers' edges carry the old value. A write is unseen only when every node from its target
    up the alias chain has one user and the chain starts inside the forward (not at an input or a module attribute,
    which every get_attr of it reads). ``is_tensor``: whether a node's value is a tensor (an in-place operator on a
    Python number writes nothing)."""
    changed = {}
    for n in nodes:
        target = written(n, modules)
        if target is None or not is_tensor(target):
            continue
        chain = [target]
        while isinstance(source := aliased(chain[-1], modules), fx.Node):
            chain.append(source)
        if chain[-1].op == "get_attr":
            chain += [m for m in nodes if m.op == "get_attr" and m.target == chain[-1].target]
        if any(len(m.users) != 1 for m in chain) or chain[-1].op in ("placeholder", "get_attr"):
            for m in chain:
                changed.setdefault(m, n)
    return changed
