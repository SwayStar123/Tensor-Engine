"""Rewrites of a traced fx graph into the calls the frontend's builder reads, each computing what it replaces:
augmented assignment out of place where no other node sees the write, ``torch.stack`` as ``torch.cat``, einsums as
batched matmuls, a parameter matmul or ``addmm`` as ``F.linear``, a keyword shape as a positional one, a hand-written
activation formula as its call, a pixel shuffle or non-overlapping fold as the reshape, permute and reshape it
computes, slice writes tiling a fresh tensor as ``torch.cat``, and elementwise maps as compositions of registered
ones."""
from __future__ import annotations

import bisect
import dis
import functools
import inspect
import math
import operator
from fractions import Fraction
import string
import sys
from typing import Any, Callable, Mapping

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from .activations import ACTIVATIONS, resolve, traced_formulas
from .errors import FrontendError
from .fx_ops import (ARITHMETIC, IN_PLACE_OPERATORS, attribute, extent_term, fixed_extent, node_argument, op_key,
                     overwritten)


class _Unpacking(fx.Proxy):
    """fx's proxy, unpacking without a reference cycle; its attributes (``x.shape``) too."""

    def __iter__(self):
        """fx's, without holding its own frame in a local: that cycle keeps the whole traced stack (its modules and
        tensors) alive until a full collection."""
        caller = sys._getframe(1)
        instructions = list(dis.get_instructions(caller.f_code))
        at = instructions[bisect.bisect_left(instructions, caller.f_lasti, key=lambda i: i.offset)]
        if at.opname == "UNPACK_SEQUENCE":
            return (self[i] for i in range(at.argval))
        return self.tracer.iter(self)

    def __getattr__(self, k: str) -> "_Attribute":
        return _Attribute(self, k)


class AugmentedProxy(_Unpacking):
    """Records augmented assignment (``v += 1``) as the in-place operator it runs (`operator.iadd`), as Dynamo does;
    fx's own proxy records the out-of-place one, losing the write that another name or a view's base sees."""


class _Attribute(_Unpacking, fx.proxy.Attribute):
    """fx's attribute proxy, as `_Unpacking`."""


for _name in IN_PLACE_OPERATORS:
    setattr(AugmentedProxy, f"__{_name}__", lambda self, other, op=getattr(operator, _name):
            self.tracer.create_proxy("call_function", op, (self, other), {}))


def out_of_place_augmented(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite each augmented assignment no other node sees (on a number, or on a value no other node reads:
    `fx_ops.overwritten`) to its out-of-place operator; any other is left for `frontend._Builder.run` to refuse.
    Returns whether it rewrote."""
    nodes = list(gm.graph.nodes)
    seen = set(overwritten(nodes, record).values())
    augmented = [n for n in nodes if n.op == "call_function" and op_key(n) in IN_PLACE_OPERATORS and n not in seen]
    for n in augmented:
        n.target = getattr(operator, f"__{op_key(n)[1:]}__")
    if augmented:
        gm.recompile()
    return bool(augmented)


FRESH = {"empty", "empty_like", "new_empty", "zeros", "zeros_like", "new_zeros"}


def operands_by_position(gm: fx.GraphModule, functions) -> fx.GraphModule:
    """Each call of one of ``functions`` with the leading tensor operands its signature names passed by position, however
    written: every reader of ``node.args`` sees one call form."""
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in functions:
            args, kwargs = list(node.args), dict(node.kwargs)
            for name in list(inspect.signature(node.target).parameters)[len(args):]:
                if not isinstance(kwargs.get(name), fx.Node):
                    break
                args.append(kwargs.pop(name))
            node.args, node.kwargs = tuple(args), kwargs
    gm.recompile()
    return gm


def _sliced_axis(index, rank: int) -> tuple[int, slice] | None:
    """The one axis ``x[index]`` slices (the rest kept whole, an Ellipsis leading) and its slice, or None."""
    items = list(index) if isinstance(index, tuple) else [index]
    if items[:1] == [Ellipsis]:
        items = [slice(None)] * (rank - len(items) + 1) + items[1:]
    cut = [(axis, item) for axis, item in enumerate(items) if item != slice(None)]
    if len(items) > rank or Ellipsis in items or len(cut) != 1 or not isinstance(cut[0][1], slice):
        return None
    bounds = cut[0][1]
    if bounds.step not in (None, 1) or isinstance(bounds.start, fx.Node) or isinstance(bounds.stop, fx.Node):
        return None
    return cut[0]


def _unproven_axis(destination, source, cut: tuple[int, slice], record) -> int | None:
    """The first axis on which ``source`` does not provably share, at every input shape (`extent_term`), the extent of
    ``destination`` (on the sliced axis, of its slice ``cut``), or None: a size-1 source broadcasts where a longer
    destination or slice is written."""
    shape = record[destination.name].shape
    for axis in range(len(shape)):
        if axis == cut[0]:
            term = len(range(*cut[1].indices(shape[axis])))
        else:
            term = extent_term(destination, axis, record)
        if term is None or term != extent_term(source, axis, record):
            return axis
    return None


def slice_writes_as_cat(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite a fresh tensor filled by ``copy_`` of same-shaped tensors (equal to their slices on every axis at every
    input shape: `extent_term`) into literal slices tiling one axis of fixed extent (`fixed_extent`: they tile it at every
    input shape), read only after its last write, no source written in between, to ``torch.cat`` of the sources (e.g.
    keys written as an unrotated and a rotated part); refuse any other ``copy_`` into a slice of a fresh tensor.
    Returns whether it rewrote."""
    order = list(gm.graph.nodes)
    position = {node: k for k, node in enumerate(order)}
    rewritten = False
    for fresh in [node for node in order if op_key(node) in FRESH]:
        shape = tuple(record[fresh.name].shape)
        writes, reads, copied = [], [], False
        for user in fresh.users:
            (write,) = user.users if op_key(user) == "getitem" and len(user.users) == 1 else (None,)
            copied |= op_key(user) == "getitem" and any(op_key(reader) == "copy_" for reader in user.users)
            cut = _sliced_axis(user.args[1], len(shape)) if write is not None else None
            if cut is not None and op_key(write) == "copy_" and write.args[0] is user and len(write.args) == 2 \
                    and not write.kwargs and not write.users and isinstance(write.args[1], fx.Node) \
                    and tuple(record[write.args[1].name].shape) == tuple(record[user.name].shape) \
                    and record[write.args[1].name].dtype == record[fresh.name].dtype:
                unproven = _unproven_axis(fresh, write.args[1], cut, record)
                if unproven is not None:
                    raise FrontendError(f"{fresh.name}: copy_ into a slice of a fresh tensor needs a source whose "
                                        f"extent on axis {unproven} provably equals the tensor's (the slice's, on "
                                        "the sliced axis) at every input shape, which is not proven (a size-1 source "
                                        "would broadcast)")
                writes.append((cut, write))
            else:
                reads.append(user)
        axes = {axis for (axis, _), _ in writes}
        spans = sorted(((cut.indices(shape[axis])[:2], write) for (axis, cut), write in writes), key=lambda s: s[0])
        end = max((position[write] for _, write in writes), default=0)
        if not writes or len(axes) != 1 or any(position[read] < end for read in reads) \
                or [start for (start, _), _ in spans] != [0, *(stop for (_, stop), _ in spans[:-1])] \
                or spans[-1][0][1] != shape[min(axes)] or not fixed_extent(fresh, min(axes), record) \
                or any(later.meta.get("writes", frozenset()) & record.held(write.args[1].name)
                       for _, write in writes for later in order[position[write] + 1:end + 1]):
            if copied:
                raise FrontendError(f"{fresh.name}: slices of a fresh tensor written by copy_ trace only as copies of "
                                    "same-shaped tensors tiling one axis of fixed extent, read after the last write, "
                                    "no source written before it (their torch.cat)")
            continue
        (axis,) = axes
        with gm.graph.inserting_after(order[end]):
            joined = gm.graph.call_function(torch.cat, ([write.args[1] for _, write in spans], axis - len(shape)))
        joined.meta = dict(fresh.meta)
        for read in reads:
            read.replace_input_with(fresh, joined)
        for _, write in writes:
            view = write.args[0]
            gm.graph.erase_node(write)
            gm.graph.erase_node(view)
        name = fresh.name
        gm.graph.erase_node(fresh)
        joined._rename(name)
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


def _pair(value) -> tuple:
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def canonical_depth_to_space(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite ``F.pixel_shuffle`` of a (B, C r r, H, W) tensor, and ``F.fold`` of a (B, C k0 k1, L) one into
    non-overlapping blocks (stride the kernel, no padding or dilation), to the identical reshape into (B, C, k0, k1,
    grid rows, grid columns), permute and reshape: each position's block of features moved to a block of positions.
    Returns whether it rewrote."""
    rewritten = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in (torch.pixel_shuffle, F.fold):
            continue
        x = node.args[0]
        if node.target is torch.pixel_shuffle:
            if record[x.name].dim() != 4:
                continue
            kernel, output = (node_argument(node, "upscale_factor", 1),) * 2, None
        else:
            options = [node_argument(node, name, k, default) for k, (name, default) in enumerate(
                (("output_size", None), ("kernel_size", None), ("dilation", 1), ("padding", 0), ("stride", 1)), 1)]
            output, kernel, dilation, padding, stride = map(_pair, options)
        if not all(type(k) is int for k in kernel):
            raise FrontendError(f"{node.name}: {node.target.__name__} with a computed factor or kernel size (not a "
                                "literal integer) is not traced")
        if node.target is F.fold and (record[x.name].dim() != 3 or stride != kernel or dilation != (1, 1)
                                      or padding != (0, 0)):
            continue
        graph, start = gm.graph, node.prev
        with graph.inserting_before(node):
            features = graph.call_method("size", (x, 1))
            channels = graph.call_function(operator.floordiv, (features, kernel[0] * kernel[1]))
            if output is None:
                grid = tuple(graph.call_method("size", (x, k)) for k in (2, 3))
                output = tuple(graph.call_function(operator.mul, (side, k)) for side, k in zip(grid, kernel))
            else:
                grid = tuple(graph.call_function(operator.floordiv, (side, k)) for side, k in zip(output, kernel))
            batch = graph.call_method("size", (x, 0))
            blocks = graph.call_method("reshape", (x, batch, channels, *kernel, *grid))
            moved = graph.call_method("permute", (blocks, 0, 1, 4, 2, 5, 3))
            image = graph.call_method("reshape", (moved, batch, channels, *output))
        inherit_inserted(start, node)
        node.replace_all_uses_with(image)
        graph.erase_node(node)
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


SUMMED_STACK = "summed_stack"     # node meta: an addition `stacks_as_cat` wrote for a stack's sum
# the dtypes a sum accumulates in (no promotion, no wider accumulator): a reduced-precision sum accumulates in float32,
# which left-to-right additions do not (fp16 65504 + 65504 - 65504: the sum 65504, the additions inf)
SUMMED_ALIKE = (torch.float32, torch.float64)


def _summed_stack(gm: fx.GraphModule, stack: fx.Node, total: fx.Node) -> bool:
    """Rewrite ``torch.stack(xs, dim).sum(dim)`` to ``xs[0] + xs[1] + ...`` (a list-accumulated residual sum), each
    addition tagged `SUMMED_STACK` (`summed_stacks_promote_nothing` checks the dtypes); returns whether it did."""
    tensors, dim = node_argument(stack, "tensors", 0), node_argument(stack, "dim", 1, 0)
    if stack.kwargs.keys() - {"tensors", "dim"} or not isinstance(tensors, (tuple, list)) or len(tensors) < 2 \
            or op_key(total) != "sum" or total.args[:1] != (stack,) or total.kwargs.keys() - {"dim"} \
            or node_argument(total, "dim", 1) != dim or len(total.args) > 2:
        return False
    added, additions = tensors[0], []
    with gm.graph.inserting_before(total):
        for tensor in tensors[1:]:
            added = gm.graph.call_function(operator.add, (added, tensor))
            additions.append(added)
    inherit_meta(total, additions[:-1])
    added.meta |= total.meta
    for addition in additions:
        addition.meta[SUMMED_STACK] = stack.name
    total.replace_all_uses_with(added)
    gm.graph.erase_node(total)
    gm.graph.erase_node(stack)
    return True


def summed_stacks_promote_nothing(gm: fx.GraphModule, record: Mapping[str, Any]) -> None:
    """Refuse a stack's sum written as additions (`_summed_stack`) unless its parts share a `SUMMED_ALIKE` dtype: the
    sum promotes integers to int64 and accumulates reduced precision in float32, an addition does neither."""
    for node in gm.graph.nodes:
        if SUMMED_STACK in node.meta:
            values = [record.get(a.name) if isinstance(a, fx.Node) else a for a in node.args]
            if not all(isinstance(v, torch.Tensor) and v.dtype in SUMMED_ALIKE for v in values) \
                    or len({v.dtype for v in values}) != 1:
                raise FrontendError(f"{node.meta[SUMMED_STACK]}: the sum of a stack of "
                                    f"{sorted({str(getattr(v, 'dtype', type(v).__name__)) for v in values})} parts "
                                    "promotes or accumulates them wider, which their addition would not")


GRAD_MODES = frozenset({torch._C._set_grad_enabled, torch.autograd.grad_mode._enter_inference_mode,
                        torch.autograd.grad_mode._exit_inference_mode})     # Dynamo's grad-mode switch nodes


def grad_modes_as_detach(gm: fx.GraphModule, inputs: tuple) -> fx.GraphModule:
    """Drop Dynamo's grad-mode switches (`GRAD_MODES`: ``torch.no_grad()``, ``torch.inference_mode()``), reading each
    value they cut from autograd through ``.detach()``: in one run on ``inputs``, as each node executes, a floating
    tensor with no autograd history (a view made with grad off has none either) made from a value with grad, unless it
    is an argument with grad returned (``h.float()``). With grad off, an in-place write to any value with grad (through
    a view too) is refused: autograd passes that value's gradient through it unchanged."""
    switches = [node for node in gm.graph.nodes if node.op == "call_function" and node.target in GRAD_MODES]
    if not switches:
        return gm
    values, graded, cut, watched = {}, {}, [], []      # watched: every tensor with grad made so far

    def grad(arg):          # as the node reads it: a tensor's own, now; a tuple's any item's, when it was made
        return values[arg].requires_grad if isinstance(values[arg], torch.Tensor) else graded[arg]

    class Run(fx.Interpreter):
        def run_node(self, node):
            off = not torch.is_grad_enabled() or torch.is_inference_mode_enabled()
            versions = [tensor._version for tensor in watched]
            read = {arg: grad(arg) for arg in node.all_input_nodes}
            value = values[node] = super().run_node(node)
            if off and [tensor._version for tensor in watched] != versions:
                raise FrontendError(f"{node.name}: an in-place write with grad off to a value with grad keeps its "
                                    "gradient as if unwritten; write it out of place")
            graded[node] = value.requires_grad if isinstance(value, torch.Tensor) else \
                isinstance(value, (tuple, list)) and any(read.values())
            if isinstance(value, torch.Tensor) and value.requires_grad:
                watched.append(value)
            if isinstance(value, torch.Tensor) and value.is_floating_point() and value.grad_fn is None \
                    and node.target != "detach" and any(read.values()) \
                    and not any(values[arg] is value and read[arg] for arg in read):
                cut.append(node)
            return value

    with torch.enable_grad(), torch.inference_mode(False), torch.random.fork_rng():
        Run(gm).run(*inputs)
    for node in cut:
        with gm.graph.inserting_after(node):
            detached = gm.graph.call_method("detach", (node,))
        inherit_meta(node, [detached])
        node.replace_all_uses_with(detached, delete_user_cb=lambda user: user is not detached)
    for node in reversed(switches):
        gm.graph.erase_node(node)
    gm.recompile()
    return gm


def stacks_as_cat(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``torch.stack(xs, dim).sum(dim)`` to the sum of ``xs`` (`_summed_stack`) and any other
    ``torch.stack(xs, dim)`` to its definition ``torch.cat([x.unsqueeze(dim) for x in xs], dim)``, keeping the stack's
    name and module path (every trace of a module rewrites it alike, so structural positions agree)."""
    summed = [node for node in list(gm.graph.nodes) if node.op == "call_function" and node.target is torch.stack
              and len(node.users) == 1 and _summed_stack(gm, node, next(iter(node.users)))]
    stacks = [node for node in gm.graph.nodes if node.op == "call_function" and node.target is torch.stack]
    for node in stacks:
        tensors = node_argument(node, "tensors", 0)
        dim = node_argument(node, "dim", 1, 0)
        if node.kwargs.keys() - {"tensors", "dim"} or not isinstance(tensors, (tuple, list)):
            raise FrontendError(f"{node.name}: torch.stack needs a list of tensors and no out=")
        with gm.graph.inserting_before(node):
            parts = [gm.graph.call_method("unsqueeze", (tensor, dim)) for tensor in tensors]
            joined = gm.graph.call_function(torch.cat, (parts, dim))
        inherit_meta(node, (*parts, joined))
        node.replace_all_uses_with(joined)
        name = node.name
        gm.graph.erase_node(node)
        joined._rename(name)
    if summed or stacks:
        gm.recompile()
    return gm


def explicit_equation(equation: str, ranks: list[int]) -> str:
    """``equation`` for operands of ``ranks`` with each ellipsis spelt as fresh labels (right-aligned, as torch
    broadcasts them) and an implicit output written out (ellipsis labels, then the labels used once, sorted)."""
    equation = equation.replace(" ", "")
    inputs, arrow, output = equation.partition("->")
    terms = inputs.split(",")
    named = lambda term: len(term.replace("...", ""))  # noqa: E731
    width = max((rank - named(term) for term, rank in zip(terms, ranks) if "..." in term), default=0)
    fresh = "".join([c for c in string.ascii_letters if c not in equation][:width])
    terms = [term.replace("...", fresh[width - (rank - named(term)):]) for term, rank in zip(terms, ranks)]
    labels = "".join(terms)
    output = output.replace("...", fresh) if arrow else fresh + "".join(
        sorted(c for c in set(labels) if c not in fresh and labels.count(c) == 1))
    return f"{','.join(terms)}->{output}"


def narrows_as_slices(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``torch.narrow(x, dim, start, length)`` to its definition, the slice ``x[..., start:start + length]``
    along ``dim``."""
    narrows = [node for node in gm.graph.nodes if node.target is torch.narrow
               or node.op == "call_method" and node.target == "narrow"]
    for node in narrows:
        x, dim, start, length = (node_argument(node, key, k) for k, key in enumerate(("input", "dim", "start",
                                                                                         "length")))
        if not isinstance(dim, int):
            raise FrontendError(f"{node.name}: torch.narrow needs a literal dim")
        with gm.graph.inserting_before(node):
            if isinstance(start, int) and isinstance(length, int):
                stop = None if start < 0 and start + length == 0 else start + length    # x[-k:0] would be empty
            elif not isinstance(start, int) or start < 0:     # a negative start would need a None stop
                raise FrontendError(f"{node.name}: torch.narrow with a traced start or length needs a literal start "
                                    "of 0 or more")
            else:
                stop = gm.graph.call_function(operator.add, (start, length))
                inherit_meta(node, [stop])
            index = (*[slice(None)] * dim, slice(start, stop)) if dim >= 0 else \
                (Ellipsis, slice(start, stop), *[slice(None)] * (-dim - 1))
            sliced = gm.graph.call_function(operator.getitem, (x, index))
        sliced.meta = dict(node.meta)
        node.replace_all_uses_with(sliced)
        gm.graph.erase_node(node)
    if narrows:
        gm.recompile()
    return gm


SPLITS = {"split": 2, "chunk": 2, "tensor_split": 2, "unbind": 1}      # the position of each one's dim argument


def parameter_splits_as_indexing(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite each piece ``w.split(...)[k]`` (``chunk``, ``tensor_split``, ``unbind``) of a parameter value
    (`_parameter_value`) to the identical indexing view ``w[:, ..., start:stop]`` (``w[:, ..., k]``) along the split's
    dim, its bounds the traced fractions of ``w``'s extent there: the builder reads a parameter view by indexing. An
    unread piece is dropped and a read empty one refused; a split read other than by its pieces is left for the builder
    to refuse. Returns whether it rewrote."""
    rewritten = False
    for node in list(gm.graph.nodes):
        if op_key(node) not in SPLITS or any(op_key(user) != "getitem" or not isinstance(user.args[1], int)
                                             for user in node.users):
            continue
        source = node.args[0] if node.args else None
        if not _parameter_value(gm, source):
            continue
        rank = record[source.name].ndim
        dim = node_argument(node, "dim", SPLITS[op_key(node)], 0) % rank
        extent = record[source.name].shape[dim]
        pieces = record[node.name]
        for user in list(node.users):
            if not user.users:
                gm.graph.erase_node(user)
                continue
            k = user.args[1] % len(pieces)
            if op_key(node) != "unbind" and not pieces[k].shape[dim]:
                raise FrontendError(f"{user.name}: piece {k} of a parameter's {op_key(node)} is empty along dim {dim}; "
                                    "an empty parameter view has no rule")
            before = user.prev
            with gm.graph.inserting_before(user):
                if op_key(node) == "unbind":
                    selector = k
                else:
                    start = sum(piece.shape[dim] for piece in pieces[:k])
                    selector = slice(*(_fraction_of(gm, source, dim, Fraction(at, extent), open_at)
                                       for at, open_at in ((start, 0), (start + pieces[k].shape[dim], 1))))
            inherit_inserted(before, user)
            user.args = (source, (*(slice(None),) * dim, selector))
        gm.graph.erase_node(node)
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


def parameter_repeats_as_broadcast(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite ``x <op> w.repeat_interleave(k, dim)`` for an elementwise ``op`` and a parameter value ``w``
    (`_parameter_value`: each entry tied over k coordinates) to the identical broadcast over groups
    ``(x.reshape(..., -1, k, ...) <op> w.unsqueeze(dim + 1)).reshape(x.shape)``. Any other read of it is refused.
    Returns whether it rewrote."""
    rewritten = False
    for node in list(gm.graph.nodes):
        if op_key(node) != "repeat_interleave" or not node.args or not _parameter_value(gm, node.args[0]):
            continue
        source, repeats = node.args[0], node_argument(node, "repeats", 1)
        rank = record[source.name].ndim
        dim = node_argument(node, "dim", 2)
        if not isinstance(repeats, int) or node.kwargs.keys() - {"repeats", "dim"} or dim is None and rank != 1:
            raise FrontendError(f"{node.name}: repeat_interleave of a parameter is lowered for an integer count along "
                                "one named dim (or of a vector)")
        dim = (dim or 0) % rank
        for user in list(node.users):
            others = [arg for arg in user.args if arg is not node]
            if op_key(user) not in ARITHMETIC or user.kwargs or len(user.args) != 2 or len(others) != 1 \
                    or not isinstance(others[0], fx.Node):
                raise FrontendError(f"{node.name}: repeat_interleave of a parameter (each entry tied over {repeats} "
                                    f"coordinates) is lowered only as an operand of elementwise arithmetic with a "
                                    f"tensor, not read by {user.name}")
            x = others[0]
            shape = record[x.name].shape
            axis = len(shape) - rank + dim
            if record[user.name].shape != shape or axis < 0 or shape[axis] != record[node.name].shape[dim]:
                raise FrontendError(f"{user.name}: repeat_interleave of a parameter is lowered only against a tensor "
                                    "of the result's shape")
            start = user.prev
            with gm.graph.inserting_before(user):
                extents = gm.graph.call_function(getattr, (x, "shape"))
                sizes = [gm.graph.call_function(operator.getitem, (extents, k)) for k in range(len(shape))]
                grouped = gm.graph.call_method("reshape", (x, *sizes[:axis], -1, repeats, *sizes[axis + 1:]))
                tied = gm.graph.call_method("unsqueeze", (source, dim + 1))
                joined = gm.graph.create_node(user.op, user.target, tuple(
                    grouped if arg is x else tied for arg in user.args))
                flat = gm.graph.call_method("reshape", (joined, *sizes))
            inherit_inserted(start, user)
            _computed_by(user, flat)
        gm.graph.erase_node(node)
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


def _parameter_value(gm: fx.GraphModule, node) -> bool:
    """Whether ``node`` is computed from parameters and no input of the module (a parameter or a view of one)."""
    parameters = dict(gm.named_parameters(remove_duplicate=False))
    pending, seen = [node], set()
    while pending:
        current = pending.pop()
        if not isinstance(current, fx.Node) or current in seen:
            continue
        if current.op == "placeholder":
            return False
        seen.add(current)
        pending += current.all_input_nodes
    return any(n.op == "get_attr" and n.target in parameters for n in seen)


def _fraction_of(gm: fx.GraphModule, source: fx.Node, dim: int, fraction: Fraction, open_at: int) -> fx.Node | None:
    """``fraction`` of ``source``'s extent along ``dim`` as a slice bound: None where it is ``open_at`` (0 for a start,
    1 for a stop), else nodes."""
    if fraction == open_at:
        return None
    length = gm.graph.call_function(operator.getitem, (gm.graph.call_function(getattr, (source, "shape")), dim))
    scaled = length if fraction.numerator == 1 else gm.graph.call_function(operator.mul, (length, fraction.numerator))
    return gm.graph.call_function(operator.floordiv, (scaled, fraction.denominator))


def einsum_plan(name: str, equation: str, count: int) -> tuple | None:
    """How ``torch.einsum(equation)`` of ``count`` operands is a batched matmul: the operands in matmul order, each
    one's permutation (batch labels, then its free labels, the one contracted label inner) and the output's; None for
    two operands with no contracted label (an outer product, read by `frontend._product_factors`)."""
    equation = equation.replace(" ", "")
    if "->" not in equation or "." in equation:
        raise FrontendError(f"{name}: einsum {equation!r} needs an explicit output and no ellipsis")
    inputs, output = equation.split("->")
    terms = inputs.split(",")
    if len(terms) != count or count not in (1, 2):
        raise FrontendError(f"{name}: einsum {equation!r} is lowered for one or two operands")
    if any(len(set(term)) != len(term) for term in (*terms, output)) or set(output) - set(inputs):
        raise FrontendError(f"{name}: einsum {equation!r} repeats a label in one operand (a diagonal) or outputs a "
                            "label no operand has")
    alone = [label for k, term in enumerate(terms) for label in term
             if label not in output and all(label not in other for other in terms[:k] + terms[k + 1:])]
    if alone:
        raise FrontendError(f"{name}: einsum {equation!r} sums label {alone[0]!r} of one operand alone (a reduction, "
                            "not a contraction); write the sum")
    if count == 1:
        return (0,), ((tuple(terms[0].index(label) for label in output),), None)
    if not [label for label in terms[0] if label in terms[1] and label not in output]:
        return None
    for first in (0, 1):            # either operand's free labels, then one free label of the other
        a, b = terms[first], terms[1 - first]
        contracted = [label for label in a if label in b and label not in output]
        batch = [label for label in a if label in b and label in output]
        left, right = [label for label in a if label not in b], [label for label in b if label not in a]
        if len(contracted) == 1 and len(right) == 1 and left and (len(left) == 1 or not batch):
            result = batch + left + right
            return (first, 1 - first), ((tuple(a.index(label) for label in batch + left + contracted),
                                         tuple(b.index(label) for label in batch + contracted + right)),
                                        tuple(result.index(label) for label in output))
    raise FrontendError(f"{name}: einsum {equation!r} is lowered to one matmul: one contracted label, one free label "
                        "of one operand and free labels of the other (several only without batch labels); merge or "
                        "add labels with a reshape first")


def einsums_as_matmul(gm: fx.GraphModule, inputs: tuple = ()) -> fx.GraphModule:
    """Rewrite ``torch.einsum`` to permutes, a broadcast expand and one batched ``matmul`` (`einsum_plan`); shapes
    come from the trace metadata or a fake run on ``inputs`` (neither: no expand)."""
    def permuted(x, order, created):
        if order == tuple(range(len(order))):
            return x
        swap = order == (*range(len(order) - 2), len(order) - 1, len(order) - 2)
        created.append(gm.graph.call_method("transpose", (x, -2, -1)) if swap else
                       gm.graph.call_method("permute", (x, *order)))
        return created[-1]

    def shape(operand):
        return getattr(operand.meta.get("val", operand.meta.get("example_value")), "shape", None) \
            if isinstance(operand, fx.Node) else None

    def extent(operand, axis):
        return None if shape(operand) is None else shape(operand)[axis]

    def expanded(x, at, rank, other, axis, created):
        created.append(gm.graph.call_method("size", (other, axis)))
        sizes = [-1] * rank
        sizes[at] = created[-1]
        created.append(gm.graph.call_method("expand", (x, *sizes)))
        return created[-1]

    def operands_of(node):
        operands = node.args[1:]
        return list(operands[0]) if len(operands) == 1 and isinstance(operands[0], (tuple, list)) else list(operands)

    plans, steps = {}, {}
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not torch.einsum:
            continue
        if node.kwargs or not isinstance(node.args[0], str):
            raise FrontendError(f"{node.name}: einsum needs a literal equation and no keyword arguments")
        if "." in node.args[0] or "->" not in node.args[0]:
            if inputs and any(shape(operand) is None for operand in operands_of(node)):
                _fake_shapes(gm, inputs)
            if all(shape(operand) is not None for operand in operands_of(node)):
                node.args = (explicit_equation(node.args[0], [len(shape(op)) for op in operands_of(node)]),
                             *node.args[1:])
        steps |= _pairwise_einsums(gm, node, operands_of(node))
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not torch.einsum:
            continue
        plan = einsum_plan(steps.get(node, node.name), node.args[0], len(operands_of(node)))
        if plan is not None:
            plans[node] = plan
    if not plans:
        return gm
    if inputs and any(shape(operand) is None for node in plans if len(operands_of(node)) == 2
                      for operand in operands_of(node)):
        _fake_shapes(gm, inputs)
    for node, (sequence, (orders, output)) in plans.items():
        operands = [operands_of(node)[k] for k in sequence]
        created = []
        with gm.graph.inserting_before(node):
            parts = [permuted(operand, order, created) for operand, order in zip(operands, orders)]
            if len(parts) == 2:
                (a, b), (first, second) = parts, orders
                ka, kb = extent(operands[0], first[-1]), extent(operands[1], second[-2])
                if ka == 1 and kb != 1:
                    a = expanded(a, -1, len(first), operands[1], second[-2], created)
                elif kb == 1 and ka != 1:
                    b = expanded(b, -2, len(second), operands[0], first[-1], created)
                created.append(gm.graph.call_function(operator.matmul, (a, b)))
            permuted(created[-1] if created else parts[0], output or (), created)
        inherit_meta(node, created)
        if created:
            _computed_by(node, created[-1])
        else:
            node.replace_all_uses_with(parts[0])
            gm.graph.erase_node(node)
    gm.recompile()
    return gm


def _pairwise_einsums(gm: fx.GraphModule, node: fx.Node, operands: list) -> dict[fx.Node, str]:
    """Rewrite an einsum of more than two operands to its left-to-right chain of two-operand einsums (the same function:
    each step sums the labels no later operand or the output has), ``node`` the last; each step's name for messages."""
    equation = node.args[0].replace(" ", "")
    if len(operands) < 3 or "->" not in equation or "." in equation:
        return {}
    inputs, output = equation.split("->")
    terms = inputs.split(",")
    if len(terms) != len(operands):
        return {}
    names, term, value = {}, terms[0], operands[0]
    for k in range(1, len(terms)):
        later = "".join(terms[k + 1:]) + output
        joined = output if k == len(terms) - 1 else "".join(
            dict.fromkeys(label for label in term + terms[k] if label in later))
        step = f"{term},{terms[k]}->{joined}"
        if k == len(terms) - 1:
            node.args = (step, value, operands[k])
            step_node = node
        else:
            with gm.graph.inserting_before(node):
                step_node = gm.graph.call_function(torch.einsum, (step, value, operands[k]))
            inherit_meta(node, [step_node])
        names[step_node] = f"{node.name} (step {k} of {equation!r})"
        term, value = joined, step_node
    return names


def _fake_shapes(gm: fx.GraphModule, inputs: tuple) -> None:
    """Every node's ``meta["val"]``, from a run on fake tensors with symbolic sizes (data-dependent ones unbacked): no
    parameter, buffer or random state changes."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp
    try:
        FakeTensorProp(gm, FakeTensorMode(allow_non_fake_inputs=True, shape_env=ShapeEnv())).propagate(*inputs)
    except Exception as error:
        raise FrontendError(f"einsum lowering reads its operands' shapes (a size-1 contracted label is broadcast) from "
                            f"a fake-tensor run, which failed: {error}") from error


def inherit_meta(node: fx.Node, created) -> None:
    """Give nodes a rewrite inserts for ``node`` its meta except its value (``val``, ``example_value``), so they keep
    its module path (structural positions agree across builds)."""
    for new in created:
        new.meta = {key: value for key, value in node.meta.items() if key not in ("val", "example_value")}


def inherit_inserted(start: fx.Node, node: fx.Node) -> None:
    """`inherit_meta` for the nodes a rewrite inserted between ``start`` and ``node``."""
    created, current = [], start.next
    while current is not node:
        created.append(current)
        current = current.next
    inherit_meta(node, created)


def _computed_by(node: fx.Node, new: fx.Node) -> None:
    """Make ``node`` compute what ``new`` (inserted before it, unused) computes, keeping ``node``'s name and users, and
    erase ``new``: an FX name, once used, is never handed out again."""
    node.op, node.target = new.op, new.target
    node.args, node.kwargs = new.args, new.kwargs
    node.graph.erase_node(new)


# torch's spelling of a functional (what torch.export records inside nn.RMSNorm) -> the functional the builder reads
FUNCTIONAL_SPELLINGS = {torch.rms_norm: F.rms_norm}


def canonical_functionals(gm: fx.GraphModule) -> None:
    """Rewrite a call of a functional's torch spelling (`FUNCTIONAL_SPELLINGS`) to the identical functional."""
    calls = [node for node in gm.graph.nodes if node.op == "call_function" and node.target in FUNCTIONAL_SPELLINGS]
    for node in calls:
        node.target = FUNCTIONAL_SPELLINGS[node.target]
    if calls:
        gm.recompile()


def canonical_addmm(gm: fx.GraphModule) -> None:
    """Rewrite ``addmm(bias, x, weight)`` with unit alpha and beta and a weight attribute (e.g. GPT-2's Conv1D) to the
    identical ``F.linear(x, weight.t(), bias)``."""
    rewritten = False
    for node in list(gm.graph.nodes):
        if node.target is not torch.addmm or len(node.args) != 3 or node.kwargs.keys() - {"alpha", "beta"} \
                or any(node.kwargs.get(key, 1) != 1 for key in ("alpha", "beta")) \
                or not isinstance(node.args[2], fx.Node) or node.args[2].op != "get_attr":
            continue
        bias, x, weight = node.args
        with gm.graph.inserting_before(node):
            transposed = gm.graph.call_method("t", (weight,))
            linear = gm.graph.call_function(F.linear, (x, transposed, bias))
        inherit_meta(node, (transposed, linear))
        node.replace_all_uses_with(linear)
        gm.graph.erase_node(node)
        rewritten = True
    if rewritten:
        gm.recompile()


def positional_shapes(gm: fx.GraphModule) -> None:
    """Rewrite ``x.reshape(shape=s)`` and ``x.view(size=s)`` to the identical positional ``x.reshape(s)``."""
    keywords = {"reshape": "shape", "view": "size"}
    rewritten = False
    for node in gm.graph.nodes:
        keyword = keywords.get(op_key(node))
        if keyword in node.kwargs and len(node.args) == 1:
            node.args = (*node.args, node.kwargs[keyword])
            node.kwargs = {key: value for key, value in node.kwargs.items() if key != keyword}
            rewritten = True
    if rewritten:
        gm.recompile()


def parameter_matmuls_as_linear(gm: fx.GraphModule) -> None:
    """Rewrite ``x @ W.t()`` (``.transpose``, ``.permute(1, 0)``, ``.T``) and ``x @ W`` for a 2-D parameter attribute W
    to the identical ``F.linear(x, W)`` and ``F.linear(x, W.t())`` (e.g. a lowered einsum ``btf,of->bto``)."""
    def parameter(node):
        if not isinstance(node, fx.Node) or node.op != "get_attr":
            return False
        value = attribute(gm, node.target)
        return isinstance(value, nn.Parameter) and value.ndim == 2

    def transposed(node):
        if not isinstance(node, fx.Node) or len(node.args) < 1 or not parameter(node.args[0]):
            return False
        rest = node.args[1:]
        return (node.op == "call_method" and (node.target == "t" and not rest or node.target == "transpose"
                                               and {d % 2 for d in rest} == {0, 1} and len(rest) == 2
                                               or node.target == "permute" and tuple(rest) in ((1, 0), ((1, 0),)))
                or node.op == "call_function" and node.target is getattr and tuple(rest) in (("T",), ("mT",)))

    rewritten = False
    for node in list(gm.graph.nodes):
        if op_key(node) != "matmul" or len(node.args) != 2 or node.kwargs:
            continue
        x, weight = node.args
        view = weight if transposed(weight) else None
        if view is not None:
            weight = view.args[0]
        elif parameter(weight):
            with gm.graph.inserting_before(node):
                weight = gm.graph.call_method("t", (weight,))
            inherit_meta(node, (weight,))
        else:
            continue
        with gm.graph.inserting_before(node):
            _computed_by(node, gm.graph.call_function(F.linear, (x, weight)))
        if view is not None and not view.users:
            gm.graph.erase_node(view)
        rewritten = True
    if rewritten:
        gm.recompile()


def canonical_activations(gm: fx.GraphModule) -> None:
    """Rewrite a subgraph that computes a registry activation's hand-written formula (`Activation.formulas`, e.g.
    GPT-2's tanh GELU) to that activation's call, when no other node reads its intermediates."""
    rewritten = False
    for formula, name in traced_formulas().items():
        activation = ACTIVATIONS[name]
        root = _formula_root(formula)
        erased = set()
        for node in list(gm.graph.nodes):
            binding = {}
            if node in erased or not _computes(root, node, binding):
                continue
            (source,) = binding.values()
            inner, pending = set(), [node]
            while pending:
                current = pending.pop()
                if current is not source and current not in inner:
                    inner.add(current)
                    pending += [arg for arg in current.all_input_nodes]
            if any(user not in inner for current in inner - {node} for user in current.users):
                continue
            with gm.graph.inserting_before(node):
                call = gm.graph.call_function(resolve(activation.functions[0]), (source,), dict(activation.options))
            inherit_meta(node, [call])
            node.replace_all_uses_with(call)
            for dead in [current for current in reversed(gm.graph.nodes) if current in inner]:
                gm.graph.erase_node(dead)
            erased |= inner
            rewritten = True
    if rewritten:
        gm.recompile()


def _computes(template, node, binding: dict) -> bool:
    """Whether ``node`` computes the template expression, up to the order of add / mul operands; ``binding`` maps the
    template's placeholder to the one node it reads."""
    if not isinstance(template, fx.Node):
        return not isinstance(node, fx.Node) and node == template
    if template.op == "placeholder":
        return binding.setdefault(template, node) is node
    if not isinstance(node, fx.Node) or op_key(node) != op_key(template) or node.kwargs \
            or len(node.args) != len(template.args):
        return False
    orders = [node.args]
    if op_key(node) in ("add", "mul") and len(node.args) == 2:
        orders.append(node.args[::-1])
    for args in orders:
        trial = dict(binding)
        if all(_computes(t, a, trial) for t, a in zip(template.args, args)):
            binding.update(trial)
            return True
    return False


@functools.cache
def _formula_root(formula: Callable) -> fx.Node:
    """The node a formula's FX trace returns."""
    return next(node for node in fx.symbolic_trace(formula).graph.nodes if node.op == "output").args[0]


CLAMPS = {"clamp": ("min", "max"), "clip": ("min", "max"), "clamp_min": ("min", None), "clamp_max": (None, "max"),
          "hardtanh": ("min_val", "max_val")}
HARDTANH_BOUNDS = (-1.0, 1.0)


def canonical_maps(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite floating-point elementwise maps to the identical composition of calls the builder reads:
    ``log_sigmoid(x)`` to ``-softplus(-x)``, ``addcmul(a, b, c, value=v)`` to ``a + b * c * v`` and a clamp to the
    one bound 0 (``clamp``, ``clip``, ``clamp_min``, ``clamp_max``) to ``relu(x)`` or ``-relu(-x)``, refusing any other
    (``hardtanh`` included); an in-place clamp (``clamp_``, ``inplace=True``) likewise where no other node
    sees its write (`fx_ops.overwritten`). An integer one (a clamp of token ids: `frontend._Builder.relabel`) is left
    as is. Returns whether it rewrote."""
    seen = set(overwritten(list(gm.graph.nodes), record).values())
    rewritten = False
    for node in list(gm.graph.nodes):
        key = op_key(node)
        clamp = key[:-1] if key and key.endswith("_") and key[:-1] in CLAMPS else key
        if node.op not in ("call_function", "call_method") or clamp not in ("log_sigmoid", "addcmul", *CLAMPS) \
                or not record[node.name].is_floating_point():
            continue
        start = node.prev
        with gm.graph.inserting_before(node):
            if key == "log_sigmoid":
                inner = gm.graph.call_function(operator.neg, (node_argument(node, "input", 0),))
                last = gm.graph.call_function(operator.neg, (gm.graph.call_function(F.softplus, (inner,)),))
            elif key == "addcmul":
                last = _addcmul(gm.graph, node)
            else:
                last = _clamp(gm.graph, node, clamp, node in seen)
        inherit_inserted(start, node)
        _computed_by(node, last)
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


def _addcmul(graph: fx.Graph, node: fx.Node) -> fx.Node:
    if node.kwargs.keys() - {"input", "tensor1", "tensor2", "value"} or len(node.args) > 3:
        raise FrontendError(f"{node.name}: addcmul takes its input, two tensors and a value (no out=)")
    a, b, c = (node_argument(node, name, k) for k, name in enumerate(("input", "tensor1", "tensor2")))
    value = node.kwargs.get("value", 1)
    if isinstance(value, fx.Node):
        raise FrontendError(f"{node.name}: addcmul with a computed value is not traced; write a + v * b * c")
    tracer = fx.proxy.GraphAppendingTracer(graph)
    return (fx.Proxy(a, tracer) + _times(fx.Proxy(b, tracer) * fx.Proxy(c, tracer), value)).node


def _clamp(graph: fx.Graph, node: fx.Node, key: str, seen: bool) -> fx.Node:
    """``seen``: whether another node reads the value an in-place spelling writes."""
    if "out" in node.kwargs:
        raise FrontendError(f"{node.name}: {key} with out= is not traced")
    if seen:
        raise FrontendError(f"{node.name} ({op_key(node)}) writes in place while another node reads it; write it out "
                            "of place")
    defaults = HARDTANH_BOUNDS if key == "hardtanh" else (None, None)
    named = [(name, default) for name, default in zip(CLAMPS[key], defaults) if name is not None]
    given = {name: node_argument(node, name, k + 1, default) for k, (name, default) in enumerate(named)}
    lo, hi = (given.get(name) for name in CLAMPS[key])
    if any(isinstance(bound, fx.Node) for bound in (lo, hi)):
        raise FrontendError(f"{node.name}: {key} with a tensor bound has no scale rule")
    if any(bound is not None and not math.isfinite(bound) and bound != side for bound, side in ((lo, -math.inf),
                                                                                                 (hi, math.inf))):
        raise FrontendError(f"{node.name}: {key} to [{lo}, {hi}]: a bound that is NaN or infinite on the clamped side "
                            "is no map the engine reads")
    lo, hi = (None if bound is None or math.isinf(bound) else bound for bound in (lo, hi))   # open side's inf: none
    if lo is None and hi is None:
        raise FrontendError(f"{node.name}: {key} with neither (finite) bound")
    if lo is not None and hi is not None or lo or hi:
        raise FrontendError(f"{node.name}: {key} to [{lo}, {hi}] has no rule: only clamp_min(x, 0) = relu(x) and "
                            "clamp_max(x, 0) = -relu(-x) are identities of maps the engine reads; any other bound "
                            "shifts values by rounding, passes a vanishing input's scale below a cap, or rounds the "
                            "bound in low precision; other clamps are not supported yet")
    x = fx.Proxy(node_argument(node, "input", 0), fx.proxy.GraphAppendingTracer(graph))
    return (F.relu(x) if hi is None else -F.relu(-x)).node


def _times(x, c):
    """``x * c``, or ``x`` itself for c = 1."""
    return x if c == 1 else x * c
