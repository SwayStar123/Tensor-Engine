"""Rewrites of a traced fx graph into the calls the frontend's builder reads, each computing what it replaces:
augmented assignment out of place where no other node sees the write, an uninitialised buffer filled by slice writes
as ``torch.cat``, ``torch.stack`` as ``torch.cat``, einsums as batched matmuls, a ``type`` cast as ``to``, a parameter
matmul or ``addmm`` as ``F.linear``, a hand-written activation formula as its call."""
from __future__ import annotations

import functools
import operator
from typing import Any, Callable, Mapping

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from .activations import ACTIVATIONS, resolve, traced_formulas
from .errors import FrontendError
from .fx_ops import IN_PLACE_OPERATORS, node_argument, op_key, overwritten


class AugmentedProxy(fx.Proxy):
    """Records augmented assignment (``v += 1``) as the in-place operator it runs (`operator.iadd`), as Dynamo does;
    fx's own proxy records the out-of-place one, losing the write that another name or a view's base sees."""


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


UNINITIALISED = {"new_empty", "empty", "empty_like"}
OUT_OF_PLACE = "write the parts out of place (torch.cat)"


def _slice_write(node: fx.Node, buffer: fx.Node) -> tuple | None:
    """(index, written value, the nodes to erase) when ``node`` writes slices of ``buffer`` in place
    (``buffer[index] = value``, ``buffer[index].copy_(value)``, the index slices and ``...`` only: any other index
    is a scatter), else None."""
    write = None
    if not node.args or node.args[0] is not buffer:
        return None
    if node.op == "call_function" and node.target is operator.setitem and node.args[2] is not buffer:
        write = node.args[1], node.args[2], (node,)
    elif node.op == "call_function" and node.target is operator.getitem and len(node.users) == 1:
        copy, = node.users
        if copy.op == "call_method" and copy.target == "copy_" and copy.args[0] is node and not copy.users \
                and len(copy.args) == 2 and not copy.kwargs:
            write = node.args[1], copy.args[1], (copy, node)
    if write is None:
        return None
    items = write[0] if isinstance(write[0], tuple) else (write[0],)
    return write if all(item is Ellipsis or isinstance(item, slice) for item in items) else None


def _written_span(index, shape: tuple) -> tuple | None:
    """(dim, start, stop) of the one unit-step slice ``index`` takes of a tensor of ``shape`` (the last dim when it
    takes everything); None for any other index."""
    items = list(index) if isinstance(index, tuple) else [index]
    if items.count(Ellipsis) > 1:
        return None
    if Ellipsis in items:
        at = items.index(Ellipsis)
        items[at:at + 1] = [slice(None)] * (len(shape) - len(items) + 1)
    items += [slice(None)] * (len(shape) - len(items))
    if len(items) != len(shape) or any(bound is not None and type(bound) is not int
                                       for item in items for bound in (item.start, item.stop, item.step)):
        return None
    spans = [item.indices(size) for item, size in zip(items, shape)]
    partial = [dim for dim, (span, size) in enumerate(zip(spans, shape)) if span != (0, size, 1)]
    if len(partial) > 1 or any(spans[dim][2] != 1 for dim in partial):
        return None
    dim = partial[0] if partial else len(shape) - 1
    return dim, spans[dim][0], spans[dim][1]


def filled_buffers_as_cat(gm: fx.GraphModule, record: Mapping[str, Any]) -> bool:
    """Rewrite an uninitialised buffer (``new_empty``, ``torch.empty``) that slice writes (`_slice_write`) fill
    along one dim before anything reads it to the ``torch.cat`` of the written values, keeping its name; a buffer
    with slice writes that do not fill it so is refused. Returns whether it rewrote."""
    rewritten = False
    position = {n: i for i, n in enumerate(gm.graph.nodes)}
    for buffer in [n for n in gm.graph.nodes if op_key(n) in UNINITIALISED]:
        users = sorted(buffer.users, key=position.get)
        writes = [_slice_write(n, buffer) for n in users]
        written = [write for write in writes if write is not None]
        if not written:
            continue

        def refusal(reason: str, name: str = buffer.name) -> FrontendError:
            return FrontendError(f"{name}: {reason}; {OUT_OF_PLACE}")
        shape, dtype = tuple(record[buffer.name].shape), record[buffer.name].dtype
        if not shape:
            raise refusal("an uninitialised buffer with no dims is written in place")
        spans = [_written_span(index, shape) for index, _, _ in written]
        if None in spans or len({dim for dim, _, _ in spans}) != 1:
            raise refusal("an uninitialised buffer's in-place writes must each take one literal unit-step slice of "
                          "the same dim")
        dim = spans[0][0]
        order = sorted(range(len(spans)), key=lambda i: spans[i][1:])
        edges = [0, *(spans[i][2] for i in order)]
        if [spans[i][1] for i in order] != edges[:-1] or edges[-1] != shape[dim]:
            raise refusal(f"the slices written to the uninitialised buffer, {[spans[i][1:] for i in order]} of dim "
                          f"{dim}, do not tile its {shape[dim]} entries")
        last = max((nodes[0] for _, _, nodes in written), key=position.get)
        early = next((n for n, write in zip(users, writes) if write is None and position[n] < position[last]), None)
        if early is not None:
            raise refusal(f"{early.name} reads the uninitialised buffer before its last slice is written")
        for (_, start, stop), (_, value, _) in zip(spans, written):
            part = record[value.name] if isinstance(value, fx.Node) else None
            expected = (*shape[:dim], stop - start, *shape[dim + 1:])
            if not isinstance(part, torch.Tensor) or tuple(part.shape) != expected or part.dtype != dtype:
                found = f"{tuple(part.shape)} {part.dtype}" if isinstance(part, torch.Tensor) else repr(value)
                raise refusal(f"the write of {found} into the uninitialised buffer's slice of shape {expected} "
                              f"{dtype} broadcasts or casts it")
        anchor = last.next
        for _, _, nodes in written:
            for node in nodes:
                gm.graph.erase_node(node)
        anchor.prepend(buffer)          # after every written value, before every reader
        position[buffer] = position[last]
        buffer.op, buffer.target = "call_function", torch.cat
        buffer.args, buffer.kwargs = ([written[i][1] for i in order], dim), {}
        rewritten = True
    if rewritten:
        gm.recompile()
    return rewritten


def stacks_as_cat(gm: fx.GraphModule) -> fx.GraphModule:
    """Rewrite ``torch.stack(xs, dim)`` to its definition ``torch.cat([x.unsqueeze(dim) for x in xs], dim)``, keeping
    the stack's name and module path (every trace of a module rewrites it alike, so structural positions agree)."""
    stacks = [node for node in gm.graph.nodes if node.op == "call_function" and node.target is torch.stack]
    for node in stacks:
        tensors = node_argument(node, "tensors", 0)
        dim = node_argument(node, "dim", 1, 0)
        if node.kwargs.keys() - {"tensors", "dim"} or not isinstance(tensors, (tuple, list)):
            raise FrontendError(f"{node.name}: torch.stack needs a list of tensors and no out=")
        with gm.graph.inserting_before(node):
            parts = [gm.graph.call_method("unsqueeze", (tensor, dim)) for tensor in tensors]
            joined = gm.graph.call_function(torch.cat, (parts, dim))
        for created in (*parts, joined):
            created.meta = dict(node.meta)
        node.replace_all_uses_with(joined)
        name = node.name
        gm.graph.erase_node(node)
        joined._rename(name)
    if stacks:
        gm.recompile()
    return gm


def einsum_plan(name: str, equation: str, count: int) -> tuple | None:
    """How ``torch.einsum(equation)`` of ``count`` operands is a batched matmul: each operand's permutation (batch
    labels, then its free labels, the one contracted label inner) and the output's; None for two operands with no
    contracted label (an outer product, read by `frontend._product_factors`)."""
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
        return ((tuple(terms[0].index(label) for label in output),), None)
    a, b = terms
    contracted = [label for label in a if label in b and label not in output]
    if not contracted:
        return None
    batch = [label for label in a if label in b and label in output]
    left, right = [label for label in a if label not in b], [label for label in b if label not in a]
    if len(contracted) > 1 or len(right) != 1 or not left or len(left) > 1 and batch:
        raise FrontendError(f"{name}: einsum {equation!r} is lowered to one matmul: one contracted label, one free "
                            "label of the second operand and free labels of the first (several only without batch "
                            "labels); merge or add labels with a reshape first")
    result = batch + left + right
    return ((tuple(a.index(label) for label in batch + left + contracted),
             tuple(b.index(label) for label in batch + contracted + right)),
            tuple(result.index(label) for label in output))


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

    plans = {}
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target is not torch.einsum:
            continue
        if node.kwargs or not isinstance(node.args[0], str):
            raise FrontendError(f"{node.name}: einsum needs a literal equation and no keyword arguments")
        plan = einsum_plan(node.name, node.args[0], len(operands_of(node)))
        if plan is not None:
            plans[node] = plan
    if not plans:
        return gm
    if inputs and any(shape(operand) is None for node in plans if len(operands_of(node)) == 2
                      for operand in operands_of(node)):
        _fake_shapes(gm, inputs)
    for node, (orders, output) in plans.items():
        operands = operands_of(node)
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
        for new in created:
            new.meta = {key: value for key, value in node.meta.items() if key not in ("val", "example_value")}
        if created:
            _computed_by(node, created[-1])
        else:
            node.replace_all_uses_with(parts[0])
            gm.graph.erase_node(node)
    gm.recompile()
    return gm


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


def _computed_by(node: fx.Node, new: fx.Node) -> None:
    """Make ``node`` compute what ``new`` (inserted before it, unused) computes, keeping ``node``'s name and users, and
    erase ``new``: an FX name, once used, is never handed out again."""
    node.op, node.target = new.op, new.target
    node.args, node.kwargs = new.args, new.kwargs
    node.graph.erase_node(new)


def type_casts_as_to(gm: fx.GraphModule) -> None:
    """Rewrite the cast ``x.type(dtype)`` to the identical ``x.to(dtype)`` (``x.type()`` names the type, and stays)."""
    casts = [node for node in gm.graph.nodes if node.op == "call_method" and node.target == "type"
             and isinstance(node_argument(node, "dtype", 1), torch.dtype) and not node.kwargs.keys() - {"dtype"}]
    for node in casts:
        node.target = "to"
    if casts:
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
        node.replace_all_uses_with(linear)
        gm.graph.erase_node(node)
        rewritten = True
    if rewritten:
        gm.recompile()


def parameter_matmuls_as_linear(gm: fx.GraphModule) -> None:
    """Rewrite ``x @ W.t()`` (``.transpose``, ``.permute(1, 0)``, ``.T``) and ``x @ W`` for a 2-D parameter attribute W
    to the identical ``F.linear(x, W)`` and ``F.linear(x, W.t())`` (e.g. a lowered einsum ``btf,of->bto``)."""
    def parameter(node):
        if not isinstance(node, fx.Node) or node.op != "get_attr":
            return False
        value = gm
        for atom in node.target.split("."):
            value = getattr(value, atom)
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
