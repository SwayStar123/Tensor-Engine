"""Rewrites of a traced fx graph into the calls the frontend's builder reads, each computing what it replaces:
augmented assignment out of place where no other node sees the write, ``torch.stack`` as ``torch.cat``, einsums as
batched matmuls, a parameter matmul or ``addmm`` as ``F.linear``, a hand-written activation formula as its call."""
from __future__ import annotations

import functools
import operator
import string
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
        if "." in node.args[0] or "->" not in node.args[0]:
            if inputs and any(shape(operand) is None for operand in operands_of(node)):
                _fake_shapes(gm, inputs)
            if all(shape(operand) is not None for operand in operands_of(node)):
                node.args = (explicit_equation(node.args[0], [len(shape(op)) for op in operands_of(node)]),
                             *node.args[1:])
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
        inherit_meta(node, created)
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


def inherit_meta(node: fx.Node, created) -> None:
    """Give nodes a rewrite inserts for ``node`` its meta except its value (``val``, ``example_value``), so they keep
    its module path (structural positions agree across builds)."""
    for new in created:
        new.meta = {key: value for key, value in node.meta.items() if key not in ("val", "example_value")}


def _computed_by(node: fx.Node, new: fx.Node) -> None:
    """Make ``node`` compute what ``new`` (inserted before it, unused) computes, keeping ``node``'s name and users, and
    erase ``new``: an FX name, once used, is never handed out again."""
    node.op, node.target = new.op, new.target
    node.args, node.kwargs = new.args, new.kwargs
    node.graph.erase_node(new)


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
