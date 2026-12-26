"""The tensors that cannot vary, decided in the verified core (`Core/Constancy.lean`: `constant_sound`, `hull_sound`).
The graph is sent entry by entry, one node per tensor: a fixed entrywise op (`entrywise_cones.scalar_cone_op`) as its
scalar multiple or its term's instructions, every other tensor an atom in its producer's declared range. A constant
tensor takes one value at every value of the atoms, so of the inputs and parameters: its total derivative in anything
upstream is zero in exact arithmetic. A parameter's use every path from which to the loss passes one (`cut_uses`,
decided in `Core/ConstancyCut.lean`) passes it no gradient in exact arithmetic (in floats a rounding residue): `onset`
leaves a parameter whose every use is cut unstepped, `GRADIENT_CUT_PARAMETER` stated. Each tensor's hull bounds its
entries (never a law: nothing says a value is attained).

Trusted: the encoding (each node is its op entry by entry; each op's output, inputs, parameter use and stream start,
and the loss inputs), the producers' declared bounds and the activations' flat pieces, and the step from a constant
tensor on every path to a zero gradient (`loss_eq` proves the forward equality, not the per-use binding). Without the
core nothing is read: no tensor is constant, every hull is unbounded and no use is cut."""
from __future__ import annotations

import math
from fractions import Fraction
from numbers import Real
from urllib.parse import quote

from . import core, premise_decisions, rule_memo
from .activations import ACTIVATIONS
from .assumptions import ATTAINED_GATE_CHANGE, ATTAINED_GATE_GRADIENT
from .defn import term
from .defn.memo import term_for
from .entrywise_cones import scalar_cone_op
from .exponents import ONE
from .graph import Graph, Op, Tensor
from .uniform_value import DTYPES

Hull = tuple[Fraction | None, Fraction | None] | None    # (low, high), an end None unbounded; None: no entry
_TERM = {"add": 2, "sub": 2, "mul": 2, "neg": 1, "exp": 1}     # instruction -> arity


def _rat(value) -> str:
    q = Fraction(value)
    return f"{q.numerator} {q.denominator}"


def _end(value) -> str:
    return "_" if value is None or not math.isfinite(value) else _rat(value)


def _declared(op: Op | None) -> str:
    """The producer's declared bounds (`Primitive.value_bounds`) as a node's range."""
    from .primitives import of
    bounds = None if op is None else of(op).value_bounds(op)
    return "_ _" if not bounds else f"{_end(bounds[0])} {_end(bounds[1])}"


def _activation(fn: str, arg: int) -> str:
    """An activation node: its sign and flat pieces, an end included where the executed derivative vanishes there."""
    phi = ACTIVATIONS[fn]
    pieces = []
    for low, high in phi.flat:
        at = low if math.isfinite(low) else high if math.isfinite(high) else 0.0
        closed = [math.isfinite(end) and all(phi.derivative_vanishes(end, dtype) for dtype in DTYPES)
                  for end in (low, high)]
        pieces += [_end(low), str(int(closed[0])), _end(high), str(int(closed[1])), _rat(phi.flat_value(at))]
    return " ".join(["act", str(int(phi.nonnegative)), str(len(phi.flat)), *pieces, str(arg)])


def _power(power) -> str:
    return ",".join(f"{quote(axis, safe='')}:{p}" for axis, p in power.powers)


def _term_nodes(op: Op, slots: list[int], nodes: list[str]) -> int | None:
    """Appends ``op``'s term as nodes over its inputs' ``slots``: its output's node; None (nothing appended) where it
    is not a fixed entrywise term of dense inputs at the output's labels, finite literals and plain instructions."""
    from .primitives import of
    definition = term_for(of(op), op)
    if definition is None or not isinstance(definition.out, term.Co):
        return None
    for node in term.walk(definition.out):
        if isinstance(node, term.Input):
            if node.one_hot or node.labels != definition.out.labels:
                return None
        elif isinstance(node, term.Const):
            if node.table is not None or isinstance(node.value, bool) or not isinstance(node.value, Real) \
                    or not math.isfinite(node.value):
                return None
        elif not isinstance(node, term.Co) or node.attr is not None:
            return None
    at: dict[int, int] = {}
    for node in term.walk(definition.out):
        if isinstance(node, term.Input):
            at[id(node)] = slots[node.index]
            continue
        args = [] if isinstance(node, term.Const) else [at[id(a)] for a in node.args]
        if isinstance(node, term.Const):
            line = f"const {_rat(node.value)}"
        elif node.fn == "identity" and len(args) == 1:
            at[id(node)] = args[0]
            continue
        elif _TERM.get(node.fn) == len(args):
            line = " ".join([node.fn, *map(str, args)])
        elif node.fn.partition("@")[0] in ACTIVATIONS and len(args) == 1:
            line = _activation(node.fn, args[0])
        else:
            line = "atom"
        nodes.append(f"{line} _ _")
        at[id(node)] = len(nodes) - 1
    return at[id(definition.out)]


def _op_nodes(op: Op, index: dict[str, int], nodes: list[str]) -> None:
    """Appends ``op``'s nodes, its output's last with the declared range."""
    from .primitives import of
    slots = [index[x.name] for x in op.inputs]
    declared = _declared(op)
    if scalar_cone_op(op):
        if (multiplier := of(op).scalar_multiplier(op)) and math.isfinite(multiplier[1]):
            slot, coefficient, power = multiplier
            powers = [] if power == ONE else [_power(power)]
            nodes.append(" ".join(["scale", _rat(coefficient), str(len(powers)), *powers, str(slots[slot]), declared]))
            return
        start = len(nodes)
        if (out := _term_nodes(op, slots, nodes)) is not None:
            if out == len(nodes) - 1 and out >= start:
                nodes[out] = f"{nodes[out].removesuffix(' _ _')} {declared}"
            else:       # the term is one of its inputs
                nodes.append(f"scale 1 1 0 {out} {declared}")
            return
    nodes.append(f"atom {declared}")


def _op_line(op: Op, index: dict[str, int]) -> str:
    """``op`` as a cut's graph op: its output, whether it uses a parameter, the stream start it updates, its inputs."""
    stream = str(index[Graph.stream_of(op.output).name]) if op.stream_role == "update" else "_"
    ins = [str(index[x.name]) for x in op.inputs]
    return " ".join(["op", str(index[op.output.name]), str(int(op.param is not None)), stream, str(len(ins)), *ins])


def _read(graph: Graph) -> tuple[dict[str, tuple[bool, Hull]], frozenset[str]]:
    """Per tensor: whether it cannot vary, and its hull; and the cut parameter uses (by output name)."""
    if not core.available():
        return {name: (False, (None, None)) for name in graph.tensors}, frozenset()
    index, nodes = {}, []
    for t in graph.tensors.values():
        if t.producer is None:
            nodes.append(f"atom {_declared(None)}")
            index[t.name] = len(nodes) - 1
    for op in graph.ops:
        _op_nodes(op, index, nodes)
        index[op.output.name] = len(nodes) - 1
    loss = [str(index[t.name]) for t in graph.loss_inputs]
    ops = [_op_line(op, index) for op in graph.ops]
    *replies, cut = core.ask("\n".join(["constancy", *nodes, "cut", *ops, " ".join(["loss", str(len(loss)), *loss])])
                             ).split("\n")
    names = {i: name for name, i in index.items()}

    def hull(low: str, high: str) -> Hull:
        return None if low == "!" else tuple(None if end == "_" else Fraction(end) for end in (low, high))
    read = {name: (replies[i].split()[0] == "1", hull(*replies[i].split()[1:])) for name, i in index.items()}
    return read, frozenset(names[int(i)] for i in cut.split()[1:])


def _reading(graph: Graph) -> tuple[dict[str, tuple[bool, Hull]], frozenset[str]]:
    return rule_memo.once(("constancy", graph), graph, lambda: _read(graph))


def reading(graph: Graph) -> dict[str, tuple[bool, Hull]]:
    return _reading(graph)[0]


def hull(graph: Graph, t: Tensor) -> Hull:
    return reading(graph)[t.name][1]


def cut_uses(graph: Graph) -> frozenset[str]:
    """The parameter uses (by output name) every path from which to the loss passes a tensor that cannot vary, decided
    in the core (`Core/ConstancyCut.lean`: `cutUses_iff`); that each passes its parameter a gradient zero in exact
    arithmetic is trusted. A path follows an op's inputs and a block's update to its stream start
    (`Graph.downstream_tensors`)."""
    return _reading(graph)[1]


# the premises whose statement places the op's input in [-b, b] (a gate's mean square at most 1; its change read on
# entries in [-2, 2])
INPUT_RANGE = {ATTAINED_GATE_GRADIENT.name: 1, ATTAINED_GATE_CHANGE.name: 2}


@premise_decisions.decides(ATTAINED_GATE_GRADIENT)
@premise_decisions.decides(ATTAINED_GATE_CHANGE)
def _input_outside_its_range(d, statement) -> list[premise_decisions.Ruling]:
    """Refuted at each op whose rows rest on it (`positivity.READINGS`) and whose input's hull never enters the
    premised range."""
    from .claims.attainment import READINGS, role_prefix     # cycle: the claims read the primitives
    bound, found = INPUT_RANGE[statement.name], []
    kinds = [key for key, premises in READINGS.items() if statement in premises]
    for op in d.graph.ops:
        if not any(op.kind == key[0] and key[4].startswith(role_prefix(op)) for key in kinds):
            continue
        h = hull(d.graph, op.inputs[0])
        if h is None or h[1] is not None and h[1] < -bound or h[0] is not None and h[0] > bound:
            found.append(premise_decisions.Ruling(
                op.output.name, f"its input {op.inputs[0].name} never enters [-{bound}, {bound}]"))
    return found
