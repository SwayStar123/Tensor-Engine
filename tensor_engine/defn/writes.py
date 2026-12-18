"""One summary per DAG node. Its flip witnesses are checked against the
conditioning set at the use, not by walking the DAG once per path."""
from __future__ import annotations

from typing import NamedTuple

from .. import core, provenance
from ..primitives.base import PARAM, _upstream_ops, _upstream_params, sign_symmetric_draw, unknown_value
from .memo import dependent
from .scalar import _list


def bits(*flags):
    return " ".join(str(int(x)) for x in flags)


@dependent
def _ancestors(op):
    return tuple(o for t in op.inputs for o in _upstream_ops(t))


def draw(op, zero=None):
    """External draw evidence. The effective start belongs to the sweep, never to the term cache."""
    from ..primitives import of
    if op is None or op.param is None:
        return "0 0 0 0 0 0 0"
    p = op.param
    ancestors = _ancestors(op) if p.tied else ()
    return bits(provenance.zero_at_init(p) if zero is None else p.name in zero,
                sign_symmetric_draw(op), op.value_mapped, p.tied, p.depth_tied,
                any(of(o).stream_role is not None for o in ancestors),
                any(o.param is not None and o.param.name == p.name for o in ancestors))


def fresh(op):
    from .init import ask
    return core.available() and ask("fresh " + draw(op)) == "1"


class Witness(NamedTuple):
    kind: str = "_"
    flips: frozenset = frozenset()
    axes: frozenset = frozenset()

    def given(self, others):
        from .init import ask
        if not self.flips:
            return self
        names = {name: k for k, name in enumerate(self.flips)}
        reads = frozenset().union(*(_upstream_params(x) for x in others))
        wire = f"given {self.kind} {_list(names.values())} {_list(names[n] for n in reads if n in names)}"
        return self if ask(wire) == self.kind else Witness()


def witness(t, *given):
    if not core.available():
        return Witness()
    # Local memo also covers callers outside a derivation. No reuse across zero sets.
    cache = provenance.once_in_scope("write summaries", (), None, dict, False)

    def visit(x):
        if x not in cache:
            cache[x] = _node(x, visit)
        return cache[x]

    return visit(t).given(given)


def _node(t, visit):
    from ..primitives import of
    from .init import ask
    op = t.producer
    if op is None:
        return Witness()
    rule = of(op)
    slots = rule.odd_slots(op)
    if op.param is not None:
        kind = ask(f"leaf {draw(op)} " + bits(PARAM in rule.linear_inputs(op), PARAM in slots))
        if kind == "z":
            return Witness("z", axes=frozenset(t.dims))
        if kind == "o":
            return Witness("o", frozenset({op.param.name}), frozenset(op.param.out_dims).intersection(t.dims))
        # A fixed coefficient is unchanged by the input flip; an added
        # coefficient passes the input only on a certified zero shift.
        if rule.adds_param:
            from .queries import passes_shift
            if not passes_shift(op, provenance.zero_at_init(op.param)):
                return Witness()
            slots = (0,)
        elif op.value_mapped or unknown_value(op) is not None:
            return Witness()
    elif rule.sums_operands:
        acc = Witness("z", axes=frozenset(t.dims))
        for i, x in enumerate(op.inputs):
            part = visit(x).given(op.inputs[:i] + op.inputs[i + 1:])
            kind = ask(f"sum {acc.kind} {part.kind}")
            if kind == "_":
                return Witness()
            acc = Witness(kind, acc.flips | part.flips, acc.axes & part.axes if x.dims == t.dims else frozenset())
        return acc
    odd = tuple(i for i in slots if i != PARAM)
    for i in odd:
        x = op.inputs[i]
        part = visit(x).given(op.inputs[:i] + op.inputs[i + 1:])
        kind = ask(f"pass {_list(odd)} {i} {part.kind}")
        if kind != "_":
            return Witness(kind, part.flips, part.axes if x.dims == t.dims else frozenset())
    return Witness()
