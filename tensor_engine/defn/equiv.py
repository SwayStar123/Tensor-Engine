"""Generators on a primitive term. The read wire supplies the DAG; the suffix restores
the operands and scalar literals erased by the read projection."""
from __future__ import annotations

import math
from functools import lru_cache
from numbers import Real
from typing import NamedTuple

from .. import core
from . import reads, term


def _detail(t):
    if isinstance(t, term.Param):
        return "param"
    if isinstance(t, term.Fac):
        return "factor"
    if isinstance(t, term.Const) and isinstance(t.value, Real) and not t.value:
        return "zero"
    if isinstance(t, term.Co) and t.fn == "clamp" and not t.attr:
        return "zero"
    if isinstance(t, term.Const) and isinstance(t.value, term.Numeric) and not t.value.op.attrs[t.value.attribute]:
        return "numericZero"
    if isinstance(t, term.Const) and t.labels and isinstance(t.value, (tuple, list)):
        data, shape = t.value, []
        while isinstance(data, (tuple, list)) and data:
            shape.append(len(data))
            data = data[0]
        return " ".join(["literal", str(len(shape)), *map(str, shape)])
    if isinstance(t, term.Red):
        return f"red {t.how} {t.groups}"
    if isinstance(t, term.Move) and isinstance(t.ix, term.Aff) and t.ix.fill:
        return "infinity" if math.isinf(t.ix.fill) and t.ix.fill < 0 else "fill"
    return "_"


def _program(op):
    from ..primitives import of
    from ..primitives.base import scoped_memo, term_for
    from .scalar import _function
    memo = scoped_memo("term actions")
    if op not in memo:
        defn = term_for(of(op), op)
        wire = reads._encode(op, defn, "reads.action", function=_function, visibility=False)
        memo[op] = " ".join((wire, str(int(op.param is not None)), *map(_detail, term.walk(defn.out))))
    return memo[op]


@lru_cache(maxsize=8192)
def _ask(text):
    return core.ask(text)


@core.verified(lambda op: ())
def odd(op):
    from ..primitives.base import slots
    names = slots(op)
    return tuple(names[int(i)] for i in _ask(_program(op) + " odd").split())


def _unknown(op, xs, w):
    from ..provenance import par_generic
    return par_generic(*(p for p in (*xs, w) if p is not None))


@core.verified(_unknown)
def signs(op, xs, w):
    from ..provenance import Parity
    ps = (*xs, w) if op.param is not None else xs
    ps = [None if q is None else Parity.of(q) for q in ps]
    active = _unknown(op, xs, w).mixed
    if not active:
        return Parity()
    # Sources with the same input character vector share a program.
    groups = [("", active)]
    for q in ps:
        masks = (("z", active),) if q is None else (("-1", q.odd), ("0", q.mixed), ("1", active & ~(q.odd | q.mixed)))
        groups = [(code + " " + token, bits & mask) for code, bits in groups for token, mask in masks if bits & mask]
    odd_bits = mixed = 0
    prefix = _program(op) + " flip"
    for code, mask in groups:
        result = _ask(prefix + code)
        if result == "-1":
            odd_bits |= mask
        elif result == "0":
            mixed |= mask
    return Parity(odd_bits, mixed)


def _items(tokens, item):
    return tuple(item(next(tokens)) for _ in range(int(next(tokens))))


class Shape(NamedTuple):
    affine: bool = False
    summed: bool = False
    history: bool = False
    diagonal: bool = False
    factor: bool = False
    value: tuple[int, ...] = ()
    exchange: tuple[int, ...] = ()
    order: tuple[str, ...] = ()
    slices: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    carried: tuple[int, ...] = ()
    fixed: tuple[int, ...] = ()
    storage: bool = True


@core.verified(lambda op: Shape())
def shape(op):
    return _shape(_program(op))


@lru_cache(maxsize=4096)
def _shape(program):
    tokens = iter(_ask(program + " shape").split())
    flags = [next(tokens) == "1" for _ in range(5)]
    i = next(tokens)
    return Shape(*flags, () if i == "_" else (int(i),), _items(tokens, int),
                 _items(tokens, core._unname), _items(tokens, core._unname), _items(tokens, core._unname),
                 _items(tokens, int), _items(tokens, int), next(tokens) == "1")


def _pinned(op):
    from ..primitives.base import rescaled
    return rescaled(op, {})


@core.verified(_pinned)
def scaling(op):
    from ..primitives.base import floor_bound, rescaled, slots
    program = _program(op)
    names = slots(op)
    result = _scales(program, names, False)
    # Only a conditional scale law needs the upstream moment calculation.
    if result[2] and floor_bound(op):
        result = _scales(program, names, True)
    return rescaled(op, *result)


@lru_cache(maxsize=4096)
def _scales(program, names, floor):
    from ..assumptions import NORM_EPS_NEGLIGIBLE
    tokens = iter(_ask(f"{program} scale {int(floor)}").split())

    def form():
        return {names[int(next(tokens))]: reads._ratio(tokens) for _ in range(int(next(tokens)))}
    degrees = form()
    ties = tuple(form() for _ in range(int(next(tokens))))
    stated = {names[i]: (NORM_EPS_NEGLIGIBLE,) for i in _items(tokens, int)}
    return degrees, ties, stated


@core.verified(lambda op: ())
def copies(op):
    tokens = iter(_ask(_program(op) + " copies").split())

    def item(j):
        k = next(tokens)
        return int(j), None if k == "_" else int(k)
    return _items(tokens, item)


@core.verified(lambda op, given, shared: frozenset())
def identical(op, given, shared):
    fields = [str(n) for axes in given for n in (len(axes), *sorted(axes))]
    tokens = iter(_ask(" ".join([_program(op), "identical", str(int(shared)), *fields])).split())
    return frozenset(_items(tokens, int))


@core.verified(lambda op, out: [frozenset()] * len(op.inputs))
def shifts(op, out):
    from ..primitives.base import FEATURES, KEYS, POSITION
    tokens = iter(_ask(_program(op) + " shifts").split())
    kinds = (POSITION, FEATURES, KEYS)
    return [frozenset(k for k in kinds if (s := next(tokens)) == "0" or s in ("1", "2") and k in out)
            for _ in op.inputs]


@core.verified(lambda op, axis: False)
def symmetric(op, axis):
    view = shape(op)
    return not view.storage and axis not in view.blocked


def _list(values):
    return " ".join([str(len(values)), *sorted(values)])


@core.verified(lambda op, out, direct, own, rule: [frozenset()] * len(direct))
def inherit(op, out, direct, own, rule):
    from ..index_maps import POSITION_WISE, position_map
    from ..primitives.base import PARAM, slots
    wise = rule is not None and position_map(op) == POSITION_WISE
    fields = ["reads.inherit", _list(out), str(len(direct))]
    for j, k, row in zip(slots(op), own, direct, strict=True):
        ties = () if rule is None else rule.ties
        fields.extend([_list(k), _list(row), str(int(wise and j != PARAM)), str(int(j == PARAM and not op.param.shape)),
                       core._fraction(rule.degrees.get(j, 0) if rule else 0), str(len(ties)),
                       *(core._fraction(t.get(j, 0)) for t in ties), str(int(rule is not None and j in rule.stated))])
    tokens = iter(_ask(" ".join(fields)).split())
    return [frozenset(_items(tokens, str)) for _ in range(int(next(tokens)))]


@core.verified(lambda op, dims: None)
def coordinate(op, dims):
    answer = _ask(_program(op) + " coordinate " + _list([core._name(d.name) for d in dims]))
    return None if answer == "_" else int(answer)
