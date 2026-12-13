"""Generators on a primitive term. The read wire supplies the DAG; the suffix restores
the operands and scalar literals erased by the read projection."""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache, reduce
from numbers import Real
from typing import NamedTuple

from .. import core
from . import reads, term


def _detail(op, t):
    if isinstance(t, term.Input):
        layout = term.placement(op.inputs[t.index])
        return f"in {0 if layout is None else len(layout)}"
    if isinstance(t, term.Param):
        sides = (side[0] if side is not None else "_" for side in t.slots)
        return " ".join(["param", str(len(t.slots)), *sides])
    if isinstance(t, term.Fac):
        value = op.attrs.get("base_factor", 1.0)
        fixed = op.has_factor and op.factor is not None
        coefficient = "1 " + core._fraction(Fraction(value)) if math.isfinite(value) else "0"
        return f"factor {int(fixed)} {coefficient}"
    if isinstance(t, term.Const) and isinstance(t.value, Real) and not t.value:
        return "zero"
    if isinstance(t, term.Co) and t.fn == "clamp" and not t.attr:
        return "zero"
    if isinstance(t, term.Const) and isinstance(t.value, term.Numeric) and not t.value.op.attrs[t.value.attribute]:
        return "numericZero"
    if isinstance(t, term.Sel):
        scale, k = term._extent_law(t.executed_k)
        return f"select {int(scale is not None and not scale.powers)} {int(k or 0)} {int(t.finite)}"
    if isinstance(t, term.Const) and t.labels and isinstance(t.value, (tuple, list)):
        return _literal(t.value, t.labels)
    if isinstance(t, term.Pred):
        match t.pred:
            case ("=", term.Label(), ("table", ids, term.Label(), term.Label())):
                return _literal(ids, (), tag="lookup")
    if isinstance(t, term.Red):
        return f"red {t.how} {t.groups} {int(bool(t.axes))}"
    if isinstance(t, term.Move) and isinstance(t.ix, term.Radix) and t.ix.extents is None:
        return "unplaced"
    if isinstance(t, term.Move) and isinstance(t.ix, term.Aff) and t.ix.fill:
        return "infinity" if math.isinf(t.ix.fill) and t.ix.fill < 0 else "fill"
    return "_"


def _seq(xs):
    xs = list(xs)
    return str(len(xs)) + " " + " ".join(map(str, xs)) if xs else "0"


def _literal(value, labels, tag="literal"):
    """Storage extents, logical digits per storage axis and exact row-major entries."""
    import torch
    data = torch.as_tensor(value, dtype=torch.float64, device="cpu")
    if not data.numel() or not data.isfinite().all():
        return "_"
    widths = _seq(len(l.packed) or 1 for l in labels)
    cells = _seq(core._fraction(Fraction(x)) for x in data.flatten().tolist())
    return f"{tag} {_seq(data.shape)} {widths} {cells}"


def _counts(op, labels):
    ids = {None: 0}

    def intern(scale):
        return ids.setdefault(scale, len(ids))

    fields = []
    for lab in labels:
        law = lab.terms if lab.dim is not None or lab.count is not None else None
        fields.extend((intern(law), _seq(core._fraction(x) for _, x in law.powers) if law is not None else "0"))
    pairs = op.own_pairs
    fields.extend((intern(pairs.queries if pairs else None), intern(pairs.keys if pairs else None),
                   int("position_count" in op.attrs)))
    return " ".join(map(str, fields))


def _certificates():
    from ..claims import KEY_POSITION_NULL, NORM_SIGN_EQUIVARIANT, SINKHORN_EXECUTED
    facts = KEY_POSITION_NULL.facts.keys() | NORM_SIGN_EQUIVARIANT.facts.keys() | SINKHORN_EXECUTED.facts.keys()
    return _seq(map(core._name, sorted(facts)))


def _program(op):
    from ..primitives import of
    from ..primitives.base import scoped_memo, term_for
    from .scalar import _function
    memo = scoped_memo("term actions")
    if op in memo:
        return memo[op]
    defn = term_for(of(op), op)
    labels = {}
    wire = reads._encode(op, defn, "reads.action", function=_function, visibility=False, label_ids=labels)
    detail = " ".join(_detail(op, t) for t in term.walk(defn.out))
    program = f"{wire} {int(op.param is not None)} {detail} {_counts(op, labels)} " + _certificates()
    memo[op] = program
    return program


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
    return _project(_program(op) + " flip", (*xs, w) if op.param is not None else xs)


def _project(request, ps, own=None):
    from ..provenance import Parity, par_generic
    ps = [None if q is None else Parity.of(q) for q in ps]
    active = par_generic(*(p for p in ps if p is not None)).mixed
    if not active:
        return Parity()
    # Sources with the same input character vector share a program.
    groups = [("", active)] if own is None else [(" 1", active & own), (" 0", active & ~own)]
    for q in ps:
        masks = (("z", active),) if q is None else (("-1", q.odd), ("0", q.mixed), ("1", active & ~(q.odd | q.mixed)))
        groups = [(code + " " + token, bits & mask) for code, bits in groups for token, mask in masks if bits & mask]
    odd_bits = mixed = 0
    for code, mask in groups:
        result = _ask(request + code)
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
    factor: tuple[Fraction, bool] | None = None
    value: tuple[int, ...] = ()
    exchange: tuple[int, ...] = ()
    order: tuple[str, ...] = ()
    slices: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    carried: tuple[int, ...] = ()
    fixed: tuple[int, ...] = ()
    storage: bool = True
    coordinates: tuple = ()


@core.verified(lambda op: Shape())
def shape(op):
    return _shape(_program(op))


@lru_cache(maxsize=4096)
def _shape(program):
    tokens = iter(_ask(program + " shape").split())
    flags = [next(tokens) == "1" for _ in range(4)]
    tag = next(tokens)
    factor = None if tag == "_" else (reads._ratio(tokens), tag == "powered")
    i = next(tokens)
    return Shape(*flags, factor, () if i == "_" else (int(i),), _items(tokens, int),
                 _items(tokens, core._unname), _items(tokens, core._unname), _items(tokens, core._unname),
                 _items(tokens, int), _items(tokens, int), next(tokens) == "1", _view(tokens))


def _view(tokens):
    tag = next(tokens)
    if tag == "order":
        return tag, _items(tokens, int)
    if tag == "regroup":
        return tag, int(next(tokens)), int(next(tokens))
    return ()


def coordinates(op, held):
    from ..coordinates import regrouped
    match shape(op).coordinates:
        case ("order", slots):
            return tuple(held[k] for k in slots)
        case ("regroup", first, last):
            dims = op.output.dims
            return regrouped(held, first, last, dims[first:len(dims) - last])
    return None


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


def _given(op, given, shared):
    from ..primitives import of
    axes = given if given is not None else [()] * len(op.inputs)
    sums = [of(x.producer).fixed_sums(x.producer) if x.producer and any(axes) else () for x in op.inputs]
    return " ".join([str(int(shared)), *(_seq(sorted(row)) for row in (*axes, *sums))])


@core.verified(lambda op, given, shared: frozenset())
def identical(op, given, shared):
    tokens = iter(_ask(f"{_program(op)} identical {_given(op, given, shared)}").split())
    return frozenset(_items(tokens, int))


@core.verified(lambda op, out, given: [frozenset()] * (len(op.inputs) + (op.param is not None)))
def shifts(op, out, given):
    from ..primitives.base import KEYS, floor_bound, pairwise_contractions, slots
    program = _program(op)
    floor = bool(_scales(program, slots(op), False)[2]) and floor_bound(op)
    pairs = bool(op.param is not None and KEYS in out and op.inputs and pairwise_contractions(op.inputs[0]))
    fields = [program, "pull", _given(op, given, False), _list(out), str(int(floor)), str(int(pairs))]
    tokens = iter(_ask(" ".join(fields)).split())
    return [frozenset(_items(tokens, str)) for _ in range(int(next(tokens)))]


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
    # No named coordinates requested: one common factor, not independent channel scales.
    axes = () if dims is None else dims
    answer = _ask(_program(op) + " coordinate " + _list([core._name(d.name) for d in axes]))
    return None if answer == "_" else int(answer)


class Observation(NamedTuple):
    """The parameter action and which contraction the provenance sweep observes."""
    source: str
    transpose: bool
    growing: bool
    reduction: str
    axes: tuple = ()
    other: tuple = ()
    rank: int = 0


def observation(op):
    from .scalar import require_scalar
    require_scalar()     # interpreting a missing zero as a live slot would change the observer
    return _observation(_program(op))


@lru_cache(maxsize=4096)
def _observation(program):
    tokens = iter(_ask(program + " observe").split())
    source = next(tokens)
    transpose, growing = (next(tokens) == "1", next(tokens) == "1") if source == "matrix" else (False, False)
    reduction = next(tokens)
    args = source, transpose, growing, reduction
    if reduction == "state":
        return Observation(*args, tuple(map(int, tokens)))
    if reduction == "sum":
        return Observation(*args, _items(tokens, int))
    if reduction in ("paired", "product"):
        rank = int(next(tokens))
        return Observation(*args, _items(tokens, int), _items(tokens, int), rank)
    return Observation(*args)


def initial(op, xs, sweep):
    """Apply the term to the sweep's generators, including the opposite-side history."""
    from .. import provenance
    from ..primitives.base import sign_symmetric_draw
    p = op.param
    if sweep is None:
        # Without a distribution or history only the supplied slot flips are available.
        return signs(op, xs, None) if p is None else _unknown(op, xs, provenance.source(p.name))
    obs = observation(op)
    zero = p is not None and p.name in sweep.out.zero
    reread = p is not None and p.name in sweep.out.reread
    symmetric = obs.source == "addition" and not zero and sign_symmetric_draw(op)
    gaussian = p is not None and provenance.kind_of(p) == "nn"
    opposite = (p.name, not obs.transpose) if obs.source == "matrix" else None
    after = opposite in sweep.hist
    flags = (zero, symmetric, reread, sweep.data, gaussian, after)
    request = " ".join([_program(op), "init", *(str(int(v)) for v in flags)])
    fed = (reduce(provenance.par_merge, (sweep.out.parity[t.name] for t in sweep.fed[opposite]))
           if after else {})
    src = provenance.source(p.name) if p is not None else {}
    inputs = [None if t.name in sweep.out.zeros else x for t, x in zip(op.inputs, xs, strict=True)]
    return _project(request, (*inputs, src, fed), provenance._SOURCES.marked)
