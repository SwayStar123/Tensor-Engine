"""First-step coefficients of an op read from its term and its adjoint (`diff.adjoint`), structurally: a term is a
constant c times one of the readable forms (c T, T / c, -T, peeled until none is left), each reading its operands as
linear forms (constants times one input, `_combination`):
- a sum of forms with a constant or one drawn parameter (a fixed zero: no form),
- a product of two forms of distinct inputs, a mask draw times a form,
- a registered scalar function of one form.
A constant may be the op's own parameter at a known init value, whose gradient the adjoint gives
(`_parameter_gradient`). An adjoint is read as the seed times a constant times at most one factor (`_cotangent`), which
must be the term's own partial (`diff.partial`)."""
from __future__ import annotations

import math
from contextvars import ContextVar
from functools import wraps
from dataclasses import fields, replace
from fractions import Fraction

from ..activations import ACTIVATIONS
from ..exponents import Mono
from .. import measurable
from . import diff
from .mask import Inverted
from .term import FEATURE, POSITION, Co, Const, Draw, Fac, Fold, Input, Move, Param, Red, Slot, Stop, Term, co, walk

def _divide(a: float, b: float) -> float | None:
    return None if b == 0 else a / b


_ARITHMETIC = {"mul": lambda a, b: a * b, "div": _divide, "neg": lambda a: -a}


def _alike(a: Term, b: Term) -> bool:
    """Whether two terms range over the same labels, in any order (a commutative operand order sets the output's)."""
    return set(a.labels) == set(b.labels)


_READ = ContextVar("linear_step_read", default=None)


def _memoized(fn):
    """Term answers share one evaluation, never a later shape or step context."""
    @wraps(fn)
    def lookup(t, op, ctx):
        state = _READ.get()
        if state is None or state[0] is not op or state[1] is not ctx:
            token = _READ.set((op, ctx, {}))
            try:
                return lookup(t, op, ctx)
            finally:
                _READ.reset(token)
        memo = state[2]
        if (fn, t) not in memo:
            memo[fn, t] = fn(t, op, ctx)
        return memo[fn, t]
    return lookup


@_memoized
def _constant(t: Term, op, ctx) -> float | None:
    """The finite value of a term made only of numbers and the engine's multiplier, None for any other term."""
    if isinstance(t, Fac):
        value = float(ctx.factor(op))
    elif isinstance(t, Const):
        value = t.resolve(ctx)
        value = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    elif isinstance(t, Param):
        from ..primitives.base import init_value, unknown_value
        value = None if unknown_value(op) is not None else init_value(op, ctx)
    elif isinstance(t, Co) and t.fn == "ones_like":
        value = 1.0
    elif isinstance(t, Co) and t.fn in _ARITHMETIC:
        args = [_constant(a, op, ctx) for a in t.args]
        value = None if None in args else _ARITHMETIC[t.fn](*args)
    else:
        value = None
    return value if value is not None and math.isfinite(value) else None


@_memoized
def _growth(t: Term, op, ctx) -> Mono | None:
    """The growth exponent of a constant term: the engine's multiplier's, a literal's O(1) or a stated scale, combined
    by the arithmetic; None where one is not derived."""
    if isinstance(t, Fac):
        scale = getattr(ctx, "factor_scale", None)
        return None if scale is None else scale(op)
    if isinstance(t, Param):
        return None
    if isinstance(t, Const):
        return t.scale if t.scale is not None else None if callable(t.value) else Mono()
    if isinstance(t, Co) and t.fn in _ARITHMETIC:
        g = [_growth(a, op, ctx) for a in t.args]
        return None if None in g else g[0] + g[1] if t.fn == "mul" else g[0] - g[1] if t.fn == "div" else g[0]
    return Mono()


@_memoized
def _combination(t: Term, op, ctx) -> dict[int, tuple[float, Mono | None]] | None:
    """{input index: (c, its growth, `_growth`)} where the output's value is Sum c x of inputs of the same labels
    (empty for a fixed zero), None for any other term."""
    if isinstance(t, Input):
        return None if t.one_hot else {t.index: (1.0, Mono())}
    if isinstance(t, Stop):
        return _combination(t.arg, op, ctx)
    if isinstance(t, Fold):
        return _combination(t.step, op, ctx)
    if isinstance(t, Co) and t.fn in ("add", "sub", "neg"):
        parts = [_combination(a, op, ctx) for a in t.args]
        if None in parts or any(not _alike(a, t) and part for a, part in zip(t.args, parts)):
            return None         # a zero of other labels broadcasts; an input's must be the sum's
        out: dict[int, tuple[float, Mono | None]] = {}
        for k, part in enumerate(parts):
            sign = -1.0 if t.fn == "neg" or t.fn == "sub" and k else 1.0
            for i, (c, growth) in part.items():
                if out.setdefault(i, (0.0, growth))[1] != growth:
                    return None         # one input under two different growths: no single scale
                out[i] = (out[i][0] + sign * c, growth)
        return {i: v for i, v in out.items() if v[0] != 0}
    if isinstance(t, Co) and t.fn in ("mul", "div"):
        for factor, rest in ((t.args[1], t.args[0]), *(((t.args[0], t.args[1]),) if t.fn == "mul" else ())):
            if (c := _constant(factor, op, ctx)) is not None and (inner := _combination(rest, op, ctx)) is not None:
                if not _alike(t, rest) or c == 0 and t.fn == "div":
                    return None
                if c == 0:
                    return {} if _zero(factor, op, ctx) else None
                g = _growth(factor, op, ctx)
                g = None if g is None else g if t.fn == "mul" else -g
                return {i: (v * c if t.fn == "mul" else v / c, None if q is None or g is None else q + g)
                        for i, (v, q) in inner.items()}
        return None
    return {} if _constant(t, op, ctx) is not None and _zero(t, op, ctx) else None


@_memoized
def _zero(t: Term, op, ctx) -> bool:
    """Whether a finite constant term is exactly zero, decided on its literals (a rounded product can underflow to 0):
    a zero literal, or a product, quotient or negation whose numerator has one."""
    if isinstance(t, Const):
        value = t.resolve(ctx)
        return isinstance(value, (int, float)) and not isinstance(value, bool) and Fraction(value) == 0
    if isinstance(t, Co) and t.fn in ("mul", "neg"):
        return any(_zero(a, op, ctx) for a in t.args)
    return isinstance(t, Co) and t.fn == "div" and _zero(t.args[0], op, ctx)


def _same(a, b) -> bool:
    """Whether two terms, or their fields, are structurally equal."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, Term):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, tuple):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


def _unit_required(op, quantity, witnessed):
    from ..errors import FirstStepRefused
    if not witnessed:
        raise FirstStepRefused(f"{op.output.name}: the {quantity} rounds to one without a unit witness")


def _cotangent(t: Term, op, ctx, units_only=False) -> tuple[float, Term | None] | None:
    """(c, f) where an adjoint term is the seed `Slot` times the constant c times at most one other factor f (None:
    none), as nested products in any order. For an additive seed accept only literal unit signs."""
    if isinstance(t, Slot):
        return 1, None
    if isinstance(t, diff.Transpose):
        return _cotangent(t.grad, op, ctx, units_only)
    if not isinstance(t, diff.Differential):
        return None
    c, others, seeded = 1, [], False
    for a in t.args:
        if (k := _constant(a, op, ctx)) is not None:
            if units_only and not (isinstance(a, Const) and a.value in (-1, 1)):
                return None
            c *= k
        elif isinstance(a, (Slot, diff.Differential, diff.Transpose)):
            if seeded or (inner := _cotangent(a, op, ctx, units_only)) is None:
                return None
            seeded, c = True, c * inner[0]
            others += [] if inner[1] is None else [inner[1]]
        else:
            others.append(a)
    return (c, others[0] if others else None) if seeded and len(others) <= 1 else None


def _cotangent_factor(t: Term, op, ctx) -> float | None:
    """c where an adjoint term is the seed times the constant c alone, else None."""
    read = _cotangent(t, op, ctx)
    return None if read is None or read[1] is not None else read[0]


def _slope(d: Term, t: Co, k: int, op, ctx) -> float | None:
    """c where the adjoint ``d`` of an input is the seed times the constant c times the partial of ``t`` at its operand
    ``k`` (`diff.partial`; a constant partial is read with the constants), else None."""
    read = _cotangent(d, op, ctx)
    if read is None:
        return None
    c, factor = read
    partial = diff.partial(t, k)
    if factor is not None:
        return c if _same(factor, partial) else None
    slope = _constant(partial, op, ctx)
    return None if not slope else c / slope


def _form(t: Term, op, ctx) -> tuple[int, float] | None:
    """(input index, c) where t is c times one input (`_combination`), None for any other term."""
    found = _combination(t, op, ctx)
    if found is None or len(found) != 1:
        return None
    (i, (c, _)), = found.items()
    return i, c


def _addends(t: Term):
    """Flatten unshared sums only. Leave shared terms for the memoized linear combination reader."""
    seen, shared = set(), set()
    for node in walk(t):
        for arg in node.operands:
            if arg in seen:
                shared.add(arg)
            seen.add(arg)
    pending = [(1., t)]
    while pending:
        sign, node = pending.pop()
        if node not in shared and isinstance(node, Co) and node.fn in ("add", "sub", "neg"):
            for k in reversed(range(len(node.args))):
                pending.append((-sign if node.fn == "neg" or node.fn == "sub" and k else sign, node.args[k]))
        else:
            yield sign, node


def _split(t: Term, op, ctx):
    """(k, draws, found) where t is the constant k plus the (sign, `Param`) summands ``draws`` that are not constants
    plus the linear combination ``found`` of inputs (`_combination`) over t's labels, in any order of the addends; None
    for any other term."""
    k, draws, rest = 0.0, [], []
    for sign, a in _addends(t):
        if (c := _constant(a, op, ctx)) is not None:
            k += sign * c
        elif isinstance(a, Param):
            draws.append((sign, a))
        else:
            rest.append(a if sign > 0 else co("neg", a))
    if not rest:
        return k, draws, {}
    total = co("add", *rest)
    found = _combination(total, op, ctx) if _alike(total, t) else None
    return None if found is None else (k, draws, found)


def _peel(t: Term, op, ctx, *, structure_only=False) -> tuple[float, Term] | None:
    """(c, T) where t is the constant c times T over the same labels (c T, T c, T / c or -T), else None. A constant made
    of the op's parameter is not peeled: its gradient is not the rest's (`_summed` reads it)."""
    if not isinstance(t, Co):
        return None
    if t.fn == "neg":
        c, rest = -1.0, t.args[0]
    elif t.fn in ("mul", "div"):
        operands = ((t.args[1], t.args[0]), *(((t.args[0], t.args[1]),) if t.fn == "mul" else ()))
        found = next(((c, factor, rest) for factor, rest in operands if (c := _constant(factor, op, ctx)) is not None
                      and not any(isinstance(n, Param) for n in walk(factor))), None)
        if found is None:
            return None
        c, factor, rest = found
        if c == 0 and not _zero(factor, op, ctx):
            return None         # a rounded product underflowed to 0: not a fixed zero
        c = _divide(1.0, c) if t.fn == "div" else c
        # A supplied multiplier or literal is the applied value; a composite can round to one.
        if not structure_only and c == 1:
            _unit_required(op, "first-step scale", not isinstance(factor, Co) or factor.fn == "ones_like")
    else:
        return None
    return None if c is None or not _alike(rest, t) else (c, rest)


def _through(rule, factors):
    """``rule`` of an op's linear forms of its inputs as a rule of the inputs: each input's gradient is its form's times
    |c| (``factors``: the adjoint's constants, None for a gradient that does not flow)."""
    from ..step_constants import scaled
    pullback = rule.backward

    def backward(g):
        return tuple(replace(s, rms=0.0, abs_mean=0.0, kurt=0.0) if c is None else scaled(s, abs(c))
                     for s, c in zip(pullback(g), factors))
    return replace(rule, backward=backward)


def _parameter_gradient(d, op, xs, sc, labels, reference):
    """The gradient law of the op's parameter from its adjoint ``d`` (a seed over ``labels``): the seed times the
    constant 1 (the ``reference`` input's uses) or a linear form of one input, summed over the labels the parameter does
    not vary along, times the parameter differential's constant (`diff.adjoint`) the law carries; None for any other
    adjoint."""
    from ..step_constants import parameter_gradient, signed
    derivative, d = (1.0, d) if (peeled := _peel(d, op, sc.ctx)) is None else peeled
    read = _cotangent(d, op, sc.ctx)
    if read is None or any(lab.sort == POSITION and lab.dim is not None for lab in labels):
        return None         # a lead position axis: the uses `sc.uses` and K count are not those of the lead's copies
    c, factor = read
    if factor is None:
        if reference is None or c != 1:
            return None
        _unit_required(op, "additive parameter cotangent", _cotangent(d, op, sc.ctx, units_only=True) == (1, None))
        x, dense = reference, False
    elif (form := _form(factor, op, sc.ctx)) is not None and set(factor.labels) == set(labels) and c * form[1] != 0:
        x, dense = signed(xs[form[0]], c * form[1]), True
    else:
        return None
    return parameter_gradient(sc, op, x, d.labels, labels, dense, derivative)


def _summed(split, adjoint, t, op, xs, sc):
    """The `StepRule` of y = k + (one parameter drawn at init) + Sum c_i x_i, a constant k and the forms of inputs of
    ``split`` (`_split`). The draw is zero-mean, independent of the inputs and shared by every use (certified by the
    graph's facts, `measurable.independent_of_weight`); a constant k shifts one input's law (`shift_rule`; a table is not
    a number: its profile is not read). None where an adjoint is not the seed times a constant."""
    from ..primitives.base import unknown_value, weight_std
    from ..step_constants import Stat, StepRule, combination, drawn_along, fixed_draw, shift_rule, signed
    ctx = sc.ctx
    k, draws, found = split
    factors = [None if (d := adjoint.get(i)) is None else _cotangent_factor(d, op, ctx) for i in range(len(xs))]
    if any(adjoint.get(i) is not None and c is None for i, c in enumerate(factors)):
        return None
    reference = xs[min(found)] if found else None
    gradient = None if None not in adjoint else _parameter_gradient(adjoint[None], op, xs, sc, t.labels, reference)
    if None in adjoint and (gradient is None or len(found) > 1):
        return None
    if len({op.inputs[i].name for i in found}) < len(found):
        return None         # one tensor under two inputs: fully correlated summands
    coefficients = [found[i][0] if i in found else 0.0 for i in range(len(xs))]
    growths = [found[i][1] if i in found else None for i in range(len(xs))]
    if draws:
        if len(draws) > 1:
            return None
        sign, b = draws[0]
        if not (sign > 0 and k == 0 and found and gradient is not None
                and b.differential is None and unknown_value(op) == "random draw"
                and sc.facts is not None and measurable.independent_of_weight(sc.facts, op)):
            return None     # a tied or reread draw may correlate with x
        std, positions = abs(weight_std(op, ctx)), reference.positions
        draw = Stat(std, 1.0, uses=sc.constant_uses(positions), positions=positions, random_gram=fixed_draw(op, std),
                    along=drawn_along(op, ctx, b.labels))
        return replace(combination(sc, op, xs, coefficients, growths, factors, [draw]), gradient=gradient)
    if k:
        if len(xs) != 1 or len(found) != 1:
            return None
        (i, (c, _)), = found.items()
        return replace(_through(shift_rule(sc, op, signed(xs[i], c), k), factors), gradient=gradient)
    if len(found) > 1:
        return combination(sc, op, xs, coefficients, growths, factors)
    carried = StepRule(lambda g: (g,) * len(xs))
    if not found:
        return _through(replace(carried, abs_mean=0.0, kurt=0.0, gradient=gradient), factors)
    (source, (c, _)), = found.items()
    x = signed(xs[source], c)
    return _through(replace(carried, abs_mean=x.abs_mean, kurt=x.kurt, inherit=source == 0, gradient=gradient,
                                 uses=None if source == 0 else x.uses, classes=None if source == 0 else x.score_classes,
                                 structured=True, along=x.along, atom=x.atom, row_atom=x.row_atom), factors)


def _product(t, adjoint, op, xs, sc):
    """The `StepRule` of y = L1 L2, two linear forms of the two different inputs over the output's labels, each input's
    adjoint the seed times its form's constant times the other form; None for any other term."""
    from ..step_constants import product_rule, signed
    if not (isinstance(t, Co) and t.fn == "mul" and len(t.args) == 2 and len(xs) == 2):
        return None
    forms = [_form(a, op, sc.ctx) if _alike(a, t) else None for a in t.args]
    if None in forms or op.inputs[forms[0][0]].name == op.inputs[forms[1][0]].name:
        return None         # one tensor under both inputs is not independent of itself
    factors = {i: None if (d := adjoint.get(i)) is None else _slope(d, t, k, op, sc.ctx)
               for k, (i, _) in enumerate(forms)}
    if any(adjoint.get(i) is not None and c is None for i, c in factors.items()):
        return None
    (i, ci), (j, cj) = sorted(forms)
    rule = product_rule(sc, op, signed(xs[i], ci), signed(xs[j], cj), [factors[i] is None, factors[j] is None])
    return _through(rule, [factors[i], factors[j]])


def _registered(fn: str) -> bool:
    if fn in ACTIVATIONS:
        return True
    try:
        ACTIVATIONS.family_key(fn)
    except KeyError as error:
        if error.args != (fn,):
            raise
        return False
    return True


def _pointwise(t, adjoint, op, xs, sc):
    """The `StepRule` of y = f(L), a registered scalar function (`activations.ACTIVATIONS`, a family member's key
    included) of a linear form of the op's one input over the output's labels, the adjoint the seed times the form's
    constant times f's partial; None for any other term."""
    from ..step_constants import pointwise_rule, signed
    if not (isinstance(t, Co) and t.attr is None and len(t.args) == 1 and len(xs) == 1 and _registered(t.fn)
            and _alike(t.args[0], t) and (form := _form(t.args[0], op, sc.ctx)) is not None):
        return None
    i, c = form
    d = adjoint.get(i)
    if d is not None and (factor := _slope(d, t, 0, op, sc.ctx)) is None:
        return None
    return _through(pointwise_rule(sc, op, signed(xs[i], c), t.fn), [None if d is None else factor])


def _masked(t, adjoint, op, xs, sc):
    """The `StepRule` of y = m L, m a `mask.Inverted` draw (drop probability from the law) and L a linear form of
    the op's one input, in either order; the identity where it never drops (eval mode); None for any other term."""
    from ..step_constants import StepRule, mask_rule, signed
    if not (isinstance(t, Co) and t.fn == "mul" and len(t.args) == 2 and len(xs) == 1):
        return None
    for k in range(2):
        m = t.args[1 - k]
        if (isinstance(m, Draw) and isinstance(m.law, Inverted) and _alike(t.args[k], t)
                and (form := _form(t.args[k], op, sc.ctx)) is not None):
            break
    else:
        return None
    i, c = form
    d = adjoint.get(i)
    if d is not None and (factor := _slope(d, t, k, op, sc.ctx)) is None:
        return None
    x = signed(xs[i], c)
    keep = 1 - m.law.dropped(sc.ctx)    # the Bernoulli parameter used by the executor
    rule = (StepRule(lambda g: (g,), abs_mean=x.abs, kurt=x.kurt, inherit=True) if keep == 1
            else mask_rule(sc, op, x, keep, _alike(m, t)))
    return _through(rule, [None if d is None else factor])


def _transported(t, adjoint, op, xs, sc):
    """The `StepRule` of y = index maps (`Move`) and sums or means (`Red`, over feature labels) of a linear form of the
    op's one input, the adjoint the seed transposed through them times the form's constant; None for any other term.
    Maps above a sum must leave its entries in place (a sum's output is not an op input to read a map on)."""
    from ..step_constants import scale_rule, signed
    from ..step_transport import moved_rule, refused, summed_rule
    from . import entry_map
    if not (isinstance(t, (Move, Red)) and len(xs) == 1):
        return None
    moves, node = [], t
    while isinstance(node, Move) and len(node.args) == 1:
        moves.append(node)
        node = node.args[0]
    sums = []
    while isinstance(node, Red) and node.how in ("sum", "mean") and node.groups == 1:
        sums.append(node)
        node = node.arg
    if (form := _form(node, op, sc.ctx)) is None or form[0] != 0 or not isinstance(t, Move) and not sums:
        return None
    d = adjoint.get(0)
    if d is not None and (factor := _cotangent_factor(d, op, sc.ctx)) is None:
        return None
    x = signed(xs[0], form[1])
    positions = entry_map.positions_of(op.inputs[0], sc.extent(x))

    def mapped(dims=None):
        bare = Input(sums[0].labels if sums else node.labels, 0)
        for m in reversed(moves):
            bare = replace(m, args=(bare,))
        try:
            return entry_map.read(bare, op, sc.ctx, positions, dims)
        except entry_map.Unread as e:
            raise refused(op, str(e)) from e
    if not sums:
        return _through(moved_rule(sc, op, x, mapped()), [None if d is None else factor])
    over = [lab for r in sums for lab in r.over]
    dims = [lab.dim for lab in over]
    held = op.inputs[0].dims
    if (any(lab.sort != FEATURE or lab.dim not in held for lab in over) or len(set(dims)) < len(dims)
            or len(set(held)) < len(held)):
        raise refused(op, "a sum over labels that are not distinct feature dims of an input of distinct dims")
    count = math.prod(sc.ctx.size(lab.dim) for r in sums if r.how == "mean" for lab in r.over)
    rule = summed_rule(sc, op, x, tuple(op.inputs[0].dims.index(dim) for dim in dims))
    if moves:
        kept = tuple(dim for dim in op.inputs[0].dims if dim not in dims)
        emap = mapped(kept)
        if emap.positions is not None or emap.features is not None:
            raise refused(op, "an index map of a sum that moves its entries: its law on a sum's statistics is not "
                              "derived")
    rule = _through(rule, [None if d is None else factor])
    return rule if count == 1 else scale_rule(rule, 1.0 / count, xs)


def _read(defn, op, xs, sc):
    t, adjoint = defn.out, diff.adjoint(defn)
    if (split := _split(t, op, sc.ctx)) is not None and (rule := _summed(split, adjoint, t, op, xs, sc)) is not None:
        return rule
    if (peeled := _peel(t, op, sc.ctx)) is not None:
        from ..step_constants import scale_rule
        c, inner = peeled
        rule = _read(replace(defn, out=inner), op, xs, sc)
        return rule if rule is None or c == 1 else scale_rule(rule, c, xs)
    if None in adjoint:
        return None         # only `_summed` derives the parameter's gradient
    return (_product(t, adjoint, op, xs, sc) or _pointwise(t, adjoint, op, xs, sc) or _masked(t, adjoint, op, xs, sc)
            or _transported(t, adjoint, op, xs, sc))


def _drawn_elsewhere(t: Term, op, ctx) -> bool:
    """Whether a parameter of the term, up to constant factors, is read other than as a summand of a sum."""
    if (peeled := _peel(t, op, ctx, structure_only=True)) is not None:
        return _drawn_elsewhere(peeled[1], op, ctx)
    return any(not isinstance(a, Param) and any(isinstance(n, Param) for n in walk(a)) for _, a in _addends(t))


def step_rule(defn, op, xs, sc):
    """The `StepRule` of an op whose term is a constant times a readable form (module docstring), None for any other."""
    from ..primitives.base import refuse_unknown_gain, unknown_value
    token = _READ.set((op, sc.ctx, {}))
    try:
        if op.param is not None and unknown_value(op) is not None and _drawn_elsewhere(defn.out, op, sc.ctx):
            refuse_unknown_gain(op)         # a parameter of unknown value multiplying or composed is a gain
        return _read(defn, op, xs, sc)
    finally:
        _READ.reset(token)
