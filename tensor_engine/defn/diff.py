"""Forward and reverse differentiation of labelled terms. The default seed is a free Slot; a missing
derivative is zero. A recurrence saves its incoming states and runs one more scan, backwards for a pullback."""
from __future__ import annotations

from dataclasses import dataclass, replace

from ..graph import Dim
from ..steps import STEPS
from .term import (POSITION, Aff, Co, Const, Defn, Ein, Fold, Input, Move, Param, Rec, Red, Sel, Slot, Start, Stop,
                   Term, co, walk)


def _literal(x):
    return Const((), x)


def partial(t: Co, i: int):
    """The local multiplier of operand i. Branches use the executed convention at ties."""
    fn, args = t.fn, t.args
    x = args[0]
    if fn in ("isfinite", "zeros_like") or fn in STEPS or fn == "where" and i == 0:
        return None
    if fn == "mul":
        return args[1 - i]
    if fn == "div":
        return co("div", co("neg", t) if i else _literal(1), args[1])
    if fn == "pow":
        if i:
            return co("mul", t, co("log", x))
        return co("mul", args[1], co("pow", x, co("sub", args[1], _literal(1))))
    if fn == "where":
        return co("where", x, _literal(int(i == 1)), _literal(int(i == 2)))
    if fn in ("max", "min"):
        return co("share", args[i], args[1 - i], attr=fn)
    if fn in ("add", "sub", "neg", "identity"):
        return _literal(-1 if fn == "neg" or fn == "sub" and i else 1)
    if fn == "sq":
        return co("mul", _literal(2), x)
    if fn == "sqrt0":
        return co("where", co("equal", x, _literal(0)), _literal(0), co("div", _literal(0.5), t))
    if fn == "sqrt":
        return co("div", _literal(0.5), t)
    if fn == "rsqrt":
        return co("mul", _literal(-0.5), co("div", t, x))
    if fn == "reciprocal":
        return co("neg", co("sq", t))
    if fn == "exp":
        return t
    if fn == "log":
        return co("reciprocal", x)
    if fn == "sigmoid":
        return co("mul", t, co("sub", _literal(1), t))
    if fn == "tanh":
        return co("sub", _literal(1), co("sq", t))
    if fn == "sin":
        return co("cos", x)
    if fn == "cos":
        return co("neg", co("sin", x))
    return co("slope", x, attr=(fn, t.attr))


@dataclass(frozen=True, eq=False)
class Differential(Ein):
    """Match the primal shape after the labelled product. Like is a shape dependency only."""
    like: Term = None


@dataclass(frozen=True, eq=False)
class Transpose(Term):
    """Scatter through an index map or expand a reduced cotangent in the original groups."""
    source: Move | Red
    grad: Term
    index: int

    @property
    def operands(self):
        return (self.grad, self.source)


def _plus(a, b):
    return b if a is None else a if b is None else co("add", a, b)


def _states(t):
    pos = next(l for l in t.labels if l.sort == POSITION)
    return replace(t, out=t.state, labels=(pos, *t.state.labels), name=None)


def _weight(t):
    x = t.arg
    if t.how == "max":
        if t.first is not None:
            return co("winner", x, t.first, attr=t.over)
        ties = co("equal", x, t)
        return co("div", ties, replace(t, how="sum", arg=ties, name=None))
    if t.how == "prod":
        zero = co("equal", x, _literal(0))
        safe = co("where", zero, _literal(1), x)
        zeros = replace(t, how="sum", arg=zero, name=None)
        product = replace(t, arg=safe, name=None)
        return co("mul", co("equal", zero, zeros), co("div", product, safe))
    raise NotImplementedError(t.how)


def _unit(lab) -> bool:
    """Whether label ``lab`` has exactly one coordinate at every shape."""
    extent = lab.dim if lab.extent == "infer" else lab.extent
    return (extent.extent if isinstance(extent, Dim) else extent) == 1


def _unit_ratio(t) -> bool:
    """Whether ``t`` is a over its sum along labels of one coordinate: 1 wherever defined, so no change reaches it."""
    den = t.args[1] if isinstance(t, Co) and t.fn == "div" else None
    return isinstance(den, Red) and den.how == "sum" and den.arg is t.args[0] and all(map(_unit, den.over))


def _push(t, ds, values):
    if _unit_ratio(t):
        return None
    if isinstance(t, Stop):
        return ds[0]
    if isinstance(t, Rec):
        state = Slot(t.state.labels)
        active = [(s, d) for s, d in zip(t.at, ds) if d is not None]
        slots = {s: Slot(s.labels) for s, _ in active}
        env = {**slots, t.state: state}
        body = _forward((t.next, t.out), env, values)
        if body.get(t.out) is None:
            return None
        return replace(t, args=(*t.args, _states(t), *(d for _, d in active)), state=state,
                       at=(*t.at, t.state, *slots.values()), next=body.get(t.next) or co("zeros_like", state),
                       out=body[t.out], name=None)
    if isinstance(t, Fold):
        return ds[0]
    if isinstance(t, Red):
        if t.how in ("sum", "mean"):
            return replace(t, arg=ds[0], name=None)
        weights = _weight(t)
        return replace(t, how="sum", arg=co("mul", ds[0], weights), name=None)
    if isinstance(t, Move):
        return replace(t, args=tuple(d or co("zeros_like", a) for a, d in zip(t.args, ds)),
                       ix=replace(t.ix, fill=0.) if isinstance(t.ix, Aff) else t.ix)
    if not isinstance(t, (Ein, Co)):
        raise NotImplementedError(type(t))
    out = None
    for i, d in enumerate(ds):
        if d is None:
            continue
        if isinstance(t, Ein):
            out = _plus(out, Differential(t.labels, (*t.args[:i], d, *t.args[i + 1:]), like=t))
        elif isinstance(t, Co) and (p := partial(t, i)) is not None:
            args = (d, p) if set(t.labels) <= set(d.labels + p.labels) else (d, p, co("ones_like", t))
            out = _plus(out, Differential(t.labels, args, like=t))
    return out


def _nodes(roots):
    return walk(Ein((), tuple(roots)), bodies=False)[:-1]


def _forward(roots, env, values):
    for t in _nodes(roots):
        ds = tuple(env.get(a) for a in t.operands)
        if any(ds) and not isinstance(t, Sel) and (values or not isinstance(t, Stop)):
            env[t] = _push(t, ds, values)
    return env


def _pull(t, g):
    if isinstance(t, Rec):
        state, out = Slot(t.state.labels), Slot(t.out.labels)
        body = _reverse(((t.next, state), (t.out, out)))
        for a, s in zip(t.args, t.at):
            if s in body:
                yield a, Rec(a.labels, (*t.args, _states(t), g), state, (*t.at, t.state, out),
                             body.get(t.state) or co("zeros_like", state), body[s], t.memory, reverse=True)
    elif isinstance(t, Fold):
        yield t.step, g
    elif isinstance(t, (Move, Red)):
        for i, a in enumerate(t.operands):
            up = Transpose(a.labels, t, g, i)
            if isinstance(t, Red) and t.how not in ("sum", "mean"):
                up = co("mul", up, _weight(t))
            yield a, up
    elif isinstance(t, (Ein, Co)):
        for i, a in enumerate(t.args):
            if isinstance(t, Ein):
                args = (g, *t.args[:i], *t.args[i + 1:])
                if set(a.labels).difference(*(x.labels for x in args)):
                    args += (co("ones_like", a),)
            else:
                p = partial(t, i)
                if p is None:
                    continue
                args = (g, p)
            yield a, Differential(a.labels, args, like=a)
    elif t.operands:
        raise NotImplementedError(type(t))


def _reverse(pairs):
    env = {}
    for t, g in pairs:
        env[t] = _plus(env.get(t), g)
    for t in reversed(_nodes(env)):
        if t in env and not isinstance(t, (Sel, Stop)):
            for a, cotangent in _pull(t, env[t]):
                env[a] = _plus(env.get(a), cotangent)
    return env


def _leaves(defn):
    for t in walk(defn.out):
        if isinstance(t, Param):
            yield None, t
        if isinstance(t, Input):
            yield t.index, t


def _scaled(t, v):
    if isinstance(t, Param) and t.differential is not None:
        return co("mul", v, t.differential)
    return v


def parameter_adjoint(defn: Defn) -> Term | None:
    """The parameter's cotangent without its derivative factor (`_scaled`): its structure, not its scale."""
    grad = adjoint(defn).get(None)
    scales = [t.differential for i, t in _leaves(defn) if i is None and t.differential is not None]
    if isinstance(grad, Co) and grad.fn == "mul" and any(grad.args[1] is s for s in scales):
        return grad.args[0]
    return grad


def tangent(defn: Defn, index: int | None, seed: Term | None = None, *, values: bool = False) -> Term | None:
    """Directional derivative for input index, or the parameter (None); ``values``: of the output's value, a
    stop-gradient passing its argument's (it cuts gradients, not values)."""
    env = {t: _scaled(t, seed or Slot(t.labels)) for i, t in _leaves(defn) if i == index}
    return _forward((defn.out,), env, values).get(defn.out)


def passes(defn: Defn, index: int) -> str | None:
    """How the output cotangent reaches input ``index``: "seed" where its adjoint is the seed on the output's labels
    times one or a parameter constant along the features (an add, a bias, a scalar gain: the feature norms' orders
    unchanged), "gain" where times a ones-initialised parameter varying along them (a per-class gain: unchanged at init,
    after it under `BOUNDED_COTANGENT_GAIN`), else None (a reduction, a slope, a product of activations)."""
    a = adjoint(defn).get(index)
    if not (isinstance(a, Differential) and a.labels == defn.out.labels and len(a.args) == 2
            and isinstance(a.args[0], Slot) and a.args[0].labels == defn.out.labels):
        return None
    factor = a.args[1]
    if isinstance(factor, Const):
        return "seed" if factor.value == 1 and factor.scale is None else None
    if not isinstance(factor, Param):
        return None
    if not any(label.sort == "f" for label in factor.labels):
        return "seed"
    return "gain" if factor.start == Start.ONES else None


def reads_value(defn: Defn, index: int | None) -> bool:
    """Whether the output's value reaches input index, or the parameter (None), along operands, recurrence bodies and
    a masked max's eligibility (not only as a shape, `Const.like`, or a fold's stream). Python by choice: it selects
    `step_damping`'s edges, it decides no bound."""
    seen, todo = set(), [defn.out]
    while todo:
        t = todo.pop()
        if id(t) in seen:
            continue
        seen.add(id(t))
        if isinstance(t, Param) and index is None or isinstance(t, Input) and t.index == index:
            return True
        todo.extend(t.operands)
        if isinstance(t, Rec):
            todo.extend((t.next, t.out))
        if isinstance(t, Red) and t.first is not None:      # a masked max's eligibility
            todo.append(t.first)
    return False


def adjoint(defn: Defn, seed: Term | None = None) -> dict[int | None, Term]:
    """Output cotangent pulled back to each input index and to the parameter (None)."""
    env = _reverse(((defn.out, seed or Slot(defn.out.labels)),))
    result = {}
    for i, t in _leaves(defn):
        if t in env:
            result[i] = _plus(result.get(i), _scaled(t, env[t]))
    return result
