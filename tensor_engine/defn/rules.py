"""Compile a term to the four rule-language programs, before any exponents are known.

A term builder can leave its operands formal (X, Y, W) where their labels do not affect the rule. The same
builder gets concrete labelled operands for execution. A claim summarising several instructions must match the
whole pattern, including repeated uses. No rule is selected by the name given to the resulting RuleSet.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from .. import rulelang as r
from ..activations import ACTIVATIONS
from ..errors import DerivationError
from ..assumptions import MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS, UNCORRELATED_COPY_GRADIENTS
from ..rulelang import G, ONE_, SIGMA, Acting, Cat, MaxOf, Var, claim, present
from . import structure, term
from .mask import Inverted

X, Y, W = term.Input((), 0), term.Input((), 1), term.Param(())


@dataclass(frozen=True)
class Reading:
    """The forward and change terms, and a pullback yielding (input index, gradient) for each path."""
    value: r.Expr
    change: r.Expr
    pull: Callable
    assumes: tuple = ()
    parameter: r.Expr | None = None
    stated: Callable | None = None
    reads_logits: bool = False
    ranks: int | None = None


def _backward(paths) -> tuple | r.Each:
    """Join paths arriving at the same input, in input order. A single path needs no max."""
    if isinstance(paths, r.Each):
        return paths
    parts = {}
    for i, g in paths:
        parts.setdefault(i, []).append(g)
    return tuple(gs[0] if len(gs) == 1 else MaxOf(Cat(*gs)) for gs in (parts[i] for i in range(len(parts))))


def _binary(fn, a, b):
    """The finite product rule includes da db; the adjoint uses the other factor at the original point."""
    assumes = a.assumes + b.assumes
    if fn == "mul":
        value = claim("MUL_FORWARD", a=a.value, b=b.value)
        change = present("MUL_DELTA", a=a.value, da=a.change, b=b.value, db=b.change)
        assumes += (PRODUCT_CHANGE_MOMENTS,)

        def pull(g):
            yield from a.pull(claim("MUL_BACKWARD", g=g, other=b.value))
            yield from b.pull(claim("MUL_BACKWARD", g=g, other=a.value))
    else:
        value = claim("ADD_FORWARD", a=a.value, b=b.value)
        change = present("ADD_BOUND", a=a.change, **({} if b.change is r.NOTHING else {"b": b.change}))

        def pull(g):
            for operand in (a, b):
                yield from operand.pull(claim("ADD_BACKWARD", g=g))
    return Reading(value, change, pull, tuple(dict.fromkeys(assumes)))


def broadcast(x=None):
    """The adjoint of broadcasting a parameter, with the upstream gradient factored out."""
    args = dict(copies=r.COPIES)
    if x is not None:
        args["x"] = x
    summed = claim("BROADCAST_BACKWARD_SUM" if x is None else "GAIN_PARAM_GRADIENT", **args, mean=ONE_, noise=ONE_)
    return r.broadcast_pick(summed, (UNCORRELATED_COPY_GRADIENTS,))


def _diagonal(a):
    change = present("GAIN_DELTA", sigma=Var("sigma"), dx=a.change, mu=Var("mu"), x=a.value, grown=Var("grown"))
    return Reading(claim("GAIN_FORWARD", sigma=SIGMA, x=a.value),
                   Acting(change, init=(0,), grown=(2,), decorrelates=False),
                   lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=SIGMA)),
                   (PRODUCT_CHANGE_MOMENTS, MULTIPLIER_SCALE_BOUNDS), broadcast(a.value))


TO_END = r.Term(claim("LERP_BACKWARD", g=G, sigma=SIGMA), 0, 1)


def _interpolate(a, b):
    """a + w (b - a): one mean-zero map acts on both changes. Its VJP reaches a twice."""
    change = present("LERP_DELTA", da=a.change, db=b.change, sigma=Var("sigma"), mu=Var("mu"),
                     a=a.value, b=b.value, grown=Var("grown"))

    def pull(g):
        yield from a.pull(g)
        yield from a.pull(TO_END)
        yield from b.pull(TO_END)
    return Reading(claim("LERP_FORWARD", a=a.value, b=b.value, sigma=SIGMA),
                   Acting(change, init=(1, 2), grown=(5, 6), decorrelates=True), pull,
                   (PRODUCT_CHANGE_MOMENTS,), broadcast(MaxOf(Cat(a.value, b.value))))


FN = r.Str("fn")
SUBGAUSSIAN_INPUT = r.Flag("subgaussian_input")     # `subgaussian_read`
NONPOSITIVE_INPUT = r.Flag("nonpositive_input")     # `nonpositive_read`


def _by_fn(table: tuple, read, body, which: int) -> r.Case:
    """One case per claim the activations name (``read(activation)``), each listing the activations that name it; an
    on-range one's reads its sub-Gaussian claim ``which`` (`Activation.subgaussian_claims`) on a sub-Gaussian input and
    its nonpositive one (`Activation.nonpositive`) on a nonpositive input instead, where its range claims do not hold
    (`subgaussian_read`, `nonpositive_read`)."""
    groups: dict = {}
    for fn, activation in table:
        sg, np_ = activation.subgaussian_claims, activation.nonpositive
        groups.setdefault((read(activation), None if sg is None else sg[which],
                           None if np_ is None else np_[2][which]), []).append(fn)

    def cases(name, sg, np_):
        out = body(name) if sg is None else r.If(SUBGAUSSIAN_INPUT, body(sg), body(name))
        return out if np_ is None else r.If(NONPOSITIVE_INPUT, body(np_), out)
    return r.Case(FN, tuple((tuple(fns), cases(*key)) for key, fns in groups.items()))


def _activation_stated(self, op, assumptions=None):
    from ..primitives.act import _lipschitz_claim, _range_premises, _ranged, _unranged
    from ..primitives.base import Primitive
    fn = op.attrs["fn"]
    regime = _lipschitz_claim(fn).regime
    own = Primitive.own_stated(self, op, assumptions) + (() if regime is None else (regime,))
    if not _ranged(fn):
        return own
    premises = _range_premises(op.output.name, fn, op.inputs[0])
    if premises is None:
        raise DerivationError(_unranged(op.output.name, fn, op.inputs[0]))
    return own + premises


def _activation(x):
    """The registered function's growth profile, change bound and derivative under its input regime."""
    table = tuple(sorted(ACTIVATIONS.items()))
    limited = r.StrIn(FN, tuple(fn for fn, a in table if a.scale == "bounded_input"))
    regime = r.If(limited, r.Regime(x.value.index, "input"), r.NOTHING)
    bound = r.If(limited, r.If(r.Absent(x.change), r.NOTHING, r.Require(x.change, r.BOUNDED_CHANGE)), r.NOTHING)
    value = _by_fn(table, lambda a: a.forward_claim, lambda c: x.value if c is None else claim(c, x=x.value), 0)
    change = _by_fn(table, lambda a: a.lipschitz_claim or "ACT_LIPSCHITZ", lambda c: present(c, dx=x.change), 1)

    def pull(g):
        return x.pull(_by_fn(table, lambda a: a.backward_claim or "ACT_BACKWARD", lambda c: claim(c, g=g), 2))
    return Reading(r.Do(regime, value), r.Do(bound, change), pull, stated=_activation_stated)


def _fixed_stated(self, op, assumptions=None):
    from ..primitives.base import loaded_table_stated
    from ..primitives.scale import _known_scale
    return loaded_table_stated(self, op, assumptions) + (() if _known_scale(op) else (MULTIPLIER_SCALE_BOUNDS,))


def _fixed(a):
    return Reading(claim("GAIN_FORWARD", sigma=r.K, x=a.value),
                   present("GAIN_FORWARD", sigma=r.K, x=a.change),
                   lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=r.K)), stated=_fixed_stated)


def _point(t):
    """Pure coordinatewise expressions compose without channel routing."""
    match t:
        case term.Input(index=i):
            return Reading(r.Input(i), r.Change(i), lambda g: ((i, g),))
        case term.Co(fn="add" | "mul" as fn, args=(a, b)) if a.labels == b.labels:
            return _binary(fn, _point(a), _point(b))
    raise NotImplementedError(f"No pointwise exponent rule for {t}")


def _broadcast_parameter(b):
    """Broadcast one entry, possibly from a same-scale crop or a fixed row table."""
    match b:
        case term.Param():
            return True
        case term.Move(ix=term.Aff(tap=None, stride=1, kernel=1), args=(term.Param(labels=(stored,)),),
                       labels=(target,)):
            return stored.dim.size == target.dim.size
        case term.Ein(args=(term.Pred(pred=("=", row, ("table", _, q, k))),
                            term.Param(labels=(first, *suffix)))):
            return (row == first and not row.dim.size.powers and q.sort == term.POSITION and k.sort == term.KEY
                    and b.labels == (q, k, *suffix))
    return False


def _family(t):
    """An individual term, or all the arms selected by an op attribute. Each must match the same summary."""
    from . import fold, normalise, selection
    arms = t.items() if isinstance(t, dict) else ((None, t),)
    if not arms:
        return None
    if all(fold.matches(k, v) for k, v in arms):
        return fold.writes(_point(X), _point(Y))
    if all(selection.matches(k, v) for k, v in arms):
        return selection.selected(_point(X), _point(Y))
    if all(normalise.matches(k, v) for k, v in arms):
        return normalise.normalise(_point(X))
    return None


def read(t: term.Term | dict[str | bool, term.Term]) -> Reading:
    match t:
        case term.Rec():
            from .scan import rank_one, unroll
            if rank_one(t):
                return unroll()
        case term.Stop(arg=term.Input() as x):
            return replace(_point(x), pull=lambda g: ())
        case term.Const(value=0, like=term.Input() as x):
            # Zero has no finite exponent. Keep the shape source's upper bound but no change or VJP.
            return Reading(r.Input(x.index), r.NOTHING, lambda g: ())
        case term.Fold(step=term.Input(index=1) as y, stream=term.Input(index=0) as x) if x.labels == y.labels:
            from .fold import through
            return through(_point(x), _point(y))
        case term.Fold(step=term.Input() as x, stream=stream) if x is stream:
            return _point(x)
        case term.Co(fn="mul", args=(term.Input() as x, term.Draw(law=Inverted()) as draw)) if (
                draw.labels in (x.labels, x.labels[:1])):
            from .mask import masked
            return masked(_point(x))
        case term.Co(fn="add", args=(term.Input() as x, w)) if set(w.labels) <= set(x.labels) and _broadcast_parameter(w):
            scale = r.Else(Var("sigma"), r.Need(Var("grown"), "grown"))
            added = _binary("add", _point(x), Reading(scale, r.UPDATE, lambda g: ()))
            return replace(added, parameter=broadcast())
        case term.Co(fn="mul", args=(term.Ein(args=(a, term.Param() as w)) as product, term.Fac())):
            from .matrix import contracts, contraction
            if contracts(a, w, product.labels):
                match a:
                    case term.Input(index=0) as x:
                        return contraction(_point(x))
                    case term.Move(ix=term.Aff(tap=term.Label()), args=(term.Input(index=0) as x,)):
                        return contraction(_point(x))
        case term.Ein(args=(term.Input(index=0) as p, term.Input(index=1) as v)):
            from .key_sum import key_sum, over_keys
            if over_keys(t, p, v):
                return key_sum(_point(p), _point(v))
        case term.Co(fn="add", args=(term.Input() as a, term.Const() | term.Buf())):
            return _binary("add", _point(a), Reading(ONE_, r.NOTHING, lambda g: ()))
        case term.Co(fn="mul", args=(term.Input() as a, term.Fac())):
            return _fixed(_point(a))
        case term.Co(fn="mul", args=(term.Co(fn="mul" | "div", args=(term.Input() as a, table)), term.Fac())) if (
                all(isinstance(node, (term.Const, term.Buf, term.Co)) for node in term.walk(table))):
            return _fixed(_point(a))
        case term.Co(fn=fn, args=(term.Input(index=0) as a,)) if fn is FN or structure.activation(t):
            return _activation(_point(a))
        case term.Co(fn="add", args=(term.Input() as a, term.Co(fn="mul", args=(
                term.Param() as w, term.Co(fn="sub", args=(term.Input() as b, start)))))) if (
                start is a and a.labels == b.labels and set(w.labels) <= set(a.labels)):
            return _interpolate(_point(a), _point(b))
        case term.Co(fn="mul", args=(term.Input() as a, term.Param() as w)) if set(w.labels) <= set(a.labels):
            return _diagonal(_point(a))
    return _family(t) or _point(t)


def derive(name: str, t: term.Term | dict[str | bool, term.Term], forward_homogeneity=None):
    from ..primitives.base import Primitive
    result = read(t)
    rules = r.RuleSet(name, result.value, result.change, _backward(result.pull(G)), result.parameter,
                      forward_homogeneity=forward_homogeneity, reads_logits=result.reads_logits,
                      ranks=result.ranks, source=result.pull.__module__)
    return rules, result.assumes, result.stated or Primitive.own_stated
