"""Compile a term to a DAG of four-channel rule applications, before any exponents are known.

A Transfer reads the ports of one node. Reading holds those ports' producers, so an effect (Emit, Acting,
Require, Regime) stays in its own scope. Only a single node can be exported as a single RuleSet.

A term builder can leave its operands formal (X, Y, W) where their labels do not affect the rule. The same
builder gets concrete labelled operands for execution. A claim summarising several instructions must match the
whole pattern, including repeated uses. No rule is selected by the name given to the resulting RuleSet.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache

from .. import rulelang as r
from ..activations import ACTIVATIONS
from ..errors import DerivationError
from ..exponents import ONE
from ..assumptions import MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS, UNCORRELATED_COPY_GRADIENTS
from ..rulelang import G, ONE_, SIGMA, Acting, Cat, MaxOf, Var, claim, present
from . import contractions, program, structure, term
from .mask import Inverted
from .program import Reading, dims, require

X, Y, W = term.Input((), 0), term.Input((), 1), term.Param(())


@dataclass(frozen=True)
class Transfer:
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
    return Transfer(value, change, pull, tuple(dict.fromkeys(assumes)))


def broadcast(x=None):
    """The adjoint of broadcasting a parameter, with the upstream gradient factored out."""
    args = dict(copies=r.COPIES)
    if x is not None:
        args["x"] = x
    summed = claim("BROADCAST_BACKWARD_SUM" if x is None else "GAIN_PARAM_GRADIENT", **args, mean=ONE_, noise=ONE_)
    return r.broadcast_pick(summed, (UNCORRELATED_COPY_GRADIENTS,))


def _diagonal(a):
    change = present("GAIN_DELTA", sigma=Var("sigma"), dx=a.change, mu=Var("mu"), x=a.value, grown=Var("grown"))
    return Transfer(claim("GAIN_FORWARD", sigma=SIGMA, x=a.value),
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
    return Transfer(claim("LERP_FORWARD", a=a.value, b=b.value, sigma=SIGMA),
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
    return Transfer(r.Do(regime, value), r.Do(bound, change), pull, stated=_activation_stated)


def _fixed_stated(self, op, assumptions=None):
    from ..primitives.base import loaded_table_stated
    from ..primitives.scale import _known_scale
    return loaded_table_stated(self, op, assumptions) + (() if _known_scale(op) else (MULTIPLIER_SCALE_BOUNDS,))


def _fixed(a):
    return Transfer(claim("GAIN_FORWARD", sigma=r.K, x=a.value),
                   present("GAIN_FORWARD", sigma=r.K, x=a.change),
                   lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=r.K)), stated=_fixed_stated)


def _port(i):
    """Operands are local ports, not expressions in the parent op's environment."""
    return Transfer(r.Input(i), r.Change(i), lambda g: ((i, g),))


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


@cache
def _summary(transfer, arity):
    """Intern the closed program for an instruction family; only the port bindings vary."""
    return transfer(*map(_port, range(arity)))


def _softmax(t):
    """The numerator and denominator share the *same* exponentials of centred logits."""
    match t:
        case term.Co(fn="div", args=(e, term.Red(how="sum", over=(axis,), arg=total))) if e is total:
            match e:
                case term.Co(fn="exp", args=(term.Co(fn="sub", args=(x, term.Red(how="max") as shift)),)) if (
                        shift.arg is x and shift.over == (axis,) and shift.groups == t.args[1].groups == 1):
                    return x, axis
    return None


def _contraction(t, product, visit):
    from . import key_sum, matrix
    a, b = product.args
    scaled = product is not t
    if isinstance(a, term.Param):
        a, b = b, a
        product = replace(product, args=(a, b))
    if isinstance(b, term.Param):
        if not b.slots:
            sides = ["out_dims" if lab in product.labels else "in_dims" for lab in b.labels]
            slots = tuple((side, sides[:i].count(side)) for i, side in enumerate(sides))
            weight = replace(b, slots=slots)
        else:
            weight = b
        # The local matrix theorem sees the operand as one input, not its producer's parameter axes.
        port = term.Input(a.labels, 0)
        local = replace(product, args=(port, weight))
        require(matrix.contracts(local), t, "a full input and output side for the matrix action")
        source = a.args[0] if isinstance(a, term.Move) and isinstance(a.ix, term.Aff) else a
        return Reading(t, (visit(source),), program.matmul(product, scaled), matrix.contraction(_port(0)), b)
    if a.labels == b.labels:
        multiplied = term.co("mul", a, b)
        if product.labels == multiplied.labels:
            return visit(multiplied)
        bound = contractions.summed(product)
        reduced = term.red("sum", bound, multiplied)
        require(reduced.labels == product.labels, t, "a supported output permutation for this contraction")
        return visit(reduced)
    args = visit(a), visit(b)
    if not scaled and key_sum.over_keys(product, a, b):
        return Reading(t, args, lambda g, n, k, p, v: g.attend(p, v, n),
                       key_sum.key_sum(_port(0), _port(1)))
    over = contractions.summed(product)
    if (over and a.labels[:2] == b.labels[:2] == (term.B, term.P)
            and a.labels[2:2 + len(over)] == b.labels[2:2 + len(over)] == over
            and product.labels == (*a.labels[:2], *a.labels[2 + len(over):], *b.labels[2 + len(over):])):
        return Reading(t, args, lambda g, n, k, w, v: g.mix(w, v, tuple(l.dim for l in over), n,
                                                           scale=k if scaled else ONE))
    require(False, t, "a Gram law for this contraction and its two adjoint sums")


def _fold(t, visit, variant):
    from . import fold
    x = visit(t.stream)
    if t.step is t.stream and variant is None:
        return Reading(t, (x,), lambda g, n, k, a: g.stream(a, n, t.count), _port(0))
    write = fold.write(t)
    if write is not None:
        b, weight = write
        require(variant is None or variant == (weight is not None), t, "matching projected write arms")
        return Reading(t, (x, visit(b)),
                       lambda g, n, k, a, b: g.residual(a, b, n, scale=k, normalized=n if weight else None),
                       _summary(fold.writes, 2), weight)
    require(variant is None and t.step.labels == t.stream.labels, t,
            "a transport bound for repeated non-additive writes")
    return Reading(t, (x, visit(t.step)), lambda g, n, k, a, b: g.stream_map(a, b, n),
                   fold.through(_port(0), _port(1)))


def _coordinate(t, visit, variant):
    from . import normalise, selection
    if parts := normalise.parts(t):
        x, _, _, gain, *_ = parts
        require(variant is None or normalise.matches(variant, parts), t, "matching divisor regimes")
        return Reading(t, (visit(x),), program.projection(t, parts), _summary(normalise.normalise, 1), gain)
    if parts := selection.parts(t):
        s, v, *_ = parts
        require(variant is None or selection.matches(variant, parts), t, "matching selection regimes")
        return Reading(t, (visit(s), visit(v)), program.selected(t, parts), _summary(selection.selected, 2))
    require(variant is None, t, "a common claim for all variants")
    if pair := _softmax(t):
        x, axis = pair
        if axis.sort == term.KEY:
            return Reading(t, (visit(x),), lambda g, n, k, a: g.softmax(a, n, mask="none"))
        require(axis.sort == term.FEATURE and x.labels[-1] == axis, t, "a softmax along a trailing feature")
        return Reading(t, (visit(x),), lambda g, n, k, a: g.feature_softmax(a, axis.dim, n))
    match t.fn, t.args:
        case fn, (x,) if fn is FN or structure.activation(replace(t, args=(X,))):
            return Reading(t, (visit(x),), program.activation(fn), _activation(_port(0)))
        case "mul", (term.Ein(args=(a, b)) as e, term.Fac()) if isinstance(a, term.Param) or isinstance(b, term.Param):
            return _contraction(t, e, visit)
        case "mul", (x, term.Draw(law=Inverted() as law) as draw) if draw.labels in (x.labels, x.labels[:1]):
            from .mask import masked
            per = "coordinate" if draw.labels == x.labels else "example"
            return Reading(t, (visit(x),), program.mask(t, law, per), masked(_port(0)), draw)
        case "mul", (term.Co(fn="mul" | "div" as op, args=(x, c)), term.Fac()) if (
                all(isinstance(a, (term.Const, term.Buf, term.Co)) for a in term.walk(c))):
            return Reading(t, (visit(x),), program.constant(t, c, op, scaled=True), _fixed(_port(0)))
        case "mul", (x, term.Fac()) | (term.Fac(), x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.scale(a, k, n), _fixed(_port(0)))
        case "add", (a, term.Co(fn="mul", args=(term.Param() as w, term.Co(fn="sub", args=(b, start))))) if (
                start is a and a.labels == b.labels and set(w.labels) <= set(a.labels)):
            return Reading(t, (visit(a), visit(b)), lambda g, n, k, x, y: g.lerp(x, y, n, n, dims(w)),
                           _interpolate(_port(0), _port(1)), w)
        case "mul", (x, term.Param() as w) | (term.Param() as w, x) if set(w.labels) <= set(x.labels):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.gain(a, n, dims(w)), _diagonal(_port(0)), w)
        case "add", (x, w) if set(w.labels) <= set(x.labels) and _broadcast_parameter(w):
            scale = r.Else(Var("sigma"), r.Need(Var("grown"), "grown"))
            added = _binary("add", _port(0), Transfer(scale, r.UPDATE, lambda g: ()))
            return Reading(t, (visit(x),), program.shift(t, w), replace(added, parameter=broadcast()), w)
        case "add", (x, (term.Const() | term.Buf()) as c):
            return Reading(t, (visit(x),), program.constant(t, c, t.fn),
                           _binary("add", _port(0), Transfer(ONE_, r.NOTHING, lambda g: ())))
        case "mul" | "div", (x, (term.Const() | term.Buf()) as c):
            return Reading(t, (visit(x),), program.constant(t, c, t.fn), _fixed(_port(0)))
        case "add" | "mul" as fn, (a, b) if a.labels == b.labels:
            build = (lambda g, n, k, x, y: g.add(x, y, n)) if fn == "add" else program.product(t)
            return Reading(t, (visit(a), visit(b)), build, _binary(fn, _port(0), _port(1)))
    require(False, t, "a coordinatewise value, finite-change and adjoint claim on this range")


def _instruction(t, visit, variant):
    match t:
        case term.Input():
            return Reading(t)
        case term.Co():
            return _coordinate(t, visit, variant)
        case term.Rec():
            from .scan import rank_one, unroll
            require(rank_one(t), t, "a differentiated transition bound for this recurrence")
            return Reading(t, tuple(map(visit, t.args)), program.unroll(t), unroll())
        case term.Stop(arg=x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.stop_gradient(a, n),
                           replace(_port(0), pull=lambda g: ()))
        case term.Const(value=0, like=term.Input() as x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.zero(a, n),
                           Transfer(r.X, r.NOTHING, lambda g: ()))
        case term.Fold():
            return _fold(t, visit, variant)
        case term.Ein(args=(_, _)):
            return _contraction(t, t, visit)
        case term.Red(how="sum", arg=term.Co(fn="mul", args=(a, b)), groups=1) if (
                t.over and a.labels != b.labels and set(t.over) <= set(a.labels) & set(b.labels)):
            return visit(term.ein(t.labels, a, b))
        case term.Red(how="sum" | "mean", groups=1) if t.over:
            return Reading(t, (visit(t.arg),), program.reduction(t))
        case term.Move():
            return Reading(t, tuple(map(visit, t.args)), program.movement(t))
        case term.Red():
            require(False, t, f"a {t.how} reduction moment bound and a bound on its adjoint")
        case term.Ein():
            require(False, t, "a joint moment and adjoint law for this contraction arity")
        case term.Sel():
            require(False, t, "a margin and conditional jump law outside a selected sum")
        case term.Draw():
            require(False, t, "a fresh draw moment and gradient independence law for this use")
        case term.Param():
            require(False, t, "an initialization and update action for a standalone parameter")
    require(False, t, "a value and finite-change bound outside a supported arithmetic instruction")


def read(t: term.Term) -> Reading:
    """A rule circuit. Summary cuts expose operand terms, so producers may themselves be compound."""
    known = {}

    def visit(node):
        if node not in known:
            known[node] = _instruction(node, visit, None)
        return known[node]
    return visit(t)


def derive(name: str, t: term.Term | dict[str | bool, term.Term], forward_homogeneity=None):
    """Export one instruction. A compound program needs Graph.define to retain internal rule environments."""
    from ..primitives.base import Primitive
    cells = [_instruction(v, read, k) for k, v in t.items()] if isinstance(t, dict) else [read(t)]
    result = cells[0].transfer
    for cell in cells:
        require(result is not None and cell.transfer is result
                and all(isinstance(a.node, term.Input) and a.node.index == i for i, a in enumerate(cell.operands)),
                cell.node, "Graph.define to compose local environments")
    rules = r.RuleSet(name, result.value, result.change, _backward(result.pull(G)), result.parameter,
                      forward_homogeneity=forward_homogeneity, reads_logits=result.reads_logits,
                      ranks=result.ranks, source=result.pull.__module__)
    return rules, result.assumes, result.stated or Primitive.own_stated
