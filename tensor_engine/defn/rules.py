"""Compile a term to a DAG of four-channel rule applications, before any exponents are known.

A Transfer reads the ports of one node. Reading holds those ports' producers, so an effect (Emit, Acting,
Require, Regime) stays in its own scope. Only a single node can be exported as a single RuleSet.

The registry declares a static claim program for Lean. Instantiation reads the actual term and must return
that very program. Compound programs are checked one wire at a time; no rule is selected by a kind name.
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


@dataclass(frozen=True, eq=False)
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
    upstream: Callable | None = None
    post: Callable | None = None
    report: Callable | None = None
    block: Callable | None = None
    reach: Callable | None = None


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
    from ..primitives.base import released_zeros_stated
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
    return Transfer(value, change, pull, tuple(dict.fromkeys(assumes)),
                    report=released_zeros_stated if fn == "add" else None)


def broadcast(x=None):
    """The adjoint of broadcasting a parameter, with the upstream gradient factored out."""
    args = dict(copies=r.COPIES)
    if x is not None:
        args["x"] = x
    summed = claim("BROADCAST_BACKWARD_SUM" if x is None else "GAIN_PARAM_GRADIENT", **args, mean=ONE_, noise=ONE_)
    return r.broadcast_pick(summed, (UNCORRELATED_COPY_GRADIENTS,))


def diagonal(a):
    change = present("GAIN_DELTA", sigma=Var("sigma"), dx=a.change, mu=Var("mu"), x=a.value, grown=Var("grown"))
    return Transfer(claim("GAIN_FORWARD", sigma=SIGMA, x=a.value),
                   Acting(change, init=(0,), grown=(2,), decorrelates=False),
                   lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=SIGMA)),
                   (PRODUCT_CHANGE_MOMENTS, MULTIPLIER_SCALE_BOUNDS), broadcast(a.value))


TO_END = r.Term(claim("LERP_BACKWARD", g=G, sigma=SIGMA), 0, 1)


def interpolate(a, b):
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
    from ..primitives.act import lipschitz_claim, range_premises, ranged, unranged
    from ..primitives.base import Primitive
    fn = op.attrs["fn"]
    regime = lipschitz_claim(fn).regime
    own = Primitive.default_stated(self, op) + (() if regime is None else (regime,))
    if not ranged(fn):
        return own
    premises = range_premises(op.output.name, fn, op.inputs[0])
    if premises is None:
        raise DerivationError(unranged(op.output.name, fn, op.inputs[0]))
    return own + premises


@cache
def _activation(table):
    """The registered function's growth profile, change bound and derivative under its input regime."""
    x = _port(0)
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
    from ..primitives.scale import known_scale
    return loaded_table_stated(self, op, assumptions) + (() if known_scale(op) else (MULTIPLIER_SCALE_BOUNDS,))


def fixed(a):
    return Transfer(claim("GAIN_FORWARD", sigma=r.K, x=a.value),
                   present("GAIN_FORWARD", sigma=r.K, x=a.change),
                   lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=r.K)), stated=_fixed_stated)


@cache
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
def summary(transfer, arity):
    """Intern the closed program for an instruction family; only the port bindings vary."""
    return transfer(*map(_port, range(arity)))


def activation():
    return _activation(tuple(sorted(ACTIVATIONS.items())))


@cache
def binary(fn):
    return _binary(fn, _port(0), _port(1))


@cache
def shift():
    scale = r.Else(Var("sigma"), r.Need(Var("grown"), "grown"))
    added = _binary("add", _port(0), Transfer(scale, r.UPDATE, lambda g: ()))
    return replace(added, parameter=broadcast())


@cache
def offset():
    from ..primitives.base import loaded_table_stated
    return replace(_binary("add", _port(0), Transfer(ONE_, r.NOTHING, lambda g: ())), report=loaded_table_stated)


@cache
def stopped():
    return replace(_port(0), pull=lambda g: ())


@cache
def zero():
    return Transfer(r.X, r.NOTHING, lambda g: ())


def identity():
    return _port(0)


def _sum_stated(self, op, assumptions=None):
    from .. import rules
    from ..primitives.base import Primitive
    from ..primitives.feature_reduce import INIT_MEAN_READING
    coherent = assumptions is None or rules.init_coherent(op, assumptions)
    return Primitive.default_stated(self, op) + ((INIT_MEAN_READING,) if coherent else ())


@cache
def reduced(axis):
    """EQUICORRELATED_SUM: init splits into coherent and independent axes, changes align, VJP broadcasts."""
    if axis == term.FEATURE:
        from ..primitives.feature_reduce import ALIGNED_CHANGES, SIZE
        assumes, stated = (ALIGNED_CHANGES,), _sum_stated
    else:
        from ..primitives.position_reduce import INDEPENDENT_POSITIONS, SIZE
        assumes, stated = (INDEPENDENT_POSITIONS,), None
    x = _port(0)
    value = r.If(r.INIT_COHERENT, r.Sum(x.value, r.coherent_split(SIZE), r.K),
                 r.Sum(x.value, r.SumGains(SIZE, "independent"), r.K))
    change = r.If(r.Absent(x.change), r.NOTHING, r.Sum(x.change, r.SumGains(SIZE, "aligned"), r.K))
    return Transfer(value, change, lambda g: x.pull(r.Sum(g, r.K)), assumes, stated=stated)


def _reduce(t, x, over, how, visit, kept=False, table=None):
    axis = over[0].sort
    require(axis in (term.FEATURE, term.POSITION) and all(l.sort == axis and l in x.labels for l in over),
            t, "a homogeneous sum over named operand axes")
    axes = tuple(x.labels.index(l) for l in over)

    def applies(op):
        attrs = op.attrs
        if (attrs["operation"] != how or attrs["keepdim"] != kept
                or tuple(i % len(x.labels) for i in attrs["reduce_axes"]) != axes):
            return False
        if axis == term.FEATURE:
            return tuple(l.dim for l in over) == attrs["over"]
        return (all(l.count is not None for l in over) and sum((l.count for l in over), ONE) == attrs["size"]
                and attrs.get("table") == table)

    return Reading(t, (visit(x),), program.reduction(t, axes, over, how, kept, table), reduced(axis), domain=applies)


def _spread_stated(self, op, assumptions=None):
    from ..primitives.base import Primitive, coupled_examples
    if "groups" in op.attrs:
        return coupled_examples(op)
    return Primitive.default_stated(self, op)


@cache
def probabilities(axis):
    """For p = exp(s) / sum(exp(s)), the same centred product p (v - <p,v>) acts on ds and dp."""
    if axis == term.KEY:
        from ..assumptions import SPREAD_ATTENTION
        from ..primitives.softmax import VISIBLE
        mass, gradient, size = "SOFTMAX_UNIFORM_INIT", "SOFTMAX_DERIVATIVE", dict(keys=VISIBLE)
        assumes, stated = (SPREAD_ATTENTION,), None
    else:
        from ..assumptions import SPREAD_MEMBERS
        from ..primitives.feature_softmax import OVER
        mass, gradient, size = "BLOCK_SOFTMAX_WEIGHTS", "BLOCK_SOFTMAX_DERIVATIVE", dict(size=OVER)
        assumes, stated = (SPREAD_MEMBERS,), _spread_stated
    x = _port(0)
    value = r.Do(r.Regime(x.value.index, "input"), claim(mass, **size))
    change = r.If(r.Absent(x.change), r.NOTHING,
                  r.Do(r.Require(x.change, r.BOUNDED_CHANGE), claim(gradient, v=x.change, **size)))
    return Transfer(value, change, lambda g: x.pull(claim(gradient, v=g, **size)), assumes, stated=stated)


def _row(t, x, axis, sink, visit):
    if axis.sort == term.FEATURE:
        require(sink is None and x.labels[-1] == axis, t, "a softmax along a trailing feature")
        return Reading(t, (visit(x),), lambda g, n, k, a: g.feature_softmax(a, axis.dim, n),
                       probabilities(term.FEATURE), domain=lambda op: op.attrs["over"] == axis.dim)
    require(axis.sort == term.KEY and len(x.labels) >= 3 and x.labels[2] == axis
            and x.labels[1].sort == term.POSITION, t, "a row on a labelled key axis")
    query, mask = x.labels[1], "none"
    match x:
        case term.Co(fn="where", args=(term.Pred(pred=("<=", key, q)), scores, term.Const(labels=()) as fill)) if (
                (key, q) == (axis, query) and scores.labels == x.labels and fill.value == float("-inf")):
            x, mask = scores, "causal"

    def applies(op):
        return (op.attrs["mask"] == mask and op.attrs["keys"] == axis.count
                and op.attrs["queries"] == query.count and (op.param is None) == (sink is None))

    if sink is None:
        return Reading(t, (visit(x),), lambda g, n, k, a: g.softmax(a, n, mask=mask),
                       probabilities(term.KEY), domain=applies)
    from .row_rules import with_sink
    features = tuple(l for l in x.labels if l.sort == term.FEATURE)
    require(isinstance(sink, term.Param) and sink.labels == features and
            (not sink.slots or sink.slots == tuple(("out_dims", i) for i in range(len(features)))),
            t, "one learned sink logit per retained feature entry")
    return Reading(t, (visit(x),), lambda g, n, k, a: g.sink_softmax(a, n, sink=n, mask=mask),
                   summary(with_sink, 1), sink, domain=applies)


def _contraction(t, product, visit):
    from . import key_sum, matrix, weighted
    a, b = product.args
    scaled = product is not t
    if isinstance(a, term.Param):
        a, b = b, a
        product = replace(product, args=(a, b))
    if isinstance(b, term.Param):
        from . import causal, member
        if b.slots and b.slots[0] == ("group_dims", 0):
            return member.read(t, product, visit)
        if not scaled and (tap := causal.read(t, a, b, visit)):
            return tap
        if not b.slots:
            sides = ["out_dims" if lab in product.labels else "in_dims" for lab in b.labels]
            slots = tuple((side, sides[:i].count(side)) for i, side in enumerate(sides))
            weight = replace(b, slots=slots)
        else:
            weight = b
        local = replace(product, args=(a, weight))
        require(matrix.contracts(local), t, "a full input and output side for the matrix action")
        source, frames = matrix.window(a, b.labels[-1])
        return Reading(t, (visit(source),), program.matmul(product, scaled, frames), summary(matrix.contraction, 1), b,
                       domain=lambda op: matrix.applies(op, product, source))
    if contractions.mixture_axis(product):
        from . import stack_read
        if entry := stack_read.read(product, visit):
            return entry
    if group := contractions.grouped_row(t):
        axis, masked, ids = group
        require(axis.count == ONE and axis.extent == len(ids), t, "a fixed partition with a known axis extent")
        scores = masked.args[1]
        pos = scores.labels.index(axis)
        return Reading(t, (visit(scores),), lambda g, n, k, a: g.group_softmax(a, pos, ids, n),
                       probabilities(term.FEATURE), domain=lambda op: (
                           op.attrs["over"] == () and op.attrs["groups"] == ids and op.attrs["axis"] == pos))
    if scaled or a.labels != b.labels:
        if result := weighted.contraction(t, product, visit):
            return result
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
                       summary(key_sum.key_sum, 2), domain=lambda op: (
                           a.labels[1].count == op.attrs["queries"] and a.labels[2].count == op.attrs["keys"]))
    require(False, t, "a Gram law for this contraction and its two adjoint sums")


def _fold(t, visit):
    from . import fold, transport
    require(t.step.labels == t.labels, t, "a fold returning exactly its step axes")
    if t.step is t.stream and (first := fold.singleton(t.step)):
        return Reading(t, (visit(first),), lambda g, n, k, a: g.depth_stack(a, n, t.count), identity())
    x = visit(t.stream)
    if pair := fold.appended(t.step):
        stack, entry = pair
        require(stack is t.stream and stack.labels[2].count == t.count, t,
                "the same stack and horizon at every append")
        return Reading(t, (x, visit(entry)), lambda g, n, k, a, b: g.depth_push(a, b, n), summary(fold.append, 2))
    if mixed := transport.parts(t):
        source, mix, gate, branch = mixed
        return Reading(t, (x, visit(mix), visit(gate), visit(branch)),
                       lambda g, n, k, *xs: g.hyper_residual(*xs, n, scale=k), summary(transport.writes, 4),
                       domain=lambda op: transport.bounded(op, source, t.count))
    if t.step is t.stream:
        return Reading(t, (x,), lambda g, n, k, a: g.stream(a, n, t.count), identity())
    write = fold.write(t)
    if write is not None:
        b, weight = write
        return Reading(t, (x, visit(b)),
                       lambda g, n, k, a, b: g.residual(a, b, n, scale=k, normalized=n if weight else None),
                       summary(fold.writes, 2), weight, domain=lambda op: fold.applies(op, t, b, weight))
    require(t.step.labels == t.stream.labels, t,
            "a transport bound for repeated non-additive writes")
    return Reading(t, (x, visit(t.step)), lambda g, n, k, a, b: g.stream_map(a, b, n),
                   summary(fold.through, 2))


def _coordinate(t, visit):
    from . import normalise, selection
    match t:
        case term.Co(fn="mul", args=(term.Move(ix=term.Radix(), args=(
                term.Ein(args=(_, term.Param(slots=(("group_dims", 0), *_)))) as dot,)) as packed, term.Fac())):
            from .member import read as grouped
            return grouped(t, dot, visit, packed)
    if parts := contractions.scaled_reduction(t):
        red, kept, ratio = parts
        if red.groups == 1 and red.over and (ratio is not None or red.how == "sum" and isinstance(red.arg, term.Input)):
            return _reduce(t, red.arg, red.over, "mean" if ratio is not None else "sum", visit, kept)
    match t:
        case term.Co(fn="mul", args=(term.Ein(args=(term.Const(labels=(row, l), value=tuple() as table), x)) as e,
                                     term.Fac())) if (
                l.sort == row.sort == term.POSITION and l in x.labels and l.count == ONE and row.extent == len(table)
                and e.labels == tuple(row if lab == l else lab for lab in x.labels)):
            return _reduce(t, x, (l,), "table", visit, table=table)
    if (t.fn == "mul" and len(t.args) == 2 and isinstance(t.args[0], term.Ein)
            and len(t.args[0].args) == 2 and isinstance(t.args[1], term.Fac)):
        from . import weighted
        if result := weighted.contraction(t, t.args[0], visit):
            return result
    if parts := normalise.parts(t):
        x, _, _, gain, *_ = parts
        return Reading(t, (visit(x),), program.projection(t, parts), summary(normalise.normalise, 1), gain,
                       domain=lambda op: normalise.applies(op, parts))
    if parts := selection.parts(t):
        s, v, *_ = parts
        return Reading(t, (visit(s), visit(v)), program.selected(t, parts), summary(selection.selected, 2),
                       domain=lambda op: selection.applies(op, parts))
    if row := contractions.normalized(t):
        return _row(t, *row, visit)
    from . import row_rules
    if t.fn == "where" and (masked_row := row_rules.restriction(t, visit)):
        return masked_row
    if t.fn == "div" and (sweeps := contractions.sweeps(t)):
        return row_rules.alternating(t, sweeps, visit)
    match t.fn, t.args:
        case fn, (x,) if structure.function(t):
            from ..primitives.act import executed
            return Reading(t, (visit(x),), program.activation(fn), activation(),
                           domain=lambda op: executed(op) == fn)
        case "mul", (term.Ein(args=(a, b)) as e, term.Fac()) if isinstance(a, term.Param) or isinstance(b, term.Param):
            return _contraction(t, e, visit)
        case "mul", (x, term.Draw(law=Inverted() as law) as draw) if draw.labels in (x.labels, x.labels[:1]):
            from .mask import masked
            per = "coordinate" if draw.labels == x.labels else "example"
            return Reading(t, (visit(x),), program.mask(t, law, per), summary(masked, 1), draw,
                           domain=lambda op: op.attrs.get("per") == per)
        case "mul", (term.Co(fn="mul" | "div" as op, args=(x, c)), term.Fac()) if (
                all(isinstance(a, (term.Const, term.Buf, term.Co)) for a in term.walk(c))):
            return Reading(t, (visit(x),), program.constant(t, c, op, scaled=True), summary(fixed, 1))
        case "mul", (x, term.Fac()) | (term.Fac(), x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.scale(a, k, n), summary(fixed, 1))
        case "add", (a, term.Co(fn="mul", args=(term.Param() as w, term.Co(fn="sub", args=(b, start))))) if (
                start is a and a.labels == b.labels and set(w.labels) <= set(a.labels)):
            return Reading(t, (visit(a), visit(b)), lambda g, n, k, x, y: g.lerp(x, y, n, n, dims(w)),
                           summary(interpolate, 2), w)
        case "mul", (x, term.Param() as w) | (term.Param() as w, x) if set(w.labels) <= set(x.labels):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.gain(a, n, dims(w)), summary(diagonal, 1), w)
        case "add", (x, w) if set(w.labels) <= set(x.labels) and _broadcast_parameter(w):
            return Reading(t, (visit(x),), program.shift(t, w), shift(), w)
        case "add", (x, (term.Const() | term.Buf()) as c):
            return Reading(t, (visit(x),), program.constant(t, c, t.fn), offset())
        case "mul", (term.Const() as c, x):
            return Reading(t, (visit(x),), program.constant(t, c, t.fn), summary(fixed, 1))
        case "mul" | "div", (x, (term.Const() | term.Buf()) as c):
            return Reading(t, (visit(x),), program.constant(t, c, t.fn), summary(fixed, 1))
        case "add" | "mul" as fn, (a, b) if a.labels == b.labels:
            build = (lambda g, n, k, x, y: g.add(x, y, n)) if fn == "add" else program.product(t)
            return Reading(t, (visit(a), visit(b)), build, binary(fn))
    require(False, t, "a coordinatewise value, finite-change and adjoint claim on this range")


def _instruction(t, visit):
    match t:
        case term.Input():
            return Reading(t)
        case term.Co():
            return _coordinate(t, visit)
        case term.Rec():
            from .scan import rank_one, unroll
            transition = rank_one(t)
            require(transition, t, "a differentiated transition bound for this recurrence")
            return Reading(t, tuple(map(visit, t.args)), program.unroll(t, transition), summary(unroll, 0),
                           domain=lambda op: transition.matches(op, t))
        case term.Stop(arg=x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.stop_gradient(a, n), stopped())
        case term.Const(value=0, like=term.Input() as x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.zero(a, n), zero())
        case term.Fold():
            return _fold(t, visit)
        case term.Ein(args=(_, _)):
            return _contraction(t, t, visit)
        case term.Red(how="sum", arg=term.Co(fn="mul"), groups=1) if contractions.mixture_axis(t):
            from . import weighted
            return weighted.window(t, visit)
        case term.Red() if (triangle := contractions.triangle(t)):
            from .row_rules import triangle as prefix
            return prefix(t, triangle, visit)
        case term.Red(how="sum", arg=term.Co(fn="mul", args=(a, b)), groups=1) if (
                t.over and a.labels != b.labels and set(t.over) <= set(a.labels) & set(b.labels)):
            require(t.arg.labels == term.co("mul", a, b).labels and len(set(t.over)) == len(t.over)
                    and t.labels == tuple(l for l in t.arg.labels if l not in t.over), t,
                    "an exact sum of the labelled product")
            return visit(term.ein(t.labels, a, b))
        case term.Red(how="sum" | "mean", groups=1) if t.over:
            return _reduce(t, t.arg, t.over, t.how, visit)
        case term.Move():
            from . import index_rules, movement
            if isinstance(t.ix, term.Cat):
                return index_rules.joined(t, visit)
            if plan := movement.repeated_axes(t):
                return index_rules.repetitions(t, *plan, visit)
            if patch := index_rules.patches(t, visit):
                return patch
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


def _operand(t):
    """Only a bounded number of copies can use the unscaled pointwise pullback."""
    from .pointwise import peer_source
    while source := peer_source(t):
        require(t.ix.axis.count == ONE, t, "a copy-gradient law for a growing or unplaced peer broadcast")
        t = source
    return t


def read(t: term.Term) -> Reading:
    """A rule circuit. Summary cuts expose operand terms, so producers may themselves be compound."""
    known = {}

    def visit(node):
        if node not in known:
            cell = _instruction(node, lambda x: visit(_operand(x)))
            known[node] = cell if cell.node is node else replace(cell, original=node)
        return known[node]
    if isinstance(t, term.Input):
        # A map returning its operand unchanged is replication with no new digits.
        from . import index_rules, movement
        return index_rules.repetitions(t, *movement.repeated_axes(t), visit)
    return visit(t)


def declare(name: str, result: Transfer, forward_homogeneity=None):
    return _export(name, result, forward_homogeneity)


@cache
def _export(name, result, forward_homogeneity):
    """The rule language and premise readers of an instruction, shared by export and instantiation."""
    rules = r.RuleSet(name, result.value, result.change, _backward(result.pull(G)), result.parameter,
                      forward_homogeneity=forward_homogeneity, reads_logits=result.reads_logits,
                      ranks=result.ranks, source=result.pull.__module__)
    return rules, result.assumes


def instantiate(op, out, declared, *, requested=None):
    """Select the local theorem on the actual node. A lowering must supply the same theorem."""
    if declared.source is None:
        if requested is not None:
            require(requested.transfer is None, out, "the declared hand rule, not an instruction transfer")
        return declared, None
    from . import pointwise
    from .correspondence import labelled
    nodes = term.walk(out)
    require(all(map(labelled, nodes)), out, "a claim for these labelled axes")
    if any(isinstance(t, term.Move) and isinstance(t.ix, (term.Bc, term.Mod)) for t in nodes):
        for axes in pointwise.broadcasts(term.Defn(out)).values():
            require(pointwise.copies(op, None, axes) == ONE, out,
                    "a copy-gradient law for a growing or unplaced peer broadcast")
    cell = read(out)
    require(cell.transfer is not None and len(cell.operands) == len(op.inputs)
            and all(isinstance(a.node, term.Input) and a.node.index == i for i, a in enumerate(cell.operands)),
            out, "one local instruction with the op's actual input ports")
    if requested is not None:
        require(requested.transfer is cell.transfer, out, "the transfer of this exact instruction")
    result, _ = declare(declared.name, cell.transfer, declared.forward_homogeneity)
    require(result is declared, out, "the registered instruction's claim and premises")
    require((not isinstance(out, term.Fold) or out.count == op.attrs["depth"])
            and (cell.domain is None or cell.domain(op)), out, "the theorem's actual labelled arguments")
    return result, cell.transfer
