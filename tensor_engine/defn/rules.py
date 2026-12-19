"""Compile a term to a DAG of four-channel rule applications, before any exponents are known.

A Transfer reads the ports of one node. Reading holds those ports' producers, so an effect (Emit, Acting,
Require, Regime) stays in its own scope. Only a single node can be exported as a single RuleSet.

The registry declares the program for Lean replay. Instantiation must recover that program before
selecting any alternative moment law. Compound programs are checked one wire at a time.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum, auto
from functools import cache

from .. import rulelang as r
from ..activations import ACTIVATIONS
from ..errors import DerivationError
from ..exponents import ONE
from ..assumptions import Stated, MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS, UNCORRELATED_COPY_GRADIENTS
from ..rulelang import G, ONE_, SIGMA, Acting, Cat, MaxOf, Var, claim, present
from . import contractions, program, structure, term
from .canonical import canonical, number
from .mask import Inverted
from .program import Reading, require


class JointCapture(Enum):
    """When the instruction uses JOINT_CAPTURE_INDEPENDENCE."""
    KNOWN = auto()
    DIFFUSE_PRODUCT = auto()


@dataclass(frozen=True, eq=False)
class Transfer:
    """The forward and change terms, and a pullback yielding (input index, gradient) for each path."""
    value: r.Expr
    change: r.Expr
    pull: Callable
    assumes: tuple = ()
    parameter: r.Expr | None = None
    stated: Callable | None = None
    decided: Callable | None = None         # (op, assumptions) -> the obligations it decides in place of stating them
    reads_logits: bool = False
    ranks: int | None = None
    joint: JointCapture | None = None
    state_direction: Stated | None = None
    draw: bool = False
    unscaled: Transfer | None = None
    coupled: Transfer | None = None

    def rule_set(self, name, forward_homogeneity=None, *, source=None):
        """The declaration alone doesn't make a hand transfer an instruction selected by read."""
        return r.RuleSet(name, self.value, self.change, _backward(self.pull(G)), self.parameter,
                         forward_homogeneity=forward_homogeneity, reads_logits=self.reads_logits,
                         ranks=self.ranks, source=source, state_direction=self.state_direction)


def _backward(paths) -> tuple | r.Each:
    """Join paths arriving at the same input, in input order. A single path needs no max."""
    if isinstance(paths, r.Each):
        return paths
    parts = {}
    for i, g in paths:
        parts.setdefault(i, []).append(g)
    return tuple(gs[0] if len(gs) == 1 else MaxOf(Cat(*gs)) for gs in (parts[i] for i in range(len(parts))))


@cache
def _binary(fn, a, b, independent=False):
    """Compose in one rule environment. No port of a child instruction escapes its scope."""
    from ..claims import MONOMIAL_EXPONENT

    assumptions = tuple(dict.fromkeys(a.assumes + b.assumes))
    if fn in ("add", "sub"):
        # A sign changes neither a change bound nor a pullback exponent.
        value = claim("ADD_FORWARD", a=a.value, b=b.value)
        change = present("ADD_BOUND", a=a.change, **({} if b.change is r.NOTHING else {"b": b.change}))

        def pull(g, weighted=None):
            for operand in (a, b):
                if weighted is None:
                    yield from operand.pull(claim("ADD_BACKWARD", g=g))
                else:
                    yield from operand.pull(g, weighted)

        parameter = _join(a.parameter, b.parameter)
        return Transfer(value, change, pull, assumptions, parameter)

    if fn == "mul" and b.change is r.NOTHING:
        if a.unscaled is not None and b.value is r.K:
            # One bound on the whole fixed multiplier; do not strip a second Fac.
            return _binary(fn, a.unscaled, b, independent=independent)
        # Fixed entries, including a table divisor, have unit order. Fac supplies the size dependence.
        power = b.value
        return Transfer(claim("GAIN_FORWARD", sigma=power, x=a.value),
                        present("GAIN_FORWARD", sigma=power, x=a.change),
                        lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=power)),
                        assumptions, _times(a.parameter, power), _fixed_stated, _fixed_decided,
                        unscaled=a if power is ONE_ else None)

    if b.change is r.UPDATE and fn == "mul":
        # The local action splits into an initial and a grown map, unlike a moving tensor port.
        change = present("GAIN_DELTA", sigma=Var("sigma"), dx=a.change, mu=Var("mu"), x=a.value, grown=Var("grown"))

        def pull(g, weighted=None):
            if weighted is None:
                return a.pull(claim("GAIN_BACKWARD", g=g, sigma=SIGMA))
            return a.pull(weighted, weighted)

        return Transfer(claim("GAIN_FORWARD", sigma=SIGMA, x=a.value),
                        Acting(change, init=(0,), grown=(2,), decorrelates=b.draw), pull,
                        assumptions + (PRODUCT_CHANGE_MOMENTS,) + (() if b.draw else (MULTIPLIER_SCALE_BOUNDS,)),
                        _join(_times(a.parameter, SIGMA), broadcast(_single(a.value))))

    def product(x, y):
        return r.Under(MONOMIAL_EXPONENT.rests, claim("MONOMIAL_EXPONENT", partial=x, factor=y))

    if fn == "div":
        # (a+da)/(b+db) - a/b = (da - (a/b) db)/(b+db); both denominators need inverse moments.
        inverse = r.Sub(ONE_, _single(b.value))
        value = product(a.value, inverse)

        def moved(x, power):
            return r.If(r.Absent(x), r.NOTHING, product(x, power))

        change = r.Cat(moved(a.change, inverse), moved(b.change, product(value, inverse)))
        left, right = inverse, product(value, inverse)
    else:
        value = claim("MUL_FORWARD", a=a.value, b=b.value) if independent else product(a.value, b.value)
        change = present("MUL_DELTA", a=a.value, da=a.change, b=b.value, db=b.change)
        left, right = b.value, a.value

    def pull(g):
        for operand, other in ((a, left), (b, right)):
            yield from operand.pull(claim("MUL_BACKWARD", g=g, other=other) if independent else product(g, other))

    parameter = _join(_times(a.parameter, left), _times(b.parameter, right))
    return Transfer(value, change, pull, assumptions + (PRODUCT_CHANGE_MOMENTS,), parameter,
                    joint=JointCapture.DIFFUSE_PRODUCT if fn == "mul" else None,
                    coupled=_binary(fn, a, b) if independent else None,
                    unscaled=a if b is _constant(ONE_) else None)


def _single(x):
    return x if isinstance(x, r.Input) else MaxOf(x)


def _times(p, x):
    return None if p is None else r.Sum(p, _single(x))


def _join(a, b):
    if a is None:
        return b
    return a if b is None else MaxOf(Cat(a, b))


def broadcast(x=None):
    """The adjoint of broadcasting a parameter, with the upstream gradient factored out."""
    args = dict(copies=r.COPIES)
    if x is not None:
        args["x"] = x
    summed = claim("BROADCAST_BACKWARD_SUM" if x is None else "GAIN_PARAM_GRADIENT", **args, mean=ONE_, noise=ONE_)
    return r.broadcast_pick(summed, (UNCORRELATED_COPY_GRADIENTS,))


@cache
def _weight(start):
    scale = r.Else(Var("sigma"), r.Need(Var("grown"), "grown"))
    return Transfer(scale, r.UPDATE, lambda g: (), parameter=broadcast(), draw=start == term.Start.DRAW)


@cache
def _constant(power):
    return Transfer(power, r.NOTHING, lambda g: (), stated=_fixed_stated, decided=_fixed_decided)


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
    own = Primitive.own_stated(self, op, assumptions) + (() if regime is None else (regime,))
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
    from .bounds import known_scale
    return loaded_table_stated(self, op, assumptions) + (() if known_scale(op) else (MULTIPLIER_SCALE_BOUNDS,))


def _fixed_decided(op, assumptions):
    from ..assumptions import Decided, Decision
    from .bounds import known_scale
    if not known_scale(op):
        return ()
    return (Decided(MULTIPLIER_SCALE_BOUNDS.name, Decision.DERIVED,
                    f"{op.output.name}: a fixed nonzero finite multiplier per entry"),)


@cache
def _port(i):
    """Operands are local ports, not expressions in the parent op's environment."""
    return Transfer(r.Input(i), r.Change(i), lambda g, weighted=None: ((i, g),))


def broadcast_parameter(b):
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
def stopped():
    return replace(_port(0), pull=lambda g: ())


@cache
def zero():
    return Transfer(r.X, r.NOTHING, lambda g: ())


def identity():
    return _port(0)


def softmax_parts(t):
    """The numerator and denominator share the *same* exponentials of centred logits."""
    match t:
        case term.Co(fn="div", args=(e, term.Red(how="sum", over=(axis,), arg=total))) if e is total:
            match e:
                case term.Co(fn="exp", args=(term.Co(fn="sub", args=(x, term.Stop(arg=term.Red(how="max") as shift))),)) if (
                        shift.arg is x and shift.over == (axis,) and shift.groups == t.args[1].groups == 1):
                    return x, axis
    return None


def _contraction(t, product, visit):
    from . import key_sum, matrix
    a, b = product.args
    scaled = product is not t
    if isinstance(b, term.Param):
        # A fresh declaration has no storage slots yet. Allocate the builder's output side first.
        weight = b
        if not b.slots:
            read = contractions.summed(product)
            written = tuple(l for l in product.labels if l not in a.labels)
            require(b.labels in (written + read, read + written), t, "a full input and output side for the matrix action")
            weight = replace(b, labels=written + read, slots=matrix.slots(written, read))
        # The local matrix theorem sees the operand as one input, not its producer's parameter axes.
        port = term.Input(a.labels, 0)
        local = replace(product, args=(port, weight))
        require(matrix.contracts(local), t, "a full input and output side for the matrix action")
        source, frames = matrix.window(a, weight.labels[-1])
        build = program.matmul(replace(product, args=(a, weight)), scaled, frames)
        return Reading(t, (visit(source),), build, summary(matrix.contraction, 1), b,
                       domain=lambda op: matrix.applies(op, product, source))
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
    over = contractions.summed(product)
    if (over and a.labels[:2] == b.labels[:2] == (term.B, term.P)
            and a.labels[2:2 + len(over)] == b.labels[2:2 + len(over)] == over
            and product.labels == (*a.labels[:2], *a.labels[2 + len(over):], *b.labels[2 + len(over):])):
        return Reading(t, args, lambda g, n, k, w, v: g.mix(w, v, tuple(l.dim for l in over), n,
                                                           scale=k if scaled else ONE))
    require(False, t, "a Gram law for this contraction and its two adjoint sums")


def _fold(t, visit):
    from . import fold
    x = visit(t.stream)
    if t.step is t.stream:
        return Reading(t, (x,), lambda g, n, k, a: g.stream(a, n, t.count), identity())
    write = fold.residual_ports(t)
    if write is not None:
        b, weight = write
        return Reading(t, (x, visit(b)),
                       lambda g, n, k, a, b: g.residual(a, b, n, scale=k, normalized=n if weight else None),
                       summary(fold.writes, 2), weight, domain=lambda op: (
                           bool(op.attrs.get("normalized")) == (weight is not None)))
    require(t.step.labels == t.stream.labels, t,
            "a transport bound for repeated non-additive writes")
    return Reading(t, (x, visit(t.step)), lambda g, n, k, a, b: g.stream_map(a, b, n),
                   summary(fold.through, 2))


def _coordinate(t, visit, local):
    from . import normalise, selection
    if parts := normalise.parts(t):
        x, _, _, gain, *_ = parts
        return Reading(t, (visit(x),), program.projection(t, parts), summary(normalise.normalise, 1), gain,
                       domain=lambda op: normalise.applies(op, parts))
    if parts := selection.parts(t):
        s, v, *_ = parts
        return Reading(t, (visit(s), visit(v)), program.selected(t, parts), summary(selection.selected, 2),
                       domain=lambda op: selection.applies(op, parts))
    if pair := softmax_parts(t):
        x, axis = pair
        if axis.sort == term.KEY:
            return Reading(t, (visit(x),), lambda g, n, k, a: g.softmax(a, n, mask="none"))
        require(axis.sort == term.FEATURE and x.labels[-1] == axis, t, "a softmax along a trailing feature")
        return Reading(t, (visit(x),), lambda g, n, k, a: g.feature_softmax(a, axis.dim, n))
    match t.fn, t.args:
        case fn, (x,) if structure.activation(replace(t, args=(term.Input(x.labels, 0),))):
            from ..primitives.act import executed
            return Reading(t, (visit(x),), program.activation(fn), activation(),
                           domain=lambda op: executed(op) == fn)
        case "mul", (term.Ein(args=(_, term.Param())) as e, term.Fac()):
            return _contraction(t, e, visit)
        case "mul", (x, term.Draw(law=Inverted() as law) as draw) if draw.labels == law.axes(x.labels):
            from .mask import masked
            per = law.per
            return Reading(t, (visit(x),), program.mask(t, law, per), summary(masked, 1), draw,
                           domain=lambda op: op.attrs.get("per") == per)
        case "rsqrt", (x,) if visit(x).transfer is _constant(ONE_):
            return Reading(t, transfer=_constant(ONE_))
        case "add" | "sub" | "mul" | "div" as fn, (a, b) if t.attr is None:
            if fn == "div":
                # Literal reciprocals have already been folded. Table bounds belong to the registered kernel.
                require(isinstance(b, (term.Const, term.Buf)) and number(b) is None, t,
                        "a certified nonzero denominator and inverse moments at both endpoints")
            args = visit(a), visit(b)
            if all(arg.transfer is _constant(ONE_) for arg in args):
                return Reading(t, transfer=_constant(ONE_))
            if not local and fn != "div":
                return program.arithmetic(t, args)
            x, y = (arg.transfer for arg in args)
            require(x is not None and y is not None, t, "local pointwise operands")
            return Reading(t, args, transfer=_binary(fn, x, y, independent=fn == "mul"))
    require(False, t, "a coordinatewise value, finite-change and adjoint claim on this range")


def _instruction(t, visit, local):
    match t:
        case term.Input():
            return Reading(t, transfer=_port(t.index))
        case term.Co():
            return _coordinate(t, visit, local)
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
        case term.Const() | term.Buf():
            return Reading(t, transfer=_constant(ONE_))
        case term.Fac():
            return Reading(t, transfer=_constant(r.K))
        case term.Param():
            return Reading(t, transfer=_weight(t.start), resource=t)
        case term.Move() if local and broadcast_parameter(t):
            return Reading(t, transfer=_weight(t.args[0].start))
        case term.Fold():
            return _fold(t, visit)
        case term.Ein(args=(_, _)):
            return _contraction(t, t, visit)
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
    require(False, t, "a value and finite-change bound outside a supported arithmetic instruction")


def _peer_source(t):
    """The local ports before expansion. The pullback sums the copies after the local derivative."""
    while isinstance(t, term.Move) and isinstance(t.ix, term.Bc) and t.ix.axis == t.ix.extent:
        axis = t.ix.axis
        require(axis.count is not None, t, "a bound extent for the peer broadcast")
        match t.args:
            case (term.Move(ix=term.Drop(axis=slot), args=(source,)) as dropped,) if (
                    slot.extent == 1 and slot.sort == axis.sort and slot.sort in (term.BATCH, term.POSITION)
                    and axis in t.labels and dropped.labels == tuple(l for l in t.labels if l != axis)
                    and source.labels == tuple(slot if l == axis else l for l in t.labels)):
                t = source
            case _:
                break
    return t


def read(t: term.Term, *, local=False) -> Reading:
    """A rule circuit. Summary cuts expose operand terms, so producers may themselves be compound."""
    known, sources = {}, {}
    # Scope and selection readers bind the exact shared body, outside TermEval's arithmetic.
    if not any(isinstance(x, (term.Fold, term.Rec, term.Sel)) for x in term.walk(t)):
        proposal = canonical(t, sources=sources, port=_peer_source)
        sources[proposal] = t
        t = proposal

    def visit(node):
        if node not in known:
            cell = _instruction(node, lambda x: visit(_peer_source(x)), local)
            original = sources.get(node, node)
            known[node] = cell if cell.node is original else replace(cell, original=original)
        return known[node]
    result = visit(t)
    if local and result.build is None:
        ports = {x.index: cell for x, cell in known.items() if isinstance(x, term.Input)}
        result = replace(result, operands=tuple(ports[i] for i in sorted(ports)))
    return result


def edge(fn, leaf):
    """The graph's ports after lowering: a negative edge is a scale, a scalar multiplier lives in Fac."""
    if isinstance(leaf, term.Param):
        other = _weight(term.Start.ONES if fn == "mul" else term.Start.DRAW)
    elif isinstance(leaf, (term.Fac, term.Const, term.Buf)):
        other = _constant(r.K if fn == "mul" else ONE_)
    else:
        other = _port(1)
    return _binary("add" if fn == "sub" else fn, _port(0), other, independent=fn == "mul")


def select_products(graph, products):
    """Select the conservative law when the bound moment query cannot prove independence.

    Do not cache a proof: a subsequent solve still discharges MUL_FORWARD on its own graph or states it.
    """
    from .. import core, measurable
    from ..assumptions import INDEPENDENT_FACTORS
    if products:
        facts = measurable.analyse(graph).moments if core.available() else {}
        for op in products:
            if facts.get(op.output.name) != INDEPENDENT_FACTORS.name:
                op.attrs["monomial"] = True


# A fused proof covers the same paths in a single claim (and keeps its per-term attainment witnesses).
TO_END = r.Term(claim("LERP_BACKWARD", g=G, sigma=SIGMA), 0, 1)
_PACKED = {}


def _pack(transfer, ports, forward, delta, weighted):
    """Bind the ports in declaration order. The composed VJP says which paths see the parameter."""
    from .. import claims
    inputs = {key: _port(i) for i, key in enumerate(ports)}
    values = {k: port.value for k, port in inputs.items()}
    changes = {"d" + k: port.change for k, port in inputs.items()}
    value = claim(forward, **values, sigma=SIGMA)
    change = present(delta, **changes, sigma=Var("sigma"), mu=Var("mu"), **values, grown=Var("grown"))

    def routes(coefficient):
        return tuple(i for i, row in enumerate(getattr(claims, delta).terms) if coefficient in dict(row))

    paths = tuple(transfer.pull(G, weighted))
    acted = sorted({i for i, g in paths if g is weighted})
    gradient = broadcast(MaxOf(Cat(*(_port(i).value for i in acted))))
    return replace(transfer, value=value,
                   change=Acting(change, routes("sigma"), routes("grown"), decorrelates=True),
                   pull=lambda g: paths, parameter=gradient)


def arithmetic(name, expression, *leaves, pack=None):
    """Export the same term the kernel declares, with abstract ports and storage."""
    transfer = read(expression(*leaves), local=True).transfer
    if pack is not None:
        _PACKED[transfer] = _pack(transfer, *pack)
    return declare(name, transfer)


def declare(name: str, result: Transfer, forward_homogeneity=None):
    return _export(name, _PACKED.get(result, result), forward_homogeneity)


@cache
def _export(name, result, forward_homogeneity):
    """The rule language and premise readers of an instruction, shared by export and instantiation."""
    from ..primitives.base import Primitive
    rules = result.rule_set(name, forward_homogeneity, source=result.pull.__module__)
    return rules, result.assumes, result.stated or Primitive.own_stated


@cache
def _matches(declared, transfer):
    """Rulelang expressions have identity equality. Compare the entire shared program, including claim arguments."""
    @cache
    def same(a, b):
        if type(a) is not type(b):
            return False
        if a is b:
            return True
        if isinstance(a, tuple):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if is_dataclass(a):
            return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
        return a == b

    return same(declared, transfer.rule_set(declared.name, declared.forward_homogeneity))


def instantiate(op, out, declared, *, requested=None):
    """Select the local theorem on the actual node. A lowering must supply the same theorem."""
    if declared.source is None:
        if requested is not None:
            require(requested.transfer is None or _matches(declared, requested.transfer), out,
                    "the same claim program as the declared hand rule")
        return declared
    from . import pointwise
    from .correspondence import labelled
    nodes = term.walk(out)
    require(all(map(labelled, nodes)), out, "a claim for these labelled axes")
    if any(isinstance(t, term.Move) and isinstance(t.ix, term.Bc) for t in nodes):
        for axes in pointwise.broadcasts(term.Defn(out)).values():
            require(pointwise.copies(op, axes) is not None, out,
                    "a bound extent for the peer broadcast")
    cell = read(out, local=True)
    require(cell.transfer is not None and len(cell.operands) == len(op.inputs)
            and all(isinstance(a.node, term.Input) and a.node.index == i for i, a in enumerate(cell.operands)),
            out, "one local instruction with the op's actual input ports")
    if requested is not None:
        require(requested.transfer is cell.transfer, out, "the transfer of this exact instruction")
    result, _, _ = declare(declared.name, cell.transfer, declared.forward_homogeneity)
    require(result is declared, out, "the registered instruction's claim and premises")
    require((not isinstance(out, term.Fold) or out.count == op.attrs["depth"])
            and (cell.domain is None or cell.domain(op)), out, "the theorem's actual labelled arguments")
    if cell.transfer.coupled is not None and op.attrs.get("monomial"):
        return declare(declared.name, cell.transfer.coupled)[0]
    return result
