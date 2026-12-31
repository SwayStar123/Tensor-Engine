"""Compile a term to a DAG of four-channel rule applications, before any exponents are known.

A Transfer reads the ports of one node. Reading holds those ports' producers, so an effect (Emit, Acting,
Require, Regime) stays in its own scope. Only a single node can be exported as a single RuleSet.

The registry declares the program for Lean replay. A sum's or product's moment law is read where the core shows it,
else the joint reading (`_moment_read`). Compound programs are checked one wire at a time.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum, auto
from fractions import Fraction
from functools import cache

from .. import rulelang as r
from ..activations import ACTIVATIONS
from ..steps import STEPS
from ..errors import DerivationError
from ..exponents import ONE
from ..assumptions import (DRAW_ACTION, INDEPENDENT_FACTORS, INIT_SUM_SEPARATION, MULTIPLIER_SCALE_BOUNDS,
                           ORTHOGONAL_ADDENDS, PRODUCT_CHANGE_MOMENTS, STEP_ATTAINMENT, UNCORRELATED_COPY_GRADIENTS,
                           Stated)
from ..rulelang import G, ONE_, SIGMA, Acting, Cat, MaxOf, Var, claim, present
from . import bounds, contractions, memo, program, structure, term
from .canonical import canonical, number, rebuild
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
    sum_ports: bool = False
    signed_paths: bool = False

    def rule_set(self, name, forward_homogeneity=None, *, source=None):
        """The declaration alone doesn't make a hand transfer an instruction selected by read."""
        program_type = SignedPaths if self.signed_paths else SumRules if self.sum_ports else r.RuleSet
        if self.joint is JointCapture.DIFFUSE_PRODUCT:
            program_type = ProductRules
        # a value not the binary claim (a hand-edited transfer) has no joint reading: instantiation refuses its program
        joint = issubclass(program_type, _Joint) and isinstance(self.value, r.Claim)
        value = program_type.reading(self.value) if joint else self.value
        return program_type(name, value, self.change, _backward(self.pull(G)), self.parameter,
                            forward_homogeneity=forward_homogeneity, reads_logits=self.reads_logits,
                            ranks=self.ranks, source=source, state_direction=self.state_direction)


@dataclass(frozen=True, eq=False)
class _Pull:
    """Reverse a local circuit once, joining incoming paths before applying each adjoint."""
    operands: tuple[Transfer, ...]
    adjoint: Callable

    def __call__(self, g):
        order = {}

        def visit(pull):
            if pull not in order:
                if isinstance(pull, _Pull):
                    for operand in pull.operands:
                        visit(operand.pull)
                order[pull] = []

        visit(self)
        order[self].append(g)
        for pull, terms in reversed(order.items()):
            gradient = terms[0] if len(terms) == 1 else MaxOf(Cat(*terms))
            if isinstance(pull, _Pull):
                for operand, dg in zip(pull.operands, pull.adjoint(gradient), strict=True):
                    order[operand.pull].append(dg)
            else:
                yield from pull(gradient)


def _backward(paths) -> tuple | r.Each:
    """Join paths arriving at the same input, in input order. A single path needs no max."""
    if isinstance(paths, r.Each):
        return paths
    parts = {}
    for i, g in paths:
        parts.setdefault(i, []).append(g)
    return tuple(gs[0] if len(gs) == 1 else MaxOf(Cat(*gs)) for gs in (parts[i] for i in range(len(parts))))


@cache
def _binary(fn, a, b):
    """Compose in one rule environment. No port of a child instruction escapes its scope."""
    assumptions = tuple(dict.fromkeys(a.assumes + b.assumes))
    if fn in ("add", "sub"):
        # A sum of paths is bounded by their maximum, even when a path occurs with both signs.
        parameter = _join(a.parameter, b.parameter)
        if fn == "sub" or isinstance(a.pull, _Pull) or isinstance(b.pull, _Pull):
            pull = _Pull((a, b), lambda g: (g, g))
            # Keep signed paths separate until addition. The upper bound must reach divisors too.
            value = (Cat(a.value, b.value) if fn == "sub" else
                     Cat(present("ADD_BOUND", a=a.value), present("ADD_BOUND", b=b.value)))
            return Transfer(value, Cat(a.change, b.change), pull, assumptions, parameter, signed_paths=True)

        pull = _Pull((a, b), lambda g: (claim("ADD_BACKWARD", g=g),) * 2)
        value = claim("ADD_FORWARD", a=a.value, b=b.value)
        change = present("ADD_BOUND", a=a.change, **({} if b.change is r.NOTHING else {"b": b.change}))
        return Transfer(value, change, pull, assumptions, parameter,
                        sum_ports=isinstance(a.value, r.Input) and isinstance(b.value, r.Input))

    if b is _constant(ONE_):
        # The registered multiplier contract bounds the entire table (including any reciprocal).
        return a
    if b is _constant(r.K):
        return Transfer(claim("GAIN_FORWARD", sigma=r.K, x=a.value),
                        present("GAIN_FORWARD", sigma=r.K, x=a.change),
                        _Pull((a,), lambda g: (claim("GAIN_BACKWARD", g=g, sigma=r.K),)),
                        assumptions, _times(a.parameter, r.K), _fixed_stated, _fixed_decided,
                        signed_paths=a.signed_paths)

    if b.change is r.UPDATE:
        if a.parameter is not None:
            raise DerivationError("need a separate graph instruction per parameter action")
        # Distribute over paths before applying a claim: crossing two lists of terms duplicates both.
        sigma, mu, grown = Var("sigma"), Var("mu"), Var("grown")
        change = Cat(present("GAIN_DELTA", sigma=sigma, dx=a.change),
                     present("GAIN_DELTA", mu=mu, x=a.value),
                     present("GAIN_DELTA", grown=grown, dx=a.change))
        action = Acting(change, init=(0,), grown=(2,), decorrelates=b.draw)
        assumptions += (PRODUCT_CHANGE_MOMENTS, MULTIPLIER_SCALE_BOUNDS)
        if b.draw:
            assumptions += (DRAW_ACTION,)
        return Transfer(claim("GAIN_FORWARD", sigma=SIGMA, x=a.value), action,
                        _Pull((a,), lambda g: (claim("GAIN_BACKWARD", g=g, sigma=SIGMA),)), assumptions,
                        broadcast(_single(a.value)), signed_paths=a.signed_paths)

    # A moment reply is about the two immediate graph ports, never an internal product.
    if not isinstance(a.value, r.Input) or not isinstance(b.value, r.Input):
        raise DerivationError("need a separate graph instruction for each product with its own ports")
    value = claim("MUL_FORWARD", a=a.value, b=b.value)
    change = present("MUL_DELTA", a=a.value, da=a.change, b=b.value, db=b.change)

    def adjoint(g):
        for other in (b.value, a.value):
            yield claim("MUL_BACKWARD", g=g, other=other)

    parameter = _join(_times(a.parameter, b.value), _times(b.parameter, a.value))
    return Transfer(value, change, _Pull((a, b), adjoint), assumptions + (PRODUCT_CHANGE_MOMENTS,), parameter,
                    joint=JointCapture.DIFFUSE_PRODUCT)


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
    return loaded_table_stated(self, op, assumptions) + (() if bounds.known_scale(op) else (MULTIPLIER_SCALE_BOUNDS,))


def _fixed_decided(op, assumptions):
    from ..assumptions import Decided, Decision
    if not bounds.known_scale(op):
        return ()
    return (Decided(MULTIPLIER_SCALE_BOUNDS.name, Decision.DERIVED,
                    f"{op.output.name}: a fixed nonzero finite multiplier per entry"),)


@cache
def _port(i):
    """Operands are local ports, not expressions in the parent op's environment."""
    return Transfer(r.Input(i), r.Change(i), lambda g: ((i, g),))


def _crop_fraction(pad, axis):
    """Fraction of the stored axis removed at one end; positive padding is not a crop."""
    if pad == 0:
        return 0
    match pad:
        case ("round", label, fraction) if label == axis and isinstance(fraction, (int, Fraction)):
            return -fraction
    return None


def parameter_interval(ix, stored, target):
    """Unit steps with two inward endpoints select each retained entry exactly once."""
    from .reads import interval
    if (stored.sort != term.FEATURE or target.sort != term.FEATURE or stored.dim is None
            or target.dim is None or stored.dim.size != target.dim.size or ix.axis != stored
            or ix.window != target or ix.mode != "zeros" or ix.fill != 0 or ix.reverse
            or ix.tap is not None or ix.stride != 1 or ix.kernel != 1 or ix.dilation != 1):
        return None
    cut = interval(ix)
    if cut is None:
        left, right = (_crop_fraction(pad, stored) for pad in (ix.lo, ix.hi))
        if left is None or right is None:
            return None
        cut = left, 1 - right
    lo, hi = cut
    if all(isinstance(v, (int, Fraction)) for v in cut) and 0 <= lo < hi <= 1:
        return cut
    return None


def broadcast_parameter(b):
    """Broadcast one entry, possibly from a same-scale crop or a fixed row table."""
    match b:
        case term.Param():
            return True
        case term.Move(ix=term.Aff() as ix, args=(term.Param(labels=(stored,)),), labels=(target,)):
            # An injective interval on the stored axis, with no padding or replication.
            return parameter_interval(ix, stored, target) is not None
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
    # A shape-only zero is bounded both by its input and by one. It cannot
    # transmit a growing scale to a fixed offset materialized on that shape.
    return Transfer(r.Saturate(r.X, ONE_), r.NOTHING, lambda g: ())


@cache
def step():
    """A step leaf (`steps.STEPS`): value and change bounded by its slope part plus its residual's range (the core's,
    `Core/Step.lean`), never through phi' (0 off the breakpoints: no pull)."""
    linear = r.StrIn(FN, tuple(fn for fn, leaf in STEPS.items() if leaf.slope))
    value = r.If(linear, Cat(r.X, ONE_), ONE_)
    change = r.If(r.Absent(r.DX), r.NOTHING, r.If(linear, Cat(r.DX, ONE_), ONE_))
    return Transfer(value, change, lambda g: (), assumes=(STEP_ATTAINMENT,))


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
    from .. import core
    from . import key_sum, matrix
    a, b = product.args
    scaled = product is not t
    over = contractions.summed(product)
    if isinstance(b, term.Param):
        # A fresh declaration has no storage slots yet. Allocate the builder's output side first.
        weight = b
        if not b.slots:
            written = tuple(l for l in product.labels if l not in a.labels)
            require(b.labels in (written + over, over + written), t, "a full input and output side for the matrix action")
            weight = replace(b, labels=written + over, slots=matrix.slots(written, over))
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
        reduced = term.red("sum", over, multiplied)
        require(reduced.labels == product.labels, t, "a supported output permutation for this contraction")
        return visit(reduced)

    # In a bilinear action only shared labels may be bound. A private query orients the two adjoints.
    shared = set(a.labels) & set(b.labels)
    missing = "a Gram law for this contraction and its two adjoint sums"
    require(over and shared.issuperset(over), t, missing)
    private = tuple(l for l in product.labels if l not in shared)
    queries = [l for l in private if l.sort == term.POSITION]
    if not queries:
        end = 2 + len(over)
        require(a.labels[:2] == b.labels[:2] == (term.B, term.P)
                and a.labels[2:end] == b.labels[2:end] == over
                and product.labels == (*a.labels[:2], *a.labels[end:], *b.labels[end:]), t, missing)
        return Reading(t, (visit(a), visit(b)), lambda g, n, k, w, v: g.mix(
            w, v, tuple(l.dim for l in over), n, scale=k if scaled else ONE))

    require(len(queries) == 1, t, missing)
    query, = queries
    if query in b.labels:
        a, b = b, a

    if not scaled and key_sum.over_keys(product, a, b):
        require(core.available() or product.args == (a, b), t,
                core.UNAVAILABLE.name + ": cannot establish contraction correspondence")
        return Reading(t, (visit(a), visit(b)), lambda g, n, k, p, v: g.attend(p, v, n),
                       summary(key_sum.key_sum, 2), sequences=(None, term.KEY),
                       domain=lambda op: (
                           a.labels[1].count == op.attrs["queries"] and a.labels[2].count == op.attrs["keys"]))

    # Each retained common coordinate selects its own inner product over the same ordered suffix.
    require(len(private) == 2 and private[0] == query and private[1].sort == term.KEY, t, missing)
    key = private[1]
    batch = a.labels[0]
    kept = tuple(l for l in product.labels if l in shared and l != batch)
    features = kept + over
    require(batch.sort == term.BATCH and all(l.sort == term.FEATURE and l.dim is not None for l in features)
            and a.labels == (batch, query, *features) and b.labels == (batch, key, *features)
            and product.labels == (batch, query, key, *kept), t, missing)
    require(core.available(), t, core.UNAVAILABLE.name + ": cannot establish contraction correspondence")

    return Reading(t, (visit(a), visit(b)), lambda g, n, f, q, k: g.contract(q, k, tuple(l.dim for l in over), n),
                   sequences=(term.POSITION, term.KEY))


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


def _coordinate(t, visit, local, region, widen):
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
    if t.fn in STEPS:
        return Reading(t, (visit(t.args[0]),), program.step(t.fn), step())
    if cell := region(t):
        return cell
    match t.fn, t.args:
        case "mul", (term.Ein(args=(_, term.Param())) as e, term.Fac()):
            return _contraction(t, e, visit)
        case "mul", (x, term.Draw(law=Inverted() as law) as draw) if draw.labels == law.axes(x.labels):
            from .mask import masked
            per = law.per
            return Reading(t, (visit(x),), program.mask(t, law, per), summary(masked, 1), draw,
                           domain=lambda op: op.attrs.get("per") == per)
        case "sq", (a,) if t.attr is None and not local:
            return program.arithmetic(replace(t, fn="mul", args=(a, a)), (visit(a), visit(a)))
        case "add" | "sub" | "mul" | "div" as fn, (a, b) if t.attr is None:
            if not local and (wide := widen(t)) is not t:
                return visit(wide)
            missing = "a coordinatewise value, finite-change and adjoint claim on this range"
            if fn == "div":
                missing += "\nNeed a certified nonzero denominator and inverse moments at both endpoints."
            try:
                args = visit(a), visit(b)
            except DerivationError as error:
                # A missing argument law prevents a quotient or broadcast from binding its own domain.
                if fn == "div" or a.labels and b.labels and a.labels != b.labels:
                    require(False, t, f"{missing}\n{error}")
                raise
            if fn == "div":
                require(args[1].table, t, missing)
            if not local and fn != "div":
                return program.arithmetic(t, args)
            require(not local or all(arg.build is None for arg in args), t,
                    "separate graph ports for instruction producers")
            if local and args[1].transfer is not None and args[1].transfer.change is r.UPDATE:
                require(set(b.labels) <= set(a.labels), t, "parameter axes occurring in the operand")
            x, y = (arg.transfer for arg in args)
            require(x is not None and y is not None, t, "local pointwise operands")
            if fn == "mul" and y is _constant(ONE_):
                require(args[1].table, t, "a fixed multiplier contract for the whole table")
            return Reading(t, args, transfer=_binary(fn, x, y))
    require(False, t, "a coordinatewise value, finite-change and adjoint claim on this range")


def _instruction(t, visit, local, region, widen):
    from .. import core
    match t:
        case term.Input():
            return Reading(t, transfer=_port(t.index))
        case term.Co():
            return _coordinate(t, visit, local, region, widen)
        case term.Rec():
            from .chain import prefix_sum
            from .scan import rank_one, translation, unroll
            if not local and (axis := translation(t)) is not None:
                return Reading(t, tuple(map(visit, t.args)), program.prefix(t, axis))
            transition = rank_one(t)
            if transition is None and prefix_sum(t):
                return Reading(t, (visit(t.args[0]),), program.cumsum(t))
            if transition is None:
                require(core.available(), t, core.UNAVAILABLE.name + ": cannot certify the transition")
                require(False, t, "a differentiated transition bound for this recurrence\n"
                        "A prefix sum requires an inclusive translation by one precomputed write stream; "
                        "there is no execution law for hoisting a step-local write.")
            return Reading(t, tuple(map(visit, t.args)), program.unroll(t, transition), summary(unroll, 0),
                           domain=lambda op: transition.matches(op, t))
        case term.Stop(arg=x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.stop_gradient(a, n), stopped())
        case term.Const(value=0, like=term.Term() as x):
            require(isinstance(x, term.Input) or core.available(), t,
                    core.UNAVAILABLE.name + ": cannot bind a compound shape witness")
            return Reading(t, (visit(x),), lambda g, n, k, a: g.zero(a, n), zero())
        case term.Const() | term.Buf():
            if local:
                fixed = t.scale is None if isinstance(t, term.Const) else not t.moving
                require(fixed, t, "a growth and change law for a nonfixed leaf")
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
            require(t.how == "sum" or core.available(), t,
                    core.UNAVAILABLE.name + ": cannot establish mean correspondence")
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


def _copied(a, labels, shared):
    """An operand missing feature axes of a pointwise result read the same along each, as torch broadcasts (`Bc`)."""
    for axis in (l for l in labels if l not in a.labels):
        out = tuple(l for l in labels if l in a.labels or l == axis)
        if (a, out) not in shared:
            shared[a, out] = term.move(out, term.Bc(axis, axis.dim), a)
        a = shared[a, out]
    return a


def _matched(fn, a, b, labels, shared):
    """Graph arithmetic on matching ports: missing feature axes copied, a quotient the product with the reciprocal.
    ``shared`` keeps one reciprocal and one copy per operand, as the value they replace is one."""
    if fn == "div":
        if b not in shared:
            shared[b] = term.Co(b.labels, "div", (term.Const((), 1.0), b))
        b, fn = shared[b], "mul"
    return term.Co(labels, fn, (_copied(a, labels, shared), _copied(b, labels, shared)))


def _broadcast(fn, a, b, labels, shared):
    """`_matched` on computed operands, checked equal to the original instruction; None where it changes nothing
    or the ports would still differ."""
    computed = (term.Co, term.Red, term.Ein, term.Input, term.Move, term.Stop)
    if a.labels == b.labels or not all(
            isinstance(x, computed) and all(l.sort == term.FEATURE for l in labels if l not in x.labels)
            for x in (a, b)):
        return None
    wide = _matched(fn, a, b, labels, shared)
    if any(x.labels != labels for x in wide.args):
        return None
    from .. import core
    require(core.available(), wide, core.UNAVAILABLE.name + ": cannot check a broadcast form")
    require(_equal(fn, a.labels, b.labels, labels), wide, "a broadcast form equal to the original arithmetic")
    return wide


@cache
def _equal(fn, a, b, labels):
    """`_matched` over fresh ports against the original instruction (`core.equivalent` on the value wires)."""
    from types import SimpleNamespace
    from .. import core
    from .reads import valued
    ports = term.Input(a, 0), term.Input(b, 1)
    op = SimpleNamespace(inputs=tuple(SimpleNamespace(dims=program.dims(p)) for p in ports),
                         output=SimpleNamespace(dims=tuple(l.dim for l in labels if l.sort == term.FEATURE)), attrs={})
    wires = (valued(op, term.Defn(x), "")[0] for x in (term.Co(labels, fn, ports), _matched(fn, *ports, labels, {})))
    return core.equivalent(*wires)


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
            case (source,) if (axis.sort in (term.BATCH, term.POSITION)
                               and t.labels == (axis, *source.labels) and axis not in source.labels):
                # A missing leading axis broadcasts without dropping a singleton first.
                t = source
            case _:
                break
    return t


def _tables(root):
    """Regions read entirely from registered fixed tables and scalar literals.

    These have no pull or change. No range follows: the consuming instruction must
    state or certify bounds for the whole executed multiplier, not its factors.
    """
    tables = set()
    for x in term.walk(root):
        if isinstance(x, (term.Const, term.Buf)):
            if (x.table is not None or isinstance(x.value, term.FixedRead)) and not (
                    isinstance(x, term.Const) and x.scale is not None or isinstance(x, term.Buf) and x.moving):
                tables.add(x)
        elif isinstance(x, term.Co) and x.attr is None and any(a in tables for a in x.args):
            if all(a in tables or number(a) is not None for a in x.args):
                tables.add(x)
    return tables


class _Widen(Exception):
    """An instruction of the source tree that the generic arithmetic reader needs in its broadcast form."""

    def __init__(self, node):
        self.node = node


def _widened(root, wide):
    """``root`` with every instruction of ``wide`` broadcast, and each rebuilt node's node of ``root``."""
    new, origin, shared = {}, {}, {}
    for x in term.walk(root, bodies=False):
        node = rebuild(x, new) if any(new.get(a, a) is not a for a in term.children(x)) else x
        if x in wide:
            node = _broadcast(x.fn, *node.args, x.labels, shared)
        new[x], origin[node] = node, x
    return new[root], origin


def read(t: term.Term, *, local=False, declared=None) -> Reading:
    """A rule circuit. Summary cuts expose operand terms, so producers may themselves be compound."""
    wide = set()
    while True:
        # Re-read from the source: the proposal and every parent see the same broadcast instruction.
        source, origin = _widened(t, wide) if wide else (t, {})
        try:
            return _read(source, local, declared)
        except _Widen as error:
            node = origin.get(error.node, error.node)
            require(node not in wide, node, "a broadcast form that matches the ports")    # each widens once
            wide.add(node)


def _read(t, local, declared):
    from . import moment, regions
    regions.validate_inputs(t)
    nodes = term.walk(t)
    scoped = any(isinstance(x, (term.Fold, term.Rec, term.Sel)) for x in nodes)
    premises = ()
    if not local and not scoped and any(isinstance(x, term.Red) for x in nodes):
        from ..assumptions import ROW_SLOPE_ARITHMETIC
        from .row_slope import stable
        proposal = stable(t)
        if proposal is not t:
            premises = (ROW_SLOPE_ARITHMETIC,)
            t = proposal
            nodes = term.walk(t)
    ports, paths = regions.registry_paths(t)
    ratios = moment.cuts(t)
    known, sources = {}, {}
    carriers = set()
    bounded = set()
    # The correspondence wire can name only one stored weight. Never reorder across allocations.
    instructions = set(term.walk(t, bodies=False))    # those `_widened` can rewrite
    if not scoped:
        proposal = canonical(t, sources=sources, port=_peer_source)
        regions.validate_inputs(proposal)  # reassociation can deepen a balanced product
        if sum(isinstance(x, term.Param) for x in nodes) <= 1:
            require(proposal in sources, t, "the same computation with a recorded canonical source")
            sources[proposal] = t
            t = proposal
        else:
            sources.clear()
    tables = _tables(t)

    cuts, boundaries = regions.cuts(t)
    # A join has graph operands, not a single scalar law. Keep arithmetic and registered leaves
    # acting on such a frontier as graph instructions, not charts on an assumed dense input.
    joins = {x for x, base in cuts.items() if isinstance(x, term.Co) and x is base and x not in boundaries}
    # Port isometries of a registered chain keep the base multiplier contract.
    signed_ports = {a for b in boundaries for a in b.args if sources.get(a, a) in ports}

    chart = summary(regions.transfer, 1)
    # A local rule must reproduce its complete declared program (including table contracts).
    use_chart = not local or (declared is not None
                              and declared is declare(declared.name, chart, declared.forward_homogeneity)[0])

    def region(node):
        original = sources.get(node, node)
        if original in ratios:
            return moment.reading(node, original, visit(ratios[original]))
        base = cuts.get(node)
        # The same joint-support obligation applies at any frontier with multiple graph operands.
        from .. import core
        joined = (not local and core.available() and base is not None and base is not node
                  and len(visit(base).operands) > 1)
        on_join = not local and (joined or any(a in joins for a in node.args))
        if not local and (base in joins or joined) and node.fn in ("add", "sub", "mul", "sq"):
            return None     # graph arithmetic on graph operands; a square is the product of its operand with itself
        registered = on_join and structure.activation(replace(node, args=tuple(
            term.Input(a.labels, i) for i, a in enumerate(node.args))))
        if base in boundaries and not local and not registered:
            from .. import core
            missing = "a support and cotangent transfer across a registry boundary"
            if not core.available():
                missing += "\n" + core.UNAVAILABLE.name + ": cannot certify a scalar region"
            require(node in boundaries and original in paths, original, missing)
        if (registered or structure.activation(original) or node in boundaries) and (not local or not use_chart):
            # Registry boundaries retain their own domain, alignment and no-core contracts.
            from ..primitives.act import executed
            return Reading(node, tuple(map(visit, node.args)), program.activation(original.fn), activation(),
                           domain=lambda op: executed(op) == original.fn)
        if not use_chart or node in signed_ports or base is None or base is node or node.labels != base.labels:
            return None
        operand = visit(base)
        return Reading(node, (operand,), regions.builder(original, operand.source), chart)

    def widen(node):
        """The broadcast form of graph arithmetic: of the source instruction, by reading again."""
        original = sources.get(node, node)
        if original not in instructions:    # an intermediate of the proposal's reassociation has no source
            return _broadcast(node.fn, *node.args, node.labels, {}) or node
        if (isinstance(original, term.Co) and original.attr is None and original.fn in ("add", "sub", "mul", "div")
                and not any(a in tables for a in original.args)
                and _broadcast(original.fn, *original.args, original.labels, {}) is not None):
            raise _Widen(original)
        return node

    def visit(node):
        if local and node in known and isinstance(node, term.Co) and node not in tables:
            require(False, node, "a separate graph instruction for a shared expression")
        if node not in known:
            cell = (Reading(node, transfer=_constant(ONE_), table=True) if node in tables else
                    _instruction(node, lambda x: visit(_peer_source(x)), local, region, widen))
            if cell.materialize:
                carriers.add(cell.resource)
            if isinstance(node, term.Co) and node.fn in ("mul", "div") and any(x in tables for x in node.args):
                bounded.add(node)
            original = sources.get(node, node)
            if node in signed_ports and isinstance(node, term.Co) and cell.build is not None:
                build = cell.build

                def reflect(g, name, factor, x):
                    from ..primitives.base import entry_ceiling, entry_floor
                    require(entry_floor(x) is None and entry_ceiling(x) is None, original,
                            "support under sign reflection at a registry boundary")
                    return build(g, name, factor, x)
                cell = replace(cell, build=reflect)
            known[node] = cell if cell.node is original else replace(cell, original=original)
        return known[node]
    try:
        result = visit(t)
    except DerivationError:
        # Keep every existing graph expansion and its premises. A kink inside
        # an otherwise refused region may disappear from the whole derivative.
        original = sources.get(t, t)
        port = regions.chart_port(original) if boundaries and use_chart else None
        if port is None:
            raise
        operand = Reading(port, transfer=_port(port.index))
        return Reading(t, (operand,), regions.builder(original, port), chart, original=original)
    if local and bounded:
        require(result.transfer is not None and result.transfer.stated is _fixed_stated, t,
                "a multiplier contract for the whole fixed expression")
        result = replace(result, table=True)
    if local:
        require(all(cell.transfer is None or cell.transfer.joint is not JointCapture.DIFFUSE_PRODUCT
                    for node, cell in known.items() if node is not t), t,
                "a separate graph instruction for each product with its own ports")
    if not local and any(isinstance(v, term.Param) for v in nodes):
        # Only ports visited by the arithmetic reader are free to allocate; opaque cuts own their internals.
        carriers.update(program.scaled_shifts(term.walk(t)).intersection(known))
    if carriers or premises:
        result = replace(result, carriers=frozenset(carriers), premises=premises)
    if local and result.build is None:
        ports = {x.index: cell for x, cell in known.items() if isinstance(x, term.Input)}
        result = replace(result, operands=tuple(ports[i] for i in sorted(ports)))
    return result


def edge(fn, leaf):
    """The graph's ports after lowering: a negative edge is a scale, a scalar multiplier lives in Fac."""
    if isinstance(leaf, term.Param):
        other = _weight(leaf.start)
    elif isinstance(leaf, (term.Fac, term.Const, term.Buf)):
        other = _constant(r.K if fn == "mul" else ONE_)
    else:
        other = _port(1)
    return _binary(fn, _port(0), other)


def arithmetic(name, expression, *leaves):
    """Export the same term the kernel declares, with abstract ports and storage."""
    return declare(name, read(expression(*leaves), local=True).transfer)


def declare(name, result, forward_homogeneity=None):
    return _export(name, result, forward_homogeneity)


@cache
def _export(name, result, forward_homogeneity):
    from ..primitives.base import Primitive
    rules = result.rule_set(name, forward_homogeneity, source=result.pull.__module__)
    return rules, result.assumes, result.stated or Primitive.own_stated


def _replay_program(rules):
    """Typed register program, one entry per distinct instruction, independent of object sharing; headed by the
    program's class."""
    registers, names = {}, {}

    def intern(node):
        if id(node) not in names:
            record = type(node), tuple(operand(v) for v in vars(node).values())
            names[id(node)] = registers.setdefault(record, len(registers))
        return names[id(node)]

    def operand(value):
        if isinstance(value, (r.Expr, r.Cond, r.Str)):
            return type(value), intern(value)
        if isinstance(value, tuple):
            return tuple(map(operand, value))
        return value

    header = tuple(operand(v) for v in vars(rules).values())
    return type(rules), header, tuple(registers)


def _moment_read(value, premise: str, joint):
    """``value`` where the core shows ``premise`` at the op or the call evaluates no graph (`vocabulary._moment`), else
    ``joint``, which needs no moment law."""
    from ..rulelang.vocabulary import UNREAD
    return r.If(r.StrIn(r.Str("moment"), (premise, UNREAD)), value, joint)


class _Joint(r.RuleSet):
    """Two forward readings of the same ports: the declared law (``premise``) where the core shows it, and the joint
    one elsewhere (`_moment_read`)."""
    premise: str | None = None          # the declared law's premise name (a class attribute, not a field)
    joint: r.Under | None = None        # the joint reading's own premises (beside its claims' rests), as its node
    joint_claims: tuple[str, ...] = ()  # the claims the joint reading reads (`claims.rests.alternatives`)


class ProductRules(_Joint):
    """The independence law, or the monomial law (claims.MONOMIAL_EXPONENT) of factors sharing a source."""
    premise = INDEPENDENT_FACTORS.name
    joint_claims = ("MONOMIAL_EXPONENT",)

    @classmethod
    def reading(cls, value):
        left, right = (v for _, v in value.args)
        name, = cls.joint_claims
        return _moment_read(value, cls.premise, claim(name, partial=left, factor=right))


class SignedPaths(r.RuleSet):
    """Triangle bounds on composed paths. No lower bound survives a possible cancellation."""


class SumRules(_Joint):
    """Two signed inputs: ADD_BOUND and NONCANCEL_CORRELATED give max under uniform separation."""
    premise = ORTHOGONAL_ADDENDS.name
    joint = r.Under((INIT_SUM_SEPARATION,), ONE_)
    joint_claims = ("ADD_BOUND", "NONCANCEL_CORRELATED")  # their upper and lower bounds: Theta, not the identity

    @classmethod
    def reading(cls, value):
        values = tuple(v for _, v in value.args)
        if len(values) != 2:    # pairwise separation does not keep three or more addends apart
            raise DerivationError(f"init sum separation reads exactly two addends, not {len(values)}")
        return _moment_read(value, cls.premise, replace(cls.joint, e=Cat(*values)))


def instantiate(op, out, declared, *, requested=None):
    """Select the local theorem on the actual node. A lowering must supply the same theorem."""
    from ..primitives import of
    actual = memo.term_for(of(op), op).out if declared.source is not None else None
    if out is None:
        out = actual
    if declared.source is None:
        if requested is not None and requested.transfer is not None:
            proposed = requested.transfer.rule_set(declared.name, declared.forward_homogeneity)
            require(declared is of(op).rule_set and requested.transfer is read(out, local=True).transfer
                    and _replay_program(declared) == _replay_program(proposed),
                    out, "the same claim program as the declared hand rule")
        return declared
    from . import pointwise
    from .correspondence import labelled
    nodes = term.walk(out)
    require(all(map(labelled, nodes)), out, "a claim for these labelled axes")
    if any(isinstance(t, term.Move) and isinstance(t.ix, term.Bc) for t in nodes):
        for axes in pointwise.broadcasts(term.Defn(out)).values():
            require(pointwise.copies(op, axes) is not None, out,
                    "a bound extent for the peer broadcast")
    cell = read(out, local=True, declared=declared)
    if cell.build is None and actual is not out:
        def bindings(terms):
            return ({(v.index, v.labels, v.one_hot) for v in terms if isinstance(v, term.Input)},
                    {v.labels for v in terms if isinstance(v, term.Param)})
        executed = term.walk(actual)
        require(out.labels == actual.labels and bindings(nodes) == bindings(executed)
                and pointwise.broadcasts(term.Defn(out)) == pointwise.broadcasts(term.Defn(actual)),
                out, "the executed port and storage axes")
        # Bias execution checks the rounded length with crop_bounds. Require those same endpoints.
        def intervals(terms):
            return [(v.ix.axis, v.ix.window, parameter_interval(v.ix, v.ix.axis, v.ix.window))
                    for v in terms if isinstance(v, term.Move) and isinstance(v.ix, term.Aff)]
        require(intervals(nodes) == intervals(executed), out, "the executed crop interval and extent")
        require(not cell.table and not _tables(actual), out, "the executed multiplier including its table and inverse")
        def fixed(terms):
            return [number(v) if number(v) is not None else v for v in terms
                    if isinstance(v, (term.Const, term.Buf))]
        require(fixed(nodes) == fixed(executed), out, "the executed fixed operands")
        stored = [v for v in executed if isinstance(v, term.Param)]
        requested_storage = [v for v in nodes if isinstance(v, term.Param)]
        require(len(stored) == len(requested_storage) and all(
            (not w.slots or w.slots == v.slots) and w.differential is v.differential
            for w, v in zip(requested_storage, stored)), out, "the executed storage slots and differential")
    if cell.table:
        require(out is actual, out, "the executed multiplier including its table and inverse")
        if any(isinstance(v, term.Co) and v.fn == "div" for v in nodes):
            require(bounds.known_scale(op, actual), out, "a certified nonzero denominator for the executed table")
    require(cell.transfer is not None and len(cell.operands) == len(op.inputs)
            and all(isinstance(a.node, term.Input) and a.node.index == i for i, a in enumerate(cell.operands)),
            out, "one local instruction with the op's actual input ports")
    if requested is not None:
        require(requested.transfer is cell.transfer, out, "the transfer of this exact instruction")
    result, _, _ = declare(declared.name, cell.transfer, declared.forward_homogeneity)
    require(result is declared, out, "the registered instruction's claim and premises")
    require((not isinstance(out, term.Fold) or out.count == op.attrs["depth"])
            and (cell.domain is None or cell.domain(op)), out, "the theorem's actual labelled arguments")
    return declared
