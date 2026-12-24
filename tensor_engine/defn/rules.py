"""Compile a term to a DAG of four-channel rule applications, before any exponents are known.

A Transfer reads the ports of one node. Reading holds those ports' producers, so an effect (Emit, Acting,
Require, Regime) stays in its own scope. Only a single node can be exported as a single RuleSet.

The registry declares the program for Lean replay. Instantiation must recover that program before
selecting any alternative moment law. Compound programs are checked one wire at a time.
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
from ..assumptions import DRAW_ACTION, STEP_ATTAINMENT, Stated, MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS, UNCORRELATED_COPY_GRADIENTS
from ..rulelang import G, ONE_, SIGMA, Acting, Cat, MaxOf, Var, claim, present
from . import bounds, contractions, ein, memo, program, structure, term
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
    sum_ports: bool = False
    signed_paths: bool = False
    onset: Callable | None = None  # check support and propagate uncertainty at each onset sweep
    dilation_law: str | None = None  # needed if a reader ignores scale and no exact degree was proved

    def rule_set(self, name, forward_homogeneity=None):
        """One export path, including the obligations and local replay requirement."""
        return declare(name, self, forward_homogeneity)[0]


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
    fn = op.attrs["fn"]
    regime = lipschitz_claim(fn).regime
    own = self._standard_stated(op, assumptions) + (() if regime is None else (regime,))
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
    return Transfer(r.X, r.NOTHING, lambda g: ())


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


POSITIVE_MASS = Stated(
    "positive mass in floating-point exponential rows",
    "Every intermediate offset is finite in execution and source and emitted rows retain finite positive total "
    "mass. Rounding (including underflow of individual "
    "entries) preserves the predicted scales of weights and gradients.")


PAIR_DOMAIN = Stated(
    "uniform visible pair counts",
    "The declared pair counts describe every contributing row block and each selection population, "
    "including detached selectors, not just the largest source. Pair operands execute in their recorded "
    "batch, position and trailing feature layouts. Every declared pair source covers its full domain. "
    "Each intervening operation preserves these physical axes on every input without broadcasting, except "
    "that a key concatenation appends the declared domains. Finite key counts match execution; an unspecified "
    "count denotes the sequence length.")


SELECTION_LAYOUT = Stated(
    "common runtime position extents",
    "The supplied score and value tensors have identical runtime leading shapes before the member axis. "
    "All members, including those outside selection, are finite. Any selected normalization retains a positive "
    "denominator in execution. The gather and its adjoint do not broadcast. "
    "Contracting the indicator-restricted scores gives the same values and, with indices held, the same adjoints "
    "as gathering those members and summing their weighted values, including any selected-mass normalization.")


SELECTION_ORDER = Stated(
    "floating-point ranking correspondence",
    "Rounding preserves the selected indices, including at cutoff ties, and the scales of scores, "
    "weighted values, and score and value gradients through all intermediate operations.")


SMOOTH_ROWS = Stated(
    "smooth live exponential rows",
    "Live operations in the translation are differentiable, including a unique winner at every live maximum. "
    "Detached row offsets are held fixed in the pullback.")


class _Ratio(Reading):
    """Justify recentering on the original wire, then bind the stable representative as usual."""

    def representative(self):
        from .bounds import ratio
        row = ratio(self.source)
        require(row and row.sink is self.resource and len(row.axes) == 1, self.source,
                "a certified translation of the actual logits")
        logits, (axis,) = row.logits, row.axes
        operand, = self.operands
        if operand.source is not logits:
            operand = replace(operand, original=logits)
        stable = term.softmax(logits, axis, sink=row.sink)
        return Reading(stable, (operand,), self.build, resource=row.sink, positioned=self.positioned)


def _contraction(t, product, visit):
    from . import matrix
    # With no exclusive labels neither operand is a coefficient. Factor the
    # bilinear map into the same local product and reduction used by Red(mul).
    a, b = product.args
    if a.labels == b.labels and not any(isinstance(x, term.Param) for x in product.args):
        over = contractions.summed(product)
        proposal = term.co("mul", a, b)
        if over:
            from .. import core
            require(core.available(), t, "verified contraction correspondence")
            proposal = term.red("sum", over, proposal)
        require(t is product and proposal.labels == product.labels, t, "a product permutation law")
        return visit(proposal)
    ports = contractions.resolve_roles(product)
    if isinstance(ports, contractions.MissingLaw):
        require(False, t, ports.description)
    a, b = ports.left, ports.right
    scaled = product is not t
    if isinstance(b, term.Param):
        # A fresh declaration has no storage slots yet. Allocate the builder's output side first.
        weight = b
        if not b.slots:
            read = ports.over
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
    require(ports.over, t, "a broadcast product and its adjoint sums")
    return Reading(t, (visit(a), visit(b)), program.contraction(product, ports, scaled), ein.transfer(ports),
                   positioned=True)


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


def _coordinate(t, visit, local, region):
    from . import normalise
    if parts := normalise.parts(t):
        x, _, _, gain, *_ = parts
        return Reading(t, (visit(x),), program.projection(t, parts), summary(normalise.normalise, 1), gain,
                       domain=lambda op: normalise.applies(op, parts))
    from .bounds import ratio
    if row := ratio(t):
        x, axes = row.logits, row.axes
        require(len(axes) == 1, t, "a joint normalization law over these axes")
        axis, = axes

        if row.sink is not None:
            require(row.sink.start is term.Start.DRAW, t, "a supported extra logit start")
            # Moving query and key last leaves precisely the axes reshaped from the parameter.
            require(tuple(l.sort for l in x.labels[:3]) == (term.BATCH, term.POSITION, term.KEY)
                    and x.labels[2] == axis and x.labels[3:] == row.sink.labels
                    and all(l.sort == term.FEATURE for l in row.sink.labels), t,
                    "an extra logit layout with one parameter per trailing feature coordinate")

        def build(g, name, factor, a, *, extent_of=None):
            if axis.sort == term.KEY:
                keys, queries, count = program.key_counts(t, x, axis, a, extent_of)
                counts = dict(mask="none", keys=keys, queries=queries, key_count=count)
                if row.sink is None:
                    return g.softmax(a, name, **counts)
                return g.sink_softmax(a, name, sink=name, **counts)
            require(axis.sort == term.FEATURE and x.labels[-1] == axis, t, "a softmax along a trailing feature")
            return g.feature_softmax(a, axis.dim, name)

        premises = (POSITIVE_MASS, SMOOTH_ROWS) + ((PAIR_DOMAIN,) if axis.sort == term.KEY else ())
        return _Ratio(t, (visit(x),), build, resource=row.sink, premises=premises, positioned=axis.sort == term.KEY)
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


def _instruction(t, visit, local, region):
    from . import selection
    if parts := selection.selected_sum(t):
        s, v, *_ = parts
        return Reading(t, (visit(s), visit(v)), program.selected(t, parts), summary(selection.selected, 2),
                       domain=lambda op: selection.applies(op, parts), premises=(SELECTION_LAYOUT, SELECTION_ORDER))
    match t:
        case term.Input():
            return Reading(t, transfer=_port(t.index))
        case term.Co():
            return _coordinate(t, visit, local, region)
        case term.Rec():
            from .scan import reading
            return reading(t, visit)
        case term.Stop(arg=x):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.stop_gradient(a, n), stopped())
        case term.Const(value=0, like=term.Input() as x):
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
            from .. import core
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


@memo.scope()
def read(t: term.Term, *, local=False, declared=None) -> Reading:
    """A rule circuit. Summary cuts expose operand terms, so producers may themselves be compound."""
    from . import regions
    depth = regions.validate_inputs(t)
    ports, paths = regions.registry_paths(t)
    known, sources = {}, {}
    for node in term.walk(t, auxiliary=True):
        if isinstance(node, term.Ein):
            require(type(node) is term.Ein, node, "a broadcast adjoint law for this contraction constructor")
    carriers = set()
    bounded = set()
    # The correspondence wire can name only one stored weight. Never reorder across allocations.
    nodes = term.walk(t)
    scoped = any(isinstance(x, (term.Fold, term.Rec, term.Sel)) for x in nodes)
    # Keep iterative certificates on their original DAG, not a second deep proposal.
    if not scoped and depth <= regions.MAX_DEPTH:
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
    shifts = regions.additive_paths(term.walk(t), sources=sources) if joins and not local else set()
    # Port isometries of a registered chain keep the base multiplier contract.
    signed_ports = {a for b in boundaries for a in b.args if sources.get(a, a) in ports}

    chart = summary(regions.transfer, 1)
    # A local rule must reproduce its complete declared program (including table contracts).
    use_chart = not local or (declared is not None
                              and declared is declare(declared.name, chart, declared.forward_homogeneity)[0])

    def region(node):
        original = sources.get(node, node)
        base = cuts.get(node)
        on_join = not local and any(a in joins for a in node.args)
        if not local and base in joins and node not in shifts and node.fn in ("add", "sub", "mul", "sq"):
            return None     # graph arithmetic on graph operands; a square is the product of its operand with itself
        # Scalar charts cannot transport a physical key; keep its local maps.
        paired = any(axis.sort == term.KEY for axis in node.labels)
        registered = (on_join or paired) and structure.activation(replace(node, args=tuple(
            term.Input(a.labels, i) for i, a in enumerate(node.args))))
        if base in boundaries and not local and not registered:
            require(node in boundaries and original in paths, original,
                    "a support and cotangent transfer across a registry boundary")
        if (registered or structure.activation(original) or node in boundaries) and (not local or not use_chart):
            # Registry boundaries retain their own domain, alignment and no-core contracts.
            from ..primitives.act import executed
            return Reading(node, tuple(map(visit, node.args)), program.activation(original.fn), activation(),
                           domain=lambda op: executed(op) == original.fn)
        if paired or not use_chart or node in signed_ports or base is None or base is node or node.labels != base.labels:
            return None
        operand = visit(base)
        return Reading(node, (operand,), regions.builder(original, operand.source), chart)

    def visit(node):
        if local and node in known and isinstance(node, term.Co) and node not in tables:
            require(False, node, "a separate graph instruction for a shared expression")
        if node not in known:
            cell = (Reading(node, transfer=_constant(ONE_), table=True) if node in tables else
                    _instruction(node, lambda x: visit(_peer_source(x)), local, region))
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
    result = visit(t)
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
        result = replace(result, carriers=frozenset(carriers),
                         arithmetic_ports=frozenset(a for a in known if isinstance(a, term.Param)))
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
    return _export(name, result, forward_homogeneity), result.assumes


@cache
def _export(name, result, forward_homogeneity):
    program_type = SignedPaths if result.signed_paths else SumRules if result.sum_ports else InstructionRules
    if result.joint is JointCapture.DIFFUSE_PRODUCT:
        program_type = ProductRules
    return program_type(name, result.value, result.change, _backward(result.pull(G)), result.parameter,
                        forward_homogeneity=forward_homogeneity, reads_logits=result.reads_logits,
                        ranks=result.ranks, source=result, state_direction=result.state_direction)


def _bind_hand(op, out, declared, transfer):
    from ..primitives import of
    pattern = transfer.rule_set(declared.name, declared.forward_homogeneity)
    # The export adds only its transfer to the plain program; a program subtype evaluates differently.
    bindings = ein.unify(declared, pattern) if type(pattern) in (type(declared), InstructionRules) else None
    require(bindings is not None, out, "the same claim program as the declared hand rule")
    from ..primitives.base import Primitive, _transfer
    primitive = of(op)
    reader = getattr(primitive.own_stated, "__func__", None)
    symbol = ein.symbols()
    # The base reader states this transfer's premises only when it resolves to this same transfer.
    states = (transfer.stated is None or symbol(reader) == symbol(transfer.stated)
              or reader is Primitive.own_stated and _transfer(primitive, op) is transfer)
    require(states and set(map(symbol, transfer.assumes)) <= set(map(symbol, primitive.own_stated(op))),
            out, "the premises of the declared law")
    if not bindings:
        return
    product = contractions.binary_product(out)
    require(product is not None, out, "a unique binary contraction with at most one multiplier")
    ports = contractions.roles(product)
    require(ports, out, "the same reduction axes in the emitted kernel")
    inputs = {x.index: x for x in product.args}
    for expr, block in bindings:
        if isinstance(block, ein.FixedAxis):
            require(block.matches(op, expr, inputs), out, "the reduced occurrence for the fixed-sum guard")
        else:
            require(contractions.count_matches(op, expr, block.labels(inputs), ports), out,
                    "the product of the counts of the reduced labels")


def _replay_program(rules):
    """Typed register program, one entry per distinct instruction, independent of object sharing."""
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

    # Compare the claim program, not the generating transfer (absent on hand programs).
    header = tuple(operand(v) for k, v in vars(rules).items() if k != "source")
    return header, tuple(registers)


class InstructionRules(r.RuleSet):
    """Exported programs must retain their replay and obligation contract even when copied."""

    def __post_init__(self):
        super().__post_init__()
        if self.source is None:
            raise ValueError("an instruction program requires its originating transfer")


class ProductRules(InstructionRules):
    """Two forward readings of the same ports. Static replay only knows the independence law."""

    @property
    def joint_value(self):
        left, right = (value for _, value in self.forward.args)
        return claim("MONOMIAL_EXPONENT", partial=left, factor=right)

    def claims(self, direction=None, lean=False):
        names = super().claims(direction, lean)
        return names + (self.joint_value.name,) if not lean and direction in (None, "forward") else names


class SignedPaths(InstructionRules):
    """Triangle bounds on composed paths. No lower bound survives a possible cancellation."""


class SumRules(InstructionRules):
    """Two signed inputs: ADD_BOUND and NONCANCEL_CORRELATED give max under uniform separation."""

    @property
    def joint_value(self):
        from ..assumptions import INIT_SUM_SEPARATION
        return r.Under((INIT_SUM_SEPARATION,), Cat(*(value for _, value in self.forward.args)))


@memo.dependent
def _moment_reading(declared, op):
    """Read the same constructor on hand-declared ports until all kernels export their term."""
    from ..assumptions import INDEPENDENT_FACTORS, ORTHOGONAL_ADDENDS
    from ..primitives import of
    if declared.source is None:
        definition = memo.term_for(of(op), op)
        if (definition is None or not isinstance(definition.out, term.Co)
                or not all(isinstance(_peer_source(a), term.Input) for a in definition.out.args)):
            return None
        cell = read(definition.out, local=True)
        if cell.transfer is None or not (cell.transfer.sum_ports or cell.transfer.joint is JointCapture.DIFFUSE_PRODUCT):
            return None
        instantiate(op, definition.out, declared, requested=cell)
        declared = cell.transfer.rule_set(declared.name)
    if isinstance(declared, ProductRules):
        return INDEPENDENT_FACTORS.name, replace(declared, forward=declared.joint_value)
    if isinstance(declared, SumRules):
        return ORTHOGONAL_ADDENDS.name, replace(declared, forward=declared.joint_value)


def forward(declared, op, xs, p, ctx):
    """Select the conditional rule-language reading on the graph being evaluated, outside op memoisation."""
    from .. import core, measurable, provenance
    from ..rulelang import semantics
    if declared.forward_homogeneity is None and len(xs) > 1 and p is None and hasattr(ctx, "graph"):
        choice = _moment_reading(declared, op)
        if choice:
            premise_name, alternative = choice
            bound = (op.output.producer is op and ctx.graph.tensors.get(op.output.name) is op.output
                     and all(ctx.graph.tensors.get(x.name) is x for x in op.inputs))
            facts = {}
            if bound and core.available():
                facts = provenance.once_in_scope("arithmetic moments", id(ctx.graph), ctx.graph,
                                                 lambda: measurable.analyse(ctx.graph)).moments
            if facts.get(op.output.name) != premise_name:
                declared = alternative
    return semantics.forward(declared, op, xs, p, ctx)


def instantiate(op, out, declared, *, requested=None):
    """Select the local theorem on the actual node. A lowering must supply the same theorem."""
    from ..primitives import of
    actual = memo.term_for(of(op), op).out if declared.source is not None else None
    if out is None:
        out = actual
    if declared.source is None:
        if requested is not None and requested.transfer is not None:
            if contractions.binary_product(out) is not None:
                _bind_hand(op, out, declared, requested.transfer)
                return declared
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
    inputs = cell.local_inputs()
    require(cell.transfer is not None and len(inputs) == len(op.inputs)
            and all(isinstance(a.node, term.Input) and a.node.index == i for i, a in enumerate(inputs)),
            out, "one local instruction with the op's actual input ports")
    if requested is not None:
        require(requested.transfer is cell.transfer, out, "the transfer of this exact instruction")
    result, _ = declare(declared.name, cell.transfer, declared.forward_homogeneity)
    require(result is declared, out, "the registered instruction's claim and premises")
    require((not isinstance(out, term.Fold) or out.count == op.attrs["depth"])
            and (cell.domain is None or cell.domain(op)), out, "the theorem's actual labelled arguments")
    return declared
