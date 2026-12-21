"""Compile a term to a DAG of four-channel rule applications, before any exponents are known.

A Transfer reads the ports of one node. Reading holds those ports' producers, so an effect (Emit, Acting,
Require, Regime) stays in its own scope. Only a single node can be exported as a single RuleSet.

The registry declares a static claim program for Lean. Instantiation reads the actual term and must return
that very program. Compound programs are checked one wire at a time; no rule is selected by a kind name.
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
from . import contractions, memo, program, structure, term
from .canonical import canonical
from .mask import Inverted
from .program import Reading, dims, require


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
    joint = JointCapture.DIFFUSE_PRODUCT if fn == "mul" else None
    return Transfer(value, change, pull, tuple(dict.fromkeys(assumes)), joint=joint)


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


def fixed(a):
    return Transfer(claim("GAIN_FORWARD", sigma=r.K, x=a.value),
                   present("GAIN_FORWARD", sigma=r.K, x=a.change),
                   lambda g: a.pull(claim("GAIN_BACKWARD", g=g, sigma=r.K)), stated=_fixed_stated,
                   decided=_fixed_decided)


@cache
def _port(i):
    """Operands are local ports, not expressions in the parent op's environment."""
    return Transfer(r.Input(i), r.Change(i), lambda g: ((i, g),))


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
def binary(fn):
    return _binary(fn, _port(0), _port(1))


@cache
def shift():
    scale = r.Else(Var("sigma"), r.Need(Var("grown"), "grown"))
    added = _binary("add", _port(0), Transfer(scale, r.UPDATE, lambda g: ()))
    return replace(added, parameter=broadcast())


@cache
def offset():
    return _binary("add", _port(0), Transfer(ONE_, r.NOTHING, lambda g: ()))


@cache
def stopped():
    return replace(_port(0), pull=lambda g: ())


@cache
def zero():
    return Transfer(r.X, r.NOTHING, lambda g: ())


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
        return Reading(stable, (operand,), self.build, resource=row.sink)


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


def _coordinate(t, visit):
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

        def build(g, name, factor, a):
            if axis.sort == term.KEY:
                count = program.pair_count(t, a)
                if row.sink is None:
                    return g.softmax(a, name, mask="none", key_count=count)
                return g.sink_softmax(a, name, sink=name, mask="none", key_count=count)
            require(axis.sort == term.FEATURE and x.labels[-1] == axis, t, "a softmax along a trailing feature")
            return g.feature_softmax(a, axis.dim, name)

        premises = (POSITIVE_MASS, SMOOTH_ROWS) + ((PAIR_DOMAIN,) if axis.sort == term.KEY else ())
        return _Ratio(t, (visit(x),), build, resource=row.sink, premises=premises)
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
        # A table divisor is not a scalar literal; the fixed-table kernel still divides.
        case "mul", (term.Co(fn="mul" | "div" as op, args=(x, c)), term.Fac()) if (
                all(isinstance(a, (term.Const, term.Buf, term.Co)) for a in term.walk(c))):
            return Reading(t, (visit(x),), program.constant(t, c, op, scaled=True), summary(fixed, 1))
        case "mul", (x, term.Fac()):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.scale(a, k, n), summary(fixed, 1))
        case "add", (a, term.Co(fn="mul", args=(term.Co(fn="sub", args=(b, start)), term.Param() as w))) if (
                start is a and a.labels == b.labels and set(w.labels) <= set(a.labels)):
            return Reading(t, (visit(a), visit(b)), lambda g, n, k, x, y: g.lerp(x, y, n, n, dims(w)),
                           summary(interpolate, 2), w)
        case "mul", (x, term.Param() as w) if set(w.labels) <= set(x.labels):
            return Reading(t, (visit(x),), lambda g, n, k, a: g.gain(a, n, dims(w)), summary(diagonal, 1), w)
        case "add", (x, w) if set(w.labels) <= set(x.labels) and broadcast_parameter(w):
            return Reading(t, (visit(x),), program.shift(t, w), shift(), w)
        case "add", (x, (term.Const() | term.Buf()) as c):
            return Reading(t, (visit(x),), program.constant(t, c, t.fn), offset())
        case "mul", (x, (term.Const() | term.Buf()) as c):
            return Reading(t, (visit(x),), program.constant(t, c, t.fn), summary(fixed, 1))
        case "add" | "mul" as fn, (a, b) if a.labels == b.labels:
            build = (lambda g, n, k, x, y: g.add(x, y, n)) if fn == "add" else program.product(t)
            return Reading(t, (visit(a), visit(b)), build, binary(fn))
    require(False, t, "a coordinatewise value, finite-change and adjoint claim on this range")


def _instruction(t, visit):
    from . import selection
    if parts := selection.selected_sum(t):
        s, v, *_ = parts
        return Reading(t, (visit(s), visit(v)), program.selected(t, parts), summary(selection.selected, 2),
                       domain=lambda op: selection.applies(op, parts), premises=(SELECTION_LAYOUT, SELECTION_ORDER))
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


@memo.scope()
def read(t: term.Term) -> Reading:
    """A rule circuit. Summary cuts expose operand terms, so producers may themselves be compound."""
    known, sources = {}, {}
    for node in term.walk(t, auxiliary=True):
        if isinstance(node, term.Ein):
            require(type(node) is term.Ein, node, "a broadcast adjoint law for this contraction")
    # The run interpreter binds recurrent slots by identity in the shared body.
    if not any(isinstance(x, (term.Fold, term.Rec)) for x in term.walk(t)):
        proposal = canonical(t, sources=sources, port=_peer_source)
        sources[proposal] = t
        t = proposal

    def visit(node):
        if node not in known:
            cell = _instruction(node, lambda x: visit(_peer_source(x)))
            original = sources.get(node, node)
            known[node] = cell if cell.node is original else replace(cell, original=original)
        return known[node]
    return visit(t)


def declare(name: str, result: Transfer, forward_homogeneity=None):
    return _export(name, result, forward_homogeneity)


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
    cell = read(out)
    require(cell.transfer is not None and len(cell.operands) == len(op.inputs)
            and all(isinstance(a.node, term.Input) and a.node.index == i for i, a in enumerate(cell.operands)),
            out, "one local instruction with the op's actual input ports")
    if requested is not None:
        require(requested.transfer is cell.transfer, out, "the transfer of this exact instruction")
    result, _, _ = declare(declared.name, cell.transfer, declared.forward_homogeneity)
    require(result is declared, out, "the registered instruction's claim and premises")
    require((not isinstance(out, term.Fold) or out.count == op.attrs["depth"])
            and (cell.domain is None or cell.domain(op)), out, "the theorem's actual labelled arguments")
    return result
