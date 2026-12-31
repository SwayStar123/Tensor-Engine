"""Primitive exponent rules shared by the Python evaluator and generated Lean model; absent quantities are empty term
lists."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar

from ..assumptions import ACTIVATION_ALIGNMENT, TRAINED_GAIN_READING, UNCORRELATED_COPY_GRADIENTS, Stated

class Expr:
    """A rule expression; its value is a list of exponent terms."""


class Cond:
    """A condition of an `If`."""


# ----- expressions -------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Input(Expr):
    index: int                  # the scale of input `index`


@dataclass(frozen=True, eq=False)
class Change(Expr):
    index: int                  # the change of input `index` in this channel (absent: none)


@dataclass(frozen=True, eq=False)
class Var(Expr):
    name: str                   # a quantity of the op, its parameter, context or assumptions (`VARS`)


@dataclass(frozen=True, eq=False)
class Item(Expr):
    what: str                   # a read of an input: its scale, change, size, feature size or broadcast copies (`ITEMS`)
    slot: str | None = None     # the input the op names so (`attrs["slots"]`; absent if it has none); None: the one an
                                # `Each` is at


@dataclass(frozen=True, eq=False)
class Attr(Expr):
    name: str                   # a monomial attribute of the op (`ATTRS`; absent if not set)


@dataclass(frozen=True, eq=False)
class Unit(Expr):
    """The exponent 0 (scale 1)."""


@dataclass(frozen=True, eq=False)
class Sum(Expr):
    parts: tuple[Expr, ...]     # every combination of one term per part, added left to right (first part outermost)

    def __init__(self, *parts: Expr):
        object.__setattr__(self, "parts", parts)


@dataclass(frozen=True, eq=False)
class Sub(Expr):
    a: Expr
    b: Expr                     # one term: negation does not commute with a max


@dataclass(frozen=True, eq=False)
class Scale(Expr):
    claim: str                  # e's terms times a claim's named constant (`Claim.value`), or, if ``term`` is set, the
    name: str                   # coefficient of the input ``name`` in that term (`Claim.coef`)
    e: Expr                     # one term when the factor is negative
    term: int | None = None


@dataclass(frozen=True, eq=False)
class Times(Expr):
    e: Expr
    by: Any                     # a `Str` naming a positive rational (`STRS`): e's terms times it


@dataclass(frozen=True, eq=False)
class Cat(Expr):
    parts: tuple[Expr, ...]     # the terms of every part, in order (a max of maxes)

    def __init__(self, *parts: Expr):
        object.__setattr__(self, "parts", parts)


@dataclass(frozen=True, eq=False)
class Each(Expr):
    """``body`` at every input from ``first`` on (a variable-arity op's), their terms concatenated in input order;
    ``Item`` reads the input it is at. As a rule set's ``backward``: the gradient of every input is ``body`` at it
    (the max of its terms)."""
    body: Expr
    first: int = 0


@dataclass(frozen=True, eq=False)
class MaxOf(Expr):
    e: Expr                     # the componentwise max of the terms, one term (none if there are none)


@dataclass(frozen=True, eq=False)
class Prune(Expr):
    e: Expr                     # e's terms without those another term dominates (`rules._prune`)


@dataclass(frozen=True, eq=False)
class EffectiveCount(Expr):
    size: Expr                  # one term: the number of terms of a sum, whose effective independent count it is
    how: Any                    # a `Str` or a literal coherence (`rules._effective_count`)


@dataclass(frozen=True, eq=False)
class Saturate(Expr):
    a: Expr
    b: Expr                     # one term each; Python: ctx.saturate (piecewise minimum), Lean: ordered choice


@dataclass(frozen=True, eq=False)
class Else(Expr):
    a: Expr
    b: Expr                     # a's terms, or b's if a has none (a default)


@dataclass(frozen=True, eq=False)
class Claim(Expr):
    """A claim's exponent reading: for every combination of its arguments' terms (first argument outermost), its terms.
    ``present``: arguments without terms are left out, with the claim's terms that read them (`rules._present`);
    otherwise a term reading one fails."""
    name: str
    args: tuple[tuple[str, Expr], ...]
    present: bool = False


def claim(name: str, **args: Expr) -> Claim:
    return Claim(name, tuple(args.items()))


def present(name: str, **args: Expr) -> Claim:
    return Claim(name, tuple(args.items()), present=True)


@dataclass(frozen=True, eq=False)
class Term(Expr):
    e: Expr
    index: int
    count: int | None = None    # the number of terms e must have (None: at least index + 1)


@dataclass(frozen=True, eq=False)
class If(Expr):
    cond: Cond
    then: Expr
    orelse: Expr


@dataclass(frozen=True, eq=False)
class Case(Expr):
    s: Any                      # a `Str`
    cases: tuple[tuple[tuple[str, ...], Expr], ...]   # the first case listing the string's value (none: fail)

    def arms(self) -> list[str]:
        return ["|".join(values) for values, _ in self.cases]


@dataclass(frozen=True, eq=False)
class Need(Expr):
    e: Expr                     # e's terms, which must not be absent
    what: str


@dataclass(frozen=True, eq=False)
class Let(Expr):
    name: str
    value: Expr
    body: Expr


@dataclass(frozen=True, eq=False)
class Ref(Expr):
    name: str


@dataclass(frozen=True, eq=False)
class Fail(Expr):
    """The rule does not apply to this op: it raises ``what``, which may name {kind}, {name}, {inputs[i]} (an input's
    name) and the named expressions ``args`` (one term each) formatted in Python; Lean raises the raw text."""
    what: str
    args: tuple[tuple[str, Expr], ...]
    python_only: ClassVar[tuple[str, ...]] = ("args",)      # fields not generated into Lean (`walk(lean=True)`)

    def __init__(self, what: str, **args: Expr):
        for name, e in args.items():
            effects = {type(n).__name__ for n in walk(e) if isinstance(n, (Acting, Emit, Fail, Regime, Require))}
            if effects:
                raise ValueError(f"Fail argument {name} must be pure, not {sorted(effects)}")
        object.__setattr__(self, "what", what)
        object.__setattr__(self, "args", tuple(args.items()))


@dataclass(frozen=True, eq=False)
class Deviation(Expr):
    """The terms of the context's deviation of input ``input`` from its copies along the axis the op records as the dim in
    its attribute ``axis`` (`Context.deviation`): none for exact copies; ``otherwise`` when the context has no deviation
    (the input is off that copy flow)."""
    input: int
    axis: str
    otherwise: Expr


@dataclass(frozen=True, eq=False)
class Require(Expr):
    """``ctx.require_le(term, bound, why)`` for every term of e (no terms of its own; the bound is read only if e has
    terms); ``why`` may name {kind}, {name}."""
    e: Expr
    why: str
    bound: Expr = Unit()        # one term
    # a premise of the forward value alone, which no change or cotangent rule reads (the forward each consumer reads
    # is checked where it is computed): not re-imposed at a consumer's operands (`solve._EvalContext.domain`)
    value_only: bool = False


BOUNDED_CHANGE = "input change of {kind} {name} must be O(1)"      # a `Require` of an op's input change


@dataclass(frozen=True, eq=False)
class Regime(Expr):
    """Declare an operand read against an O(1) reference and, when saturating, require its scaled value bounded.
    Which reads are declared depends on the op alone (`semantics.regime_reads` raises otherwise)."""
    input_index: int | str | None       # an input, or the one the op names so; None: the parameter
    what: str
    saturates: bool = True
    gain: Expr = Unit()
    divisor: bool = False       # a reciprocal read, even when the rule's change term is inactive (`RegimeRead.divisor`)
    desideratum: bool = False   # not saturating, yet Theta(1) is required (`RegimeRead.desideratum`)


@dataclass(frozen=True, eq=False)
class Emit(Expr):
    channel: str                # every term of e goes to this channel (no terms of its own)
    e: Expr


@dataclass(frozen=True, eq=False)
class Acting(Expr):
    """``e`` (a `Cat`, or a present `Claim`) whose components ``init`` and ``grown`` (part or claim-term indices) are a
    map's init and grown parts acting on an input change, the others its own terms: the two parts are sent to their
    channels (`rules.acting_routes`). The map is a parameter or, if the op has none, an input (an activation, read as a
    fixed matrix: ``decorrelates`` false)."""
    e: Expr
    init: tuple[int, ...]
    grown: tuple[int, ...]
    decorrelates: bool          # the init map is drawn independently per block with mean zero

    def __post_init__(self):
        if isinstance(self.e, Cat):
            count, what = len(self.e.parts), f"a Cat of {len(self.e.parts)}"
        elif isinstance(self.e, Claim) and self.e.present:
            from .. import claims
            read = getattr(claims, self.e.name)
            if read.counts:
                raise ValueError(f"claim {read.name}: an Acting reads each term as a single-term claim, which would "
                                 "drop its crossovers (it declares counts)")
            count = len(read.terms)
            what = f"claim {self.e.name}, which has {count}"
        else:
            raise TypeError(f"Acting over {type(self.e).__name__}: a Cat or a present Claim")
        if set(self.init) & set(self.grown):
            raise ValueError(f"Acting: components {set(self.init) & set(self.grown)} are both init and grown")
        if not all(0 <= i < count for i in self.init + self.grown):
            raise ValueError(f"Acting: init {self.init} and grown {self.grown} must be components of {what}")


@dataclass(frozen=True, eq=False)
class Do(Expr):
    effect: Expr                # evaluated for its effects, then the value of `then`
    then: Expr


@dataclass(frozen=True, eq=False)
class Under(Expr):
    """``e``, resting on ``stated`` (`claims.core.read_under`) about a sum over ``over``; ``init_only``: at init only."""
    stated: tuple
    e: Expr
    over: Expr | None = None
    init_only: bool = False


@dataclass(frozen=True, eq=False)
class OnTestedInput(Expr):
    """The `UpdateGains` ``e`` acting on its tested input: it reads the tested-use conditions of its structure
    (`rules.tested_use_stated`), ``routed`` where its positions are a routed member's M. Given ``fan_in`` (and
    ``positions``, default 1), ``e`` is any reading of the parameter's update or grown part acting coherently on its
    tested input over ``fan_in``, at the parameter's structure. Lean's `eval` reads ``e``; the certificate checker the
    premises (`Rules/Lang.lean`'s `testedUse`)."""
    e: Expr
    routed: Cond | None = None
    fan_in: Expr | None = None
    positions: Expr | None = None

    def __post_init__(self):
        if self.fan_in is None and not isinstance(self.e, UpdateGains):
            raise TypeError(f"OnTestedInput over {type(self.e).__name__}: not an UpdateGains, and no fan_in")


@dataclass(frozen=True, eq=False)
class UpdateGains(Expr):        # rules.update_gains
    fan_in: Expr
    fan_out: Expr
    how: Any                    # a `Str`
    positions: Expr
    rank: Expr                  # absent: no cap
    part: str = "whole"         # or "coherent" / "own" (`rules.update_gains`)


@dataclass(frozen=True, eq=False)
class SumGains(Expr):           # rules.sum_gains
    size: Expr
    how: Any


@dataclass(frozen=True, eq=False)
class PropagationGain(Expr):    # rules.propagation_gain
    fan_in: Expr
    fan_out: Expr
    share: Expr                 # absent: no part built through the transpose
    part: str = "whole"         # or "built" / "clt" (`rules.propagation_gain`)


NOTHING = Cat()
ONE_ = Unit()
X, DX, G, K = Input(0), Change(0), Var("grad"), Var("factor")       # the input, its change, the gradient, the factor
COPIES = Sub(Var("output_size"), Var("param_fan_out"))               # the dims a vector parameter is shared across
SIGMA = Need(Var("sigma"), "sigma")                                  # a parameter random part that must be present


# ----- strings and conditions --------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Str:
    name: str                   # a string quantity (`STRS`)


@dataclass(frozen=True, eq=False)
class Param:
    name: str                   # a shared helper's string argument (`helpers`)


@dataclass(frozen=True, eq=False)
class Absent(Cond):
    e: Expr


@dataclass(frozen=True, eq=False)
class Flag(Cond):
    name: str                   # `FLAGS`


@dataclass(frozen=True, eq=False)
class StrIn(Cond):
    s: Any                      # a `Str` or a literal
    values: tuple[str, ...]


def str_eq(s, value: str) -> StrIn:
    return StrIn(s, (value,))


@dataclass(frozen=True, eq=False)
class DeviatingAlong(Cond):
    """The context's deviation axis (`Context.deviation_axis`) is the axis recorded in attribute ``axis``."""
    axis: str


@dataclass(frozen=True, eq=False)
class OnCopies(Cond):
    """The context has input ``input``'s deviation along the axis recorded in attribute ``axis`` (`Deviation` reads it,
    not its ``otherwise``)."""
    input: int
    axis: str


@dataclass(frozen=True, eq=False)
class FixedSums(Cond):
    """Input ``input``'s producer fixes its sums exactly (`Primitive.fixed_sums`) over the input axis the dim in
    attribute ``axis`` is linked to (`Primitive.axis_links`); false if the op records no such dim."""
    input: int
    axis: str


@dataclass(frozen=True, eq=False)
class Le(Cond):
    a: Expr                     # one term each, compared on every axis (`Mono.le`)
    b: Expr


@dataclass(frozen=True, eq=False)
class Not(Cond):
    c: Cond


@dataclass(frozen=True, eq=False)
class And(Cond):
    a: Cond
    b: Cond


@dataclass(frozen=True, eq=False)
class Or(Cond):
    a: Cond
    b: Cond


TRAINING = str_eq(Str("gradient_scale"), "training")     # the gradients are read at their trained scale
INIT_COHERENT = Flag("init_coherent")           # the op's sum is read coherent at init along some summed dim
COHERENT_SIZE = Var("coherent_size")            # the size of those dims (`Assumptions.init_coherent`)
COHERENT_AVERAGE = Flag("coherent_average")     # the op's average adds aligned at init (`rules.average_coherence`)
INIT_COHERENT = Flag("init_coherent")     # the op's sum is coherent at init (`Assumptions.init_coherent`)


def param_part(name: str) -> Expr:
    """A part of the parameter's scales (sigma, mu, grown), absent without a parameter (a call on the inputs alone)."""
    return If(Flag("has_param"), Var(name), NOTHING)


UPDATE = param_part("mu")      # the parameter's change per step (absent: none)


def present_(e: Expr) -> Cond:
    return Not(Absent(e))


def _independent(e: Expr, stated: tuple[Stated, ...], over: Expr | None) -> Expr:
    """``e``'s independent (CLT) term, read under ``stated`` about its sum over ``over``."""
    return Under(stated, Term(e, 1), over) if stated else Term(e, 1)


def pick(e: Expr, also: Cond | None = None, stated: tuple[Stated, ...] = (), over: Expr | None = None) -> If:
    """Of a sum's coherent and independent (CLT) terms: the coherent one where the sum is coherent at init
    (`INIT_COHERENT`: identical copies, or an upper bound) or the gradient scale is training's (``also``: a further
    condition there); ``stated``: what the independent term's sum over ``over`` rests on."""
    trained = TRAINING if also is None else And(also, TRAINING)
    return If(Or(INIT_COHERENT, trained), Term(e, 0), _independent(e, stated, over))


def init_under(stated: tuple[Stated, ...], e: Expr, over: Expr) -> Under:
    """`Under` at init only: training's aligned reading needs none."""
    return Under(stated, e, over, init_only=True)


def broadcast_pick(e: Expr, stated: tuple[Stated, ...] = (), over: Expr = COPIES) -> If:
    """Of a parameter use's broadcast sum's coherent and independent terms: the independent one when the use's mean
    vanishes (or is not yet built, at init), else the larger of it and the coherent one shifted by that mean
    (`provenance.broadcast_parameter_means`: identical copies, a bound, a training-built or a given mean); ``stated``,
    ``over``: as `pick`'s."""
    mean = Var("broadcast_mean")
    independent = _independent(e, stated, over)
    return If(Absent(mean), independent, MaxOf(Cat(Sum(Term(e, 0), mean), independent)))


def common_part(size: Expr, how) -> Expr:
    """The exponent of the common direction of a sum of ``size`` terms read with coherence ``how``: relative size
    K_eff^-1/2 (the `effective` coefficient of claims.EQUICORRELATED_SUM's first term)."""
    return Scale("EQUICORRELATED_SUM", "effective", EffectiveCount(size, how), 0)


def trained_common(size: Expr, init) -> Expr:
    """`common_part` of a sum training has aligned, else read as ``init`` (aligned in training and independent at init
    is `common_part(size, Str("gradient_coherence"))`)."""
    return If(TRAINING, common_part(size, "aligned"), common_part(size, init))


def aligned_gain(size: Expr, how) -> Expr:
    """The gain of a sum of ``size`` terms read with coherence ``how`` (`rules.aligned_gain`)."""
    return MaxOf(SumGains(size, how))


def activation_gains(size: Expr) -> Expr:
    """The gains of a sum of ``size`` activation changes at `Assumptions.activation_alignment`, resting on
    `ACTIVATION_ALIGNMENT` where ``size`` grows."""
    return Under((ACTIVATION_ALIGNMENT,), SumGains(size, Str("activation_alignment")), over=size)


def activation_gain(size: Expr) -> Expr:
    """The max of `activation_gains`."""
    return MaxOf(activation_gains(size))


def value_change_gains(size: Expr) -> Expr:
    """The gains of an averaged values' change over ``size`` positions (`rules.value_change_gains`): the more coherent
    of the alignment's and the values' own (value_independence)."""
    return Prune(Cat(activation_gains(size), SumGains(size, Str("value_independence"))))


def averaged_product_delta(weight: Expr, dweights: Expr, values: Expr, dvalues: Expr, size: Expr) -> Expr:
    """The change of a normalised average sum_k w_k v_k over ``size`` positions (claims.MUL_DELTA): each weights' change
    (its terms ``dweights``, summing to zero over the positions, so it reads the values' deviation) on the values and on
    their change with the alignment gain, the weights on the values' change with `value_change_gains`."""
    return Let("moved", dweights, Let("gain", activation_gain(size), Cat(
        Sum(present("MUL_DELTA", da=Ref("moved"), b=values), Ref("gain")),
        Sum(present("MUL_DELTA", a=weight, b=values, db=dvalues), value_change_gains(size)),
        Sum(present("MUL_DELTA", da=Ref("moved"), db=dvalues), Ref("gain")))))


SUMMED_COPIES = Item("broadcast_copies")     # the copies of the broadcast axes the input's gradient sums (`ITEMS`)


def _copy_sum(term: int, stated: Stated) -> Under:
    return Under((stated,), Term(claim("BROADCAST_BACKWARD_SUM", copies=SUMMED_COPIES, mean=G, noise=G), term, 2),
                 over=SUMMED_COPIES)


# ----- rule sets ---------------------------------------------------------------------------------------------------

DIRECTIONS = ("forward", "delta", "backward", "param_activation")


@dataclass(frozen=True, eq=False)
class RuleSet:
    """A primitive's four rules. ``backward``: one expression per input, each read as the max of its terms (None if
    it has none), or an `Each` for a variable number of inputs; ``param_activation``: one term (None: the op has no
    parameter)."""
    name: str                   # its Lean name (`Rules/Gen.lean`)
    forward: Expr
    delta: Expr
    backward: tuple[Expr, ...] | Each
    param_activation: Expr | None = None
    forward_homogeneity: str | None = None      # the Lean theorem that its forward is covariant under exponent shifts
    # `ranks`, `reads_logits` and `state_direction` are not generated: Python picks the operands Lean sweeps over
    # (`rules.operands`) and states the premise (`Primitive.state_projection`)
    # an input the op ranks along its last dim (a top-k): its delta also reads, after the inputs, the tensor where that
    # ranking is formed (`rules.operands`); such an op declares ``attrs["selects_all"]`` (k = N at every size: its
    # selection never changes, `rules.reselects`), ``attrs["top"]`` (how k grows, a `Mono`) and
    # ``attrs["exposure_constant"]`` (k / N at the base build)
    ranks: int | None = None
    # reads its weights' logits after its inputs (`rules.operands`) and its input's Gram overlap (P36)
    reads_logits: bool = False
    # Module defining the instruction transfer, for its named subexpressions in generated Lean.
    source: str | None = field(default=None, repr=False)
    state_direction: Stated | None = None     # premise for a verified projection off a history mixture

    def __post_init__(self):
        if isinstance(self.backward, Each) and self.backward.first:
            raise ValueError(f"{self.name}: a backward Each reads every input, not from {self.backward.first}")

    @property
    @lru_cache(maxsize=512)
    def conditional(self) -> bool:
        """Can a forward emit a requirement? Include the delta of a frozen grown part (Rules.grownRun)."""
        return _requires(self.forward) or _requires(self.delta)

    @lru_cache(maxsize=512)
    def variant_domain(self, grown: bool, shared: bool) -> bool:
        """A forward obligation that may depend on consumer-specific bindings not replayed by the LP."""
        from ..rules import ParamScales
        if grown and _requires(self.delta) and not (shared and _covered_grown(self.delta)):
            return True
        if not _requires(self.forward):
            return False
        return any(isinstance(n, (Acting, Deviation, DeviatingAlong, OnCopies))
                   or isinstance(n, Var) and n.name in ParamScales.__dataclass_fields__
                   or isinstance(n, Flag) and n.name == "has_param"
                   or isinstance(n, Str) and n.name in ("channel", "depth_how", "gradient_scale", "gradient_coherence")
                   for n in _nodes(self.forward))

    @property
    def exchangeable(self) -> bool:
        """Whether its inputs are exchangeable: each rule is an `Each` body at every input, none read by position. A
        syntactic criterion on the rule set: it does not see per-input data such as part sizes."""
        roots = (self.forward, self.delta, self.backward)
        return all(isinstance(r, Each) and not r.first for r in roots) and not any(
            isinstance(n, (Input, Change)) or isinstance(n, Item) and n.slot for r in roots for n in walk(r))

    def roots(self) -> list[tuple[str, tuple]]:
        backward = (self.backward,) if isinstance(self.backward, Each) else self.backward
        return [("forward", (self.forward,)), ("delta", (self.delta,)), ("backward", backward),
                ("param_activation", () if self.param_activation is None else (self.param_activation,))]

    def claims(self, direction: str | None = None, lean: bool = False) -> tuple[str, ...]:
        """The names of the claims its rules (or the one rule ``direction``) read; ``lean``: those Lean reads."""
        return tuple(sorted(claim_names([r for d, roots in self.roots() if direction in (None, d) for r in roots], lean)))


# an input's gradient ``G`` summed over the copies of the axes the input is broadcast along, as its arithmetic
# accumulation does: the common term at training's gradient scale, the noise term at init (`semantics.pullback`); a
# rule set of its own (its backward, read at each input) so its arms are recorded and gated as the primitives' are
PULLBACK = RuleSet("pullback", NOTHING, NOTHING, (If(Absent(SUMMED_COPIES), G, If(
    TRAINING, _copy_sum(0, TRAINED_GAIN_READING), _copy_sum(1, UNCORRELATED_COPY_GRADIENTS))),))

def identity(name: str, forward_homogeneity: str | None = None) -> RuleSet:
    """The rules of an op whose output is its input at the exponent level: forward, change and gradient pass."""
    return RuleSet(name, forward=X, delta=DX, backward=(G,), forward_homogeneity=forward_homogeneity)


def coherent_split(size: Expr) -> Expr:
    """The gain of a sum over ``size`` coordinates read coherent at init along some of its dims (`INIT_COHERENT`): an
    aligned sum over those (`COHERENT_SIZE`) of the CLT sums over the rest (claims.EQUICORRELATED_SUM, both)."""
    return Sum(SumGains(COHERENT_SIZE, "aligned"), SumGains(Sub(size, COHERENT_SIZE), "independent"))


def linear_reduction(name: str, size, coherent: bool = False) -> RuleSet:
    """The rules of a fixed sum over ``size`` coordinates times the multiplier (claims.EQUICORRELATED_SUM): independent at
    init (``coherent``: aligned along the dims `INIT_COHERENT` reads), aligned in a change."""
    init = Sum(X, SumGains(size, "independent"), K)
    return RuleSet(name, forward=If(INIT_COHERENT, Sum(X, coherent_split(size), K), init) if coherent else init,
                   delta=If(Absent(DX), NOTHING, Sum(DX, SumGains(size, "aligned"), K)), backward=(Sum(G, K),))


def claim_names(roots, lean: bool = False) -> set[str]:
    """The claims the expressions read (``lean``: in what Lean runs)."""
    return {n.name if isinstance(n, Claim) else n.claim
            for r in roots for n in walk(r, lean) if isinstance(n, (Claim, Scale))}


def _covered_grown(delta):
    """Does the logged shared update impose every obligation of the synthetic grown call?

    The latter has no input changes, so a bound on a Change has no terms. Otherwise require
    unconditional evaluation (Do and Cat evaluate all children) and expressions over just the
    identical bindings: both calls have a parameter, the same sigma, and mu = the live update.
    Refuse unknown controls, dependencies and effects rather than comparing values at a point.
    """
    unconditional, pending = set(), [delta]
    while pending:
        node = pending.pop()
        if node not in unconditional:
            unconditional.add(node)
            if isinstance(node, (Do, Cat)):
                pending.extend(children(node))
    expressions = []
    for node in _nodes(delta):
        if isinstance(node, Regime) and node.saturates:
            return False
        if isinstance(node, Require) and not isinstance(node.e, Change):
            if node not in unconditional:
                return False
            expressions.extend((node.e, node.bound))
    return all(isinstance(n, (Unit, Cat, Sum, Sub, If, Absent, And, Or, Not))
               or isinstance(n, Var) and n.name in ("sigma", "mu")
               or isinstance(n, Flag) and n.name == "has_param"
               for n in _nodes(*expressions))


def _requires(root):
    return any(isinstance(n, Require) or isinstance(n, Regime) and n.saturates for n in _nodes(root))


def _nodes(*roots):
    """The executed expression graph, visiting each shared instruction once."""
    pending, seen = list(roots), set()
    while pending:
        node = pending.pop()
        if id(node) not in seen:
            seen.add(id(node))
            yield node
            pending.extend(children(node))


def walk(node, lean: bool = False):
    """The node and everything under it (expressions, conditions, strings), in pre-order; ``lean``: only what is
    generated into Lean (not a node's `python_only` fields)."""
    yield node
    for child in children(node, lean):
        yield from walk(child, lean)


def children(node, lean: bool = False):
    skipped = getattr(node, "python_only", ()) if lean else ()
    for name, value in vars(node).items():
        for child in (value if isinstance(value, tuple) else (value,)):
            if isinstance(child, tuple):        # a claim's (name, argument) or a case's (values, expression)
                child = child[1]
            if name not in skipped and isinstance(child, (Expr, Cond, Str)):
                yield child
