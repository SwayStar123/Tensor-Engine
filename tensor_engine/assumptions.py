"""Modelling choices the derivation depends on, each from a fixed vocabulary.

Every choice is an enum or a coherence exponent (`Beta`). The enums are `Choice`s (`StrEnum`s): a member
equals, hashes, formats and reprs as its string value, so ``Structure.FLAT == "flat"``, ``f"{Structure.FLAT}"``
is ``flat`` and every serialisation is unchanged from the strings they replace. Strings are accepted
wherever a choice is expected and validated on the way in, so a typo raises ValueError instead of silently
selecting another branch.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from enum import Enum, StrEnum
from fractions import Fraction
from statistics import NormalDist
from typing import TYPE_CHECKING, ClassVar, NamedTuple

from .exponents import ONE, Envelope, Mono, Var, is_mono

if TYPE_CHECKING:
    from .graph import Tensor


class Choice(StrEnum):
    """A modelling choice from a fixed vocabulary; its repr is its value's, as for the string it replaces."""

    def __repr__(self) -> str:
        return repr(self.value)


class Structure(Choice):
    """Spectral structure of a matrix update dW, which sets how it acts on the layer's input
    (`rules.update_gains`). It belongs to the optimizer (`calculus`, `solve.derive_for`)."""
    ALIGNED = "aligned"           # (close to) rank one, built from past inputs: acts coherently (LLN); muP
    FLAT = "flat"                 # flat spectrum over min(fan_in, fan_out) directions (Muon, MuonH)
    SIGN = "sign"                 # a normalised sum over positions (Adam, Lion, Adafactor, Adam-mini): diluted by them
    INDEPENDENT = "independent"   # like a random matrix (CLT)


class Coherence(Choice):
    """How a sum of K terms of size 1 adds up (`rules.sum_gains`); a fraction beta (`Beta`) is the fourth kind."""
    ALIGNED = "aligned"           # correlated terms (LLN): K
    INDEPENDENT = "independent"   # independent terms (CLT): sqrt(K)


UNNAMED = {"names": None}      # field metadata: names nothing (`name_fields`)


@dataclass(frozen=True)
class Propagation:
    """How each linear use's fixed init weight W acts on a *change* of its input, derived from the graph
    (`provenance.derive_propagation`): the size of the part of the input's change that was built through W^T, relative
    to the change.

    A change dx decomposes into a part built through W^T (by backpropagation: the gradient of an upstream update passed
    through this use's own transpose, so it depends on W) and an independent rest. W acts on the rest with the CLT gain
    and on the built part with the coherent gain: the exponent of W dx is max(CLT gain + |dx|, coherent gain + |built|)
    (`rules.propagation_gain`, claims.PROPAGATION_SPLIT). ``shares`` maps a use (its output tensor's name) to the built
    part's exponent relative to |dx|: 0 (the whole change is built: the operator-norm bound), a negative exponent (a
    vanishing share, e.g. a use that is one of many consumers of the gradient; an `Envelope` where it depends on how the
    axes grow together), or None (nothing is built: the change is independent of W, as a dropout mask's noise is).
    ``default`` is read for the uses not listed (0: fully built, the worst case). Only uses with fan_in > fan_out on
    some axis are sensitive to it (otherwise the coherent gain does not exceed the CLT one)."""
    shares: tuple[tuple[str, Mono | Envelope | None], ...] = field(
        default=(), metadata={"names": "tensor", "fallback": "default"})
    default: Mono | None = field(default=Mono(), metadata=UNNAMED)

    def __post_init__(self):
        # one entry per use (the last given wins), in name order: equal assumptions compare equal
        object.__setattr__(self, "shares", tuple(sorted(dict(self.shares).items(), key=lambda item: item[0])))

    def share(self, use: str) -> Mono | Envelope | None:
        return dict(self.shares).get(use, self.default)

    def __str__(self) -> str:
        parts = [f"{use}: {'-' if share is None else share}" for use, share in self.shares]
        return f"Propagation({', '.join(parts)}; default {'-' if self.default is None else self.default})"


@dataclass(frozen=True)
class ExactRank:
    """The exponent of a flat update's counted rank r, after any minima with the fans. A zero exponent leaves its
    base value unspecified. ``read`` marks a graph reading (`calculus.read_rank`), which may shrink until its crossing
    at one term per step and is an envelope where different terms are the smallest along different axes. The flag is
    excluded from equality."""
    r: Mono | Envelope
    read: bool = field(default=False, init=False, compare=False)

    @classmethod
    def reading(cls, r: Mono | Envelope) -> "ExactRank":
        rank = cls(r)
        object.__setattr__(rank, "read", True)
        return rank

    def __str__(self) -> str:
        return "fixed" if self.r == ONE else f"exactly {self.r}"


class GradientScale(Choice):
    """Which gradient scales the derivation reports (they set SGD learning rates and Adam epsilon)."""
    INIT = "init"                 # sums of independent terms cancel (CLT), as at init
    TRAINING = "training"         # training correlates the terms of such sums (LLN): the larger, stability's


class JointLaw(Choice):
    """`Assumptions.capture_joint_law`: whether data-dependent selections and products are jointly independent."""
    UNKNOWN = "unknown"
    INDEPENDENT = "independent"


class Beta(str):
    """A coherence exponent beta: K terms add like K^beta independent ones (K_eff = K^beta, `rules.sum_gains`).

    A str holding the fraction's canonical form ("1", "1/2", "13/20"), so it equals and serialises as the
    strings it replaces; `fraction` is its value. Built from such a string, a Fraction or an int.
    """

    def __new__(cls, value: str | int | Fraction) -> Beta:
        if isinstance(value, Beta):
            return value
        if isinstance(value, bool) or not isinstance(value, (str, int, Fraction)):
            raise ValueError(f"not a fraction: {value!r}")
        try:
            return super().__new__(cls, str(Fraction(value)))
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"not a fraction: {value!r}") from None

    @property
    def fraction(self) -> Fraction:
        return Fraction(str(self))


def _parse(value, vocabulary: type[Choice], fractions: bool, what: str):
    """``value`` as a member of ``vocabulary`` (or, with ``fractions``, a `Beta`); ValueError if it is neither."""
    if isinstance(value, vocabulary) or (fractions and isinstance(value, Beta)):
        return value
    if isinstance(value, str):
        try:
            return vocabulary(value)
        except ValueError:
            pass
    if fractions:
        try:
            return Beta(value)
        except ValueError:
            pass
    expected = ", ".join(repr(m.value) for m in vocabulary) + (" or a fraction" if fractions else "")
    raise ValueError(f"unknown {what} {value!r}: expected {expected}")


def coherence(value) -> Coherence | Beta:
    """A sum's coherence: a `Coherence` or a fraction beta."""
    return _parse(value, Coherence, True, "coherence")


def structure(value) -> Structure | Beta:
    """A matrix update's structure: a `Structure` or a fraction beta (its action on the input sums with
    coherence beta, `rules.update_gains`)."""
    return _parse(value, Structure, True, "update structure")


class Rung(Choice):
    """The evidence a stated assumption carries (`Stated.rung`); only IRREDUCIBLE leaves it unchecked by itself."""
    STATED = "stated"               # taken on trust
    REFERENCED = "referenced"       # claims prove it; their setting is not checked to cover the use
    CHECKABLE = "checkable"         # a `validate` check exists; only its confirming run on a model discharges it there
    IRREDUCIBLE = "irreducible"     # decided by a user input supplied at this use (`supplied`)


# `validate` function name -> the assumptions it checks (its ``checks``), held here so a rung reads without torch
CHECKS = {"floor_branch": ("floored divisor base branch",), "dense_gradient_support": ("dense gradient support",),
          "bounded_radial_share": ("bounded radial share",), "uniform_ids": ("uniform ids", "spread ids"),
          "spread_attention": ("spread attention",), "use_sum_noncancellation": ("use-sum noncancellation",),
          "upstream_floor_rows": ("upstream floored rows above eps",),
          "sinkhorn_logit_range": ("sinkhorn logits within the retention bound",),
          "pool_output_floor": ("pool output at its premised base value",),
          "divisor_rows": ("divisor rows above eps at the build",),
          "first_step_alignment": ("first-step alignment",)}

_SUPPLIED = object()    # `Irreducible`'s builder's token (`supplied`): no other code builds one


@dataclass(frozen=True)
class Irreducible:
    """The record that the user-input type ``owner`` (one of `INPUT_TYPES`) decided the assumption carrying it from
    the supplied ``values`` ((field, value) of the fields its ``declares`` names). Built by `supplied` only."""
    owner: type
    values: tuple[tuple[str, object], ...]
    token: object = field(default=None, init=False, compare=False, repr=False)     # `supplied`'s; `replace` drops it


def _supplied(value, default) -> bool:
    """A field value the user supplied: not None, not a bool (a switch, not a fact), not empty, not the default."""
    return (value is not None and not isinstance(value, bool) and not (hasattr(value, "__len__") and not len(value))
            and value != default)


def _declared(owner: type, name: str) -> tuple[str, ...]:
    """The fields of the user-input type ``owner`` that decide the assumption ``name``; ValueError if none."""
    if owner not in INPUT_TYPES or not owner.declares.get(name):
        raise ValueError(f"{name!r}: no user-input type in `INPUT_TYPES` declares it ({owner.__qualname__})")
    return owner.declares[name]


def supplied(source, stated: "Stated") -> "Stated":
    """``stated`` at a use whose input ``source`` declares it: irreducible where every field deciding it is
    supplied, unchanged otherwise; ValueError if ``source``'s type does not declare it."""
    defaults = {f.name: f.default for f in fields(source)}
    names = _declared(type(source), stated.name)
    if all(_supplied(getattr(source, name), defaults[name]) for name in names):
        mark = Irreducible(type(source), tuple((name, getattr(source, name)) for name in names))
        object.__setattr__(mark, "token", _SUPPLIED)
        return replace(stated, irreducible=mark)
    return stated


@dataclass(frozen=True)
class Stated:
    """A named assumption a rule makes that is not a modelling choice: fixed, owned by the primitive or transform
    that makes it, and reported with the derivation that used it (e.g. a softmax derivative read for spread
    attention, K_eff ~ K; an orthogonalised update with a flat singular spectrum over its rank).

    ``consequence``: claims (`Claim.name`) whose engine reading rests on this assumption (as a hypothesis, or as the
    value of a parameter the claim leaves free). ``special_cases``: claims proving the
    assumption itself in a narrower setting their statements name. Neither discharges it;
    `tools/formalization_map.py` reports both with the flag. ``entails``: assumptions it includes (its statement
    says so; `calculus.reduced` drops them beside it); not part of its identity. ``rise``: for a finite-size factor the
    rules read at its asymptote 1, its closed form (op, size, uses, degrees) -> the factor (`crossover.Rise`).
    ``gradient_rank``: it is a premise on the gradient's rank or spectrum (what a flat update's operator reads,
    `solve._descriptor_operators`); not part of its identity. ``counted_rank``: it premises the gradient's counted
    rank itself, so a flat step reading that rank adds no counted-rank premise (`calculus.with_rank_premise`); not
    part of its identity. ``remainder``: what it leaves to another statement (a check's base-build part leaves other
    sizes, rows and training), stated beside it wherever it is stated (`beside`); not part of its identity.
    ``rank_floor``: it bounds eps / ||G|| below by a floor growing with a flat step's counted rank, so it holds only below
    an undetermined width (`solve._rank_floor_crossovers`); not part of its identity.

    Evidence (`rung` validates it; at most one kind): ``references``: claims listing it in `Claim.discharges`.
    ``check``: a `validate` function listing it in ``checks``. ``irreducible``: set by `supplied` where the input
    type declaring it supplies its fields, never on a module constant; never on a claim's premise.

    ``trained``: what the same init reading becomes at training gradient scale (`GradientScale.TRAINING`,
    `provenance.backward_regimes`); not part of its identity. ``summed``: for a reading of one backward vector, the
    premise on the sums of such vectors that a stored gradient upstream reads, stated with it there
    (`provenance._gradient_flow`); not part of its identity."""
    name: str
    statement: str
    consequence: tuple[str, ...] = ()
    special_cases: tuple[str, ...] = ()
    entails: tuple = field(default=(), compare=False, repr=False)
    trained: Stated | None = field(default=None, compare=False, repr=False)
    summed: Stated | None = field(default=None, compare=False, repr=False)
    rise: Callable | None = field(default=None, compare=False, repr=False)
    gradient_rank: bool = field(default=False, compare=False, repr=False)
    counted_rank: bool = field(default=False, compare=False, repr=False)
    remainder: Stated | None = field(default=None, compare=False, repr=False)
    rank_floor: bool = field(default=False, compare=False, repr=False)
    references: tuple[str, ...] = ()
    check: str = ""
    irreducible: Irreducible | None = None

    def __post_init__(self):
        if self.irreducible is not None:
            if not isinstance(self.irreducible, Irreducible):
                raise TypeError(f"{self.name}: irreducible is an `Irreducible`, not {self.irreducible!r}")
            if type(self.irreducible) is not Irreducible or self.irreducible.token is not _SUPPLIED:
                raise ValueError(f"{self.name}: an `Irreducible` is built at the use, by `supplied`")
            if tuple(name for name, _ in self.irreducible.values) != _declared(self.irreducible.owner, self.name):
                raise ValueError(f"{self.name}: the record's values are not the fields deciding it")
        if sum(map(bool, (self.references, self.check, self.irreducible))) > 1:
            raise ValueError(f"{self.name}: one kind of evidence (references, a check or irreducible), not several")

    def _validate_evidence(self) -> None:
        from .claims import CLAIMS
        for name in self.references:
            if name not in CLAIMS:
                raise ValueError(f"{self.name}: references names {name!r}, not a registered claim")
            if self.name not in CLAIMS[name].discharges:
                raise ValueError(f"{self.name}: claim {name!r} does not declare that it discharges this assumption")
        if self.check and self.name not in CHECKS.get(self.check, ()):
            raise ValueError(f"{self.name}: check {self.check!r} is not a validate function that checks this "
                             "assumption")
        if self.irreducible and (readers := sorted(n for n, c in CLAIMS.items() if self.name in c.premises)):
            raise ValueError(f"{self.name}: a premise of the readings of {', '.join(readers)} is not irreducible")

    @property
    def rung(self) -> Rung:
        self._validate_evidence()
        return (Rung.REFERENCED if self.references else Rung.CHECKABLE if self.check else
                Rung.IRREDUCIBLE if self.irreducible else Rung.STATED)

    def refused_by(self, error: Exception) -> Stated:
        """This statement read where an evaluation was refused, with the refusal's message (an engine limit, e.g. the
        scale cap, is no derived result)."""
        return replace(self, statement=f"{self.statement} Read so because an evaluation was refused: "
                                       f"{type(error).__name__}: {error}")


def beside(items: tuple) -> tuple:
    """``items`` with each statement's `Stated.remainder` right after it, where not already stated."""
    out = []
    for item in items:
        out.append(item)
        if isinstance(item, Stated) and item.remainder is not None and item.remainder not in (*items, *out):
            out.append(item.remainder)
    return tuple(out)


class Decision(Choice):
    """How the engine decided an obligation in place of stating it (`Decided`)."""
    DERIVED = "derived"     # derived from the graph and descriptors
    BOUNDED = "bounded"     # replaced by a sound bound, the rules reported not maximal
    FAILED = "failed"       # the decision failed: counted unchecked


@dataclass(frozen=True)
class Decided:
    """An obligation the engine decided itself (`Derivation.decided`): its ``name``, ``outcome`` and ``reason`` (the
    derivation, bound or failure)."""
    name: str
    outcome: Decision
    reason: str

    def __post_init__(self):
        object.__setattr__(self, "outcome", _parse(self.outcome, Decision, False, "decision"))
        if not self.name or not self.reason:
            raise ValueError(f"decided obligation {self.name!r}: a name and a reason")


EXCHANGE_EXECUTION_ARITHMETIC = Stated(
    "exchange execution arithmetic",
    "Exchange certificates prove identities of real update formulas. Equality of finite-precision trajectories "
    "additionally assumes that both runs' intermediates and states remain representable without losing nonzero "
    "contributions to underflow, and that rounding commutes with the rescaling. The derivation checks neither "
    "premise; finite inputs and outputs alone do not establish them, nor does validation at another dtype or scale.")


@dataclass(frozen=True)
class Monotonicity:
    """Whether a direction map T is monotone, <T(A) - T(B), A - B> >= 0 for all A, B (its mean response under any
    noise is then positive semidefinite), with the proof or witness ``why`` states. ``violation``: (A, B) -> how far
    the executed map's <T(A) - T(B), A - B> can fall below 0 (a float rank cut's), rounding aside; None: not at all."""
    monotone: bool
    why: Stated
    violation: Callable | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class InvariantDescent:
    """A step map T of its filtered state R alone, equivariant under a group of orthogonal maps acting absolutely
    irreducibly on the parameter's entries (its real commutant is the scalars), with <T(R), R> > 0 for almost every R:
    ``why`` proves both. ``rows``: the group holds the signed row permutations times a group absolutely irreducible
    on a row, and every row has <T(R)_i, R_i> > 0 almost surely, so a per-row normaliser keeps both. ``through``:
    what keeps both through the normalisers applied after T (`normalised`)."""
    why: Stated
    rows: bool
    through: tuple[Stated, ...] = ()

    @property
    def premises(self) -> tuple[Stated, ...]:
        return (self.why, *self.through)

    def normalised(self, per_row: bool) -> InvariantDescent | None:
        """T divided by its own norm, per matrix or (``per_row``) per row; None per row without ``rows``."""
        if per_row and not self.rows:
            return None
        kept = ROW_NORMALISED_DESCENT if per_row else NORMALISED_DESCENT
        return replace(self, through=(*self.through, kept))


NORMALISED_DESCENT = Stated(
    "invariant descent through its own norm",
    "A step T of invariant descent divided by its own Frobenius norm, a positive scalar invariant under T's group, "
    "keeps the equivariance and <N(T(R)), R> > 0.")
ROW_NORMALISED_DESCENT = Stated(
    "invariant descent through its rows' norms",
    "A step T of invariant descent whose rows each descend, divided by its own Frobenius norm per row, a positive "
    "scalar invariant under the signed row permutations times the row's group (still absolutely irreducible), keeps "
    "that equivariance and <N(T(R))_i, R_i> > 0 row by row; rows stepped at unequal radii r_i give the positive "
    "definite response chi diag(r_i) in place of chi I.")


class ParamIssue(str):
    """A `Derivation.issues` entry carrying the parameters it concerns (`lint` reports it by its type)."""

    def __new__(cls, text: str, params: tuple[str, ...]):
        self = super().__new__(cls, text)
        self.params = tuple(params)
        return self

    def __getnewargs__(self):       # copy and pickle rebuild it with its parameters
        return str(self), self.params


class NotDerived(ParamIssue):
    """Coefficients the theory does not determine."""


class NotMaximal(ParamIssue):
    """Coefficients the theory determines that the derived rules do not attain (`parts`: a slice of a shared rule);
    ``fix``: the design change that attains them."""

    def __new__(cls, text: str, params: tuple[str, ...], fix: str):
        self = super().__new__(cls, text, params)
        self.fix = fix
        return self

    def __getnewargs__(self):
        return str(self), self.params, self.fix


@dataclass(frozen=True)
class BroadcastMean:
    """Mean of one contribution to a broadcast parameter's summed gradient.

    ``exponent`` is relative to the contribution's O(1) scale. ``None`` is an exact zero; ``statistic`` names a
    loss/data assumption that is reported with the affected parameter. ``training_only`` marks a graph-derived
    mean that training builds: the initial-gradient reading (`GradientScale.INIT`) sees noise alone. ``bound`` marks a
    graph-derived mean read at its largest order (an upper bound); a user-supplied one is exact and applies at every
    gradient scale. ``carried``: its derivation's, carried onto a ray (`solve._along_assumptions`), kept as it is where
    the ray infers another (not compared).
    """
    exponent: Mono | None
    statistic: str | None = None
    training_only: bool = False
    bound: bool = False
    carried: bool = field(default=False, compare=False)


def attained_divisors(names) -> Stated:
    """Forward scales read negatively whose claimed upper bound is not known to be attained (`solve.build`); ``names``
    in graph order."""
    return Stated("attained divisors",
                  f"Rules divide by the forward scales of {', '.join(names)}, which rest on a claim whose bound "
                  "is not attained: they are read as attained; where one is below its bound, the quotient is larger "
                  "than derived.")


def attained_change_uncancelled(uses) -> Stated:
    """Readings of an attained change (a read, or a tensor found non-lazy) whose unattained part is not shown smaller
    (`solve.unattained_below`); ``uses``: a description of each."""
    return Stated("attained change not cancelled",
                  f"{'; '.join(sorted(uses))}: each reads the attained part of a change as a lower bound of the whole, "
                  "whose unattained part (a claim, update or input part, or the blocks' writes beside a stream "
                  "start's change) is not shown strictly below it on every axis (`Derivation.unattained_delta`), "
                  "assuming that part does not cancel it; where it does, the change can fall below its attained part.")


ONE_SIDED = "one-sided gradient coefficients"


def consumer_sum_noncancellation(sums) -> Stated:
    """Gradients summed over several consumers with no witness of attainment (`solve._state_consumer_sums`); ``sums``:
    a description of each, sorted (independent of op order, as `attained_change_uncancelled`)."""
    return Stated("consumer-sum noncancellation",
                  f"{'; '.join(sorted(sums))}: each tensor's gradient sums its consumers' contributions and is read at "
                  "the largest of them; no witness shows the sum attained (one consumer, one contribution strictly above "
                  "the others on every axis, `noncancel_strict_dominance`, or at init every contribution but one through "
                  "its own fresh sign-symmetric weight, `fresh_weight_conditioning_sum`), so the reading assumes the "
                  "contributions do not cancel it; where they do, the gradient and the coefficients read from it "
                  "upstream are upper bounds.")


# why a gradient is only an upper bound (`Derivation.unattained_grads`)
UNREACHED_GRADIENT = ("no attained backward path reaches its order (`solve._attained_by_order`): each path of it rests "
                      "on an unattained claim reading (`attainment.Unattained`), a sum over copies read coherent as a "
                      "bound (`provenance.coherent_copy_sums`) or passes a weight that is exactly zero at init, or the "
                      "attained part's envelope is incomparable with it (read unattained)")
class Cause(Enum):
    """Why a gradient reading (`grad_reading.GradReading`) is only an upper bound."""
    UNATTAINED = "unattained"   # no attained path reaches its order (`solve._attained_by_order`)
    UNPLACED = "unplaced"       # no path both placed and attained reaches it (`solve.unproven_edges`)
    UNSETTLED = "unsettled"     # its attained sweep did not settle
    BOUNDED = "bounded"         # built from a change read only as a bound (`step_damping`)


CAUSE_TEXTS = {
    Cause.UNATTAINED: UNREACHED_GRADIENT,
    Cause.UNPLACED: ("no path both placed and attained reaches its order: a read that may send nothing (not placed: "
                     "`solve.unproven_edges`) moves it, or its attained paths pass such a read"),
    Cause.UNSETTLED: "the sweep its attainment is read off did not settle",
    Cause.BOUNDED: "it is built from a change read only as a bound (`step_damping`)",
}


def upper_gradient(causes) -> str:
    """Why a reading with these causes is only an upper bound, each cause named."""
    return "; and ".join(CAUSE_TEXTS[c] for c in Cause if c in causes)


def one_sided_gradient_coefficients(readers) -> Stated:
    """Coefficients read from a gradient that is only an upper bound (`ParamResult.reading`, by order:
    `solve._attained_by_order`); ``readers`` maps a parameter to those coefficients. The solve's desiderata read the
    structural attainment (`solve.unattained_gradients`), the reported bounds this one."""
    listed = "; ".join(f"{name}: {', '.join(coefficients)}" for name, coefficients in sorted(readers.items()))
    why = "; or ".join(CAUSE_TEXTS[c] for c in (Cause.UNATTAINED, Cause.UNPLACED, Cause.UNSETTLED))
    return Stated(ONE_SIDED,
                  f"For these parameters' gradients {why}, so they "
                  f"are upper bounds and the coefficients read from them are one-sided ({listed}): where the gradient "
                  "is below its bound, a gradient-scaled step and the decay derived from its lr or from the gradient "
                  "(coupled L2) are off by the shortfall and epsilon is larger than the gradient it tracks. The solve "
                  "counts such an update as meeting its desideratum where the graph's structure alone attains it.")


SEEDED_COUPLING = "seeded coupling attained"


def seeded_coupling_attained(param: str, proxy) -> Stated:
    """The seeded escape's premise where the factor x grows with, ``param``, has a gradient only bounded above with no
    lower end (`seeded.blocks`); ``proxy``: x's exponent read at its upper end."""
    return Stated(SEEDED_COUPLING,
                  f"The seeded pair's coupling x grows with {param}'s gradient, which is only bounded above with no "
                  f"lower end, so its proxy x ~ {proxy} bounds it from above only. Assumed attained: x >= c {proxy} "
                  "for an O(1) c > 0, the lower bound the curvature block's dominance, the decay's and the escape "
                  "read (`seeded.blocks`).")


def previous_solve_fixed_point(saturations, trained, off: dict) -> Stated:
    """Rows of the final solve built from the previous solve's scales (`solve.Frozen`); ``off``: the reads whose scale
    at the returned point differs from the one held (`frozen_reads.mismatched`)."""
    reads = [f"{label} {', '.join(sorted(names))}" for label, names in
             (("saturation divisors", saturations), ("trained scales", trained)) if names]
    return Stated("previous-solve fixed point",
                  f"{len(saturations) + len(trained)} reads ({'; '.join(reads)}) are held at the previous solve's "
                  "value; the fixed point is self-consistent, not proved maximal or start-independent (todo P0.10 (b))"
                  + "".join(f"; not exact for {name}: held at {read}, its scale at the returned point is {returned}"
                            for name, (read, returned) in off.items()))


PRODUCT_KEPT = "per-axis product kept, joint optimality is not checked"
# what a coefficient qualified by a premise (`solve.QUALIFYING_KINDS`) is
MAXIMALITY_UNCHECKED = "per-axis product kept or built share bounded: maximality is not checked"


# the statements `solve._held_stated` makes of the unexact kinds, their caveats (`joint_rule` prefixes the reasons)
SAMPLED_COUPLED_RULES = Stated(
    "coupled rules sampled",
    ". Each rule is the min or max of linear pieces, read by finite differences on sampled rays where no certified "
    "atlas covers its axes, or summed from its axis groups' rules (certified atlases among them); either way it is "
    "checked at sampled rays' certificates only, not on every ray along which its axes grow together")
# decided, never stated (`Derivation.decided`): a held crossed-fan init, a `NotMaximal` (`solve._crossed_init_held`)
CROSSED_FAN_INITS = Stated(
    "crossed-fan inits held",
    "a crossed fan's init held at the product of its per-axis rules is stable and below its joint stable bound: "
    "decided as that `NotMaximal` gap, or refused (`NotDerived`) where it is not below it")
PER_AXIS_PRODUCT_KEPT = Stated(
    "per-axis product kept",
    ". The joint rule is not derived: the per-axis product is returned, its joint maximality not checked")
BUILT_SHARE_BOUNDED = Stated(
    "built shares bounded",
    ". Each built share is read at an upper bound (`provenance.derive_propagation`; a pin or shares that do not settle:"
    " `solve._derived_propagation`): every size is monotone in a share, so the rules resting on it are stable; their "
    "maximality is not checked")


class Checked(StrEnum):
    """How a rule returned where several axes grow together was checked (`Verdict`); a value other than CERTIFIED is
    the name of the statement `solve._held_stated` makes of it, but HELD: a held crossed fan, decided as
    `CROSSED_FAN_INITS` (`solve._crossed_init_held`)."""
    CERTIFIED = "certified on the cone"
    SAMPLED = SAMPLED_COUPLED_RULES.name
    HELD = "crossed fan's init held"
    KEPT = PER_AXIS_PRODUCT_KEPT.name
    BOUNDED = BUILT_SHARE_BOUNDED.name


@dataclass(frozen=True)
class Verdict:
    """The check of a rule returned where several axes grow together (`Derivation.coupled`,
    `Derivation.joint_optimality_unchecked`), made where it is decided. ``owners``: the parameters and factors whose
    rules rest on it (None: every rule); ``reason``: what was checked and why; ``rule``: the coupled variable it
    returns, if one."""
    kind: Checked
    owners: tuple[str, ...] | None
    reason: str
    rule: Var | None = None

    def text(self) -> str:
        return f"{self.reason}; {PRODUCT_KEPT}" if self.kind in (Checked.HELD, Checked.KEPT) else self.reason


_JOINT_RULES = {Checked.SAMPLED: SAMPLED_COUPLED_RULES, Checked.KEPT: PER_AXIS_PRODUCT_KEPT,
                Checked.BOUNDED: BUILT_SHARE_BOUNDED}


def joint_rule(kind: Checked, reasons: str) -> Stated:
    """The statement of the rules of one unexact `Checked` kind; ``reasons``: their verdicts' reasons, by parameter."""
    caveat = _JOINT_RULES[kind]
    return replace(caveat, statement=reasons + caveat.statement)


NESTED_SHARE = "a built part passing its use again has at most that use's share"


NESTED_BUILT_SHARE = "nested built share"


def nested_share(names, given: bool) -> Stated:
    """The premise of the built shares below 1 (`solve._derived_propagation`) read by the uses of ``names``; ``given``:
    shares the assumptions give, not derived."""
    what = ("given (`Assumptions.propagation`, not checked against the shares they imply)" if given
            else "fixed points, or bounds, of the shares they imply")
    return Stated(NESTED_BUILT_SHARE,
                  f"The built shares of the changes read by {', '.join(names)} are below 1: {what}. Those bound the "
                  f"sizes reached from no change only where {NESTED_SHARE} (the built sweep reads it at that share, "
                  "which is not monotone in the change: not derived).")


READOUT_COHERENCE = "readout coherence"
READOUT_COHERENCE_GENERIC = "readout coherence, generic constants"


def readout_coherence(readouts: dict[str, tuple[str, ...]]) -> tuple[Stated, ...]:
    """The coherence condition of the readouts read with the coherent gain (`provenance.coherent_readouts`: parameter ->
    why a term's sign can flip): at every base constant for those with no reason, generically for the others."""
    def condition(names):
        return (f"The derivation reads the init weight W of {', '.join(names)} acting on its input's change dx with "
                "the coherent gain (claims.PROPAGATION_SPLIT); that reading is attained, and W's derived init maximal, "
                "only while the coherence coefficient (1/n) sum_j Z_W,j dx_j stays bounded away from zero (Lean "
                "`Soundness.Coherence k`, claims.SOUNDNESS_STAGE1).")
    covered = [name for name, reasons in sorted(readouts.items()) if not reasons]
    generic = {name: reasons for name, reasons in sorted(readouts.items()) if reasons}
    out = []
    if covered:
        out.append(Stated(READOUT_COHERENCE, condition(covered) + " For the first step on one sample at one position "
                          "(which the exponents do not record), one use per matrix, every op and update on dx's path "
                          "keeps each term's sign (`Primitive.coherence_sign`, `Transform.keeps_sign`), so it is "
                          "assumed at every base constant. Proved at every depth for the bias-free MLP with a scalar "
                          "readout under `Soundness.Hyp` (claims.SOUNDNESS_STAGE1). Checked numerically at the derived "
                          "exponents over a small grid of init and step constants, k = 2 and 3, SGD and Adam, two "
                          "seeds, for relu, bounded_decay, hardsigmoid, relu6, sqrt_softplus, softplus, sigmoid and "
                          "tanh with biases (tests/test_readout_coherence.py); every other case rests on the sign "
                          "argument alone, unchecked. A batch, a reused matrix or later steps are not covered.",
                          special_cases=("soundness_stage1",)))
    if generic:
        out.append(Stated(READOUT_COHERENCE_GENERIC, condition(generic) + " No sign argument covers every base "
                          "constant, so it is assumed for generic base constants only; where it vanishes a larger init "
                          "of W is stable (docs/findings_log.md 2026-10-31). Per readout:\n"
                          + "\n".join(f"{name}: {'; '.join(reasons)}" for name, reasons in generic.items())))
    return tuple(out)


def traced_power_law(axis: str, values: tuple) -> Stated:
    """What the frontend reads along a width-like axis from its builds (`frontend._Builder.exponents`)."""
    return Stated(f"traced power laws along {axis}",
                  f"Every extent, scalar and RMS the trace reads along {axis} is one power law over its builds at "
                  f"{axis} = {', '.join(map(str, values))} (integers and scalars exact over the pair; at the "
                  "third build integers within one rounding, scalars exact or an exact power of such a traced "
                  "integer extent, else refused even if rounded; loaded tables within their sampling noise): a clamp "
                  "outside these builds is not seen by the derivation. Setup on a target refuses one in its parameter "
                  "shapes, FX operations or a value the trace reads in every build, at the target's example input "
                  "(`Traced.check_forward`); not one in a branch taken only for other input shapes.")


def structural_depth(axis: str, witness: float | None = None) -> Stated:
    """What the frontend reads along a depth axis (`frontend.repeated_blocks`, ``stacks``); ``witness``: the deeper
    build the graph's repeated block was executed against (None: none, a declared stack or an unchecked trace)."""
    checked = (f"The block repeated executes the {axis}={witness:g} build; deeper ones are assumed to repeat it alike."
               if witness is not None else "No deeper build was executed against the block repeated.")
    return Stated(f"structural depth {axis}",
                  f"{axis} is read from the stack structure (one block per stack, repeated with identical operations), "
                  "not as a power law over builds: a dependence on it is not seen by the derivation. Setup on a "
                  "target refuses one that changes a block's FX operations, or a value the trace reads in every "
                  "build, from the traced block's (`Traced.check_forward`). "
                  f"{checked}")


def declared_positions(positions: Mono) -> Stated:
    """The P_eff a sign-like update's gain reads (`rules.update_gains`), as declared rather than derived."""
    return Stated("declared P_eff",
                  f"A sign-like update reads P_eff = {positions} effective positions in its weight gradient per step, "
                  "as declared or derived from the declared positions (the graph's or the use's `positions`), not "
                  "from the data: it is fixed along every axis it does not name. For jointly Gaussian positions the "
                  "covariance count is Q S_ii / (S g)_i^2, where S is the positions' covariance matrix, g their backward "
                  "coefficients and Q = g^T S g the summed gradient's variance; mu^-2 is pi/2 times that count. "
                  "Diagonal S makes it Theta(P) if the contributions |g_p| sigma_p stay comparable; partial "
                  "independence (value_independence > 0 along seq) alone does not establish this, nor does "
                  "vanishing covariance. In general the gain reads mu^-2 for the actual sign response "
                  "mu = E[x sign G], with E x^2 = 1, rather than the covariance count.")


ACTIVATION_ALIGNMENT = Stated(
    "activation alignment",
    "The actual summands (after any selection or weighting) of an activation change contracting with another "
    "activation or change over a growing count K have the coherence `Assumptions.activation_alignment` declares "
    "(`rules.sum_gains`): aligned, gain K (LLN: training correlates them, the muP reading behind 1/d attention), "
    "an upper bound that may overstate the change; "
    "independent, gain sqrt(K), when the sum of the ordered off-diagonal uncentered cross moments "
    "sum_{i != j} E[z_i z_j] of the actual summands is at most C sum_i E[z_i^2], with C independent of K. "
    "The expectation includes output coordinates for a whole-tensor RMS. Independent summands with nonzero "
    "means can violate this bound.")


VALUE_CHANGE_COHERENCE = Stated(
    "value-change coherence",
    "A change of the values an average reads (attention over keys, pooling over a block) is read as carrying the "
    "values' common part over the positions and no more (`rules.value_change_gains`). A typical reading, not a "
    "bound: a position-shared value change (a value bias, an input shift common to every position) averages "
    "without shrinking, so the change is under-estimated; activation_alignment=\"aligned\" covers that case.")


RANDOM_FORWARD_INDEPENDENCE = Stated(
    "random forward independence",
    "The exact init moment of W x requires the weight row to be independent of its input vector (or the joint "
    "second products to factorise). A noncoherent contraction proves neither this independence nor CLT-sized "
    "fluctuations: even functions of a reused weight can retain dependence. Decided at a use whose W is a random "
    "draw x does not depend on (`measurable.independent_of_weight`).",
    consequence=("linear_init_forward",),
)

VANISHING_Z_DOT = Stated(
    "vanishing Z-dot",
    "The CLT reading of W x at init assumes every Z-dot coefficient vanishes: E ∂Z^x/∂Ẑ^{Wᵀy} = 0 "
    "(`docs/papers/tp3.md` 9b). Decided at a use whose W is a random draw x does not depend on "
    "(`measurable.independent_of_weight`): there the reading is exact.",
    consequence=("linear_init_forward",),
    special_cases=("propagation_zdot", "netsor_transpose_zdot"),
)

UNDRAWN_INIT_READING = Stated(
    "undrawn init read as a draw",
    "W's init is not an i.i.d. zero-mean draw (a constant, or a module's kept tensor: `init_law.base_law`), yet its "
    "random-matrix readings at init read it as one; a constant W x = c sum_j x_j exceeds them by sqrt(fan_in) on "
    "inputs of nonzero mean.",
)

SUMMED_BACKWARD_NONCANCELLATION = Stated(
    "summed backward noncancellation",
    "Where a stored parameter gradient upstream of a random init matrix's backward product W0^T g sums those vectors "
    "(batch, positions, a shared or depth-tied weight's uses), their Z-dot parts are read as neither cancelling the "
    "summed CLT parts nor adding coherently past a constant, at init and at training gradient scale: "
    "`random backward independence` for the sum, which claims.TRANSPOSE_EVENT_PROGRAM does not give (it bounds each "
    "vector, with probability >= 1 - delta and only at d_w >= 64 ln 9 (1 + rho) cap / eps^2 or more; task 129, P51 "
    "Theorem 1B). That the sum's coherent part keeps one use's is `use-sum noncancellation`.",
)

PRODUCT_SCALE_COEFFICIENT = Stated(
    "product scale coefficient",
    "The backward product W0^T g at a use `backward_scale` certifies is read at its CLT size s^2 fan_out ms(g) with "
    "coefficient 1, every coordinate and slice alike. Only the whole vector's scale is certified (P60b, P60c: refereed "
    "on paper, not in Lean): the coefficient and that delocalisation are assumed. Certified for a Gaussian source "
    "tall on the whole family (any g, any training), else read only through causal products with Q queries per "
    "orientation fixed along the axes the traced uses carry and d* >= 4Q - 2 at the base build, within "
    "`backward_scale.band`. In training that Q counts the stated run length (`Assumptions.steps`): the premise is that "
    "the run length is fixed, the certificate does not hold across a duration or batch transfer, which the engine does "
    "not check. "
    "The skip-branch cross moment is not covered (`attained change not cancelled`).",
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)

TRAINED_RANDOM_BACKWARD_INDEPENDENCE = Stated(
    "trained random backward independence",
    "At training gradient scale, the backward product W0^T g of a random init matrix is read at its CLT size over "
    "fan-out (claims.LINEAR_BACKWARD_RANDOM) with g the trained gradient, which training correlates with W0. Stated "
    "where `backward_scale` does not certify the use (`Derivation.decided` gives the reason). Past the query budget at "
    "fan_out / fan_in >= 1 it is refuted in general (P60c: constructed losses drive the gain to d^-2 or into W0^T's "
    "kernel); natural training kept it within [0.58, 3.6] (P60c 5d), unproved.",
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)

FACTORISED_RATE_SPLIT = Stated(
    "factorised rate split",
    "A group matched to the m factors of one composed map (`roles.factor_chains`), or the reverse, conserves its "
    "first-order output rate over them, split flat as C1's shared mode (docs/research/cross_arch_constants.md): "
    "sum_i kappa_i c_i = kappa_g c_g, each factor carrying 1/m of it. A matching policy, not derived: the split among "
    "the factors is a flat direction to first order only. A gain or norm weight between the factors is a separate "
    "multiplier, matched on its own, outside the conserved sum.",
)

KAPPA_AT_INIT = Stated(
    "kappa at init",
    "A group's kappa is E[b] / E[a] of the loss's quadratic model L0 - c a + c^2 b / 2 on held-out data along its "
    "first optimizer step at init per unit base constant, the group stepping alone, b the full second derivative "
    "(docs/research/cross_arch_conversion.md section 2). Exact in the width limit at fixed batch, positions, depth and "
    "vocabulary (`tp.kappa`), by Monte Carlo at the finite virtual width 2V with an error estimate "
    "(`FirstStep.error`: its Monte Carlo and step terms with the estimated rounding, `KAPPA_ROUNDING_ESTIMATE`); "
    "the particle bias to the width limit is uncertified (`KAPPA_PARTICLE_BIAS`) "
    "unless a width certificate bounds a mean (`FirstStep.limits`). "
    "The limit holds for Adam's |g| / eps, sign's null {G = 0}, kinks (ReLU, clamps, bounded_decay) null under a "
    "nondegenerate law and the polar factor's full-rank Gram by uniform integrability, not proved; the readout's GP "
    "fluctuation moves E a, E b by O(1/r); the limit stands for the finite width, plus the readout's finite-vocabulary "
    "term b_perp at the model's own width and vocabulary (`KAPPA_LIMIT_READOUT`). A kappa ratio predicts the ratio of "
    "optimal constants only under Theorem S's premise: (Q)'s additive block risk, the matched groups' risks differing "
    "by a rate rescale alone (same spectral shapes, alpha, noise, horizon), and that rescale persisting in training.",
)

KAPPA_STEP_EXPANSION = Stated(
    "kappa step expansion",
    "`tp.kappa`'s step bound: kappa at step h is kappa + sum_j k_j h^(2j) with |k_j h^(2j)| <= rho^(2j-2) |k_1 h^2|, "
    "rho the stencil's largest distance ratio to a recorded singularity in c (a normaliser row's complex zero, a kink "
    "or top-k crossing); no other singularity (e.g. tanh's poles) is nearer. Likewise for a paired ratio of two models' "
    "kappa_h (`tp.kappa.ratio`), rho the larger of the two, the denominator's kappa_h having no zero nearer (checked "
    "only as each side's kappa bounded away from 0 by its Monte Carlo and step terms). Not derived.",
)


def buffer_law(law: str) -> Stated:
    """The joint law a fixed buffer's declared width family is read under (`tp.program`'s particles sample it)."""
    return Stated("joint buffer law", f"assumed joint buffer law: {law}")


def width_certificate(claim: str, source: str) -> Stated:
    """The premise of a mean's width certificate (`tp.width`): ``claim`` about its width function, from ``source``."""
    return Stated("width certificate", f"`tp.width`: a mean's width limit lies in the identified set of its "
                  f"certificate, {claim} ({source}); the widths only refute it. The set is exact for exact means and "
                  "widened to the sampling box of the contrasts it reads (`KAPPA_SAMPLING_NORMAL`). Supplied, not "
                  "inferred from the widths.")


KAPPA_PARTICLE_BIAS = Stated(
    "kappa particle bias",
    "Uncertified: `tp.kappa` reads E[a], E[b] and kappa (and a paired ratio of two models' kappas) at the finite "
    "virtual width 2V for their width limits; the particle bias between them is not bounded. Its three-width "
    "extrapolation over V/2, V, 2V (`kappa._particle`) is reported as a number, never as a bound: three widths do not "
    "identify the limit (P411; a cubic in 1/V with node values 1, 1, 1 has limit 0.8). A mean whose width limit a "
    "derivation bounds carries that certificate instead (`tp.width`). The bias is the hidden law's population "
    "statistics' (normalisers, attention, conditioning). The limit read is deterministic only where no fixed-size map is "
    "shared across particles: after its own step KDA's f_down has a random rank-d Gram the heads do not average, so "
    "kappa there is the init-averaged E[b] / E[a] over replicas, whose spread does not shrink with V.")

KAPPA_LIMIT_READOUT = Stated(
    "kappa limit readout",
    "`tp.kappa` reads the readout in its width limit (P115 §1.1): an untied Gaussian readout from the growing width to "
    "fixed logits whose init logits vanish, so the held-out residual is r0 = 1/K - e_y and the cross-entropy Hessian "
    "H0 = I/K - 1 1^T/K^2 exactly, b is the Gauss-Newton term fdot^T H0 fdot, and the logits' own curvature r0^T fddot "
    "vanishes in the limit (given, not derived); the tangent lies in the span of the step targets' residuals. The data "
    "law draws targets i.i.d., independently of the inputs. At the model's own width n and vocabulary K the readout's "
    "components outside that span add b_perp = (K - 1 - D) v / (2K) d^2/dc^2 ||z||^2 (z the readout's input, v its "
    "entry variance, D the step's distinct targets: the executed Gauss-Newton and network-curvature K / n pieces, to "
    "first order in the init logits; refereed kappaexact §2). The limit is accurate at K >> n only because these cancel "
    "where z leaves a fixed-radius producer of uniform fixed gain (an eps-free norm; machine eps counts as free: "
    "b_perp = 0); a z affine in the step (a norm's gain under sign: (K - 1 - D) v n eta^2 / K) reads it, any other "
    "refuses. Dropped at finite n: the D in-span directions' own random energy (D / (K - 1 - D) of a gain's b_perp, "
    "findings 2026-11-19), and the readout step's finite-n excess, which closes with width.")

KAPPA_ROUNDING_ESTIMATE = Stated(
    "kappa rounding estimate",
    "`tp.kappa`'s float64 rounding is estimated, not bounded: per entry the larger of the final readout's "
    "`tp.series.ROUNDING` share and sqrt(2) / 2c times the larger of the stencil logits' ECnoise level near the step "
    "(`kappa._noise`, fixed order, pooled, +c only) and their first-order running error (`kappa._Line.running`: "
    "Linnainmaa's u sum |dy / dv| |v| over the recorded tape's nodes and operands, plus u |dy / ds| sum |terms| per "
    "reduction and contraction, at the orders that meet in the width limit, through detached values as the identity, "
    "not a checkpointed replay's nor the sums inside a smooth or fixed linear map, read per entry up to sqrt(N) high; "
    "the logits only, the readout input by ECnoise). The sqrt(2) reads the two ends' rounding as of equal "
    "variance and uncorrelated. A window held in one rounding cell, or a stencil not resolved to `kappa.RESOLUTION`, "
    "refuses. A bound needs certified arithmetic (#451).")

KAPPA_SAMPLING_NORMAL = Stated(
    "kappa sampling normal",
    "`tp.kappa`'s sampling error: the replica means of a and b are within a Student-t quantile (two-sided 0.27%) times "
    "their standard error of their expectations, as if the replicas were normal. Not a finite-sample guarantee: the "
    "replicas are skewed (P115 §10.2), a stratum of exact zeros (held-out rows reading no moved row, `kappa._unread`: "
    "98% of an embedding's replicas at one sequence) makes them far from normal, and the certified empirical-Bernstein "
    "range is vacuous at R = 32 (§10.3).")

RANDOM_BACKWARD_INDEPENDENCE = Stated(
    "random backward independence",
    "The backward product W0^T g of a random init matrix at init is read at its CLT size over fan-out "
    "(claims.LINEAR_BACKWARD_RANDOM): the Z-dot term from g's dependence on W0 neither cancels the CLT term nor "
    "exceeds it by more than a constant (their sums: `summed backward noncancellation`). Lean bounds each "
    "transposed vector, with probability >= 1 - delta, within [1 - eps, 1 + rho + eps] of the CLT size (rho = "
    "fan_out / fan_in of the certified block, d_w its input width) only under claims.TRANSPOSE_EVENT_PROGRAM's "
    "ordering (one pass: not across steps, a tied embedding or checkpointing) and width condition d_w >= 64 (1 + rho) "
    "(cap ln 9 + ln(4 |Wc| / delta)) / eps^2 (|Wc| certified matrices; cap: W0's matrix-vector uses per direction, "
    "batch x seq at least), so at least 64 ln 9 (1 + rho) cap / eps^2, unsatisfiable at realistic widths; reading the "
    "engine's pass as such a program is not formalised. A fan ratio growing with width has only the operator-norm "
    "upper bound (claims.PROPAGATION_SPLIT). Out of order a square W0 can cancel it or exceed 1 + rho (P51 6.1; "
    "measured: tests/test_transpose_bounds.py, tests/test_backward_chronology.py). Stated where `backward_scale` does "
    "not certify its source at one snapshot (Q = its per-step uses), in any order; where it does, only the coefficient "
    "(`product scale coefficient`). At training gradient scale: `trained random backward independence`.",
    special_cases=("netsor_transpose_master_theorem", "netsor_transpose_zdot", "propagation_zdot",
                   "transpose_sandwich_limit", "transpose_event_program"),
    trained=TRAINED_RANDOM_BACKWARD_INDEPENDENCE,
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)

BACKWARD_CLT_CONSTANT = Stated(
    "backward CLT constant",
    "At init a random linear map's transposed read has mean square exactly k^2 sigma^2 fan-out ms(g), "
    "not merely within a constant (`Linear.first_step`). Measured, not proved (`tests/test_backward_chronology.py`): "
    "the ratio to this CLT value exceeds 1 for the ordered tanh head, and the identity head's chi^2_{m + n - 1} law "
    "puts it at 1 + rho in the width limit; the exponent-level init reading does not imply equality.",
)

GAUSSIAN_BACKWARD_LAW = Stated(
    "gaussian backward law",
    "A formed gradient read as a Gaussian law in a step constant (a Gaussian's E|x| and kurtosis; "
    "`step_constants.gaussian_read`): W^T g, a sum over features, keys or copies, a softmax's or a rotation's "
    "backward. The claims give its second moment only; claims.TRANSPOSE_EVENT_PROGRAM gives no law.",
)

REPEATED_SELECTION = Stated(
    "repeated selection",
    "For a fixed position table with repeats, the energy after scattering is at least c times the incoming "
    "gradient energy, for some c > 0 independent of the scaling axes (energy is the sum of squared entries). "
    "Same-sign gradients within each fibre suffice with c = 1. This attains the scatter backward's exponent "
    "together with the fixed-multiplicity upper bound.",
    consequence=("reshape_backward_repeated",),
)

NONEMPTY_SELECTION = Stated(
    "nonempty selection",
    "A position selection that some small extent empties (a slice dropping a fixed prefix or suffix) keeps at least "
    "one entry at the base build and at every executed extent: the graph declares no base extent to check it against "
    "(a declared one is checked, `reshape._effective_selection`; the executor refuses an empty output).")

POOL_KEEPS_A_BLOCK = Stated(
    "pool keeps a block",
    "A softmax pool whose block r has no fixed extent (it grows along a scaling axis) keeps at least one block at "
    "every executed extent, r <= T: floor(T / r) >= 1 follows from no count of positions, and what is read past the "
    "pool rests on it (`index_maps.IndexMap.kept`; the executor refuses an empty pool, `pool.blocks`).")

SELECTION_ENERGY = Stated(
    "selection energy",
    "For a reshape selection, the energy of the selected entries, counting copies, is at least c times the "
    "whole input energy, with c > 0 uniform in the scaling family. This applies separately to the activation "
    "and to its change when read. Energy is the sum of squared entries.",
    consequence=("reshape_selection",),
)

CONCAT_SLICE_COUNTS = Stated(
    "concat slice counts",
    "Every concatenation part whose gradient scale is read contains at least one entry and at least a fixed "
    "positive fraction of the executed output entries across the scaling family.",
    consequence=("concat_backward_slice",),
)

CONCAT_PART_ENERGY = Stated(
    "concat part energy",
    "Each concatenation part whose gradient scale is read gets a slice of the cotangent whose mean square is at least "
    "c times the whole cotangent's, with c > 0 uniform in the scaling family (alike rows, as a reader contracting the "
    "joined axis against a random weight gives at init; along training it is stated, not derived).",
    consequence=("concat_backward_slice", "concat_backward_scatter"),
)

CONCAT_SCATTER_COUNTS = Stated(
    "concat scatter counts",
    "For each part, the executed maximum copy multiplicity times the whole output count divided by the original "
    "part count is bounded by a uniform positive constant times the power read as its concat gain count.",
    consequence=("concat_backward_scatter",),
)

UNDERIVED_DEPTH_SUM = Stated(
    "underived depth sum",
    "a history stream's update keeps no depth sum of its writes (a renormalised stream, `Primitive.depth_share`), so a "
    "read of it whose scale the loss ignores has its own parameter's gradient read at the stream's state, where it "
    "sees only the writes: not derived.",
)

UNCORRELATED_COPY_GRADIENTS = Stated(
    "uncorrelated copy gradients",
    "Copies' gradients that a random weight or data separates, and a readout reads (their mean zero at init, "
    "`provenance.copy_sums`), are read pairwise uncorrelated, so their sum is K s^2. Identical copies are derived "
    "coherent, K^2 s^2 (the Cauchy-Schwarz bound, attained), and do not rest on it; separated ones no readout reads "
    "are read coherent, a stated upper bound (an expand's), or with their mean (a broadcast parameter's).",
    consequence=("broadcast_backward_sum", "gain_param_gradient", "convex_mean_plus_noise"),
)

BACKWARD_ALIGNMENT = Stated(
    "backward alignment",
    "A grown weight part's W^T g is read with the update's declared structure acting on the backward signal g as it "
    "acts on its tested input, the fans swapped (claims.LINEAR_BACKWARD_ALIGNED). It fails if the update's output "
    "side does not relate to g as its input side relates to the tested input.",
)

MULTIPLIER_SCALE_BOUNDS = Stated(
    "multiplier scale bounds",
    "For every vector to which the multiplier exponent sigma is applied (activations, input changes and "
    "backward gradients), its entrywise multiplier w satisfies c N^(2 sigma) <= w_i^2 <= C N^(2 sigma), "
    "with 0 < c <= C < infinity independent of coordinate and scale N. These bounds give the claimed "
    "two-sided RMS scale. The multiplier's own RMS does not establish them: zeros can erase a vector's "
    "support. Stated for learned gains, loaded tables, and a zero or non-finite factor or recorded entry; a "
    "constant or derived factor times nonzero finite recorded entries meets them by construction (`Scale.stated`).",
    consequence=("gain_forward", "gain_backward"),
)

CONTRACT_FORWARD_PRODUCT_LAW = Stated(
    "contraction forward product law",
    "At init, the contraction rows have a joint representation A(x, p), B(x, w) with measurable coordinates, "
    "where the common input x and the two sources p and w are mutually independent. All dependence between the "
    "rows runs through x. Noncoherent sign parity does not establish it. Derived where each operand's own weights "
    "(off their common upstream, unknown at init) are random draws independent of their inputs and of the other "
    "operand (`contract._distinct_sources`); stated elsewhere.",
    consequence=("contract_init_forward",),
)

WEIGHTS_APART = Stated(
    "weights independent of the values' noise",
    "an average's weights (attention's probabilities, a softmax pooling's) are read as fixed given its values' noise "
    "(claims.ATTEND_MEAN_PLUS_NOISE, CONVEX_MEAN_PLUS_NOISE): the values are centred given the weights. Derived where "
    "the values are odd under a law-preserving flip of a draw the weights are independent of "
    "(`measurable.values_drawn_apart`); stated elsewhere, as where one tensor is both the keys and the values. Their "
    "cross moments over positions given the weights (a shared input's Gram and norms) are the value independence "
    "premise's. Not read where the average is read coherent (`coherent averages`)",
    consequence=("attend_mean_plus_noise", "convex_mean_plus_noise"))

CONTRACT_FORWARD_MOMENTS = Stated(
    "contraction forward moments",
    "Given each common input x, both contraction rows are in L2, the first row has second-moment matrix "
    "sa(x)^2 I, and the second row's second-moment trace is d sb(x)^2. The product sa^2 sb^2 is integrable. "
    "For the exponent reading, sa(x)^2 and sb(x)^2 have positive lower and finite upper bounds uniform in x, "
    "of orders N^(2a) and N^(2b) with constants independent of N. Marginal RMS scales alone imply neither "
    "these conditional moments nor these two-sided bounds. The engine leaves these premises stated.",
    consequence=("contract_init_forward",),
)

CONTRACT_GRADIENT_INDEPENDENCE = Stated(
    "gradient independence",
    "a contraction's score gradient dS is independent of its operands' noise, and their common part is repeated "
    "content (the init reading's beta); keys and values from one width-D input add T_eff / D to dq's mean square "
    "(T_eff = (1 - sum p^2)^2 / sum p^2), off under gradient_scale=INIT by (T_eff / D)^1/2 once T_eff > D: SGD lr "
    "overstated, Adam / Muon eps understated",
    consequence=("contract_backward_keys", "contract_backward_queries"))

COEFFICIENT_GRADIENT_INDEPENDENCE = Stated(
    "coefficient-gradient independence",
    "the gradient of a coefficient (a mix weight, a multi-stream mixing or write entry, an attention probability, a "
    "routing weight), a sum over a growing number of coordinates, is read with the output gradient fixed, independent "
    "of the noise of the vector it multiplies; in training the two are correlated, which the aligned (training) "
    "reading takes as complete alignment",
    consequence=("coefficient_gradient", "attend_backward_probs"))

SGD_PEAK = Stated(
    "sgd sized by its largest gradient",
    "a step linear in the gradient is sized by its run's peak gradient P (`onset.peak_gradients`, "
    "`ParamResult.grad_peak`): the largest of its training-scale gradient and every step's in both brackets of the "
    "onset recurrence, so no step exceeds its derived update. Where P exceeds the training-scale gradient (a "
    "normaliser dividing by an activation that has not grown yet), the trained step is below the update mu the "
    "derivation reads as attained (nondegeneracy, attained changes read as lower bounds) by their ratio. Also stated "
    "where the readings rest on a premise (`provenance.gradient_premises`): if it fails, another step may set the peak")

# decided, never stated (`Derivation.decided`): the steps before a peak-sized step is attained (`solve._peak_onset`)
PEAK_STEP_ONSET = Stated(
    "gradient-linear step onset",
    "a step linear in the gradient sized at its run's peak P is short of its derived update at step k by (G_k / P)^e: "
    "exact at step 1 (its gradient is the init state's), at most by the smaller bracket's after (`onset.Orders.lower`, "
    "aligned; under the non-cancellation the recurrence reads); derived where it is 1 at every step, bounded otherwise "
    "(a refused or cut recurrence leaves the derivation unsettled: `onset.peak_gradients`)")

INIT_SIZED_STEP = Stated(
    "step sized at the init gradient",
    "under `GradientScale.INIT` a step linear in the gradient is sized by its init-scale gradient; where the "
    "training-scale gradient of the same parameterization exceeds it on some ray (or does not settle, or the two "
    "readings rest on a premise: `provenance.gradient_premises`), the same lr over-steps the derived update by their "
    "ratio once training grows the gradient: the rules hold only before then")

EPS_DAMPED_ONSET = Stated(
    "eps-damped onset",
    "a step's eps is sized at the smallest gradient of its run (both gradient scales; where eps is per entry its row "
    "slices', also at each step of the split graph; each step of the onset recurrence: `solve.size_eps`), so it damps "
    "no step; stated where it may still damp one: a reading is refused, not settled or exactly zero, a falling step "
    "keeps eps at its sizing gradient (`calculus.FALLING_STEP`), a concat's column blocks it reads are not read, or a "
    "step still damped lowers another's gradient below its eps. There the derived update is reached only once the "
    "gradient grows back, which is not derived (a closed loop of damped steps stays damped at every fixed step in the "
    "Tensor Programs limit)")

EPS_UPPER_READING = Stated(
    "eps on an upper-only reading",
    "a step's eps is sized at the smallest gradient reading of its run (`solve.size_eps`), which needs, at each state "
    "the run reads (`solve.EpsState`: a gradient scale, a copy, a row slice, an onset step of either bracket, the "
    "damped recurrence's too), that state's own reading the gradient never falls below: attained or a lower bound "
    "(`bound_types.SIZING`). Stated where some state is read only by upper bounds (`grad_reading.GradReading`: no "
    "path both placed and attained reaches its order, `assumptions.Cause`): there the gradient may fall below eps, "
    "which then damps the step below its derived update by an amount the derivation does not size")

UPPER_ONLY_EPS = Stated(
    "upper-only eps",
    "a step's eps is sized on a gradient read only as an upper bound, a sum of equal-order terms that can cancel "
    "(`solve.cancelling_reasons`): the eps may damp the step below its undamped size, so its update row is an upper "
    "bound (an excess, which a weakening damping explains, undetermined) and no row checks the derived eps exponent")

UNCROSSED_DAMPING = Stated(
    "uncrossed damping",
    "an eps outgrowing the gradient it damps damps more at each larger build over the tested ratios, so it lowers the "
    "update's slope, never raises it")

EPS_BELOW_TRAINED_GRADIENT = Stated(
    "eps below the trained gradient",
    "an eps sized at an onset reading below the trained gradient (`solve.size_eps`) falls relative to it along width: "
    "once the gradient grows to its trained order e_trained, eps's share of the damped quantity falls as "
    "n^(e_min - e_trained) (e_min: the smallest reading's), so a base eps tuned where it matters (in training) does "
    "not transfer, a stated departure from eps tracking the quantity it is added to; and a premise reading eps "
    "against the gradient (above the arithmetic's roundoff, below a cancellation residue) holds only up to a width "
    "ratio, which is not derived")

ONSET_EPS_SCHEDULE = Stated(
    "onset eps under the batch law",
    "an eps sized at an onset reading below the trained gradient takes the training noise's batch / duration factor "
    "(`sde`); the first gradients it sits at may be dominated by their mean, whose batch law differs: not derived")

UNIT_LOSS_GRADIENT = Stated(
    "unit loss gradient per entry",
    "the loss's derivative per entry of its growing input, before the reduction `Graph.loss` declares, is Theta(1); "
    "cross-entropy over a scaled class dim is RMS classes^-1/2 (l1 at most 2)")

AUXILIARY_SELECTOR_OBJECTIVE = Stated(
    "auxiliary selector objective",
    "Every loss input gets a unit seed per entry before averaging. A selector gets its gradient from its own "
    "objective. Cross-entropy with a visibility-conditioned, parameter-independent target reads at that scale "
    "for fixed visible counts with nonzero gradient. FAILED flags a singleton, growing or unknown visible count. "
    "KL to detached attention weights has the same order at fixed counts for nondegenerate error, with different "
    "first-step constants.")

VALUES_GRADIENT_INDEPENDENCE = Stated(
    "values-gradient independence",
    "a weighted sum of gradients sum_k w_k g_k over a growing number of them (the values' over a mix's targets or "
    "attention's queries, a sink logit's over the keys) is read with the gradients independent of the weights at init "
    "(attention: a common part per value_independence) and completely aligned with them in training",
    consequence=("attend_backward_values", "convex_mean_plus_noise"))

ALIGNED_MEMBERS = Stated(
    "aligned members",
    "the row blocks of a weight's grown part that receive a gradient (a broadcast group's members, a routed output's "
    "blocks) act on it along the shared input's past directions, so their contributions to the input's gradient are "
    "aligned (a coherent sum over the active blocks, claims.SPARSE_ALIGNED_SUM attained); blocks trained on unrelated "
    "inputs would add incoherently")

WEIGHTED_PRODUCT_MOMENT = Stated(
    "weighted product moment bound",
    "the coherent weighted sum reads the products' mean square at most at the product of the operands' "
    "squared scales. An entrywise weight bound at its read scale suffices, even for dependent weights and values; "
    "otherwise the mixed second moment needs its own bound",
    consequence=("weighted_sum_coherent",))

SUM_TERM_MOMENTS = Stated(
    "sum term moments",
    "A sum a rule reads over a count (`claims.core.read_under`) is read at its terms' scales, mean squares being "
    "expectations over the law. Each term's mean square is at most a constant times the product of its factors' mean "
    "squares. Where the reading is attained it is also at least such a constant times that product, and the terms do "
    "not cancel: the sum's mean square is at least a constant times the sum of the terms' mean squares. Independent "
    "factors and independent mean-zero terms meet it; dependent ones need not: a gradient built from the operand it "
    "multiplies (dS's kurtosis growing as attention sharpens, or dS concentrating on heavy-tailed key channels), an "
    "update's output side against the backward signal. This part binds at every count. What the terms' correlations do "
    "to the count's exponent is the counted premise's own and binds only where the count grows.",
    consequence=("contract_backward_keys", "contract_backward_queries", "linear_backward_aligned"))

PER_BLOCK_ACTION = Stated(
    "per-block grown action",
    "a grown part's backward on a gradient supported on k of its N row blocks is read block by block: each active "
    "block's grown rows act on its own gradient as an update with the fans swapped (`linear.routed_grown`). For a flat "
    "(Muon) update this is (N / k)^1/2 below the whole matrix's spectral bound: its top singular directions are taken "
    "to spread over every block, so a gradient on k of them overlaps them by (k / N)^1/2. A later step's gradient on "
    "the same rows can exceed this spread reading, an open under-read (`polar router rows`).")

DEPTH_COHERENCE = Stated(
    "depth coherence policy",
    "Untied PROP is read independently over depth: assumes a depth-uniform init-map prefix bound (HDEPTH) and each "
    "block's branch orthogonal to its incoming stream at init (HORTH); a sign-flip symmetric init map given history "
    "gives both. For the gain-free pre-norm ReLU MLP, HDEPTH also follows for any history with the alpha = 1/2 "
    "gains and a bounded input from an init-only dyadic Hoelder bound of the blocks' init maps with a constant of "
    "bounded twelfth moment (`hdepth_of_flow`); that init-only bound holds at jointly iid Gaussian block init with "
    "eps > 0, k^2 L, m/n and n (kf sd)^2 = O(1), and HORTH holds at jointly iid Gaussian init independent of the "
    "input (`prenorm_adam_trained_alpha_half_gauss`, which derives both): there only the `PNBase0` premises (an input "
    "bounded at every draw, a fixed number of Adam steps), the joint Gaussian init law and measurability remain; the "
    "event holds with probability -> 1 only where L (9 e^-8)^(n + m) -> 0; upper bounds, exponents only (constant "
    "e^(O(1/eps)), growing with the step count). The changes the blocks' updates build are summed as `trained "
    "depth coherence` states.",
    special_cases=("prenorm_hdepth_from_symmetry", "prenorm_transformer_alpha_half_sym_prefix",
                   "prenorm_adam_trained_alpha_half_gauss"),
)

TRAINED_DEPTH_COHERENCE = Stated(
    "trained depth coherence",
    "For each residual stream, at the tuning horizon T, the blocks' accumulated writes U_l (each depth unit's whole "
    "write, init writes included, in the stream metric before the final norm) have a Gram ratio rho_T (Q_T = "
    "sum_l ||U_l||^2 (1 + (L - 1) rho_T)) bounded below uniformly in L. Then L of them add as L and alpha + gamma = 1 "
    "(alpha = 1 at gamma = 0), the gradients their transposed grown maps carry back alike; the coherent sum is also a "
    "proven upper bound whatever rho_T (claims.RESIDUAL_DEPTH_SUMS (2)). This is the L >> L* asymptote, "
    "L* = (1 - rho_T) / rho_T, which init, graph and optimizer do not determine; at a run-asserted rho_T the "
    "finite-depth factor is `depth_law`'s. A per-step coherence of the updates is a different quantity.")

ASSERTED_DEPTH_COHERENCE = Stated(
    "asserted depth coherence",
    "The user asserts the blocks' update-built changes add over depth as `Assumptions.depth_coherence` reads them "
    "(independent, or a Gram ratio ~ L^-beta: L of them add as L^(1 - beta/2)) in place of `trained depth "
    "coherence`; the coherent sum's proven upper bound no longer covers the reading.")

BUILT_READ_COHERENCE = Stated(
    "built read coherence",
    "a tensor every block reads into a per-block gate zero at init (through no random parameter) gets from each block "
    "the gate's grown part acting on its gradient, a self-product of what the gate's updates read with coefficient "
    "<phi(g_t), g> > 0 (backward alignment): it adds over depth as the trained reads do (L under aligned depth "
    "coherence, not sqrt L), at the init scale too",
)

RANDOM_READER_CLT = Stated(
    "random reader before a zero gate",
    "a tensor every block reads into a zero gate past a random parameter keeps the CLT depth reading at init (sqrt L), "
    "not derived: the self-product's common part (e.g. W^T W c ~ c) may make it coherent as L grows, and eps sized at "
    "it then reads up to L^-1/2 low (it damps no step, but does not transfer)",
)

GROWN_MAP_ATTAINMENT = Stated(
    "grown-map attainment",
    "Nondegeneracy and non-laziness read the coherent grown-map (PROP_GROWN) depth sum as attained: the blocks' "
    "writes do not cancel.",
)

GROWN_MAP_NEAR_IDENTITY = Stated(
    "grown-map near identity",
    "For one K over every depth L and block l, on one common event, the grown map has ||A_l^(L) - I|| <= K / L "
    "(claims.FORCED_RESPONSE_NEAR_IDENTITY at p = -1); a multi-stream residual requires the same, its transport being "
    "nonexpansive in l1, up to the stream count (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT; the e^K bound by discrete "
    "Gronwall is not formalised), and does not supply it (an exact consensus mix still compounds (1 + a)^L). The engine "
    "checks only a block's tested change against L^-1, which does not bound the sandwiched gate term W2^0 (D - D0) "
    "W1^0, the init factors or each update's operator (`grown update operator`); claims.GROWN_STEP_CERTIFICATE's "
    "sufficient budgets (first layer 1 / (L sqrt(h))) are not checked. Under a user-asserted fractional depth "
    "coherence the per-block deviation is L^-(1 - beta/2), outside the claim, and the check is not applied. An update "
    "without the applied check states `grown response unchecked`.",
    consequence=("forced_response_near_identity",),
    special_cases=("grown_depth_certificate", "grown_step_certificate", "grown_block_jacobian"),
)

# decided, never stated (`Derivation.decided`): a grown map's update operator certified at its tested gain, or refuted
GROWN_UPDATE_OPERATOR = Stated(
    "grown update operator",
    "A grown map's update RMS operator norm is within a constant of its tested gain: the per-matrix part of `grown-map "
    "near identity`, decided per use (`solve._decide_grown_operators`) or stated by structure (below).")

# The update-operator part of `GROWN_MAP_NEAR_IDENTITY`, per update structure (`rules.grown_operator`)
SIGN_UPDATE_OPERATOR = Stated(
    "grown update operator: sign",
    "A sign-like update's RMS operator norm is within a constant of its tested gain n / sqrt(t), t = min(P_eff, n). In "
    "the Gaussian sign model (S_ij = sign(g_i^T Lambda^1/2 h_j), iid Gaussian g_i, h_j, Lambda != 0) a theorem (not "
    "formalised) gives, with probability >= 1 - 6 exp(-min(m, n) / (128 pi^2)), F / (64 pi^1.5) <= ||S||_op <= 512 F, "
    "F = max(sqrt(m n / P_*), sqrt(m) + sqrt(n)), P_* <= P_eff the best-direction coherence; so this needs t = O(P_*) "
    "and t = O(fan_out), and tested positions do not certify it. That event is per matrix, not the common one over "
    "depths `grown-map near identity` assumes.",
    special_cases=("normalized_update_operator",),
)

INDEPENDENT_UPDATE_OPERATOR = Stated(
    "grown update operator: independent",
    "An independent update's RMS operator norm is within a constant of its tested gain sqrt(n): for iid Rademacher or "
    "normalised Gaussian entries it is sqrt(n) (1 + sqrt(n / m)) (1 + o_P(1)) as sqrt(m) + sqrt(n) -> infinity, "
    "uniformly in the aspect ratio (Bai-Yin, not formalised; a distributional limit, not a samplewise bound nor the "
    "common event over depths `grown-map near identity` assumes), so this needs fan_in = O(fan_out); entries drawn iid "
    "and then normalised can be heavy-tailed and outgrow it.",
    special_cases=("normalized_update_operator",),
)

# The parts of an executed step outside its transform's (`solve._descriptor_operators` states them)
RETRACTED_UPDATE_OPERATOR = Stated(
    "grown update operator: retraction",
    "A constrained step's executed change adds its retraction's term (a sphere's: a multiple of W), whose RMS operator "
    "is assumed within the transform's tested gain: along a spectrally coherent W it can exceed it by ~sqrt(n). "
    "A raw sphere also needs its iterates to stay on the fixed-radius set; the executed zero-vector handling does not "
    "establish this invariant. A raw Stiefel step also needs equal singular values at the previous iterate; "
    "post-step coordinate scaling can break this invariant even when the stored radius is reset to its new norm.")

DECAYED_UPDATE_OPERATOR = Stated(
    "grown update operator: decay",
    "Decoupled weight decay adds -lr wd W to the step; its RMS operator lr wd ||W||_R is assumed within the "
    "transform's tested gain. The engine's lr wd = Theta(1) sizes it by the init, not the update (~sqrt(L) over an "
    "update at depth L), and a spectrally coherent W (||W||_op ~ ||W||_F) adds ~sqrt(n).")

FRACTIONAL_UPDATE_OPERATOR = Stated(
    "grown update operator: fractional coherence",
    "An update read with a fractional coherence has its RMS operator norm within a constant of its tested gain (only "
    "the bounds max(sqrt(n), n / sqrt(m)) <= ||U||_R <= n are proved).",
    special_cases=("normalized_update_operator",),
)

# Exact arithmetic (`copies.exact_copies`, `solve.derive_for`). A zero that is a product with an exact zero (the zero-init
# deadlock, claim `zero_gradient_fixed_point`) needs no exact-cancellation or exact-copies assumption, only the finiteness
# and eps condition stated here.
ZERO_PRODUCTS = Stated(
    "exact zero products",
    "A gradient that is identically zero because a zero-initialised parameter multiplies it (`onset`: the exact "
    "saddle `DegenerateInit`, and the steps before a zero-init's dependents first move) stays exactly 0 under any "
    "rounding, summation order or stochastic rounding, but only while every value is finite (inf * 0 = NaN) and no "
    "eps vanishes in the state dtype (0 / 0 = NaN, `compounding.vanishes`); otherwise the executed state is NaN, not "
    "the saddle. A damped step on it is then exactly 0 / (0 + eps) = 0: no rounding noise for the damping to "
    "suppress. With L2 coupled into a normalised step, lambda W alone reaches the normaliser: a full step from step 1 "
    "(`Optimizer.steps_at_zero_gradient`, where lambda is declared), finite only while eps or (lambda W)^2 does not "
    "vanish in the state dtype.")

EXACT_CANCELLATION = Stated(
    "exact cancellation",
    "A gradient the loss's invariance makes zero in some block of a stream (`onset.block_null`) cancels only in "
    "exact arithmetic: in floats it is a ~u rounding residue, which a scale-invariant update (sign, Lion, Muon; Adam "
    "with eps below it) makes a full-size step. Stated only under an update not linear in the gradient "
    "(`Optimizer.gradient_linear`); a linear one moves it by ~u lr. One ignored at every step is not stepped "
    "(`LOSS_INVARIANT_PARAMETER`).")

CROSS_ENTROPY_SHIFT = Stated(
    "shift-invariant loss",
    "The loss is the cross-entropy over a loss input's one feature dim (its classes) or, for a pairwise one, over its "
    "keys (`validate._objective`), so it ignores a shift the same at every class (key): logsumexp. A parameter whose "
    "gradient is zero only through that shift is live under another loss (MSE, BCE, a z-loss).")

LOSS_INVARIANT_PARAMETER = Stated(
    "loss-invariant parameter",
    "The gradient is identically zero wherever defined (`onset.invariant_params`: a key bias before a softmax, a "
    "shift the same at every position reaching a per-feature centring over batch / positions (BatchNorm), a one-entry "
    "gain before a normaliser, a router before normalised top-1 weights: there only locally, a finite move "
    "re-selects), up to rounding, so the parameter is not stepped (no lr, eps, decay or beta clocks; one zero at init "
    "stays zero, its op dropped): decay would shrink it, and a scale-invariant step would make the rounding residue "
    "full-size (`exact cancellation`).")

GAUSSIAN_GATE_SEEDS = Stated(
    "Gaussian gate seeds",
    "Gate 1a.1's per-seed coordinates (RMS^power off the law, mapped by the pilot's fixed M) are i.i.d. Gaussian and "
    "independent of the pilot, so n times the Hotelling form of zbar off the true mean's line (`claims.PROJECTED_FORM`; "
    "zbar itself for an exact law) has the central T^2(p, n - 1) law and the lack-of-fit level is at most its share; "
    "RMS^power is positive, so the law is an approximation the level rests on. Likewise each gated row's y = RMS^q "
    "(q its law power, 1 on a row no crossover reaches) is jointly Gaussian across widths, so each decay "
    "bound's contrast (`claims.DECAY_CONTRAST_NULL`, both sides) has its Student-t level on H_slow's boundary; a "
    "skewed y whose spread shrinks with width (few uses per step) inflates that level (simulated: up to 4x at 30 % "
    "CV, n = 6-24): both bounds' levels are calibrated at the design's measured per-seed law before any gate seed.",
    consequence=("two_cone_level", "certified_rejection_level", "exact_law_level", "decay_contrast_null"))

GAUSSIAN_DRIFT_SEEDS = Stated(
    "Gaussian drift seeds",
    "Gate 2.1's compared seeds' latent finite losses (a diverged run's loss missing, whatever made it diverge) are "
    "i.i.d. Gaussian and independent of seed 1: each t cut has its Student-t level at a null point, and each seed's "
    "contrast there is positive with probability at most 1/2, independently (`claims.DRIFT_LEVEL`, "
    "`claims.SIGN_TAIL_DOMINATION`); the losses are not Gaussian, so the level rests on this approximation.",
    consequence=("drift_level", "sign_tail_domination", "sign_reach_level"))

GRADIENT_CUT_PARAMETER = Stated(
    "gradient-cut parameter",
    "Every gradient path from the loss is cut or passes a use or tensor the loss is invariant to, some the latter "
    "(`onset.gradient_free`): the gradient is zero only in exact arithmetic, so the parameter is not stepped (no lr, "
    "eps, decay or beta clocks; no step reads the float residue) and keeps its init.")

UNREACHED_PARAMETER = Stated(
    "unreached parameter",
    "No loss or returned tensor is computed from this parameter: no gradient, no rule. It is left out of the "
    "optimizer, gets no multiplier and keeps the module's own init.")

UNIT_BASE_RATIOS = Stated(
    "unit base ratios",
    "Executed as unit scaling (`UnitInit`): stored entries start at unit scale (the module's own init std is not "
    "read), each use's forward multiplier carries its base gain a (`Primitive.base_gain`) and unit scaling's op "
    "constants (computed at one sequence length and init law, and fixed there), and one base lr, eps and weight "
    "decay serve every group. Against the muP rendering this fixes the k - 1 per-group base ratios (a group's lr in "
    "effective-weight units proportional to a, its eps to 1 / a): a choice of O(1) constants, not derived.")

EXACT_COPIES = Stated(
    "bitwise copies",
    "Tensors computed from identical copies (`copies.computed`) are read as identical copies at every step. Executed, "
    "they stay bitwise identical only if every copy is computed by the same operations in the same order: "
    "nondeterministic reduction order (GPU atomics), stochastic rounding, or a kernel whose summation order depends "
    "on the copy's position makes them differ by ~u, a seed that an unstable symmetric state amplifies. Determinism "
    "is not permutation-equivariance, and is kernel-dependent: measured on MKL AVX512 CPU kernels, identical rows "
    "and columns stayed identical at every probed shape while a weight gradient over identical neurons broke at "
    "tile remainders; under MKL AVX2 / SSE4_2 some forward products broke too.")

# Seeded escape (`seeded`): the rounding seed and the saddle it grows from.
ROUNDING_POSITION = Stated(
    "uniform rounding position",
    "Each rounded result sits uniformly within its rounding interval, its significand is log-uniform (Benford), and "
    "the errors of different operations are independent (for two summation orders an upper estimate).")

PAIR_SADDLE = Stated(
    "pair saddle",
    "Both factors are linear in their parameter, the right one also in its path input, and the path between them is "
    "frozen (`seeded.pair_path` checks this from the graph); the state is a fixed point of the symmetric dynamics whose unstable mode is the "
    "copies' zero-sum difference, contracted by the right factor, so the mode Hessian is [[H_LL, C^T], [C, 0]] "
    "(`seeded.blocks`) with one scalar diagonal in the step: both factors share beta1 and the decoupled decay lr wd "
    "(heavy ball, `seeded.momentum_log_growth`); the base point escapes (x0 > (1 - beta0) lr0 wd0, a base-constant "
    "condition the theory leaves open, and which the curvature's sign moves); the top singular pair of the cross "
    "block is aligned (LLN) and spread evenly over both factors' entries; the second derivatives are task "
    "statistics, fixed in batch and duration.")

PATH_CURVATURE = Stated(
    "path curvature",
    "An op between the pair's factors that is not linear in its path input moves its Jacobian, per step, by at most "
    "that input's relative change (a second derivative O(1) at the input's trained scale; at an activation kink, a "
    "bounded input density there, whose population term is of that order, while a finite batch off its kinks has "
    "none); its sign and size are task statistics, so lambda's exponent is determined only where this block is at "
    "most the cross block.")

# What reads a parameter's declared gradient support (full, or a lookup's columns) rests on (`param_geometry`).
DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE = Stated(
    "dense gradient support beyond the sample",
    "Every coordinate of the parameter's gradient (for a column lookup, every coordinate of the columns it reads) "
    "receives signal on the user's data and at every size: the data's inputs have no always-zero coordinate, and no "
    "coordinate of what its declared applications pair it with is structurally zero (the input a weight or gain "
    "multiplies; for an offset such as a bias or a sink logit, the backward signal at the entries it is added to) "
    "beyond the base build, and its outputs' downstream reads cover every coordinate. Not derived: that needs "
    "per-coordinate structural zeros of the inputs and of the downstream reads (`Primitive.gradient_support` reads "
    "neither). Read by the entrywise batch law, the whole-tensor range rows and compounding's flush and eps onsets.")
DENSE_GRADIENT_SUPPORT = Stated(
    "dense gradient support",
    "at init on the base build, no coordinate of the parameter's gradient (for a column lookup, of the columns its "
    "ids reach) is structurally zero through the graph: on inputs with no exactly zero entry, each is nonzero beyond "
    "its rounding at some seed.",
    check="dense_gradient_support",
    remainder=DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE)

# Compounding rounding bias of stored low-precision states (`compounding`).
GAUSSIAN_GRADIENT_ENTRIES = Stated(
    "Gaussian gradient entries",
    "Each gradient entry is a centred Gaussian of the stated variance, independent across steps and across the entries "
    "one second-moment statistic adds (`ratchet_drift`, `flushed_fraction`).")

MEAN_FIELD_RATCHET = Stated(
    "mean-field ratchet",
    "One entry's v follows its expected one-step rise from a grid point (`ratchet_path`); the spread of v across "
    "entries of one variance and its off-grid mean are not modelled.")

GAUSSIAN_WEIGHTS = Stated(
    "Gaussian weight entries at init scale",
    "Weight entries are centred Gaussians at the rule's init RMS: the updates have not moved them off it "
    "(`update_bias`, the update condition of `exponents`).")

STRUCTURED_STEP = Stated(
    "structured step",
    "An entry's step keeps its value (and sign) across steps, as a sign-like or normalised step of a steady gradient "
    "does; noise in it dithers the rounding (`rounded_mean`).")

MEAN_FIELD_SUM = Stated(
    "mean-field sum",
    "A stored sum follows its expected realised increment at the spacing of its mean (`accumulation_path`); its "
    "spread across entries of one increment law is not modelled.")

BUILT_DERIVATIVE_ORDER = Stated(
    "built gradients are first order",
    "Built gradient terms are first order in the perturbation: the expansion point has a nonvanishing first "
    "derivative along every built path (generic operating point).",
)

MOMENTUM_NONCANCELLATION = Stated(
    "momentum numerator noncancellation",
    "The leading exponent of the filtered gradient numerator is the largest exponent in its history; leading "
    "coefficients of different steps do not cancel.",
)

PRODUCT_CHANGE_MOMENTS = Stated(
    "product change moments",
    "Each product tensor in a change (da b, a db, da db) has mean square within uniform constant factors of the "
    "product of the factor mean squares the rule reads. Concentrated factors can exceed the upper bound, and a "
    "gate can suppress a change below the lower bound. For summed products this premise concerns the actual "
    "summands, including any selection and shared axes such as batch.",
    consequence=("mul_delta",),
)

def bounded_input_range(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation's input whose entries the graph bounds (`primitives.base.entry_tail`); ``claims``: its
    forward, Lipschitz and backward claims (`primitives.act.range_claims`)."""
    return Stated(
        f"bounded input range at {op}",
        f"{op} is {fn}, whose claims ({', '.join(claims)}) hold on a bounded input range |x| <= M. The graph bounds "
        "its "
        "input's entries at init (`primitives.base.entry_tail`, derived in Python, not formalised in Lean), with M = "
        "O(1) on every axis, taken to persist through training (a cap holds it at every step). M is the Lipschitz "
        "certificate's max-norm bound of the input; that certificate refuses a constant M reaching the activation's "
        "overflow at the execution dtype (exp: 88.72 in float32, 11.09 in float16), while the derived exponents, which "
        "read no constant, still hold M = O(1).",
        consequence=claims)


def positive_input_floor(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """A floored activation's input (`Activation.floored`) whose entries the graph bounds below by a positive constant
    (`primitives.base.entry_floor`); ``claims``: its forward, Lipschitz and backward claims."""
    return Stated(
        f"positive input floor at {op}",
        f"{op} is {fn}, whose claims ({', '.join(claims)}) hold on inputs at least a positive m. The graph floors its "
        "input's entries at every size and step (`primitives.base.entry_floor`, e.g. var + eps), with m fixed by the "
        "graph but not derived.",
        consequence=claims)


def nonpositive_input(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation's input the graph bounds above by 0 at every step (`primitives.base.entry_ceiling`) but
    not in range; ``claims``: its claims on a nonpositive input (`Activation.nonpositive`), which its rules
    cite there."""
    return Stated(
        f"nonpositive input at {op}",
        f"{op} is {fn} of an input whose entries the graph's structure keeps <= 0 at every size and step "
        "(`primitives.base.entry_ceiling`, derived in Python, not formalised in Lean: e.g. -exp(w) softplus(z), a "
        "nonpositive parameter map times a nonnegative activation), with O(1) mean square (the bounded-input "
        f"requirement) but no derived range below. Its rules cite {', '.join(claims)}: the forward is Theta(1) "
        "from the mean square alone, and so is the gradient's ratio to the output's, per entry in expectation, "
        "each entry of the output gradient independent of the input's (as act_backward_lower reads; exact only "
        "where no product with a function of the same entry or softmax-like normalisation reaches the gradient); "
        "the change is bounded above by the input's (exp is 1-Lipschitz there), its lower bound not derived "
        "(entries can sink toward -inf).",
        consequence=claims)


def subgaussian_input(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation's input the graph derives sub-Gaussian at init but does not bound; ``claims`` as
    `bounded_input_range`'s. Its rules cite its sub-Gaussian claims (`primitives.act.subgaussian_claims`), whose
    premises this states."""
    from .primitives.act import subgaussian_claims
    cited = subgaussian_claims(fn)
    return Stated(
        f"sub-Gaussian input at {op}",
        f"{op} is {fn}, whose range claims ({', '.join(claims)}) need a bounded input range. Its input is derived "
        "sub-Gaussian at init, not bounded (`primitives.base.entry_tail`, derived in Python, not formalised in Lean): "
        "its psi2 norm is O(1) at every size, so E e^(lambda x) <= e^(lambda^2 v / 2) at each fixed |lambda| >= 2 with "
        "one v = O(1) at every size N >= 1, as the Lean links require. The induction over the producers: a random "
        "linear map or gain of a bounded input, or a linear map of a normalised one (a per-position RMS / layer / l2 "
        "norm with a constant gain, over dims the map sums: its mean square is at most the gain's square), its input "
        "independent of its weights, so not a tied one, and Gaussian given it with variance at most M^2 times the "
        "output's squared scale; sums of such "
        "terms with bounded or sub-Gaussian ones, products with a bounded factor, sums over a "
        "growing count of entries independent along it (Hoeffding) and activations |phi(x)| <= a + b |x|. A join (sum, "
        "product) keeps independence along a dim only for operands with disjoint random sources (random parameters, "
        "a tied one a single source; noise draws; a residual stream's earlier layers), so independent as whole "
        "vectors given the data: independent coordinates of each do not bound their product's sum. Never a "
        "random map of a sub-Gaussian input (W2 W1 x: E e^(lambda^2 |W1 x|^2 / 2) is infinite at small sizes, and "
        "for W3 W2 W1 x at every size). It rests on i.i.d. zero-mean weight entries at init (Gaussian or uniform: an "
        "orthogonal init's rows are dependent, not covered). "
        f"Its rules cite {', '.join(cited)} instead, proved per entry in expectation under these bounds: the MGF "
        "bound at lambda = 2 (output, gradient), at lambda = -2 (output, gradient: E x >= -v, so their lower bounds "
        "hold whatever the mean) and at lambda = 4 and -4 for the input and the changed input (change), taken to "
        "persist through training; the change's entry kurtosis E d^4 / (E d^2)^2 <= k^2 (Cauchy-Schwarz, so no "
        "decorrelation of the change from the input is needed); each entry of the output gradient independent of the "
        "input's entry (gradient, as act_backward_lower reads), exactly: downstream nonlinearities make it "
        "approximate, and it fails where the output reaches its own gradient through a product with a function of the "
        "same entry or a division by a sum of the output over a fixed count (a softmax-like normalisation). Typical "
        "values reach the expectation only past a width crossover set by v (exp: N ~ e^(2v)), not derived.",
        consequence=cited)


def bounded_data(name: str) -> Stated:
    """A dense graph input's entries taken bounded, where an entry tail rests on it
    (`primitives.base.data_premises`)."""
    return Stated(
        f"bounded data entries at {name}",
        f"The dense data input {name} has entries |x| <= M_data = O(1) at every size (e.g. normalised pixels; not "
        "Gaussian noise or heavy-tailed raw data). An on-range activation's input premise downstream rests on it; a "
        "sub-Gaussian law would not do (a random linear map of it is not sub-Gaussian at every size).")


MOVING_BETA_STEP_BOUND = Stated(
    "moving-beta step bound",
    "Every transform whose step is sized by a running second moment keeps its step O(1) when b2 moves with the "
    "duration rules and b1 differs from it (as a clock or a base value; equal betas drop it only at eps > 0 under "
    "the separate representable second moment premise), for the gradients training produces. Proved over every "
    "gradient history (`adam_clock_bound`) for Adam's step on one clock from base betas 0 <= b1 < b2 < 1 and a base "
    "eps > 0 given to `sde.schedule(betas=, eps=)`, conditional on the separate representable second moment premise "
    "(at eps = 0 a zero state and gradient step by 0/0); and through the run's own steps (`adam_horizon_bound`: "
    "|step| <= (1 + c1) e^(c2), c_i = (1 - b_i) x steps) when both betas run on the step clock 1 - beta ~ B/D from "
    "base and rendered betas in [1/2, 1), under the same eps and premise and the stated run shape (`run within its "
    "declared steps`). Elsewhere the worst case can be "
    "unbounded (b1^2 >= b2 past the run's steps, different clocks, b1 fixed, a warmup moving b2 alone).",
    special_cases=("adam_clock_bound", "adam_horizon_bound"),
)

REPRESENTABLE_SECOND_MOMENT = Stated(
    "representable second moment",
    "The executed second-moment update g² stays representable (no underflow to zero) at the rendered betas, eps "
    "and state dtype: stated, neither checked at execution nor derived (a base-betas eps floor does not establish "
    "it after the clock transfer).",
)

RUN_WITHIN_STEPS = Stated(
    "run within its declared steps",
    "The run takes at most its declared D/B optimizer steps, at betas constant from its first step (no resumed or "
    "longer run, no betas changed within it): `adam_horizon_bound` holds only through them, and its step is "
    "unbounded past them when b2 <= b1^2. Neither the schedule nor the rendered groups can check it.",
)

ATTAINED_STEP_MAGNITUDE = Stated(
    "attained step magnitude",
    "A damped or gradient-free (sign, normalised) update's derived change reads its step bound as attained: writing "
    "the update over its normalisation basis (entries, a column's or row's norm, eigen- or singular-vector pairs "
    "q p^T), on elements carrying a fixed share of the input energy they act on (x_j^2 for an entry or column j, "
    "(p.x)^2 for a pair; uniform where only the update's norm is used, as in a graft), the damped quantity is not "
    "below its damping and the numerator keeps a fixed share of it (a coefficient-level `momentum numerator "
    "noncancellation`); a sign or normalised argument is not below a fixed share of its scale (no cancellation to "
    "zero). A normalised step (sphere, update RMS) has an exact total size but needs the same share. Otherwise the "
    "derived change is an upper bound only (`docs/research/gain_cotangent_nondegeneracy.md`). At step one (G_ij = "
    "u_i.v_j over the uses, A = E u u^T, B_x = E x^2 v v^T, F the limiting CDF of |G_ij| / rms(G), "
    "weighted by x_j^2 / E x^2) the width-limit entry share 1 - F(0) is positive exactly "
    "when tr(A B_x) > 0 (P40, unformalised gpt-pro answer; given rms(G) -> s > 0, E x^2 > 0 and converging moments; "
    "uniform over small thresholds in "
    "probability, not almost surely): only its finite form is formalised (`entry_attainment_criterion`), whose "
    "witness has a nonzero gradient on a training input (tr(A B) > 0) and zero share. Spectral attainment implies it "
    "(m^T A m <= M tr(A B_x), formalised); the m^T A m > 0 band criterion is an unformalised gpt-pro answer "
    "(P40's reconciliation). A share eta of entries with |g| >= c rms(G), eps <= d rms(G), gives the damped magnitude "
    "eta (c / (c + d))^2 (`damped_entry_share`).",
    consequence=("adam_step_bound",),
    special_cases=("entry_attainment_criterion", "damped_entry_share"))

SAFE_END = Stated(
    "safe end of a step coefficient's interval",
    "An lr or eps whose monomials move by different factors between the base build and the build rendered is executed "
    "at its smallest factor (`coefficient_interval`): its branches' O(1) constants, and the counts a count claim's "
    "exponent reading floors, place the true factor inside [smallest, largest], and which end holds is not derived. "
    "The smallest is the stable side of an lr and the undamped side of an eps (at most the smallest gradient reading "
    "it is sized at); it can learn slower than the true factor by up to the interval's width, and it need not be the "
    "branch that holds in the limit along the move. A decay at its step-stationary equilibrium follows the lr executed. "
    "Validation reads the rows such an lr reaches against its interval: exact at the first step (an update is at most "
    "linear in its lr), leading order past it.")

PLACED = Stated(
    "builds placed by a declared P_eff",
    "At step 1 a declared P_eff (`finite_width.declare`) places every build of a measurement on one side of its "
    "parameter's sign-coherence crossover (`finite_width.placed`): the rows its safe-end lr reaches read at the branch "
    "that holds there (or the limit's, which the rows' exponents derive at), not across its interval. It places a "
    "measurement only, never a coefficient, and rests on the declaration's statements.")

DECAY_EQUILIBRIUM = Stated(
    "decay equilibrium",
    "A derived decay holds the weight at the radius its rule reads (claim `weight_decay_equilibrium`): the update's "
    "decay-weighted coherence K_a = (1 - a^2) R^2 / (eta U)^2, a = 1 - lr wd, is Theta(1) along every axis, "
    "equivalently c_eff = E<W,u> / (R U) = -sqrt(1 - a^2) (K_a - 1) / (2 a sqrt(K_a)) is O(sqrt(1 - a)) "
    "(`decay_coherence_certificate`). Proved for an unweighted one-pole linear step at fixed beta on an exactly "
    "scale-invariant weight (`decay_tangent_momentum`). Not implied by unbiased gradient noise (a sign step's biased "
    "mean, `decay_coherence_certificate` (d)), by W-independent i.i.d. gradients with a nonzero mean (K_a = 1/(1 - a) "
    "for uniform {0, 2} under SGD), by scale invariance under Adam updates (a stationary-buffer orbit, "
    "fixed eps > 0 included, `decay_adam_tangent_orbit`), or by low update rank or Gaussian init (P46's reconciled "
    "counterexamples, unformalised): each admits K_a = Theta(1 / (1 - a)) (radius Theta(N), not sqrt(N), at "
    "a = 1 - Theta(1/N)) or Theta(1 - a), and K_a depends on the decay itself. A small instantaneous "
    "|<W_t,u_t>| / (|W_t| |u_t|) is not the criterion; c_eff (expectations) or the signed radius-weighted time "
    "average is.",
    consequence=("weight_decay_equilibrium",),
    special_cases=("decay_tangent_momentum",),
)

# decided, never stated: `parameterization.parameterize` records it on a rule (`Rule.decided`) where the step is
# `decay_tangent_momentum`'s
DECAY_EQUILIBRIUM_TANGENT = Stated(
    "decay equilibrium on a scale-invariant weight",
    "`decay equilibrium` where the graph makes the loss exactly invariant under scaling this weight alone, in each "
    "copy (an exact single-parameter gauge that moves no stream, `rescaling.scale_invariant`), and the optimizer "
    "steps an unweighted linear filter with one pole, m_t = beta m_{t-1} + c g_t, beta one of its betas in [0, 1) "
    "(not weight-relative): raw gradients are tangent, so with E|m_t|^2 -> U^2, E<W_t, m_t> -> "
    "-beta eta U^2 / (1 - a beta) and K_a = (1 + a beta) / (1 - a beta) <= (1 + beta) / (1 - beta).",
)

DECAY_STEP_STATIONARITY = Stated(
    "decay step stationarity",
    "A derived decay's equilibrium reads a stationary update size: E|u_t|^2 -> U^2 at the step's derived scale, "
    "at a constant lr over the decay's memory 1 / (1 - a), and 0 < lr wd < 1 at the base constants "
    "(`weight_decay_equilibrium`, `decay_tangent_momentum`). U is a fixed-point self-consistency, not an input: "
    "scale-invariant gradients scale like 1 / R, so a linear step's U depends on the radius it sets.",
    consequence=("weight_decay_equilibrium",),
)

CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE = Stated(
    "conditionally Gaussian update coherence",
    "A sign-like update's coherence is the actual response mu = E[x sign G] of a tested coordinate to its gradient "
    "entry (P_sign = mu^-2; E y^2 = n + n (n - 1) mu^2 for pairs (x_j, G_j) independent across j with E x_j^2 = 1, "
    "a common mu and G_j != 0 almost surely, `sign_response_sum`; ties, zero-gradient atoms with sign(0) = 0, lower "
    "the n term). The "
    "covariance-based P_eff satisfies P_sign = (pi/2) P_eff for conditionally Gaussian coordinates; for activated "
    "coordinates (tanh, ReLU, exact GELU; centred gradients, bounded kurtosis and positive-definite latent covariance "
    "included) covariance can call the action coherent when it is not, incoherent when it is, or give it the wrong "
    "sign, so the general quantity is the actual-transform optimizer-response fraction. With G = c x + R, E x^2 = 1, "
    "E x^4 <= kappa, the two-sided order q_1 |c| / sqrt(v + kappa c^2) <= |mu| <= q_2 |c| / sqrt(v) holds for R "
    "conditionally symmetric with small-ball bounds, or median zero and log-concave (P41, unformalised gpt-pro "
    "answer); a nonzero median "
    "costs an additive loss, and median zero with radial small-ball bounds alone fails (mu = c^2). Uniformly over a "
    "class of conditional remainder laws (every normalised x), P41's unformalised gpt-pro answer says that order "
    "with sign mu = sign c holds iff every law's "
    "kernel h(t) = E sign(t + R) has h(0) = 0 and both h(t) and -h(-t) lie in [q_1 min(1, t/sqrt v), q_2 min(1, "
    "t/sqrt v)] for t > 0, up to the constant conversion q_1 = a/sqrt 2, q_2 = b. v is a variance scale only under "
    "a tail-energy bound.",
    consequence=("sign_response_sum", "sign_update_coherence"),
    special_cases=("sign_update_coherence", "gaussian_effective_positions"),
)


UPDATE_INPUT_ALIGNMENT = Stated(
    "update-input alignment",
    "An update of aligned structure (`Structure.ALIGNED`: rank one, built from past inputs) acts on its tested input "
    "coherently, as on the inputs it was built from: its action sums over fan-in like a law of large numbers (gain "
    "fan_in, claims.ALIGNED_UPDATE_ACTION). It fails if the tested input is unrelated to the update's input side (then "
    "fan_in/2, CLT), and the maximal-update coefficients read from it overstate the update's effect.",
    consequence=("aligned_update_action", "aligned_readout_exponent"),
)

TESTED_USE_NONCANCELLATION = Stated(
    "tested-use noncancellation",
    "Assume a common mean mu = E Z_j across the n terms Z_j = x_j sign G_j. "
    "A sign-like matrix update U acting on a tested input x (fan-in n, coordinates normalised to E x_j^2 = 1, "
    "P_sign = mu^-2, infinite at mu = 0) has an action whose root second "
    "moment over the joint law is at least a fixed "
    "fraction of the response prediction rms(U) rms(x) sqrt(n + n^2/P_sign), fluctuation term included, and "
    "exceeds a fixed fraction of it with fixed probability (kappa, tau uniform in width). Not on every "
    "draw: independent Rademacher inputs at "
    "P_sign = infinity cancel with probability 1/2 (n = 2). Proved (claims `sign_sum_second_moment`, "
    "`sign_sum_small_ball`, `sign_sum_coherent`) for independent Z_j = x_j sign G_j with tau <= E Z_j^2 <= 1, "
    "E Z_j^4 <= kappa, E Z_j E Z_j^3 >= 0 and tau > 0: take s in {-1, 1} with s mu = |mu|, rho := s mu = |mu| "
    "and a = b = 1. Then E y^2 >= tau n + n (n - 1) mu^2 and Pr(y^2 >= lambda A_* D) >= "
    "(1 - lambda)^2 / K_* for 0 < lambda < 1, with D = n + n^2 mu^2, A_* = min(tau/2, 1), K_0 = (kappa + 3)/tau^2 and "
    "K_* = K_0 + 2 sqrt K_0 + 3 (claim `sign_sum_small_ball`). For 0 < delta <= 1, "
    "Pr(y^2 >= D/8) >= 1 - delta holds in the "
    "coherent regime n/P_sign >= 4/delta. For G = c x + R, the prose steps from conditional symmetry to "
    "E Z E Z^3 >= 0, and from atomless conditional laws to tau = 1 (or small-ball bounds to tau = 1/2), are "
    "not formalised. Under dependence the bound holds in a conditional-independence setting or with an aggregate "
    "covariance / fourth-moment certificate: scalar marginals, P_sign and a nonzero aggregate gradient do not imply "
    "it. A joint-law assumption on activations, backward signals and any data-dependent mixing weights.",
    special_cases=("sign_sum_second_moment", "sign_sum_small_ball", "sign_sum_coherent"),
)

# Stated per parameter by `solve._use_sum_stated`.
USE_SUM_NONCANCELLATION_BEYOND_SAMPLE = Stated(
    "use-sum noncancellation beyond the sample",
    "A parameter's gradient averaged over its uses per example (positions, broadcast copies, tied uses; a fixed count "
    "cancels as a growing one can: u and -(1 - 1/n) u average to u / (2n)) keeps a fixed fraction of one use's "
    "coherent part (c of `TESTED_USE_NONCANCELLATION`'s split) at the base build, along the scaling axes and in "
    "training: `rules.param_activation` reads the mean's coherent part as one use's. A premise on the mean, not on a "
    "nonzero sum. A joint-law assumption: a degenerate data law cancels it, so the derived step is a bound. "
    "The mean loss's share of the uses' positions (`solve.mean_shares`) rests on it too; summed random backward "
    "products' Z-dot parts: `summed backward noncancellation`.")
USE_SUM_NONCANCELLATION = Stated(
    "use-sum noncancellation",
    "at init at the base build, on the declared data and loss, a parameter's gradient contributions from its uses "
    "within each example (positions, broadcast copies and ops, pooled) are positively aligned beyond independent "
    "sign-symmetric contributions: ||sum_u g_u||^2 / sum_u ||g_u||^2 exceeds its sign-flip null. Short-range "
    "correlated or weakly shared contributions pass it; a fixed coherent fraction is the remainder's.",
    check="use_sum_noncancellation",
    remainder=USE_SUM_NONCANCELLATION_BEYOND_SAMPLE)

USE_EFFECTIVE_POSITIONS = Stated(
    "use effective positions",
    "A parameter use whose positions are neither the sequence's, a fixed count, nor declared independent "
    "(`counts.positions_at`) sums its weight gradient over the graph's P_eff (`Graph.positions`), capped by its count "
    "(correlated positions in contiguous groups): not derived, so its batch and duration coherence rests on it.")

USE_POSITIONS = Stated(
    "use positions",
    "A parameter's uses sit at as many positions per example as each loss input averages over (each its own mean): "
    "its share of the loss's positions is not derived (`solve.mean_shares`: a count not derived, losses at different "
    "counts, a pairwise use, a broadcast position-free tensor), so its gradient is read as the mean over its uses "
    "(`rules.param_activation`), off by their ratio where they differ.")

USE_TRACE_ROUNDING = Stated(
    "use trace rounding",
    "A use trace tr(A B) (a gradient's variance over its uses, `use_kernels._variance`) within 2^-48 of its absolute "
    "trace tr(|A||B|) but not exactly 0 is read as a structural zero: the use structures are computed in floats, so "
    "a true variance that small is not told from their rounding and is read as 0 too.")


BALANCED_EXPOSURE = Stated(
    "balanced exposure",
    "Conditional on the realised selector, each member of a top-k selection (a router's expert, a key mask's "
    "selected key) has selection probability k / N, independently across positions (queries), so its gradient "
    "sums over 1 + Binomial(P - 1, k / N) of them (claims.ROUTED_EFFECTIVE_POSITIONS); for a router this also gives "
    "each member's gradient the exposure k / N. No shipped balancer establishes it (realised loads can differ by "
    "O(1) under a "
    "shared-mean token law, a constant sign step can two-cycle, one quantile sweep can leave O(1) error; exact "
    "population calibration, or a rule without the sign obstruction (not shipped), can). Symmetry gives only E p_e = k / N. "
    "Selectors that specialise by sequence or domain, or pick the same keys for every query, raise that count (up "
    "to P); unbalanced selection gives members different exposures (each its own lr / eps requirement), not "
    "modelled.",
    consequence=("routed_effective_positions",))

ROUTED_SELECTION = Stated(
    "routed member selected every step",
    "Each member of a top-k route is selected at every step; in truth with probability 1 - (1 - k / N)^P under "
    "balanced exposure (between 1 - e^-c and min(1, c), c = P k / N). Where c falls along an axis the member's "
    "expected change falls with it; no rule reads this, so its change rows are crossed where that law's slope departs "
    "from 0 (`route.selection_crossovers`).")

TAIL_SHORTFALL, TAIL_CHANCE = Fraction(1, 2), Fraction(1, 100)      # `LIMITING_MEMBER_TAIL`'s delta and eta
LIMITING_MEMBER_TAIL = Stated(
    "limiting member tail",
    "A routed member's eps operand reads its base regime at every step of the run where every member's count at every "
    "step, Binomial(P, k / N) under balanced exposure, is at least (1 - delta) of its mean c = P k / N: by the "
    "Chernoff lower tail and a union over the N members and the run's T = D / B steps it fails with chance at most "
    "N T exp(-delta^2 c / 2), at most eta wherever c >= (2 / delta^2) ln(N T / eta) (delta = "
    f"{TAIL_SHORTFALL}, eta = {TAIL_CHANCE}: stated, not derived; `route.SelectionTail`), and never where k = N. "
    "Holding at every step at once, it covers a statistic carried over steps (a running moment). An eps transfers "
    "between two builds of the same counts over the same steps, else only where both lie there, each with the steps "
    "its trainer executes (floor or ceil of D / B; undeclared, a moved D / B with no declared rule, or a change of the "
    "tokens per step off the batch with one build's declared: refused). Coupled L2's operand g + lambda W is live on unselected members, with no law in c: it transfers only "
    "between builds of the same counts.")

ROUTED_SIGN_COHERENCE = Stated(
    "routed sign coherence",
    "a routed member's sign update has coherence Theta(1 / M) over the M = 1 + Binomial(P - 1, k / N) positions "
    "selecting it (widened by O(1) through a fixed positional window), as a dense sign update has over its P positions "
    "(claims.ROUTED_EFFECTIVE_POSITIONS: Lean proves M's law, this step is stated). It needs the M summands' sizes, "
    "each scaled by its position's routing weight, to differ by bounded factors: a router whose weight on the member "
    "concentrates on a few positions lowers the effective count below M at any member count N")

UNSPLIT_ROUTED_UPDATE = Stated(
    "unsplit routed update",
    "a routed member's update whose structure has no derived coherent / own split (`rules.update_gains` reads it whole "
    "as coherent: flat, independent or a fraction) is summed aligned across the selected members by the route: an "
    "upper bound in exponent (the triangle inequality over the k members), approached at a rate not derived")

RESCALED_ROUTED_UPDATE = Stated(
    "rescaled routed update",
    "a routed member whose sign or aligned step is rescaled by a size of the whole step (`grades.rescaled`) on a route "
    "whose selection is not fixed (k or N grows): the rescale reads only the selected members' positions, so neither "
    "the coherent / own split nor the aligned sum over the selected members is shown a bound for its routed change. "
    "Never stated: its coefficients are refused (`NotDerived`) and the obligation recorded failed "
    "(`Derivation.decided`)")

ROUTER_OWN_DESCENT = Stated(
    "router's own descent",
    "at the init reading the weights' change of a route on member-private values takes its exponents from the "
    "router's own per-position descent step, the case that attains them: each member's dw_e <g^, v_e - u> is one-"
    "signed across the selected members (dw_e = -c_e <g, v_e - u>, c_e >= 0; its k^2 leading term needs the rates "
    "comparable, sum c_e ~ k c) and <g^, v_e - u> a CLT sum over the D value coordinates (coefficient-gradient "
    "independence). claims.ROUTE_WEIGHTS_SPLIT proves its consequence for i.i.d. Gaussian values: raw values (u = 0) "
    "with per-member rates, and values centred at their mean under uniform weights (k - 1 members' worth). Other "
    "router updates read the same exponents as a bound (`summed router update`, `fixed-count router update`) or not "
    "at all (their coefficients not derived)",
    consequence=("route_weights_split",), entails=(COEFFICIENT_GRADIENT_INDEPENDENCE,))

# decided, never stated (`Derivation.decided`): the flip term's lower sides, which no rule reads
ROUTE_CROSSING = Stated(
    "route crossing",
    "a step within the margin reverses the cutoff pair with probability bounded below (p22 eq. 19): the flip term's "
    "lower side, which no rule reads")

EXPERT_CONTRAST = Stated(
    "expert contrast",
    "the post-step members' Gram form is at least lambda > 0 on zero-sum weights over A u B (p22 eq. 13): the flip "
    "term's lower side, which no rule reads")

ROUTE_MARGIN = Stated(
    "route margin",
    "a route's flip term reads the margin at the ranking tensor (`rules.ranking_tensor`), at its forward scale sigma, "
    "and the step there at its RMS (Lemma 3 needs its oscillation over the members), re-selecting a fraction "
    "min(1, (r / sigma)^beta) of the k selected: the cutoff gap's power modulus (p22 eq. 17, Theorem 16), beta "
    "`Assumptions.route_margin_exponent` (default 1: Gaussian scores at init, any N and k for a step of oscillation O(r), "
    "findings 2026-11-19; an RMS budget alone allows 2/3; after training beta needs a quantitative non-collapse certificate, and an analytic non-vanishing "
    "contrast can have no power modulus at all, p25, an unverified gpt-pro answer); a part common to the members "
    "makes sigma over-read",
    consequence=("route_flip",))

ROUTER_MAXIMALITY = Stated(
    "router's own maximality",
    "a trained parameter upstream of a route's scores is sized by its own output's Theta(1) step (the per-parameter "
    "maximal update), a convention: the routed output's maximality alone does not force it (p22 Theorem 13), read "
    "at the aligned (training) gate gradient. At init that gradient is n^-1/2 below it (P430, conditional), so a "
    "step growing with its gradient (SGD) reaches Theta(1) only once alignment builds (`attainment step "
    "undetermined`); a normalised step with eps at the init reading (`solve.size_eps`) reaches it at step 0")

BOUNDARY_AVOIDANCE = Stated(
    "boundary avoidance",
    "at every decision along the limiting causal history the selected set has almost surely a strict cross-cutoff "
    "gap at the comparison scale. In one scale: the gap bounded away from zero in probability at the limiting "
    "comparison scale (positivity at each finite width is insufficient; training can collapse the scores onto a "
    "boundary, p22 Counterexample A). In the two-scale regime (`two-scale selection`): a strict lexicographic (coarse, "
    "fine) cutoff, coarse ties allowed; for a Gaussian fine field this holds exactly when no class of equal-coarse "
    "members with L2-equal influences (zero contrast variance) is split by the cutoff with positive probability on a "
    "strictly reached prefix. That criterion, and its consequence for normalised top-k (1 < k < N, no selection bias) "
    "with ideal sigmoid or sqrt(softplus) scores (`ordered score range`), init std and lr n^-1, under SGD or fixed-eps "
    "Adam (strict at every step where the activation act feeding the router is nonaffine real-analytic with "
    "{1, act(<u, x_b>)} independent (u a weight row, x_b its input tokens) on span{x_b} and, at each update, the "
    "tokens with a nonempty selection and nonzero loss derivative span the input space; a zero token under SiLU ties "
    "every logit), are refereed paper "
    "proofs, not formalised (findings 2026-12-05; measured ties: task 95; counterexamples: `test_routing`). Checked at "
    "init: a ranking zero or identical across the members at any query (the first block's included) is refused "
    "(`DegenerateInit`; with a selection bias, while the bias is equal across members). Where two-scale selection is "
    "stated, the unformalised criterion would decide this, so it stays stated beside it (without a selection bias, "
    "its replacement is recorded failed in `Derivation.decided`)",
    consequence=("route_history_transfer",))

TWO_SCALE_SELECTION = Stated(
    "two-scale selection",
    "where the ranking's init margin vanishes against its trained scale: along the fixed-count width limit and at "
    "each fixed finite horizon, the causal frozen ranking keys (executed, or logits where a common strictly increasing "
    "score keeps their order; negated through a decreasing map) have deterministic coarse values a and a jointly "
    "convergent fine field sqrt(n) (K_n - a), all frozen prefixes on the same initialization. For smooth programs (C^1 "
    "maps with polynomially weighted Lipschitz derivatives) under SGD or fixed-eps Adam (with a retained-query span) "
    "the fine law is the centred joint Gaussian with the trained covariance: a refereed paper proof, not formalised "
    "(Lean `MoeFluctuationCLT` is false as stated; findings 2026-12-05). With `boundary avoidance` the executed "
    "history converges to the lexicographic (coarse, fine) top-k (claims.ROUTE_TWO_SCALE, given its margins); a "
    "member never selected keeps its init row and coarse score 0. Checked from the graph: each member's own parameter "
    "row reads a shared input, only strictly monotone entrywise maps lead to the route, nothing else reads that chain "
    "or uses the parameter; from the derivation: the init row's reading of the input's change vanishes too; from the "
    "optimizer: no gradient-coupled L2. Assumed: the never-selected rows' init entries are iid Gaussian, independent "
    "of the rest (p34 Lemma 5.1); a zero-state optimizer, whose state and step stay 0 on a row with no gradient up to "
    "a rescaling common to those rows (a sphere retraction's, decoupled weight decay's; p34 Lemma 5.5; not decided "
    "from the descriptor beyond L2, and false for a polar or Stiefel retraction, a spectral ball, a matrix sphere's "
    "tangent step and an eigenbasis-rotated step); the router input's trained RMS positive; a selection bias equal "
    "across the members. Its lr -> 0 limit differs (p34 Propositions 17-18)",
    consequence=("route_two_scale", "route_lex_history_transfer", "moe_topk_sgd_two_scale"))

ORDERED_SCORE_RANGE = Stated(
    "ordered score range",
    "at every visited step, the input entries of each map on a route's ranking chain whose executed order holds only "
    "below a bound (`Primitive.order_bound`: torch's softplus is x above 20, below its value at 20 by up to "
    "log(1 + e^-20)) stay at most that bound, so the executed selection is the ideal score's, which the margin, "
    "`two-scale selection` and `boundary avoidance` read. Decided where that input vanishes on every ray at init and "
    "trained (`Derivation.decided`: from some scale on, base constants undetermined); float rounding (saturation "
    "ties) is precision's, not this premise's")

RESONANT_BASE_CONSTANTS = Stated(
    "resonant base constants",
    "boundary avoidance, two-scale selection and the margin reading take the base constants off p25's resonances (an "
    "unverified gpt-pro answer), each a choice of base "
    "constants of codimension one, not of exponents, so stated, not refused: lr * lambda = 1 where decoupled weight "
    "decay is on (1 - lr lambda annihilates the scores' initial random component), a router lr at which a trained "
    "contrast is identically zero (p25's G4A), and a base lr at which another trained component sends the stream the "
    "scores read to 0 (every score then vanishes at every router lr)")

POLAR_ROUTER_ROWS = Stated(
    "polar router rows",
    "a flat update on a routed output is read on the selected members at its flat gain times sqrt(N / k) "
    "(claims.SELECTED_RMS: all its energy on them), an upper bound at every reading. Attained at init where its R "
    "positions per step are at most about min(fan_in, N) (each position's own descent times a common factor) and in "
    "training where routed inputs align with its row space; with more positions at isotropic init it is "
    "max(fan_in - m / 2, fan_in / 2), m = R k / N, so the router's lr there is below its maximal one. The grown part's "
    "backward still reads spread rows (`per-block grown action`), which a later gradient on the same rows can exceed")

SUMMED_ROUTER_UPDATE = Stated(
    "summed router update",
    "a sign, aligned or flat router update keeps the init exponents `router's own descent` attains. The part along "
    "the output gradient is read as an upper bound and the rest as an uncorrelated sum. An aligned update sums the "
    "position-wise descents, a sign update changes their direction, and a polar update recovers the descent at low "
    "rank (`polar router rows`)")

UNSPLIT_ROUTER_UPDATE = Stated(
    "unsplit router update",
    "a router with an independent, fractional or whole-step rescaled sign or aligned update over growing k or N, "
    "or a flat update producing the member dim without the carried selection. The weights' change lacks a derived "
    "bound. Its coefficients are refused (`NotDerived`) and the obligation recorded failed (`Derivation.decided`).")

FIXED_COUNT_ROUTER_UPDATE = Stated(
    "fixed-count router update",
    "a router with an independent, fractional or whole-step rescaled sign or aligned update selecting a fixed k of "
    "a fixed N members. The weights' change is read at the coherent sum over k, the members' term up to a constant. "
    "The bound is attained only without cancellation")

JOINT_CAPTURE_INDEPENDENCE = Stated(
    "joint capture independence",
    "For a data-dependent selection or weighted sum (including a delta-rule read's signed recurrent scores), the "
    "weights and selected set are jointly independent of the values' centred component conditional on its recorded "
    "common component. For an elementwise product, the "
    "centred factors are jointly independent and have width-uniform nondegenerate bounded fourth and operator "
    "moments. These joint laws preserve the recorded capture law; marginal symmetry or pairwise independence alone "
    "does not.")


# stated by the softmax and attend primitives (docs/findings.md 2026-10-02 "Two unstated assumptions found by
# formalization")
SPREAD_ATTENTION_BEYOND_SAMPLE = Stated(
    "spread attention beyond the sample",
    "K_eff = 1 / sum_k p_k^2 is Theta(keys) supports only the aggregate reading (weights ~1/keys on average). The "
    "per-entry readings, weights -keys and the softmax derivative v - keys (the softmax and sink_softmax rules), need "
    "every weight in [a/keys, b/keys] with a, b > 0 fixed, i.e. a score range bounded independently of the scaling "
    "axes (at init 2M bounds every weight in [e^-2M / keys, e^2M / keys], claims.SOFTMAX_UNIFORM_INIT), at every "
    "size and row; the derivative's lower bound also needs the output gradient noncancelling, |v - mean(v) 1| >= "
    "eps |v| with eps > 0 fixed independently of the scaling axes. With a sink (K_eff = O(1)) the per-entry readings "
    "under-estimate but the W_q / W_k lrs hold unless 1 - max p -> 0; sharpness learned through q.k is not covered. "
    "Training over a growing key count need not preserve it. In P49/P42's setting (one head, iid N(0,1) "
    "initialization, averaged-loss score-rate exponent beta > 0), for ordinary attention on frozen tokens under "
    "simultaneous plain SGD at a fixed rate exponent and fixed T, realizable normalised Grams (PSD, unit diagonal, "
    "rank <= width), losses with |l'(0)| <= 1 and a common Lipschitz constant L on l', and keys ~ width^gamma below a "
    "threshold that falls with T are sufficient for the trained scores to reach their fixed-keys limits (not "
    "necessary: identical tokens reach them at any keys), and converged scores need not spread (findings 2026-11-10 "
    "\"Spread attention's derivative\" and \"Trained attention at the critical keys rate\")",
    consequence=("softmax_derivative", "softmax_derivative_noncancellation", "softmax_uniform_init",
                 "sink_softmax_normalisation", "block_softmax_derivative", "convex_mean_plus_noise"),
    special_cases=("softmax_uniform_init",))
# the block softmaxes' spread premises (the pool and feature_softmax primitives): the weight bound every row of the op
# rests on (`solve._premises_by_rule`), and the derivative's, its conditional reading's (`positivity.READINGS`)
SPREAD_POOLING = Stated(
    "spread pooling",
    "each of a block's n live slots (finite logit) has weight in [a/n, b/n], a, b > 0 fixed. An exponent only along "
    "a growing block size",
    consequence=("convex_mean_plus_noise", "block_softmax_weights"))
SPREAD_POOLING_DERIVATIVE = Stated(
    "spread pooling derivative",
    "under spread pooling's weight bounds, each signal the pooling weights' derivative maps (the values, the logits' "
    "change, the positional bias's update) is not concentrated on its mean over the live slots (|v - mean v| >= "
    "eps |v|, eps fixed; not derived from the graph): then |J v| >= (a/n) |v - mean v|",
    consequence=("block_softmax_derivative",))
SPREAD_MEMBERS = Stated(
    "spread feature softmax",
    "each of the N weights is in [a/N, b/N], a, b > 0 fixed",
    consequence=("block_softmax_weights",))
SPREAD_MEMBERS_DERIVATIVE = Stated(
    "spread feature softmax derivative",
    "under spread feature softmax's weight bounds, each signal the weights' derivative maps is not concentrated on its "
    "mean over the N entries (|v - mean v| >= eps |v|, eps fixed; not derived from the graph): the change row's "
    "logits' change and the backward row's weights' cotangent, each in its own direction; then |J v| >= (a/N) "
    "|v - mean v|",
    consequence=("block_softmax_derivative",))
SPREAD_ATTENTION = Stated(
    "spread attention",
    "at init on the base build, the scores' variance over each sampled row's unmasked keys, averaged over the rows, "
    "is at most the derivation's predicted score mean square in expectation over the init draw (a one-sided bound "
    "over seeds at the check's level), and every unmasked score is finite.",
    check="spread_attention",
    remainder=SPREAD_ATTENTION_BEYOND_SAMPLE)

KEY_COUNT_SCORE_RATE = Stated(
    "key-count score rate",
    "a normalisation of exp-logits (softmax, pooling, Sinkhorn, depth read) over a growing count whose logits are "
    "trained: the lr of the parameters the logits are computed from is undetermined along the count in general, since "
    "the logits' change depends on the input Gram and the loss, which per-op exponents do not see; the derived rate "
    "rests on that reading. Aggregate spread alone can hold at any scores for repeated key classes of "
    "positive frequency (`softmax_repeated_key_spread`); this gives no per-weight lower bound. "
    "P42's rate evidence is attention scores, confirmed only for equicorrelated tokens under a "
    "linear loss; the other normalisations follow by the same structure")

ALIGNED_HEAD_CHANGE = Stated(
    "aligned head change",
    "the leading trained attention-score change is shared across fixed heads, while their head-specific part remains "
    "at its initialization scale; this width-limit regime is stated, not inferred from the optimizer, and at finite "
    "horizon can depend on the O(1) step-size constant")

# stated on every read of claims.ATTENTION_SCORE_SCALE_MOMENT (attend's score-value covariance, `Assumptions.across_overlaps`)
SCORE_REMAINDER = Stated(
    "score remainder",
    "attention's exact output has mean square at most a constant times the bound sigma_v^2 (m + lambda P) on its "
    "linearised moment (upper bound). Regime: scores within M <= M_0 on the attended keys for every draw, with "
    "M^4 P^1/2 <= K (m + lambda P). Proved there: `AttentionScale.attention_exact_moment_dominated`, and for one fixed "
    "input the rule model's forward overlap hypothesis (`Rules.fwdHyp_attend_overlap_of_claim`). Cited otherwise "
    "for Gaussian maps only under `Gaussian score moment regime`; the bounded-score theorem does not prove that case",
    consequence=("attention_score_scale_moment",))

# the conditional rows of claims.ATTENTION_SCORE_SCALE_MOMENT's reading (`positivity.ATTAINS`)
ATTAINED_SCORE_SCALE = Stated(
    "attained score scale",
    "an attention output read through its overlap (`Assumptions.across_overlaps`) has mean square at least a constant "
    "times its bound sigma_v^2 (m + lambda P), uniformly along the ray. Its linearised output does wherever m and P "
    "are at their read scales and lambda = O(1) (claims.attention_score_scale_moment (4): (m + lambda P) / "
    "(1 + 2 lambda) <= m + lambda A); assumed: the exact output's softmax remainder (2 e^{2M} M^2 sum_k w_k |v_k|) "
    "stays below a fixed fraction of the linearised output's root mean square, and the common part m and overlap P "
    "do not fall below their read scales",
    consequence=("attention_score_scale_moment",))

GAUSSIAN_SCORE_MOMENT_REGIME = Stated(
    "Gaussian score moment regime",
    "The overlap read assumes fresh independent iid Gaussian W_q, W_k, W_v, independent of the exactly normed "
    "shared input, and score variance lambda <= s_0 with s_0 fixed along the ray. The cited Gaussian upper "
    "comparison E[o_j^2] <= C sigma_v^2 (m + lambda P) additionally requires head_dim > 32 s_0 eventually "
    "(p36 (50), the P36 check section 3). This is a stated assumption, not checked from "
    "exponents or base constants. Growing head_dim or vanishing lambda can satisfy it eventually; fixed small "
    "head_dim at nonvanishing lambda need not. Without it the overlap read is conditional and can be false: "
    "rare concentrated rows can dominate the mean square. The bounded-score Lean theorem supplies no Gaussian "
    "tail bound. No exact-output Gaussian comparison outside this regime is claimed.")

HEAD_AVERAGED_SCORES = Stated(
    "head-averaged scores",
    "with a growing retained score axis (heads, positions) at a fixed contracted size d, the exponents read scores, "
    "score changes and head shares as averages (mean squares) along it, which converge at a fixed step count (heads, "
    "canonical-rate SGD: shown in P43, not formalised; other optimizers stated). No bound uniform along it holds: over "
    "H heads the max score d^-1/2 q.k is ~ ln(H) / sqrt(d) at init, and after t steps the max score and change is "
    "O_P(ln^k_t H) with k_1 = 3 and k_2 = 5, both attained by examples (t = 1 at a bounded initial readout norm), "
    "k_t = 3 (5^(t-1) + 1) / 2 for t >= 3, not known sharp (2t + 1 given stable raw-query Grams or frozen output "
    "layers); with a positive mean change the max / mean share is O_P(ln^(2 k_t) H), changes alone included. The "
    "smallest weight over heads in a causal row p is, at init, H^(-beta_p + o_P(1)), beta_p = max_{q,r <= p} "
    "sqrt(2 (1 - C_qr) / d) > 0 for distinct tokens, so no per-head softmax constant is uniform; after t steps it is "
    "at least (p + 1)^-1 exp(-O_P(ln^k_t H)), and in the attaining examples -log P_min = Theta_P(ln^3 H) at t = 1 and "
    "Theta_P(ln^5 H) at t = 2. P43's results hold at fixed positions S, d and T, on frozen tokens of Gram C, under "
    "canonical-rate SGD with Lipschitz loss derivatives")

FIRST_STEP_COHERENCE_RATIOS = Stated(
    "first-step coherence ratios",
    "The function-space coherence factors read ratios of random quadratic forms (gamma^2 / w, the Wishart anisotropy) "
    "as ratios of their expectations, and a spectral step's response through the Daleckii-Krein divided differences; "
    "not proved, not exact at a fixed number of uses.",
    consequence=("step_function_space_coherent", "readout_coherence"))


# Diagnostic for a feature concat's training cotangent.
INPUT_PROPORTIONAL_UPDATE = Stated(
    "input-proportional consumer update",
    "the diagnostic estimates each part's gradient slice from its readers' column response; "
    "stated where `solve._concat_built` cannot decide those slices")

# stated by `parameterize` for training scales on a graph with a positions axis
PER_TOKEN_POSITIONS = Stated(
    "per-token positions",
    "the graph's `positions` (the sign-step P_eff's declared growth) is not grown with the tokens per step B: grown "
    "with B the lr counts B^1/2 twice (lr ~ B where sqrt(B) holds); P_eff's own B-dependence need not be a power "
    "(a target mean shared across uses makes it fall with B toward that mean's limit, `effective_positions.collisions`)")

# stated by `update_norms.UnitRMS(by="shape")` over an inner with no shape-fixed RMS (`Transform.full_rank_rms` None)
NOMINAL_SHAPE_RMS = Stated(
    "nominal shape RMS",
    "a shape-matched update RMS over a step whose RMS the shape does not fix divides by rho read as the inner's "
    "full-rank entry scale (`Transform.full_rank`): the rule's exponents rest on that reading, which no executed step "
    "realises (the transform does not execute)")

LOADED_SAMPLING_SDS = 3     # an axis's two-sided false-refusal level, in standard deviations, for a table's RMS drift
# per comparison (an axis's pair and third build): Bonferroni over the two keeps the axis's level
LOADED_COMPARISON_SDS = NormalDist().inv_cdf(1 - NormalDist().cdf(-LOADED_SAMPLING_SDS) / 2)

# stated by the bias and add primitives
SHIFTED_ZEROS = Stated(
    "shifted zero weights",
    "a bias, or a summand that is not itself restricted, added to attention weights that are zero outside their "
    "visible keys is nonzero at the hidden keys, so every key counts as visible (a bias still at its zero init shifts "
    "nothing: the count is then an upper bound)")

# stated by the offset and scale primitives
LOADED_TABLE_ENTRIES = Stated(
    "loaded table entries",
    "a fixed table read from the module's buffer at each scale (its shape may grow with a scaling axis) has Theta(1) "
    "entries: at the pair and third builds its RMS is within "
    f"{LOADED_COMPARISON_SDS:.2f} sampling sds of the base build's (sd sqrt(1 / (2 n)) per build: Gaussian entries, "
    f"which refuses heavier tails more often; Bonferroni over the two keeps a {LOADED_SAMPLING_SDS}-sd level per "
    "axis). A drift inside that noise passes: across a factor-2 pair a width^-1 drift up to 3 base entries, "
    "width^-1/2 up to 13. Every table gets this band; the offset's max(x, 1) is then exact, an upper bound if the "
    "table is smaller (a running mean is 0 at init), and a multiplied table is bounded away from zero. Three builds "
    "do not determine these laws")


# The lower side of the rule of a divisor D = sqrt(m + eps) or max(sqrt(m), eps) (`primitives.norm.through_floor`,
# P402 1c, 2c), stated per op where a consumer reads that side (`primitives.base.floor_read`); the eps crossovers
# (`solve._eps_crossovers`) place where the branch the rule reads ends.
_FLOOR_OUTPUT = (
    "each row is attenuated by A = m / D^2 <= min(1, m / eps), m its normalising second moment. The rule reads it on "
    "the branch E m selects at the base build: eps-free above eps, (E m / eps)^1/2 of that at or below. Each is an "
    "upper bound under every row law (E A <= min(1, E m / eps): averaging keeps it), attained iff E A is of the "
    "order min(1, E m / eps), which E m does not give (m = N with probability 1/N: E m = 1, E A ~ 1/N). Read as "
    "attained: a share of rows bounded below along the scaling axes keeps m at least a constant times E m")
_FLOOR_GRADIENT = (
    "the backward is (u_perp + rho u_par) / D, rho = eps / (m + eps), u the output gradient times the gain; an input "
    "change passes the same way. The rule reads the one factor 1 / D at E m, or at eps on the floor-bound branch. "
    "Under the rows' joint law of "
    "(u, m) that is no upper bound (the cotangent may weight rows of small m: m = N^a Z^2 gives E 1/(m + eps) ~ "
    "N^(-a/2), not N^-a), nor given by a floor on most rows' output (two floored factors need E[s_q^2 s_k^2], not "
    "their marginals); where eps dominates a radial cotangent passes at the full 1 / D even with no tangential part. "
    "Read as the gradient's order: E[(|u_perp|^2 + rho^2 |u_par|^2) / (m + eps)] is of the order "
    "E |u|^2 / (E m + eps)")
FLOOR_SIDES = ("output", "gradient")


def floor_attained(side: str, name: str) -> Stated:
    """What reading op ``name``'s floored divisor on ``side`` (`FLOOR_SIDES`) as attained rests on at init; its
    `Stated.remainder`: in training."""
    init, training = "on the rows of the init law.", "on the rows of every training step."
    if side == "output":
        trained = Stated("floored divisor attenuation attained in training", f"{name}: {_FLOOR_OUTPUT}, {training}")
        return Stated("floored divisor attenuation attained at init", f"{name}: {_FLOOR_OUTPUT}, {init}",
                      remainder=trained)
    if side == "gradient":
        trained = Stated("floored divisor gradient at its mean moment in training",
                         f"{name}: {_FLOOR_GRADIENT}, {training}")
        return Stated("floored divisor gradient at its mean moment at init", f"{name}: {_FLOOR_GRADIENT}, {init}",
                      remainder=trained)
    raise ValueError(f"floored divisor side {side!r}: one of {FLOOR_SIDES}")


FLOOR_ROWS_CHECK, SINKHORN_RANGE_CHECK = "upstream_floor_rows", "sinkhorn_logit_range"     # `primitives.base.Premise`
POOL_OUTPUT_CHECK = "pool_output_floor"
# those confirming a premised location (`lower_premise`)
PREMISE_CHECKS = (FLOOR_ROWS_CHECK, SINKHORN_RANGE_CHECK, POOL_OUTPUT_CHECK)


def lower_premise(check: str, name: str, premises: list) -> Stated:
    """What placing ``name``'s crossover location from premised base values rests on, per ``check``
    (`primitives.base.Premise`): `floor_rows_above_eps`, `sinkhorn_logits_bounded` or `pool_output_floored`."""
    if check == FLOOR_ROWS_CHECK:
        return floor_rows_above_eps(name, [p.source for p in premises])
    if check == SINKHORN_RANGE_CHECK:
        return sinkhorn_logits_bounded(name, premises)
    if check == POOL_OUTPUT_CHECK:
        return pool_output_floored(name, premises)
    raise ValueError(f"{name}: no premise is checked by {check!r}")


# where a base value's premise is read (`validate.premise_readings`)
AT_BOTH_BUILDS = ("It places this crossover's location from the base build's value, applied at another build: it is "
                  "read at init at the base build and at the build applying it (there the value moved by its derived "
                  "exponent), on the inputs read; nothing past them or past init is shown.")


def sinkhorn_logits_bounded(name: str, premises: list) -> Stated:
    """What placing ``name``'s crossover location from a multi-stream residual's mean rests on
    (`primitives.stream.Stream.base_value`): each mixing's logits within its derived bound H*."""
    bounds = ", ".join(f"{p.source} (H* = {p.bound:.6g})" for p in premises)
    return Stated("sinkhorn logits within the retention bound",
                  f"{name}: every executed logit Z of {bounds} has |Z| <= H*, the edge of the range "
                  "where the spread invariant holds and the stream's mean keeps at least 1/2 of its start's mean "
                  "square over the base build's blocks (claims.STREAM_MEAN_RETENTION, claims.SINKHORN_ROW_DEFECT), so "
                  "the stream's base value is at least its start's times sqrt(1/2), held as executed. "
                  f"{AT_BOTH_BUILDS}", check=SINKHORN_RANGE_CHECK)


def pool_output_floored(name: str, premises: list) -> Stated:
    """What placing ``name``'s crossover location from a softmax pool's lower base value rests on
    (`primitives.pool.Pool.base_value`): its executed output's RMS."""
    from .primitives.pool import LOGIT_SHARE
    floors = ", ".join(f"{p.source} (RMS >= {p.bound:.6g})" for p in premises)
    return Stated("pool output at its premised base value",
                  f"{name}: the executed pooled outputs {floors} have RMS at least the lower base "
                  f"value read, claims.POOLED_BASE_LOWER at values and logits keeping a declared share {LOGIT_SHARE:g} "
                  "of their base RMS. That claim bounds a population moment over Gaussian logit-map entries (the "
                  "logits given the input Gaussian; under another `init_law.InitLaw` only this check confirms it), "
                  f"which no sampled input RMS certifies for the executed weights. {AT_BOTH_BUILDS}",
                  check=POOL_OUTPUT_CHECK)
DIVISOR_ROWS_AT_BUILD = Stated(
    "divisor rows above eps at the build",
    "A floored divisor whose crossover has no derived location is on its eps-free base branch at a build where every "
    "row of it, read at init on the user's module built there and its example inputs, has its normalising moment above "
    "its epsilon: rows after an update, in training mode or on unseen inputs are not read.", check="divisor_rows")


def floor_rows_above_eps(name: str, sources: list[str]) -> Stated:
    """What placing ``name``'s crossover location from its ``sources``' (floored norms upstream) output base values
    rests on (`primitives.base.Base.lower`): no exponent reads it."""
    return Stated("upstream floored rows above eps",
                  f"{name}: every row of {', '.join(sources)} has its normalising second moment above its epsilon at "
                  "the trace and target sizes, so each row's attenuation is at least 1/2 (a clamp's 1) and their "
                  "output base value, else only an upper bound, is one from below too. It places this crossover's "
                  "location only; it is read at init at the build applying it, on the inputs read: nothing past them "
                  "or past init is shown.", check=FLOOR_ROWS_CHECK)


def floor_branch(name: str, bound: bool, bases: str) -> Stated:
    """The side of its floor ``name``'s mean base moment is read on (`primitives.base.floor_bound`), stated where the
    branches' exponents differ (`floor_read`); ``bases``: what it is read from."""
    side, branch = ("at most", "floor-bound") if bound else ("above", "eps-free")
    return Stated("floored divisor base branch",
                  f"{name}: at the base build the mean of its rows' normalising second moment is {side} its epsilon: "
                  f"the rules read the {branch} branch, whose exponents differ from the other's along the axes the "
                  f"moment moves on, up to its recorded crossover (past it undetermined). Read from {bases}, with the "
                  "data's scale, the init constants and every other base constant the rules leave open at 1.",
                  check="floor_branch")


# What reading a floored normaliser as a scale symmetry rests on (`primitives.norm.Norm.exactly_scale_free`).
NORM_EPS_NEGLIGIBLE = Stated(
    "norm eps negligible",
    "on every row this reading uses, at init and in training, the normaliser's floor is negligible beside its "
    "normalising second moment m. An added epsilon passes the share rho = eps / (m + eps) of a rescaling of its input "
    "(x . dF/dx = rho F(x)); a clamp is degree 0 only on rows strictly above it. The reading takes rho = 0: the "
    "output unchanged by the rescaling, the gradient along it zero (m >= eps would only bound rho by 1/2).")
# The TP limit's reading of a normaliser over a fixed statistic (`norm._tail_guard`): d > 4 is checked, this is the rest
NORMALISER_TAIL = Stated(
    "normaliser input tail",
    "a normaliser over a fixed statistic of d free entries with no eps in the width limit (eps is zero or the "
    "statistic outgrows it) reads its input law near 0: a bounded density there is assumed, not checked from the "
    "particles, so its leading gradient's mean square "
    "(E ||x||^-2) and that mean square's particle estimate (variance E ||x||^-4) are finite at the checked d > 4 (d > 8 "
    "under a step linear in the gradient, whose b reads that gradient twice); a lower order's order-k derivative term "
    "needs d > 2k for its mean square and d > 4k for its estimate, unchecked.")
# `norm._tail_guard` where the limit keeps eps (a statistic of width order 0) and the input's order is at most the threshold
FIXED_EPS_PARTICLES = Stated(
    "fixed-eps particles",
    "a normaliser over a fixed statistic whose rows are particles, at width order 0, keeps its executed eps in the "
    "limit: eps bounds its derivatives (||DF|| <= eps^-1/2), so the pulled-back gradient's moments "
    "are finite; where its input's vanishing order is at most 4 (8 under a step linear in the gradient) or underived "
    "they are bounded only by eps^-p E A^p / (E Z)^p (Z the particle statistic, A its producer tangents' envelope). Its "
    "particle error is read as the replicas' t-interval, its bias uncertified (`kappa particle bias`), screened (not "
    "certified) by `kappa._doubling`: the paired replicas' particle variance must halve per doubling of V. Not "
    "derived.")
# `norm._clamped_l2` where the clamp's branch reads an input whose particle noise the tape does not track
CLAMP_BRANCH_PARTICLES = Stated(
    "clamp branch particles",
    "an L2 clamp x / max(||x||, eps), eps > 0, decides each row's branch on an input carrying untracked particle "
    "error d (`select.UNTRACKED`): its branches agree on the threshold (x / eps), so its leading value moves by O(d) "
    "as a smooth map's; its Jacobian jumps by -u u^T / eps (u = x / ||x||) on the rows d carries across. Assumed, not "
    "derived: the signed, cotangent-weighted effect of those jumps on what is read is O(1/V), as a smooth map's "
    "particle bias. A smooth density of ||x0|| and a centred d of RMS O(V^-1/2) do not imply it: d = +-V^-1/2 "
    "radially below eps and 0 above is centred, yet every crossing is outward and the mean jump is of order "
    "V^-1/2 / eps.")

# `DeltaRule.radial_inputs`: which delta-rule positions may be degenerate, and why some inputs stay readable there
DELTA_RULE_ROWS = Stated(
    "delta-rule output rows",
    "the delta rule's output at position t, o_t = V_t w with w_s = beta_s q_t . P(t, s) k_s, vanishes with order at "
    "least min(t + 1, dk, dv) (bounded densities of the query, key and value rows near the zero set), the value matrix "
    "V_t of t + 1 <= dv rows is injective almost surely with finite conditioning moments (E sigma_min(V_t)^-p), the "
    "decay is bounded away from 0 and beta has finite inverse moments: so on the positions of order at most the "
    "normaliser's threshold a change of v, of a per-head decay or of beta (with erasure too) moves o_t by O(|o_t|).")

FIXED_NORM_GROUP_ENTRIES = Stated(
    "fixed norm group entries",
    "a norm statistic over a fixed group whose extent the graph does not declare has at least two entries per group "
    "(three when centred), so its backward keeps a tangential part and the change through it is attained; a group of one entry "
    "is a declared count, which the engine reads as zero, never this premise.")

SOFTPLUS_RARE_STRADDLE = Stated(
    "rare threshold straddles",
    "the expected fraction of a softplus / sqrt_softplus input's entries whose step crosses torch's threshold 20 "
    "(x_i <= 20 < x_i + d_i or the reverse) is O(E ms(d)), so the delta rule's [dx] is claims.ACT_SOFTPLUS_LIPSCHITZ's "
    "bound without a floor; a straddling entry moves by up to tau = log(1 + e^-20) ~ 2e-9 whatever d. With an "
    "unbounded input (a Gaussian pre-activation, a nonzero change) entries straddle with positive probability at "
    "every N, adding about tau^2 p_X(20) E|d| ~ N^delta to E ms(Delta) (~2e-105 E|d| for unit variance): the "
    "hypothesis fails for delta < 0, where the [dx] exponent drops that floor, an approximation. In float32 "
    "log1p(e^20) rounds to 20.0: the jump exists only over R and in float64",
    consequence=("act_softplus_lipschitz",))

NORMALIZED_STREAM_TRANSPORT = Stated(
    "normalised-stream transport",
    "For every normalised residual, at every interpolation point of a fixed number of optimizer steps, "
    "initialization included, evaluated at the "
    "streams the training inputs execute: the operator norm of every stream Jacobian D h_m / D h_l (where it exists, "
    "else the Lipschitz constant of the block composition: ReLU kinks are crossed along the interpolation), "
    "restricted from the tangent space at h_l to the tangent space at h_m, is at most K for all l < m; the block "
    "average (not the minimum) of K_l Lambda_l is at most K, K_l the branch's "
    "Lipschitz constant and Lambda_l <= min(1 / sqrt(eps_b), 2 / sqrt(ms + eps_b)) the local constant of the floored "
    "normaliser ending it, ms the mean square it divides by at the realised states (eps_b > 0; the raw branch RMS is "
    "not bounded below at fixed width in general, findings log 2026-11-07); and every pre-normalisation sum has RMS at "
    "least 1/K. K is free of depth at each fixed width, with high probability over a random initialization and "
    "uniformly over a bounded range of the base learning rate, and grows at most subpolynomially in width. Special "
    "case: at alpha = 1 the transport bound follows from the K_l Lambda_l average clause (`ngpt_transport_local`); "
    "that average is open. Risks: over the whole sphere, or trained, the bound can fail polynomially in width for "
    "activations whose derivative grows polynomially (p32, unverified gpt-pro answer, Thm 4.1, Thm 5.1: auxiliary "
    "loss, one Adam step, fixed large L). That answer's section 9 plausibility discussion covers only a depth-first "
    "limit with bounded phi' and phi'' "
    "and a final-output loss; it establishes no transport bound and gives no plausibility argument for ReLU or "
    "joint width-depth limits. The engine enforces none of these restrictions",
    special_cases=("ngpt_transport_local",))

INIT_STREAM_BRANCH_ORTHOGONALITY = Stated(
    "init stream/branch orthogonality",
    "a normalised residual's stream and branch, whose product a per-layer random weight flips, are read at their "
    "width-limit cross moment 0 (width before depth): at width n it is O(n^-1/2) per layer, so at a fixed width a deep "
    "enough stack can break the depth-uniform lower bound on the stream (`normalized_residual_forward_lower`)")

SYMMETRIC_ACT_INPUT = Stated(
    "symmetric activation input",
    "an activation's pre-activation is symmetric at init (z and -z alike in law): the lower bounds of silu, gelu, "
    "gelu_tanh, hardswish and hardsigmoid pair phi(z) with phi(-z), so a skewed or shifted input (a bias, a mean) can "
    "put the output below the bound (relu's, silu's and gelu's backward bounds pair phi'(z) with phi'(-z) alike: "
    "the gradient); relu6's also reads E z^4 = 3 v^2, a centred Gaussian's. Discharged for the "
    "paired ones where each input entry's sign flips alone under a law-preserving slice flip, the slices growing along "
    "every axis the input grows along, so a width average reads the symmetric law (`measurable.symmetric_input`)",
    consequence=("act_hardsigmoid_forward",))

NONCANCELLING_CHANGE_TERMS = Stated(
    "change terms not anticorrelated",
    "the terms a sum's or a product's change rule adds (an input's change beside another's, a factor's change on the "
    "other factor, their second-order product: `add_bound`, `mul_delta`, `gain_delta`) are pairwise nonnegatively "
    "correlated, so each is attained (`noncancel_sum`); a tie between anticorrelated terms can cancel below it")

# the conditional rows of the delta rule's memory sums and gradient paths (claims.recurrence, `positivity.ATTAINS`)
ATTAINED_MEMORY_SUM = Stated(
    "attained memory sum",
    "a delta rule's sums over its memory's positions reach their read scale up to a constant, uniformly along the "
    "ray: the read sum_s a_s v_s (and the value gradient's) its Cauchy-Schwarz bound where read aligned and its CLT "
    "second moment where read uncorrelated (claims.delta_rule_readout_moment), and the state ||S_t|| its bound b "
    "min(t, 1 / (1 - a)) (claims.delta_rule_state_bound): the writes over the effective memory do not cancel below "
    "the reading. Exact in mean square under readout_moment (2)'s hypothesis; assumed elsewhere",
    consequence=("delta_rule_readout_moment", "delta_rule_state_bound"))

ATTAINED_GATE_CHANGE = Stated(
    "attained gate change",
    "a decay gate's change exp(-5 sigmoid(x + dx)) - exp(-5 sigmoid(x)) reaches its Lipschitz bound (|dx| / 4 times "
    "5, claims.act_lipschitz) up to a constant, uniformly along the ray: a fixed fraction of the input change's mean "
    "square sits on entries where x and x + dx lie in [-2, 2], where the gate's slope is at least 5 e^-5 / 11 "
    "(act_bounded_decay_change_lower)")

ATTAINED_GATE_GRADIENT = Stated(
    "attained gate gradient",
    "a decay gate's input x has mean square at most 1 and its incoming gradient is independent of x, so its backward "
    "reaches the [g] term (act_bounded_decay_backward_lower: E[g^2 phi'(x)^2] >= c (1 - E x^2 / 4) E g^2). The "
    "BOUNDED_INPUT requirement fixes only x's exponent (<= 0), not this constant: an O(1) input on the gate's cap "
    "(x <= -19, e.g. tanh(.) - 25) has phi' = 0 there and passes no gradient",
    consequence=("act_bounded_decay_backward_lower",))

ATTAINED_SCAN_GRADIENT = Stated(
    "attained scan gradient",
    "a delta rule's key, write-strength and decay gradients reach the larger of their write- and erasure-path "
    "readings up to a constant, uniformly along the ray (claims.delta_rule_backward_key / _beta / _decay bound "
    "them above by sqrt(2) times it): each path's pairing of the state gradient with the state, key and value over "
    "the key and value channels does not cancel below its read channel sums, and with erasure the two paths do not "
    "cancel each other (write/erasure path noncancellation)",
    consequence=("delta_rule_backward_key", "delta_rule_backward_beta", "delta_rule_backward_decay"))

LAYER_NORM_UNCORRELATED = Stated(
    "LayerNorm uncorrelated coordinates",
    "a LayerNorm input's feature coordinates have off-diagonal products summing to zero in expectation "
    "(sum_{i != j} E[x_i x_j] = 0), so centring multiplies its expected mean square by 1 - 1/n; a common mean or "
    "correlations, including those created by an earlier LayerNorm, violate this. The first-step rule plugs this "
    "expected mean square into ms / (ms + eps) and 1 / sqrt(ms + eps) (a concentration step, O(1/sqrt n) at fixed "
    "width), as does its backward's (1 + r(2 - r))/n (`layer_norm_backward_lower_init`)",
    consequence=("centred_mean_square",))

# Stated by every non-centred norm (`primitives.norm.Norm`), read by its backward rule.
BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE = Stated(
    "bounded radial share beyond the sample",
    "the output gradient's radial share stays below a constant c < 1 along the scaling axes and in training, so the "
    "input gradient is the output gradient times the gain over the divisor (exact in exponent); a consumer reading "
    "the output's magnitude at a higher order than its direction (a loss on it) breaks this: over-estimate, stable. At "
    "init, in the width limit of a finite Gaussian-init Tensor Program (i.i.d. Gaussian matrices, pseudo-Lipschitz "
    "nonlinearities, fixed length and fan ratios) whose output feeds a fixed set of matrices w each used forward "
    "before transposed, P39 (unverified; Lean proves only the algebraic core `radial_share_bound`, given "
    "orthogonalities the limit is not shown to supply) bounds the share by 1 - prod_w (1 + fan_out_w / fan_in_w)^-1; "
    "a consumer's backward built from its own forward output (a loss on W y) can make it Theta(1), not ~1/n "
    "(measured: tests/test_transpose_bounds.py, width 512)",
    consequence=("rms_norm_backward", "l2_norm_backward"))
FIRST_STEP_ROW_SPACE = Stated(
    "first step row space",
    "a first step running another rank than its rules read acts on the measured inputs with the update's gain at that "
    "rank (`rules.update_gains`): exact where those inputs lie in the first update's row space, its rank set by the "
    "rows per step (r = B T uses <= the fans), as the first step's own inputs do; not derived where a fan sets it.")
FIRST_STEP_ALIGNMENT = Stated(
    "first-step alignment",
    "an aligned or sign-coherent first update of a matrix whose fan-in grows (`Structure.ALIGNED`, `Structure.SIGN`) is "
    "a sum over the r rows x_p of the step (B T per use), and acts on its own inputs with the gain its rules read "
    "(`rules.update_gains`, a sum over fan-in: LLN) to within sqrt(1 + nu), nu = sum_{p != q} (<x_p, x_q> - m)^2 / "
    "sum_q |x_q|^4 the other rows' overlaps over the own terms (m their mean: a mean the rows share acts coherently; "
    "nu ~ r / fan_in for independent rows). Premise: that factor's exponent along the axis stays within the conformance "
    "allowance; it fails where B T reaches a growing fan (the overlaps lead and fall, a CLT sum). The rows' weights "
    "(output gradients) are read as incoherent; one base build reads nu, not its exponent (`nu >= 1`: partial).",
    check="first_step_alignment")
SMALL_POLAR_RETRACTION = Stated(
    "small polar retraction",
    "a first step retracted onto a Stiefel manifold (s x polar) moves the weight no farther than the step itself to "
    "within the conformance allowance: the polar map's excess over the step is second order in the step over s, and is "
    "not derived (a sphere's radial one is, `validate._update_checks`).")
BOUNDED_RADIAL_SHARE = Stated(
    "bounded radial share",
    "at init, on the statistics sampled at the base build, the output gradient times the gain is not radial: its part "
    "orthogonal to the normalised input exceeds the rounding floor (what follows reads the output's direction, not only "
    "its magnitude).",
    check="bounded_radial_share",
    remainder=BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE)

BOUNDED_CENTRED_SHARE = Stated(
    "bounded centred share",
    "a centred norm's output gradient u (gain times dy) keeps its share in span{1, y} below a constant c < 1 (1 the "
    "constant over the centred entries, y the normalised output; `layer_norm_backward` annihilates the first exactly and "
    "shrinks the second by eps / (ms + eps)), so the input gradient is u over the centred input's divisor (exact in "
    "exponent); a consumer summing or averaging the output over the "
    "centred entries, or reading its magnitude (a loss on it), breaks this: over-estimate, stable")

SHARED_BATCH_MEAN = Stated(
    "shared batch mean",
    "a batch-statistics norm's input entries of one feature share a nonzero mean across examples and positions (what "
    "the norm removes), so their sum is aligned (gain K); for centred entries this is an upper bound, so its "
    "round-to-nearest stagnation size (`breaks`) is early there")

BATCH_COUPLED_STATISTICS = Stated(
    "batch-coupled statistics",
    "a norm's batch statistic couples the examples. Width and depth rules read a fixed batch, the backward's batch-mean "
    "and radial parts below a fixed fraction of the gradient; batch and duration rules read the step as a mean of B "
    "per-example gradients, at leading order in B only (O(1/B) cross-example covariances, an O(1/(B positions)) shift "
    "of the loss)")

IN_BATCH_SCORES = Stated(
    "in-batch scores",
    "a contraction across the batch (e.g. CLIP's in-batch logits) reads the batch's examples as the positions of one "
    "sequence, at the traced batch size: width and depth rules hold at a fixed batch. Each example's scores read every "
    "other example at O(1), so batch and duration rules, which read the step as a mean of independent per-example "
    "gradients, are not derived")


# stated by `precision.accumulation`
MEAN_INDEPENDENT_ROUNDING = Stated(
    "mean-independent rounding",
    "round-to-nearest accumulation errors satisfy Connolly-Higham-Mary's Model 4.7: each addition's relative error "
    "delta (|delta| <= u) has zero mean given the earlier ones and the operands. Round to nearest is deterministic, so "
    "this is a model; it fails for repeated terms and once terms fall below half the spacing at the partial sum "
    "(stagnation), `docs/papers/higham_mary.md`")

BOUNDED_PARTIAL_SUMS = Stated(
    "bounded partial sums",
    "every partial sum of a recursively computed sum has second moment at most the whole sum's (true, in any order, "
    "when the terms' uncentered products E[x_i x_l] are nonnegative, e.g. the `rules.sum_gains` model); the computed "
    "partial sums are read as the exact ones, to first order in u K")

GAUSSIAN_ENTRIES = Stated(
    "gaussian entries",
    "a stored tensor's entries are i.i.d. N(0, rms^2) rounded to the format (exact for a weight at a Gaussian init)")
TRAINED_GAIN_READING = Stated(
    "trained gain reading",
    "a sum's gain |result| / |term| is read at the derivation's trained scales or training gradients, where training "
    "has made it as coherent as it gets: an upper bound at init, so its round-to-nearest stagnation size (`breaks`) "
    "is early there")

UNIFORM_IDS = Stated(
    "uniform ids",
    "a lookup's ids follow the one-hot encoding's law (`param_geometry.LOOKUP_ENCODINGS`: uniform, two uses share an "
    "id with chance 1 / size), so a typical row's gradient sums batch x uses / size terms (at uses ~ size the largest "
    "carries a log factor) and its mean-loss gradient is max(1 / size, 1 / uses) of one use's (`vocabulary.read_share`): "
    "its lr, eps and decay rest on it. A skewed law (Zipf) gives its top id more terms and a larger gradient; `breaks` "
    "bounds the safe size from above only for a K that is attained",
    check="uniform_ids",
    consequence=("linear_lookup_rows",))

WINDOW_IDS = Stated(
    "window ids",
    "a lookup at ids computed from the token ids reads them independently of the other lookups' ids (a shifted id "
    "adds terms as an independent use would). An enumerated map (`graph.IdMap`) is exact at the traced builds, "
    "replayed elsewhere and refused where its rows leave its count's law; the buffers it reads held fixed in training; "
    "the derivation reads each reached row a 1 / rows share")

SPREAD_IDS = Stated(
    "spread ids",
    "computed ids not enumerated (several positions, e.g. an n-gram hash; a map reading other values; tokens no table "
    "reads) spread over Theta(table) rows; refused where a map of the tokens alone reaches rows growing slower than "
    "its table",
    check="uniform_ids")


INDEPENDENT_TOKENS = Stated(
    "independent tokens and targets",
    "token inputs i.i.d. over positions and targets independent of the inputs: the first-step constants' model of the "
    "data, approximate for text, whose next token depends on its context (`DataLaw`)")


@dataclass(frozen=True)
class DataLaw:
    """The data's own laws, a structural input of the first-step constants (`step_constants.step_constants`): not derivable
    from the graph, so stated, and measured by a probe where they matter (as SOAP's spectral decay, todo P2.12).

    ``tokens``: the unigram law of the one-hot token inputs, i.i.d. over positions (None: uniform over the vocabulary).
    ``targets``: the law of the targets, drawn independently of the inputs (None: uniform, a *random target*: every use's
    cross-entropy gradient is independent of the others'); a skewed law gives every use the same mean gradient 1/V - pi, whose
    shared part sums coherently across uses (the table of text laws against the random-target one: docs/findings_log.md).
    Both are independent of the inputs by assumption: a language model's next token depends on its context, which a unigram
    law does not see, so the measured text law is a bound on how much the target law can matter. ``targets_filled``: the
    targets' law is the tokens' (`from_counts` without target counts), not declared."""
    tokens: tuple[float, ...] | None = None
    targets: tuple[float, ...] | None = None
    targets_filled: bool = False
    gaussian_target_rms: float | None = None    # a squared error's real targets: Gaussian (`mse_targets`)
    declares: ClassVar = {"data law": ("tokens", "targets")}    # `supplied`: both laws given decide it

    def __post_init__(self):
        for name in ("tokens", "targets"):
            law = getattr(self, name)
            if law is not None and not (type(law) is tuple and law
                                        and all(type(p) is float and math.isfinite(p) and p >= 0 for p in law)
                                        and math.isclose(math.fsum(law), 1.0, rel_tol=0, abs_tol=1e-9)):
                raise ValueError(f"DataLaw.{name}: not a probability vector (a tuple of finite nonnegative floats summing to 1)")

    @classmethod
    def zipf(cls, classes: int) -> "DataLaw":
        """Uniform tokens, targets Zipf-distributed (p_i proportional to 1 / i) over ``classes``."""
        weights = [1 / (i + 1) for i in range(classes)]
        return cls(targets=tuple(w / math.fsum(weights) for w in weights))

    @classmethod
    def from_counts(cls, tokens=None, targets=None) -> "DataLaw":
        """The empirical laws of token counts (``targets``: the counts of the next-token labels, default the tokens' own)."""
        def law(counts):
            counts = tuple(float(c) for c in counts)
            total = sum(counts)
            return tuple(c / total for c in counts)
        return cls(None if tokens is None else law(tokens),
                   law(targets if targets is not None else tokens) if (targets is not None or tokens is not None) else None,
                   targets_filled=targets is None and tokens is not None)

    def mse_targets(self) -> Stated:
        """What a squared error's first step reads of its targets; undeclared raises."""
        if self.gaussian_target_rms is None:
            raise ValueError("a squared error reads its targets' law: declare DataLaw(gaussian_target_rms=...)")
        return Stated("squared-error targets", "real targets Gaussian (kurtosis 3, mean absolute value sqrt(2 / pi) "
                      f"times the RMS), zero-mean, RMS {self.gaussian_target_rms:g}, independent of the inputs and "
                      "across entries; other target laws (e.g. +-1) are not declarable")

    def statements(self) -> tuple[Stated, ...]:
        """What the constants assume about the data, for the report."""
        def describe(law):
            return "uniform" if law is None else f"a given law (collision probability {sum(p * p for p in law):.3g})"
        targets = "the tokens' law (filled in)" if self.targets_filled else describe(self.targets)
        stated = Stated("data law", f"token inputs {describe(self.tokens)}; targets {targets}")
        return (stated if self.targets_filled else supplied(self, stated)), INDEPENDENT_TOKENS


INPUT_TYPES = (DataLaw,)    # the user-input types whose ``declares`` decide assumptions (`supplied`)


@dataclass(frozen=True)
class SpectralProbe:
    """The eigenvalues of the second-moment matrix of a tensor's feature vectors over the uses of a batch, measured by a probe
    (a validation-only input to probe-conditioned first-step diagnostics, never to derived group constants): the
    activations' (``forward``) and the backward signals' (``backward``), by (tensor name, layer), in descending order, one per
    feature (the tensor's feature dims flattened) and measured at the shape they are used at. A spectral transform (Muon,
    Shampoo, SOAP) acts on the singular values of the gradient G = Delta X^T, which depend on the two covariances' spectra and
    not only their traces; the engine's default is flat spectra (independent coordinates), which over-estimates the response
    of Muon by 10-35% on a GPT's hidden matrices (docs/findings_log.md). Not derivable from the graph."""
    forward: dict = field(default_factory=dict, compare=False)
    backward: dict = field(default_factory=dict, compare=False)


# The desiderata the solver enforces on top of stability ("scale <= 1"), by name (`Assumptions.desiderata`), in
# canonical serialization order. Enforcement is all-or-nothing: if the requested requirements cannot all hold,
# the solver keeps its upstream-first stability solution and reports the unmet requirements. Stability
# alone leaves rescaling gauges and the residual multiplier against the block's learning rates undetermined; these
# two are what the solver's upstream-first order used to supply silently (docs/findings.md 2026-10-03 "Is the derived
# parameterization unique?"). This order does not define a priority or minimize violations.
DESIDERATA = ("non_lazy", "nondegenerate")

def desideratum_outcomes(open_members, failed) -> str:
    """"open: ...; failed: ...": members not shown to hold (`solve._decide_desiderata`), and members the derived point
    violates."""
    return " ".join(f"{label}: {'; '.join(sorted(members))}." for label, members in
                    (("open", open_members), ("failed", failed)) if members)


def nondegenerate_reads(open_reads, failed) -> Stated:
    """Enforced reads not shown nondegenerate (open: `solve._decide_desiderata`) or found vanishing (failed)."""
    return Stated(
        "nondegenerate reads",
        f"{desideratum_outcomes(open_reads, failed)} Each input an op reads against an O(1) scale of its own "
        "(`rules._regime`: an activation's knee, a softmax's temperature, a norm's eps) has trained scale Theta(1), "
        "so the op is not linearised in training; not derived here.")


def non_lazy_tensors(open_names, failed) -> Stated:
    """Tensors not shown non-lazy (open: `solve._decide_desiderata`) or `Derivation.lazy` (failed)."""
    return Stated(
        "non-lazy tensors",
        f"{desideratum_outcomes(open_names, failed)} Each changes under its own parameters' updates at least as much "
        "as its init scale (the layer is not linear in its parameters); not derived here.")


@dataclass(frozen=True)
class Assumptions:
    """Modelling choices that the derivation depends on. They are config, not truths.

    structures: each parameter's `Structure` of matrix updates (or a coherence beta), set by `solve.derive_for` from
        its optimizer (`Optimizer.structure_for`). ALIGNED fits SGD and Adam; FLAT orthogonalised updates (Muon,
        MuonH), whose same Frobenius size acts sqrt(min(fan_in, fan_out)) more weakly; INDEPENDENT acts like a
        random matrix. update_alignment: the structure of a parameter with no entry (a bare `derive`).
    propagation: how a fixed initial W acts on a *change* of its input (`Propagation`): the share of the change that
        was built through W^T, per use. None (default): derived from the graph and the parameterization by
        `derive` / `evaluate` (`provenance.derive_propagation`); rule-level calls read it as fully built
        (`Propagation()`: the operator-norm bound). An explicit value overrides the derivation.
    activation_alignment: how the *change* of one activation contracts with another (e.g. dq . k in
        attention), a `Coherence`: ALIGNED (training correlates them, LLN, which is why muP uses 1/d
        attention) or INDEPENDENT (CLT).
    activation_alignments: per op output, its own `activation_alignment` (`rules.activation_alignment`; e.g. the
        contractions a first step has not aligned yet, `bounds._unbuilt_alignment`).
    gradient_scale: which gradient scales to report (`GradientScale`). INIT: sums of independent terms
        cancel (CLT), as at init. TRAINING: training correlates the terms of sums such as sum_j g_j v_j or a
        shared parameter's gradient across heads, so they add coherently (LLN), and the update dW
        contributes to backprop through W^T. Training scales are the larger, so they are the ones
        stability needs.
    value_independence: beta in [0, 1]; the values attention averages over T key positions behave like
        T^beta independent ones (the coherence beta in `rules.sum_gains`). 1 = independent positions;
        smaller = correlated (repeated tokens, shared context). At init (uniform attention) the output is
        then ~ T^(-beta/2) of the value scale; their change is read the same way (`VALUE_CHANGE_COHERENCE`). See
        docs/findings.md for measured values.
    depth_coherence: how the blocks' update-built per-step changes add over the L blocks of a stream, the derivation's
        per-step sum standing for the horizon writes' Gram sum (`DEPTH_COHERENCE`): ALIGNED (default: a Gram ratio
        bounded below, `TRAINED_DEPTH_COHERENCE`, L terms add as L), or a user-stated beta in [0, 1] (a Gram ratio
        ~ L^-beta: the sum is L^(1 - beta/2); 1 is INDEPENDENT).
    capture_joint_law: whether data-dependent weighted selections and products satisfy
        `JOINT_CAPTURE_INDEPENDENCE`. UNKNOWN leaves their capture law unknown.
    update_ranks: per-parameter cap R on a FLAT update's rank (see `rules.update_gains`), a Mono, or the rank itself
        (`ExactRank`, a rank="auto" reading).
    fraction_steps: the trained parameters whose executed step reads a size of the whole step (`grades.rescaled` of
        `Optimizer.records_for`: a normalised sphere step, a measured RMS match, a graft), set by `solve.derive_for`:
        no coherent / own split of their structure is derived where the route reaches only selected members
        (`route._trained_uses`).
    depth_tied: output names of the stream updates whose L writes are read as one vector: those whose block has the
        SAME weights at every layer (`Graph.tie_depth`: one matrix used at all L layers, a looped / universal
        transformer; their layers' Jacobians coincide and their inputs are near-identical), and those whose write is
        built from nothing that differs across blocks at init (`roles.identical_writes`). Their L branch outputs and
        propagated changes add coherently (L), not as a random sum (sqrt L); so do a tied weight's gradient contributions
        where every update of its block is listed, elsewhere as `provenance.depth_copy_sums` derives them. None (default):
        derived from the graph's structure by `derive` (`roles.depth_tied_residuals`); a tuple overrides it.
    copy_common: output names of the sums over copies in a backward pass (`Primitive.copy_axes`: ``expand``'s gradient
        summed over the repeated copies) whose copies' gradients have a COMMON part at training scale, built by the
        updates of weights that act on the copies' paths and are not upstream of the shared value: that part adds
        coherently (copies), the rest as a CLT sum (copies / 2). At init the copies are independent and mean zero
        (``gradient_scale`` init). None (default): derived from the graph (`provenance.copy_common`); a tuple overrides it.
    grown_starts: output names of the residual streams whose start changes per step by more than its init scale (a
        readout's output): their zero-init writes are bounded over depth against max(init, the start's change)
        (`solve._start_change`); the stream's init scale is unchanged. None (default): derived by `derive` and
        `evaluate` from the parameterization (rule-level calls read none). A tuple overrides it.
    earliest: output names of the ops read at their stream block's earliest layer, an evaluation point as
        ``gradient_scale`` is (`solve.earliest_layer`): a stream op's blocks so far and a read's entries so far are
        O(1) there (`rulelang.vocabulary.attr`). Empty (default): the representative layer.
    sinkhorn_defect_decay: declared growth of the Sinkhorn iteration count: the copied-stream column-sum defect
        eps C rho^(K-1), C with any matrix-size factor (claims.SINKHORN_COLUMN_SENSITIVITY: C n-free in l1 over
        the logits, not per entry), is at most c eps prod N_axis^(-gamma_axis), a Mono of the gammas > 0
        (`Sinkhorn.copy_backward`).
        Default: fixed K, the defect keeps the gradient's scale. A stated modelling choice, not derived; each axis
        must be a scaling axis of the graph and the graph must have a Sinkhorn with eps > 0 (else `resolve_assumptions`
        raises). On the reachable fixed-size path only whether it is declared matters (the centered part dominates the
        maximum), the exponents gamma only through `Sinkhorn._source_constant`.
    broadcast_means: per-use overrides for broadcast parameter-gradient means. Missing uses derive exact zeros from
        loss invariances and otherwise state a Theta(1) loss/data mean (`provenance.broadcast_parameter_means`).
    desiderata: the requirements the solver enforces on top of stability, a subset of `DESIDERATA`: "nondegenerate"
        (a tensor read by a saturating op has trained scale Theta(1)) and "non_lazy" (no computed tensor outside a
        residual stream is lazy). If the upstream-first solution violates a requirement, the solver attempts to
        enforce all requested requirements together. If that attempt fails or its evaluated solution still violates
        a requirement, it keeps the upstream-first solution and reports the unmet requirements; it does not minimize
        violations or prioritize requirements. ``()`` is the pure upstream-first order
        (what `docs/findings.md` 2026-10-03 analysed).
        ``Derivation.unmet()["coupled"]`` reports sampled coupled rays where joint enforcement failed, even if
        the individual axes meet the requirements; stability checks remain in ``Derivation.issues``.
    init_coherent: per op read coherent at init along some dim, its output tensor and those dims' names. A summed dim
        (of a linear use summing over a growing side, a ``contract``, a feature reduction, a mix, a delta rule's keys;
        or a summed count, `Primitive.count_dims`: a position reduction's positions): terms differing along it may
        correlate (one source entry read along it, a copy, a shared mean) or E[w x] (E[a b]) can be nonzero because an
        operand carries the other's random source (weight reuse: a tied head reading its own embedding, shared query /
        key projections), which makes every dim coherent; its terms sum like a law of large numbers over those dims
        and like the CLT over the rest. A sum over copies (an expand's backward, a broadcast parameter's gradient; its
        copy dims, read as one): identical copies, or neither identical nor mean-zero (read coherent as a stated upper
        bound, `provenance.CopySum.bound`). An averaged count (`graph.AVERAGED`: attention's keys, a pool's block, a
        delta rule's memory, a route's top k): the average over a growing count is read as a
        coherent (LLN) sum, its Cauchy-Schwarz bound (`provenance.COHERENT_AVERAGE`). None (default): derived from the
        graph's structure by `derive` (`provenance.coherent_reads`); a tuple overrides it, naming dims of
        `rules.coherence_dims` (`provenance.CopySum.over` for a sum over copies) and, for a linear use or a delta rule's
        keys (one verdict), every growing summed one; one leaving out a bounded copy sum or the averaged count of a
        meeting average refuses.
    across_overlaps: per coherent average reading its score-value covariance (`RuleSet.reads_logits`), the exponent of
        P^1/2 of its input's Gram (P36, `provenance.GRAM_ACROSS_POSITIONS`). None (default): derived
        (`provenance.across_overlaps`); a tuple overrides it (an average not read coherent refuses).
        Exact-output reads retain the stated remainder and Gaussian head-bound hypotheses; the Gram is not their proof.
    held_selection: the change rules read every top-k selection held over the step, as conformance's measured passes
        execute them (`validate.HeldSelection`): no re-selection, so no flip term (claims.ROUTE_FLIP). Default: a step
        re-selects.
    route_margin_exponent: beta > 0 of the routes' margin law (`ROUTE_MARGIN`): a step r at the ranking tensor
        re-selects a fraction min(1, (r / sigma)^beta). Default 1, the Gaussian scores' (p22 Lemma 8); a stated
        modelling choice, not derived.
    steps: the run's optimizer steps T, a fact of the user's run (the traced example is its step's batch and positions,
        `trace`): a Gaussian source's vector queries through T + 1 snapshots, which the trained backward scale's
        certificate counts (`backward_scale`). None: not stated, so no source is certified by its query count.
    weight_reads: (parameter, why its executed step reads the weight other than through products) for the trained
        parameters whose optimizer does (a retraction, a trust ratio, L2 coupled into a nonlinear step), set by
        `solve.derive_for` from the optimizer (`backward_scale.weight_read`). None (a bare `derive`): not known for any.

    Strings are accepted for every choice ("aligned", "1/2", ...) and coerced; unknown values raise
    ValueError. A `Beta` must lie in [0, 1]; route_margin_exponent need only be positive (it may exceed 1).
    """

    update_alignment: Structure | Beta = field(default=Structure.ALIGNED, metadata=UNNAMED)
    structures: tuple[tuple[str, Structure | Beta], ...] = field(
        default=(), metadata={"names": "param", "fallback": "update_alignment"})
    propagation: Propagation | None = field(default=None, metadata={"nested": Propagation})
    activation_alignment: Coherence = field(default=Coherence.ALIGNED, metadata=UNNAMED)
    activation_alignments: tuple[tuple[str, Coherence], ...] = field(
        default=(), metadata={"names": "tensor", "fallback": "activation_alignment"})
    gradient_scale: GradientScale = field(default=GradientScale.TRAINING, metadata=UNNAMED)
    value_independence: Beta = field(default=Beta("1"), metadata=UNNAMED)
    depth_coherence: Coherence | Beta = field(default=Coherence.ALIGNED, metadata=UNNAMED)
    capture_joint_law: JointLaw = field(default=JointLaw.UNKNOWN, metadata=UNNAMED)
    update_ranks: tuple[tuple[str, Mono | ExactRank], ...] = field(default=(), metadata={"names": "param"})
    fraction_steps: tuple[str, ...] = field(default=(), metadata={"names": "param"})
    init_coherent: tuple[tuple[Tensor, tuple[str, ...]], ...] | None = field(default=None, metadata={"names": "random"})
    across_overlaps: tuple[tuple[str, Mono], ...] | None = field(default=None, metadata={"names": "tensor"})
    depth_tied: tuple[str, ...] | None = field(default=None, metadata={"names": "tensor"})
    copy_common: tuple[str, ...] | None = field(default=None, metadata={"names": "tensor"})
    grown_starts: tuple[str, ...] | None = field(default=None, metadata={"names": "tensor"})
    earliest: tuple[str, ...] = field(default=(), metadata={"names": "tensor"})
    sinkhorn_defect_decay: Mono = field(default=Mono(), metadata=UNNAMED)
    broadcast_means: tuple[tuple[str, BroadcastMean], ...] | None = field(default=None, metadata={"names": "tensor"})
    desiderata: tuple[str, ...] = field(default=DESIDERATA, metadata=UNNAMED)
    held_selection: bool = field(default=False, metadata=UNNAMED)
    route_margin_exponent: Fraction = field(default=Fraction(1), metadata=UNNAMED)
    steps: int | None = field(default=None, metadata=UNNAMED)
    weight_reads: tuple[tuple[str, str], ...] | None = field(default=None, metadata={"names": "param"})

    def __post_init__(self):
        def put(name: str, value) -> None:
            object.__setattr__(self, name, value)

        put("update_alignment", _unit(structure(self.update_alignment), "update_alignment"))
        put("structures", tuple((name, _unit(structure(how), f"structure of {name}"))
                                for name, how in self.structures))
        if self.propagation is not None and not isinstance(self.propagation, Propagation):
            raise ValueError(f"propagation must be a Propagation or None, not {self.propagation!r}")
        put("activation_alignment", _parse(self.activation_alignment, Coherence, False, "activation_alignment"))
        put("activation_alignments", tuple((name, _parse(how, Coherence, False, f"activation_alignment of {name}"))
                                           for name, how in self.activation_alignments))
        put("gradient_scale", _parse(self.gradient_scale, GradientScale, False, "gradient_scale"))
        put("capture_joint_law", _parse(self.capture_joint_law, JointLaw, False, "capture_joint_law"))
        try:
            beta = Beta(self.value_independence)
        except ValueError:
            raise ValueError(f"unknown value_independence {self.value_independence!r}: expected a fraction") from None
        put("value_independence", _unit(beta, "value_independence"))
        how = _unit(coherence(self.depth_coherence), "depth_coherence")       # beta 0 / 1 are aligned / independent
        put("depth_coherence", {Beta("0"): Coherence.ALIGNED, Beta("1"): Coherence.INDEPENDENT}.get(how, how))
        for named in name_fields():
            if len(named.path) == 1 and getattr(self, named.path[0]) is not None:
                put(named.path[0], tuple(getattr(self, named.path[0])))
        if not is_mono(self.sinkhorn_defect_decay) or any(p <= 0 for _, p in self.sinkhorn_defect_decay.powers):
            raise ValueError(f"sinkhorn_defect_decay must be a Mono of positive exponents, not {self.sinkhorn_defect_decay!r}")
        if self.init_coherent is not None:
            entries = tuple((output, tuple(dims)) for output, dims in self.init_coherent)
            if any(not dims or not all(isinstance(d, str) for d in dims) for _, dims in entries):
                raise ValueError("init_coherent entries name an output tensor and a nonempty tuple of dim names")
            put("init_coherent", entries)
        for name in ("across_overlaps", "broadcast_means", "init_coherent"):    # one entry per output (as Lean reads)
            names = [getattr(output, "name", output) for output, _ in getattr(self, name) or ()]
            duplicates = sorted(output for output in set(names) if names.count(output) > 1)
            if duplicates:
                raise ValueError(f"duplicate {name} outputs {duplicates}")
        if self.broadcast_means is not None:
            if any(not isinstance(mean, BroadcastMean) for _, mean in self.broadcast_means):
                raise ValueError("broadcast_means values must be BroadcastMean instances")
            put("broadcast_means", tuple(sorted(dict(self.broadcast_means).items())))
        unknown = sorted(set(self.desiderata) - set(DESIDERATA))
        if unknown:
            raise ValueError(f"unknown desiderata {unknown}: expected a subset of {DESIDERATA}")
        put("desiderata", tuple(d for d in DESIDERATA if d in self.desiderata))
        try:
            beta = Fraction(self.route_margin_exponent)
        except (TypeError, ValueError):
            raise ValueError(f"route_margin_exponent must be a fraction, not {self.route_margin_exponent!r}") from None
        if beta <= 0:
            raise ValueError(f"route_margin_exponent = {beta} must be positive")
        put("route_margin_exponent", beta)
        if self.steps is not None and (isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 0):
            raise ValueError(f"steps must be a nonnegative integer or None, not {self.steps!r}")

    def held_for(self, name: str) -> tuple:
        """What the assumptions hold for the parameter or tensor ``name``, each field's default filled in (a restated
        default is no difference): equal for two names they treat alike."""
        def read(named: NamedField):
            value = held(self, named.path)
            if value is None:
                return None
            fallback = None if named.fallback is None else getattr(held(self, named.path[:-1]), named.fallback)
            return {entry_name(e): e[1] if isinstance(e, tuple) else True for e in value}.get(name, fallback)

        return tuple(read(named) for named in name_fields())


class NamedField(NamedTuple):
    path: tuple[str, ...]        # attribute path from the `Assumptions`
    kind: str                    # "tensor" or "param" names, or "random": tensors matched by random source
    fallback: str | None         # sibling attribute read for an unlisted name


def name_fields(cls: type | None = None, path: tuple[str, ...] = ()) -> tuple[NamedField, ...]:
    """Every field of `Assumptions` holding names, nested dataclasses included, as each field declares it: metadata
    ``names`` (the kind, or None for a field naming nothing) or ``nested`` (the dataclass whose fields to read).
    Entries are names, tensors or (name or tensor, value) pairs (`entry_name`); `solve._without_pruned`,
    `parts._aliased` and `Assumptions.held_for` all walk it; a field declaring neither or both raises (the declaration
    is read, never the annotation)."""
    found = []
    owner = cls or Assumptions
    for f in fields(owner):
        where = f"{owner.__name__}.{f.name}"
        if not f.metadata.keys() & {"names", "nested"}:
            raise TypeError(f"{where} declares neither names nor nested metadata")
        if f.metadata.keys() >= {"names", "nested"}:
            raise TypeError(f"{where} declares both names and nested metadata")
        if "nested" in f.metadata:
            found += name_fields(f.metadata["nested"], path + (f.name,))
        elif f.metadata["names"] is not None:
            found.append(NamedField(path + (f.name,), f.metadata["names"], f.metadata.get("fallback")))
    return tuple(found)


def entry_name(entry) -> str:
    named = entry[0] if isinstance(entry, tuple) else entry
    return named if isinstance(named, str) else named.name


def held(owner, path: tuple[str, ...]):
    """The value at ``path`` below ``owner``; None where a nested dataclass is absent."""
    for attr in path:
        if owner is None:
            return None
        owner = getattr(owner, attr)
    return owner


def with_held(owner, path: tuple[str, ...], value):
    """``owner`` with the value at ``path`` replaced (unchanged where a nested dataclass is absent)."""
    inner = getattr(owner, path[0])
    if len(path) > 1:
        value = None if inner is None else with_held(inner, path[1:], value)
        if inner is None:
            return owner
    return replace(owner, **{path[0]: value})


def _unit(value, what: str):
    """A beta must lie in [0, 1] (K_eff between 1 and K); enum members pass through."""
    if isinstance(value, Beta) and not 0 <= value.fraction <= 1:
        raise ValueError(f"{what} = {value} is outside [0, 1]")
    return value
