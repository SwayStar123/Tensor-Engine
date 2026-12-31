"""Modelling choices the derivation depends on, each from a fixed vocabulary.

Every choice is an enum or a coherence exponent (`Beta`). The enums are `Choice`s (`StrEnum`s): a member
equals, hashes, formats and reprs as its string value, so ``Structure.FLAT == "flat"``, ``f"{Structure.FLAT}"``
is ``flat`` and every serialisation is unchanged from the strings they replace. Strings are accepted
wherever a choice is expected and validated on the way in, so a typo raises ValueError instead of silently
selecting another branch.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from fractions import Fraction
from statistics import NormalDist
from typing import TYPE_CHECKING, ClassVar, NamedTuple

from .checks import Passed
from .exponents import ONE, Envelope, Mono, Var, is_mono, ray_label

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
    """How a sum of K terms of size 1 adds up (`rules.sum_gains`); a fraction beta (`Beta`) is the third kind."""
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
    default: Mono | Envelope | None = field(default=ONE, metadata=UNNAMED)

    def __post_init__(self):
        from . import core
        shares = tuple(self.shares)
        for use, share in (("default", self.default), *shares):
            if share is None or is_mono(share) and all(share.get(axis) <= 0 for axis in share.axes):
                continue        # a monomial is <= 0 on every ray exactly when no power is positive
            ray = core.witness(share, ONE)
            if ray is core.UNKNOWN:
                raise ValueError(f"propagation share for {use}: cannot verify {share} <= 0 without the verified core")
            if ray is not None:
                raise ValueError(f"propagation share for {use} must be <= 0 on every ray; {share} is positive on "
                                 f"{ray_label(ray)}")
        # one entry per use (the last given wins), in name order: equal assumptions compare equal
        object.__setattr__(self, "shares", tuple(sorted(dict(shares).items())))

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
CHECKS = {"floor_branch": ("floored divisor eps-free branch", "floored divisor floor-bound branch"), "dense_gradient_support": ("dense gradient support",),
          "bounded_radial_share": ("bounded radial share",), "fixed_id_law": ("fixed id law",),
          "row_memory": ("row memory",), "row_step_hits": ("row step hits",),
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
class Premise:
    """A premise a claim rests on (`Claim.rests`) that is stated where it is used, built from values only the use has,
    its builder naming it ``name``."""
    name: str


SELECTED_MEAN_CENTERING_PREMISE = Premise("selected-mean centering")
ORTHOGONAL_SATURATED_BRANCH_PREMISE = Premise("orthogonal saturated Newton-Schulz branch")
PER_LAYER_BUFFERS_DIFFER = Premise("per-layer buffers differ")
WRITES_MEAN_ZERO_OVER_DEPTH = Premise("writes mean zero over depth")
DEPTH_TIED_BLOCKS = Premise("depth-tied blocks")


@dataclass(frozen=True)
class Stated:
    """A named assumption a rule makes that is not a modelling choice: fixed, owned by the primitive or transform
    that makes it, and reported with the derivation that used it (e.g. a softmax derivative read for spread
    attention, K_eff ~ K; an orthogonalised update with a flat singular spectrum over its rank).

    ``special_cases``: claims proving the assumption itself in a narrower setting their statements name; it does not
    discharge it, and `tools/formalization_map.py` reports it with the flag. ``entails``: (child, claim) pairs, the claim declaring
    in `Claim.entails` that it proves this implies the child (`deduplicates`); not part of its identity. ``rise``: for
    a finite-size factor the rules read at its asymptote 1, its closed form (op, size, uses, degrees) -> the factor
    (`crossover.Rise`).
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
    (`provenance._gradient_flow`); not part of its identity. ``family``: a premise stated per op (`per_op`), its name
    the family's at the op; not part of its identity. ``at``: the ops, tensors or parameters it is stated at, so
    ``statement`` reads the same at each (`format_stated` lists them). ``kinds``: the op kinds whose readings of
    the claims resting on it (`Claim.rests`) rest on it (empty: every op's). ``reasons``: why the engine states it
    there (e.g. a verdict per parameter), free text shown after the statement. ``convention``: engine bookkeeping, not a
    premise on the user's model or data: a derivation records it in `Derivation.conventions`, never in ``stated``,
    and a rule never rests on it; not part of its identity. ``whole``: a premise on the whole model, stated for the
    whole derivation and never for one op (the core's `wholePremises`); not part of its identity."""
    name: str
    statement: str
    special_cases: tuple[str, ...] = ()
    entails: tuple[tuple[Stated, str], ...] = field(default=(), compare=False, repr=False)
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
    at: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    family: str | None = field(default=None, compare=False, repr=False)
    convention: bool = field(default=False, compare=False, repr=False)
    whole: bool = field(default=False, compare=False, repr=False)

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
        if self.check and (self.family or self.name) not in CHECKS.get(self.check, ()):
            raise ValueError(f"{self.name}: check {self.check!r} is not a validate function that checks this "
                             "assumption")
        if self.irreducible and (readers := sorted(n for n, c in CLAIMS.items() if self.name in c.premises)):
            raise ValueError(f"{self.name}: a premise of the readings of {', '.join(readers)} is not irreducible")
        for child, _ in self.entails:
            self.entailment(child)

    def entailment(self, child: Stated) -> str | None:
        """The claim proving this implies ``child`` (`entails`); None: none is declared. ValueError if the named claim
        is not registered or does not declare the pair."""
        from .claims import CLAIMS
        name = next((name for entailed, name in self.entails if entailed == child), None)
        if name is not None and (name not in CLAIMS or (self.name, child.name) not in CLAIMS[name].entails):
            raise ValueError(f"{self.name}: its entailment of {child.name!r} names {name!r}, not a registered claim "
                             "declaring that it proves the pair")
        return name

    def deduplicates(self, child: Stated) -> bool:
        """Whether ``child``, stated beside this at one use, need not be: a claim proves this implies it and dropping
        the child leaves it reported (`reports`)."""
        return self.entailment(child) is not None and self.reports(child)

    def reports(self, child: Stated) -> Passed:
        """Whether ``child``, dropped beside this, stays reported: this is stated (rung STATED) or its referenced claims
        also discharge the child (else the child would be orphaned). ValueError on an unregistered reference."""
        from .claims import CLAIMS
        if not self.references:
            return not (self.check or self.irreducible)
        if missing := [name for name in self.references if name not in CLAIMS]:
            raise ValueError(f"{self.name}: references {missing}, not registered claims")
        return any(child.name in CLAIMS[name].discharges for name in self.references)

    @property
    def rung(self) -> Rung:
        self._validate_evidence()
        return (Rung.REFERENCED if self.references else Rung.CHECKABLE if self.check else
                Rung.IRREDUCIBLE if self.irreducible else Rung.STATED)

    @property
    def line(self) -> str:
        """Its name (its family's, for a per-op one), where it applies (`at`), its statement and its reasons."""
        return f"{self.family or self.name}{_at(self.at)}: {self.statement}{_why(self.reasons)}"

    @property
    def evidence(self) -> str:
        """How a user checks it, from its evidence (`rung`)."""
        rung = self.rung
        if rung is Rung.CHECKABLE:
            return f"check: validate.{self.check}"
        if rung is Rung.REFERENCED:
            return f"proved in a stated setting: claims {', '.join(self.references)}"
        if rung is Rung.IRREDUCIBLE:
            fields_ = ", ".join(name for name, _ in self.irreducible.values)
            return f"decided by your input: {self.irreducible.owner.__name__}({fields_})"
        return "no validate check"

    def refused_by(self, error: Exception, sites: tuple[str, ...] = ()) -> Stated:
        """This statement read where an evaluation was refused, with the refusal's message (an engine limit, e.g. the
        scale cap, is no derived result); ``sites``: where it was refused (none: derivation-wide)."""
        why = f"read so because an evaluation was refused: {type(error).__name__}: {error}"
        if not sites:
            return replace(self, reasons=self.reasons + (why,))
        return replace(self, at=self.at + sites, reasons=self.reasons + (f"{', '.join(sites)}: {why}",))


def format_stated(stated, issues=()) -> str:
    """One line per assumption, those stated at several ops merged by (family or name, statement, evidence) with the
    ops listed, and how to check it; then one per unresolved issue (`Derivation.unresolved`)."""
    groups: dict[tuple[str, str, str], tuple[list[str], list[str]]] = {}
    for item in stated:
        ops, reasons = groups.setdefault((item.family or item.name, item.statement, item.evidence), ([], []))
        ops += [op for op in item.at if op not in ops]
        reasons += [reason for reason in item.reasons if reason not in reasons]
    return "\n".join([*(f"{name}{_at(ops)}: {statement}{_why(reasons)} [{how}]"
                        for (name, statement, how), (ops, reasons) in groups.items()),
                      *(f"unresolved: {issue}" for issue in issues)])


def _at(ops) -> str:
    return f" (at {', '.join(ops)})" if ops else ""


def _why(reasons) -> str:
    return f" ({'; '.join(reasons)})" if reasons else ""


def beside(items: tuple) -> tuple:
    """``items`` with each statement's `Stated.remainder` right after it, where not already stated."""
    out = []
    for item in items:
        out.append(item)
        if isinstance(item, Stated) and item.remainder is not None and item.remainder not in (*items, *out):
            out.append(item.remainder)
    return tuple(out)


class Deduplicated(NamedTuple):
    """A stated assumption dropped beside one that provably implies it at the same use (`calculus.deduplicated`)."""
    child: Stated
    parent: Stated
    claim: str


class Decision(Choice):
    """How the engine decided an obligation in place of stating it (`Decided`)."""
    DERIVED = "derived"     # derived from the graph and descriptors
    BOUNDED = "bounded"     # replaced by a sound bound, the rules reported not maximal
    UNDECIDED = "undecided" # the engine could not decide it: it stays stated, counted unchecked
    FAILED = "failed"       # refuted, or failed where it may be false: counted unchecked


@dataclass(frozen=True)
class Decided:
    """An obligation the engine decided itself (`Derivation.decided`): its ``name``, ``outcome`` and ``reason`` (the
    derivation, bound or failure). A failed reading with a ``ray`` is refuted only on that witnessed ray. ``at``: the op
    outputs it was decided at (empty: every op; the certificate checker reads a premise's statement elsewhere)."""
    name: str
    outcome: Decision
    reason: str
    ray: str | None = None
    at: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "outcome", _parse(self.outcome, Decision, False, "decision"))
        if not self.name or not self.reason or (self.ray is not None and not isinstance(self.ray, str)):
            raise ValueError(f"decided obligation {self.name!r}: a name and a reason, with an optional ray label")
        if self.outcome is Decision.FAILED and self.at:
            raise ValueError(f"decided obligation {self.name!r}: a failure is not scoped to ops")


EXCHANGE_EXECUTION_ARITHMETIC = Stated(
    "exchange execution arithmetic",
    "Exchange certificates prove identities of real update formulas. Equality of finite-precision trajectories "
    "additionally assumes that both runs' intermediates and states remain representable without losing nonzero "
    "contributions to underflow, and that rounding commutes with the rescaling. The derivation checks neither premise; "
    "finite inputs and outputs alone do not establish them, nor does validation at another dtype or scale.")


@dataclass(frozen=True)
class Monotonicity:
    """Whether a direction map T is monotone, <T(A) - T(B), A - B> >= 0 for all A, B (its mean response under any
    noise is then positive semidefinite), with the proof or witness ``why`` states. ``violation``: (A, B) -> how far
    the executed map's <T(A) - T(B), A - B> can fall below 0 (a float rank cut's), rounding aside; None: not at all."""
    monotone: bool
    why: Stated
    violation: Callable | None = field(default=None, compare=False, repr=False)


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


def attained_divisors(name: str) -> Stated:
    """The forward scale of one divisor whose upper bound is not known to be attained (`solve.build`)."""
    return per_op("attained divisors", name,
                  "Rules divide by these forward scales, read as attained. Their bound is not shown attained; below "
                  "it, the quotient is larger than derived.")


def _sites(pairs) -> dict:
    """``at`` and ``reasons`` of (name, reason) ``pairs``, sorted (independent of op order)."""
    return {"at": tuple(sorted({name for name, _ in pairs})),
            "reasons": tuple(sorted(f"{name}: {why}" for name, why in pairs))}


def attained_change_uncancelled(uses) -> Stated:
    """Readings of an attained change (a read, or a tensor found non-lazy) beside an unattained remainder
    (`Derivation.unattained_delta`); ``uses``: (tensor, how it is read)."""
    return Stated("attained change not cancelled",
                  "Each reading takes the attained part of a change as a lower bound of the whole, whose unattained "
                  "part (a claim, update or input part, or the blocks' writes beside a stream start's change) is not "
                  "shown strictly below it on every axis, assuming that part does not cancel it; where it does, the "
                  "change can fall below its attained part.", **_sites(uses))


ONE_SIDED = "one-sided gradient coefficients"


def consumer_sum_noncancellation(sums) -> Stated:
    """Gradients summed over several consumers with no witness of attainment (`solve._state_consumer_sums`: neither
    strict dominance, `noncancel_strict_dominance`, nor fresh weights, `fresh_weight_conditioning_sum`); ``sums``:
    (tensor, its consumer and use counts)."""
    return Stated("consumer-sum noncancellation",
                  "Each tensor's gradient sums its consumers' contributions and is read at the largest of them; no "
                  "witness shows the sum attained (one consumer, one contribution strictly above the others on every "
                  "axis, or at init every contribution but one through its own fresh sign-symmetric weight), so the "
                  "reading assumes the contributions do not cancel it; where they do, the gradient and the "
                  "coefficients read from it upstream are upper bounds.", **_sites(sums))


# why a gradient is only an upper bound (`Derivation.unattained_grads`, by order: `solve._attained_by_order`): its
# paths rest on `attainment.Unattained`, `provenance.bounded_copy_sums` or a zero-init weight
UNREACHED_GRADIENT = ("no attained backward path reaches its order: each path of it rests on an unattained claim "
                      "reading, a sum over copies read coherent as a bound or passes a weight that is exactly zero at "
                      "init, or the attained part's envelope is incomparable with it (read unattained)")


def one_sided_gradient_coefficients(readers) -> Stated:
    """Coefficients read from a gradient that is only an upper bound (`Derivation.unattained_grads`); ``readers`` maps
    a parameter to those coefficients. The solve's desiderata read the structural attainment
    (`solve.unattained_gradients`), the reported bounds this one."""
    return Stated(ONE_SIDED,
                  f"For these parameters' gradients {UNREACHED_GRADIENT}. So they are upper bounds and the "
                  "coefficients read from them are one-sided: where the gradient is below its bound, a gradient-scaled "
                  "step and the decay derived from its lr or from the gradient (coupled L2) are off by the shortfall "
                  "and epsilon is larger than the gradient it tracks. The solve counts such an update as meeting its "
                  "desideratum where the graph's structure alone attains it.",
                  at=tuple(sorted(readers)),
                  reasons=tuple(f"{name}: {', '.join(coefficients)}" for name, coefficients in sorted(readers.items())))


def previous_solve_fixed_point(saturations, trained, off: dict) -> Stated:
    reads = [(name, label) for label, names in (("saturation divisor", saturations), ("trained scale", trained))
             for name in sorted(names)]
    return Stated("previous-solve fixed point",
                  "These reads, held at the previous solve's value, form a self-consistent fixed point that is not "
                  "proved maximal or independent of where the solve starts.",
                  at=tuple(dict.fromkeys(name for name, _ in reads)),
                  reasons=tuple(f"{name}: {label}" for name, label in reads)
                  + tuple(f"not exact for {name}: held at {read}, its scale at the returned point is {returned}"
                          for name, (read, returned) in off.items()))


PRODUCT_KEPT = "per-axis product kept, joint optimality is not checked"
# what a coefficient qualified by a premise (`solve.QUALIFYING_KINDS`) is
MAXIMALITY_UNCHECKED = "per-axis product kept or built share bounded: maximality is not checked"


SAMPLED_COUPLED_RULES = Stated(
    "coupled rules sampled",
    "Where several axes grow together, each rule is the min or max of linear pieces, read by finite differences on "
    "sampled rays where no certified atlas covers its axes, or summed from its axis groups' rules (certified atlases "
    "among them); either way it is checked at sampled rays' certificates only, not on every ray along which its axes "
    "grow together.")
# decided, never stated (`Derivation.decided`): a held crossed-fan init, a `NotMaximal` (`solve._crossed_init_held`)
CROSSED_FAN_INITS = Stated(
    "crossed-fan inits held",
    "A crossed fan's init held at the product of its per-axis rules is stable and below its joint stable bound: "
    "decided as that `NotMaximal` gap, or refused (`NotDerived`) where it is not below it.")
PER_AXIS_PRODUCT_KEPT = Stated(
    "per-axis product kept",
    "Where several axes grow together, the joint rule is not derived: the per-axis product is returned, its joint "
    "maximality not checked.")
BUILT_SHARE_BOUNDED = Stated(
    "built shares bounded",
    "Each built share (the share of an input's change built through the weight's own transpose) is read at an upper "
    "bound, also where it is pinned or the shares do not settle: every size is monotone in a share, so the rules "
    "resting on it are stable; their maximality is not checked.")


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


def joint_rule(kind: Checked, owners, reasons) -> Stated:
    """The statement of the rules of one unexact `Checked` kind at ``owners``; ``reasons``: their verdicts'."""
    return replace(_JOINT_RULES[kind], at=tuple(owners), reasons=tuple(reasons))


NESTED_SHARE = "a built part passing its use again has at most that use's share"


NESTED_BUILT_SHARE = "nested built share"


def nested_share(names, given: bool) -> Stated:
    what = ("as Assumptions.propagation gives them, not checked against the shares they imply" if given
            else "as fixed points or bounds of the shares they imply")
    return Stated(NESTED_BUILT_SHARE,
                  f"The built shares of the changes these uses read (the shares of their input changes built through "
                  f"their own weights) are below 1: {what}. Those bound the sizes reached from no change only where "
                  f"{NESTED_SHARE} (the built sweep reads it at that share, which is not monotone in the change: not "
                  "derived).", at=tuple(names))


PROPAGATION_START = "built shares' start"


def propagation_start(names, bottom: str, whole: str) -> Stated:
    """``bottom``, ``whole``: what the runs from nothing built and from the whole change built reached (or why not)."""
    return Stated(PROPAGATION_START,
                  f"The built shares' iteration is not a monotone ascent and reaches {bottom} from nothing built but, "
                  f"from the whole change built, {whole}: the rules read the first; no derivation selects it.",
                  at=tuple(names))


READOUT_COHERENCE = "readout coherence"
READOUT_COHERENCE_GENERIC = "readout coherence, generic constants"


def readout_coherence(readouts: dict[str, tuple[str, ...]]) -> tuple[Stated, ...]:
    """The coherence condition of the readouts read with the coherent gain (`provenance.coherent_readouts`: parameter ->
    why a term's sign can flip): at every base constant for those with no reason, generically for the others. The
    coherent reading (claims.PROPAGATION_SPLIT) is attained, and W's init maximal, only under Lean
    `Soundness.Coherence k` (claims.SOUNDNESS_STAGE1)."""
    condition = ("The derivation reads each readout's init weight W acting on its input's change dx with the coherent "
                 "gain (claims.PROPAGATION_SPLIT); that reading is attained, and W's derived init maximal, only while "
                 "the coherence coefficient (1/n) sum_j Z_W,j dx_j stays bounded away from zero (Lean "
                 "Soundness.Coherence k, claims.SOUNDNESS_STAGE1)")
    covered = tuple(name for name, reasons in sorted(readouts.items()) if not reasons)
    generic = {name: reasons for name, reasons in sorted(readouts.items()) if reasons}
    out = []
    if covered:
        out.append(Stated(READOUT_COHERENCE, condition + ". For the first step on one sample at one position (which "
                          "the exponents do not record), one use per matrix, assume the path decomposes into "
                          "same-vector Gram actions, additive increments and paired monotone slopes, with "
                          "one-signed inputs to own-update products. These local contributions are nonnegative; "
                          "their composition and nonvanishing at every base constant are assumptions. "
                          "Proved at every depth for the "
                          "bias-free MLP with a scalar readout under Soundness.Hyp (claims.SOUNDNESS_STAGE1). Checked "
                          "numerically at the derived exponents over a small grid of init and step constants, k = 2 "
                          "and 3, SGD and Adam, two seeds, for relu, bounded_decay, hardsigmoid, relu6, sqrt_softplus, "
                          "softplus, sigmoid and tanh with biases (tests/test_readout_coherence.py); every other case "
                          "rests on the sign argument alone, unchecked. A batch, a reused matrix or later steps are "
                          "not covered.", at=covered, special_cases=("soundness_stage1",)))
    if generic:
        out.append(Stated(READOUT_COHERENCE_GENERIC, condition + ". No sign argument covers every base constant, so "
                          "it is assumed for generic base constants only; where it vanishes a larger init of W is "
                          "stable (measured: a monotone, non-odd, sign-indefinite activation such as 1 + logsigmoid "
                          "zeroes it at one constant).", at=tuple(generic),
                          reasons=tuple(f"{name}: {'; '.join(reasons)}" for name, reasons in generic.items())))
    return tuple(out)


def traced_power_law(axis: str, values: tuple) -> Stated:
    """What the frontend reads along a width-like axis from its builds (`frontend._Builder.exponents`)."""
    return Stated(f"traced power laws along {axis}",
                  f"Every extent, scalar and RMS the trace reads along {axis} is one power law over its builds at "
                  f"{axis} = {', '.join(map(str, values))} (integers and scalars exact over the pair; at the "
                  "third build integers within one rounding, scalars exact or an exact power of such a traced "
                  "integer extent, else refused even if rounded; loaded tables within their sampling noise): a clamp "
                  "outside these builds is not seen by the derivation (e.g. a sliding attention window wider than every "
                  "traced key count reads as causal). Setup on a target refuses one in its parameter "
                  "shapes, FX operations or a value the trace reads in every build, at the target's example input "
                  "(`Traced.check_forward`); not one in a branch taken only for other input shapes.")


def traced_extent_guards(guards: tuple[str, ...]) -> Stated:
    """The conditions on input extents Dynamo's export traced the forward's Python branches under
    (`frontend._extent_guards`)."""
    return Stated("traced extent guards",
                  f"The forward's Python control flow on input extents was traced where {'; '.join(guards)} (Dynamo's "
                  "guards on the exported builds): a branch taken outside them is not seen by the derivation.")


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
    return Stated("declared P_eff",
                  f"A sign-like update reads P_eff = {positions} effective positions in its weight gradient per step, "
                  "as declared or derived from the declared positions (the graph's or the use's positions), not from "
                  "the data: it is fixed along every axis it does not name. For jointly Gaussian positions the "
                  "covariance count is Q S_ii / (S g)_i^2, where S is the positions' covariance matrix, g their "
                  "backward coefficients and Q = g^T S g the summed gradient's variance; mu^-2 is pi/2 times that "
                  "count. For jointly Gaussian positions, diagonal S makes it Theta(P) if the contributions "
                  "|g_p| sigma_p stay comparable; partial independence (value_independence > 0 along seq) alone does "
                  "not establish this, nor does vanishing covariance. In general the gain reads mu^-2 for the actual "
                  "sign response mu = E[x sign G], with E x^2 = 1, rather than the covariance count.")


ACTIVATION_ALIGNMENT = Stated(
    "activation alignment",
    "A change of an activation contracts with another activation or change over a growing count K with the coherence "
    "`Assumptions.activation_alignment` declares (`rules.sum_gains`): aligned, gain K (LLN: training correlates them, "
    "the muP reading behind 1/d attention), an upper bound that overstates the change where they are unrelated; "
    "independent, gain K/2 (CLT), which understates it where training aligns them.")


VALUE_CHANGE_COHERENCE = Stated(
    "value-change coherence",
    "A change of the values an average reads (attention over keys, pooling over a block) is read as carrying the "
    "values' common part over the positions and no more (`rules.value_change_gains`). A typical reading, not a bound: "
    "a position-shared value change (a value bias, an input shift common to every position) averages without "
    "shrinking, so the change is under-estimated; activation_alignment=\"aligned\" covers that case.")


RANDOM_FORWARD_INDEPENDENCE = Stated(
    "random forward independence",
    "The exact init moment of W x requires the weight row to be independent of its input vector (or the joint second "
    "products to factorise). A noncoherent contraction proves neither this independence nor CLT-sized fluctuations: "
    "even functions of a reused weight can retain dependence. Decided at a use whose W is a random draw x does not "
    "depend on, x not grown from a zero init (`measurable.independent_where_read`).",
)

GAUSSIAN_INIT_DRAWS = Stated(
    "Gaussian init draws",
    "Every draw read by the compiled init program or by a tall or per-token backward band is i.i.d. Gaussian "
    "with a nonzero base constant (the default `InitLaw.GAUSSIAN`). Every compiled parameter, including "
    "each deterministic gain, has a nonzero base constant κ. Zero-law biases start at zero by a separate "
    "mask, not by setting κ to zero. These conditions apply to the whole program (including the projected "
    "input column and readout), not just the marked rows. The square-program limit concerns complete feature rows at "
    "multiples of the checked common base, with one example and one position. It does not cover unequal "
    "total widths or uniform or orthogonal initialization. Condition on "
    "the data and fixed features, independent of these draws. The guarantee is per example, on the event that "
    "each projected feature is nonzero (a fixed ReLU can vanish with positive probability). Its width-independent "
    "norm, one for a lookup, enters the layer's base constant. The "
    "certificate checker then reads through the master theorem the init forward rows and output gradients the "
    "program's class allows (`Netsor.limitOps`; an output gradient where its row tie holds, `gradNode_route_sound`).",
    whole=True,
)

SPLIT_DRAW_LAW = Stated(
    "propagation split's draw law",
    "A matrix whose action on an input change is read split into a part built through its transpose and the rest "
    "(claims.PROPAGATION_SPLIT) has the split's operator-norm tail and CLT term under its init law: proved for i.i.d. "
    "Gaussian entries; for a uniform or orthogonal init (`init_law`, restated there) an unproved extension.",
)

UNBUILT_CHANGE_INDEPENDENCE = Stated(
    "unbuilt change independence",
    "A change's part not built through W^T (all of it at a `Propagation` share of None, declared or derived; a "
    "dropout mask's noise) is read as independent of W, so W's init acts on it with the CLT gain over a growing "
    "fan-in (claims.PROPAGATION_SPLIT's `e`). Exact for a fresh mask on an input independent of W at init; in "
    "training the change's history depends on W through the forward pass.",
)

VANISHING_Z_DOT = Stated(
    "vanishing Z-dot",
    "The CLT reading of W x at init assumes every Z-dot coefficient vanishes: E ∂Z^x/∂Ẑ^{Wᵀy} = 0 "
    "(`docs/papers/tp3.md` 9b). Decided at a use whose W is a random draw x does not depend on, x not grown from a "
    "zero init (`measurable.independent_where_read`): there the reading is exact.",
    special_cases=("propagation_zdot", "netsor_transpose_zdot"),
)

SMOOTH_ZDOT_INPUT = Stated(
    "smooth Z-dot input",
    "The input x of a use of W after its other side is a continuous function of h = k' W u (and of parts independent "
    "of W), with dx_i/dh_i existing off a countable set of each line (relu's kink included), x and dx_i/dh_i "
    "polynomially bounded: Stein's lemma in each entry of W gives its Z-dot term's mean (claims.TRANSPOSE_REUSE_STEIN). "
    "Read as y's u-component to Theta it also needs sum_i E[dx_i/dh_i] not to cancel and <h, x> to concentrate on "
    "its mean: proved for x coordinatewise in h (independent rows), premised where x reads h through other layers.",
)

ZDOT_OWN_TERM = Stated(
    "Z-dot own term",
    "A use of W after its other side carries each vector u fed there times k k' s^2 sum_i E[dx_i/dh_i] (x its input, "
    "h = k' W u): its mean at every width for Gaussian W where one vector was fed, it reads no W and x reads W only "
    "through W u, for u and x's map fixed or drawn independently of W (claims.TRANSPOSE_REUSE_STEIN). With several "
    "fed vectors, a fed vector reading W, x reading W through another use, or a uniform or orthogonal init "
    "(`init_law`, restated there) it is Yang's Z-dot, exact only in the width limit (`docs/papers/tp3.md`), and the "
    "engine pairs each fed vector with the rows' largest scale: an upper bound.",
    special_cases=("transpose_reuse_stein",),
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
    "summed CLT parts nor adding coherently past a constant, at init and at training gradient scale: `random backward "
    "independence` for the sum, which claims.TRANSPOSE_EVENT_PROGRAM does not give (it bounds each vector, with "
    "probability >= 1 - delta and only at d_w >= 64 ln 9 (1 + rho) cap / eps^2 or more). That the sum's coherent part "
    "keeps one use's is `use-sum noncancellation`.",
)

MATRIX_FAN_SIZES = Stated(
    "matrix fan leading sizes",
    "On each growth ray every matrix extent divided by its declared power of width tends to its declared base "
    "size. This allows bounded rounding error on growing extents, not a rounded reference size standing in for "
    "a different leading constant. A trace alone does not establish this contract.",
)

TOKEN_PULLBACK = Stated(
    "step-zero token pullback",
    "At this use the standardized Gaussian draw is jointly independent of all other parameters, inputs, "
    "buffers, noise and targets. These data determine the pre-use values and measurable input rows. The "
    "actual initial cotangent is the jointly measurable partial derivative in the product panel of the sum "
    "of declared per-entry losses, executing the bound downstream terms with the recorded token layout and "
    "all remaining data held fixed. The number of tokens is polynomial on each covered ray. The finite "
    "epsilon bound additionally requires actual token counts at most the declared count monomial and "
    "actual fans at least the declared fan monomials; rounding need not preserve these inequalities.",
)

PRODUCT_SCALE_COEFFICIENT = Stated(
    "product scale coefficient",
    "The backward product W0^T g at a use `backward_scale` certifies is read at its CLT size s^2 fan_out ms(g) with "
    "coefficient 1, every coordinate and slice alike. Only the whole vector's scale is certified; "
    "the coefficient and that delocalisation are assumed. The Gaussian band (claims.TALL_BACKWARD_SCALE) "
    "applies for any g on growing fan-in rays with a strict limiting aspect gap and the stated matrix fan "
    "leading sizes. The base need not be tall if the aspect tends to zero. Other routes: on paper through "
    "causal products with Q queries per orientation fixed "
    "along the axes the traced uses carry and d* >= 4Q - 2 at the base build, within `backward_scale.band`, or at init "
    "per token for a source used once whose downstream is token-separable into per-entry loss laws, ln(3Q / delta) / "
    "fan at most its base value and eps < 1 within the declared monomial envelope "
    "(`step-zero token pullback`), within band(1, aspect) in the width limit "
    "(claims.PER_TOKEN_STEP0_BACKWARD, in Lean; the trained budget's Q is unchanged): Q is the base build's per-step "
    "count, a batch transfer at fixed width is not checked (eps grows like sqrt(log B / d*)). In training that Q "
    "counts the stated run length (`Assumptions.steps`): the premise is that the run length is fixed, the certificate "
    "does not hold across a duration or batch transfer, which the engine does not check. The skip-branch cross moment "
    "is not covered (`attained change not cancelled`).",
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)

TRAINED_RANDOM_BACKWARD_INDEPENDENCE = Stated(
    "trained random backward independence",
    "At training gradient scale, the backward product W0^T g of a random init matrix is read at its CLT size over "
    "fan-out (claims.LINEAR_BACKWARD_RANDOM) with g the trained gradient, which training correlates with W0. Stated "
    "where `backward_scale` does not certify the use (`Derivation.decided` gives the reason). Past the query budget at "
    "fan_out / fan_in >= 1 nothing implies it: constructed losses violate it (a construction on paper: the gain driven "
    "to d^-2 or into W0^T's kernel); natural training kept it within [0.58, 3.6] (measured, unproved).",
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)


def buffer_law(law: str) -> Stated:
    """The joint law a fixed buffer's declared width family is read under (`tp.program`'s particles sample it)."""
    return Stated("joint buffer law", f"A fixed buffer's entries across its declared width family follow the joint "
                                      f"law {law}.")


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
    "upper bound (claims.PROPAGATION_SPLIT). Out of order a square W0 can cancel it or exceed 1 + rho (on paper; "
    "measured at width 512: 1 + rho at rho = 2 in order, a tied square use cancelling it to 1/2, "
    "tests/test_transpose_bounds.py). Stated where `backward_scale` does not certify its source at one snapshot (Q = "
    "its per-step uses), in any order; where it does, only the coefficient (`product scale coefficient`). At training "
    "gradient scale: `trained random backward independence`.",
    special_cases=("netsor_transpose_master_theorem", "netsor_transpose_zdot", "propagation_zdot",
                   "transpose_sandwich_limit", "transpose_event_program"),
    trained=TRAINED_RANDOM_BACKWARD_INDEPENDENCE,
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)

BACKWARD_CLT_CONSTANT = Stated(
    "backward CLT constant",
    "At init a random linear map's transposed read has mean square exactly k^2 sigma^2 fan-out ms(g), "
    "not merely within a constant (`Linear.first_step`). Measured, not proved (tests/test_transpose_bounds.py): the "
    "identity head's chi^2_{m + n - 1} law puts the ratio to this CLT value at 1 + rho in the width limit; a tanh "
    "head's ratio above 1 has no shipped measurement; the exponent-level init reading does not imply equality.",
)

TARGET_MEAN_INDEPENDENCE = Stated(
    "target mean independence",
    "Where the coherent sum over the uses of the loss gradient's target mean is not derived, a first-step gain drops "
    "it, which reads 0.65-1.09 of the measured SGD gain on the relu MLP preset and 0.47 on a small GPT's final norm "
    "gain, and a gradient coupled to its input refuses where a bound on it, conditional on the engine's predicted "
    "kurtoses and its Jacobian-independence reading, exceeds 5%.",
)

TARGET_MEAN_COHERENCE = Stated(
    "target mean coherence",
    "The loss gradient's target mean summed over a map's uses is linear in the logits through a Jacobian no input "
    "moves, with a Gaussian input, the softmax Jacobian's mean at its init average and Gaussian maps' second moments, "
    "and a sign step reads each entry as a Gaussian of the noise's and that sum's variance.",
)

GAUSSIAN_BACKWARD_LAW = Stated(
    "gaussian backward law",
    "A formed gradient read as a Gaussian law in a step constant (a Gaussian's E|x| and kurtosis; "
    "`step_constants.gaussian_read`): W^T g, a sum over features, keys or copies, a softmax's or a rotation's "
    "backward. The claims give its second moment only; claims.TRANSPOSE_EVENT_PROGRAM gives no law.",
)

REPRESENTATIVE_SELECTION = Stated(
    "representative selection",
    "A selection (a feature slice, an index select, a position gather, a concat's slice of g) reads the whole input's "
    "scale [x] for the kept entries and for their change: a slice holding all the energy has a larger scale, one "
    "holding none a smaller "
    "(`Ops.reindex`: m ms(out) = sum_j c_j x_j^2, c_j the times entry j is kept), so the kept entries are read as not "
    "holding a vanishing or a dominant share of it.",
)

REPEATED_SELECTION = Stated(
    "repeated selection",
    "A selection whose fixed table may take an entry twice (a repeated position, or indices of mixed signs) "
    "accumulates the copies' gradients there (`Ops.scatter`, the executed backward): at most r times the injective "
    "scatter's mean square (Cauchy-Schwarz, r the largest multiplicity, fixed: independent of the scaling axes), "
    "so the scatter's exponent is an upper bound, read as attained: the copies' gradients are read as not "
    "cancelling.",
)

INJECTIVE_SELECTION = Stated(
    "injective selection",
    "A reshape's backward scatters the output gradient into the input entries its selection reads, each at most once "
    "(`Function.Injective`: claims.RESHAPE_BACKWARD_SCATTER for a bijection, SELECT_BACKWARD_SCATTER's exact case for "
    "a selection): a plain regroup, a slice or a position table naming no position twice. Decided from the op's "
    "fixed table (`defn.structure.repeats_positions`); a repeating table is read under `repeated selection`.",
)

UNDERIVED_DEPTH_SUM = Stated(
    "underived depth sum",
    "A history stream's update keeps no depth sum of its writes (a renormalised stream, `Primitive.depth_share`), so a "
    "read of it whose scale the loss ignores has its own parameter's gradient read at the stream's state, where it "
    "sees only the writes: not derived.",
)

FINITE_PRODUCT_MOMENTS = Stated(
    "finite init product moments",
    "A sign-flip certificate (`measurable.uncorrelated_along`) reads zero raw cross moments where `operand coordinates "
    "uncorrelated` would otherwise be stated; the certified coordinates' products are presumed to have finite second "
    "moments at init (not checked).")
UNCORRELATED_COPY_GRADIENTS = Stated(
    "uncorrelated copy gradients",
    "Copies' gradients that a random weight or data separates, and a readout reads (their mean zero at init, "
    "`provenance.copy_sums`), are read pairwise uncorrelated, so their sum is K s^2: each is odd in its own draw only "
    "up to the r^-1/2 Stein term of the readout it moves, which is dropped. Those terms are coherent over the copies; "
    "copy c's is its gradient's response to H z_c, z_c its part of the fixed loss inputs z. They sum to at most the "
    "CLT size at any count K where z is first order in each copy's draw (the parts uncorrelated, sum |z_c|^2 <= "
    "|z|^2), O(1) at init, and |H| |z| = O(|grad L|) (cross-entropy or MSE against targets independent of the init "
    "outputs), which this premise takes to hold. Identical copies are derived coherent, K^2 s^2 (the Cauchy-Schwarz "
    "bound, attained), and do not rest on it; separated ones no readout reads are read coherent, a stated upper bound "
    "(an expand's), or with their mean (a broadcast parameter's).",
)

BACKWARD_ALIGNMENT = Stated(
    "backward alignment",
    "A grown weight part's W^T g is read with the update's declared structure acting on the backward signal g as it "
    "acts on its tested input, the fans swapped (claims.LINEAR_BACKWARD_ALIGNED). It fails if the update's output "
    "side does not relate to g as its input side relates to the tested input.",
)

MULTIPLIER_SCALE_BOUNDS = Stated(
    "multiplier scale bounds",
    "For every vector to which the multiplier exponent sigma is applied (activations, input changes and backward "
    "gradients), its entrywise multiplier w satisfies c N^(2 sigma) <= w_i^2 <= C N^(2 sigma), with 0 < c <= C < "
    "infinity independent of coordinate and scale N. These bounds give the claimed two-sided RMS scale. The "
    "multiplier's own RMS does not establish them: zeros can erase a vector's support. Stated for learned gains, "
    "loaded tables, and a zero or non-finite factor or recorded entry; a constant or derived factor times nonzero "
    "finite recorded entries meets them by construction (`Scale.stated`).",
)

CONTRACT_FORWARD_PRODUCT_LAW = Stated(
    "contraction forward product law",
    "At init, the contraction rows have a joint representation A(x, p), B(x, w) with measurable coordinates, "
    "where the common input x and the two sources p and w are mutually independent. All dependence between the "
    "rows runs through x. Noncoherent sign parity does not establish it. Derived where each operand's own weights "
    "(off their common upstream, unknown at init) are random draws independent of their inputs and of the other "
    "operand (`Facts.product_laws`, decided by the verified core: `Core/Product.lean`); stated elsewhere.",
)

CONTRACT_FORWARD_MOMENTS = Stated(
    "contraction forward moments",
    "Given each common input x, both contraction rows are in L2, the first row has second-moment matrix sa(x)^2 I, and "
    "the second row's second-moment trace is d sb(x)^2. The product sa^2 sb^2 is integrable. For the exponent reading, "
    "sa(x)^2 and sb(x)^2 have positive lower and finite upper bounds uniform in x, of orders N^(2a) and N^(2b) with "
    "constants independent of N. Marginal RMS scales alone imply neither these conditional moments nor these two-sided "
    "bounds. The engine leaves these premises stated.",
)

CONTRACT_GRADIENT_INDEPENDENCE = Stated(
    "gradient independence",
    "A contraction's score gradient dS is independent of its operands' noise, and their common part is repeated "
    "content (the init reading's beta); keys and values from one width-D input add T_eff / D to dq's mean square "
    "(T_eff = (1 - sum p^2)^2 / sum p^2), off under gradient_scale=INIT by (T_eff / D)^1/2 once T_eff > D: SGD lr "
    "overstated, Adam / Muon eps understated.")

COEFFICIENT_GRADIENT_INDEPENDENCE = Stated(
    "coefficient-gradient independence",
    "The gradient of a coefficient (a mix weight, a multi-stream mixing or write entry, an attention probability, a "
    "routing weight), a sum over a growing number of coordinates, is read with the output gradient fixed, independent "
    "of the noise of the vector it multiplies; in training the two are correlated, which the aligned (training) "
    "reading takes as complete alignment.")

UNCORRELATED_SUMMED_COORDINATES = Stated(
    "uncorrelated summed coordinates",
    "At init a coefficient's gradient d = sum_c g_c v_c is read as a sum of independent terms (+count/2): the noise "
    "of the vector v it multiplies is pairwise uncorrelated across the summed coordinates c, the hypothesis of the "
    "claims' identities (claims.ATTEND_BACKWARD_PROBS, claims.COEFFICIENT_GRADIENT). A random part the coordinates "
    "share (a scalar broadcast across them) under a gradient correlated across them reads count instead. Decided "
    "where v's entries differing along the summed dims have zero cross moments at init (`measurable.uncorrelated_over`).")

SGD_PEAK = Stated(
    "sgd sized by its largest gradient",
    "A step linear in the gradient is sized by its run's peak gradient P (`onset.peak_gradients`, "
    "`ParamResult.grad_peak`): the largest of its training-scale gradient and every step's in both brackets of the "
    "onset recurrence, so no step exceeds its derived update. Where P exceeds the training-scale gradient (a "
    "normaliser dividing by an activation that has not grown yet), the trained step is below the update mu the "
    "derivation reads as attained (nondegeneracy, attained changes read as lower bounds) by their ratio. Also stated "
    "where the readings rest on a premise (`provenance.gradient_premises`): if it fails, another step may set the "
    "peak.")

NORMALISER_INIT_ATTAINED = Stated(
    "normaliser input init order attained",
    "The interval recurrence (`onset.Orders.interval_inputs`, a theorem on paper) reads a rule that falls in an input "
    "(a normaliser dividing by it) at the input's init order too, taking the largest result: a lower bound on the "
    "input only where that order is attained at init. Stated where the init attainment rows "
    "(`Derivation.attained_forward`) do not show it.")

NORMALISER_INIT_ROWS = Stated(
    "normaliser input init order attained by its rows",
    "The interval read's lower bound at an input's init order (a corollary on paper): the init attainment rows "
    "(`Derivation.attained_forward`) show that order attained, and training's change is strictly below it. Rests on "
    "those rows' own premises (`Derivation.stated`: e.g. that correlated operands do not cancel), which an exactly "
    "cancelling sum such as h - h breaks.")

INIT_KINK_DENSITY = Stated(
    "init kinks at bounded density",
    "The interval recurrence reads a kink's response to its input's step-1 change as for a bounded input density at "
    "the kink; where the input is not an affine function of one Gaussian tensor (`scalar_maps.scalar_map_of`; a sum of "
    "two is flagged too, its density bounded), its density there may be singular (a product unit's, log-singular; a "
    "power's, kappa > 0) and a shift with a zero limit moves the kink's mean response by a log or an exponent more (on "
    "paper).")

BOX_CORNER_PEAK = Stated(
    "boxed rule peaks at a corner",
    "The interval recurrence reads a rule over an input's [init order, upper order] box at the box's corners: the "
    "largest value over the box for a max-plus rule (a lemma on paper), not shown for a rule with a min envelope or "
    "damping min, which may peak inside (a candidate on paper); a centre probe checks one point.")

NORMALISER_NO_CANCELLATION = Stated(
    "normaliser input not cancelled, generic constants",
    "Where training's change of an input a rule falls in is not shown strictly below its init order (a tie, above it "
    "or not comparable), the change cancels the init part only at isolated constants, as a critical lr multiplier does "
    "(a model on paper): the interval read's lower bound holds for generic constants. Below it strictly, with the init "
    "order attained, a corollary on paper certifies the bound. A corner raised to the change attained at a state "
    "(`onset._lower_corners`) also reads no later step as cancelling the change the earlier ones built.")

NORMALISER_ATTAINED = Stated(
    "normaliser input attained",
    "A rule falls in an input training has changed that nothing bounds below (exactly zero at init, a block's own "
    "tensor at its earliest layer, or a box through which a stream's fixed point diverges): the recurrence reads it at "
    "its upper order, an upper bound on the result only if the change is attained at that order (a corollary on paper, "
    "`onset.Orders.interval_inputs`).")

# decided, never stated (`Derivation.decided`): the steps before a peak-sized step is attained (`solve._peak_onset`)
PEAK_STEP_ONSET = Stated(
    "gradient-linear step onset",
    "A step linear in the gradient sized at its run's peak P is short of its derived update at step k by (G_k / P)^e: "
    "exact at step 1 (its gradient is the init state's), at most by the smaller bracket's after (`onset.Orders.lower`, "
    "aligned; under the non-cancellation the recurrence reads); derived where it is 1 at every step, bounded otherwise "
    "(a refused or cut recurrence leaves the derivation unsettled: `onset.peak_gradients`).")

BROAD_PREMISE_EXPORT = Stated(
    "premises read broadly",
    "An op premise no row's rule logs (`claims.core.regimes_read`) is placed on every row of its op, so the rules "
    "reading any of those rows carry it, a superset of those whose exponents read it.", convention=True)

BLOCKS_FIT = Stated(
    "blocks fit their positions",
    "A block map's output (a pool's T // r blocks) has at least one position: its block fits in its input's positions "
    "(r <= T). False once r outgrows T along a scaled axis (a pool's compression): it holds at the operating shapes, "
    "not in the limit. Assumed where the core certifies no position (`index_maps.fitted_blocks`) and a read rests on "
    "it (`index_maps.rests_on_fitted`).")

INIT_SIZED_STEP = Stated(
    "step sized at the init gradient",
    "Under `GradientScale.INIT` a step linear in the gradient is sized by its init-scale gradient; where the "
    "training-scale gradient of the same parameterization exceeds it on some ray (or does not settle, or the two "
    "readings rest on a premise: `provenance.gradient_premises`), the same lr over-steps the derived update by their "
    "ratio once training grows the gradient: the rules hold only before then.")

EPS_DAMPED_ONSET = Stated(
    "eps-damped onset",
    "A step's eps is sized at the smallest gradient of its run (both gradient scales; where eps is per entry its row "
    "slices', also at each step of the split graph; each step of the onset recurrence: `solve.size_eps`), so it damps "
    "no step where those readings are the exact scales (a refereed theorem: the exact scale decides); stated wherever "
    "that is not certified: a reading not attained (`solve.EpsReading.upper`: a parameter's at either scale, a slice's "
    "in the split evaluation, the seed by its law, an earliest layer's or a placed reads' lower bound not refined; a "
    "regression's seed vanishes at a target meeting the init output's limit), refused, not settled, exactly zero, a "
    "falling step's below its size (`calculus.FALLING_STEP`), a concat's column blocks it reads are not read, or a "
    "step still damped lowers another's gradient below its eps. There the derived update is reached only once the "
    "gradient grows back, which is not derived (a closed loop of damped steps stays damped at every fixed step in the "
    "Tensor Programs limit).")

EPS_BELOW_TRAINED_GRADIENT = Stated(
    "eps below the trained gradient",
    "along rays with a strict gap between the onset reading sizing eps (`solve.size_eps`) and the trained "
    "gradient, eps's trained share falls as the scale ratio to the power e_min - e_trained. A base eps tuned "
    "where it matters in training need not transfer. A premise comparing it to roundoff or a cancellation "
    "residue may hold only up to a scale ratio that is not derived.")

RANK_STABLE_LIMIT = Stated(
    "rank-stable limit",
    "The program reads a kernel that is not pseudo-Lipschitz (a kink's derivative below a trained parameter, or a "
    "sign-type step; `kernel_regularity`), where the Master Theorem's moment bound is not implied beyond Tier 1 "
    "(linear-growth kernels, degree-2 moments; a result on paper). Readings beyond Tier 1 rest on (RS_lim) at this "
    "two-sided hidden matrix: the limit Grams of the Gram-Schmidt residuals of its forward and backward query families "
    "are nonsingular after structural zeros. Not checked.")

KINKED_NORM_STEP = Stated(
    "sign-type step through a norm and a kink",
    "This parameter feeds a normalisation, then a kink with dead entries, under a sign-type step (`kernel_regularity`; "
    "eps compared with the live gradient, not the dead entries' smaller one): a dead entry gets only the norm's "
    "CLT-scale projection y_i <y, dy> / n, which the step moves a full entry with one global sign. Its step-1 update "
    "and the readings through it are in law (shown on paper at batch 1; larger batches not analysed), not the "
    "deterministic values the first-step rules read.")

ONSET_EPS_SCHEDULE = Stated(
    "onset eps under the batch law",
    "An eps sized at an onset reading below the trained gradient takes the training noise's batch / duration factor "
    "(`sde`); the first gradients it sits at may be dominated by their mean, whose batch law differs: not derived.")

UNIT_LOSS_GRADIENT = Stated(
    "unit loss gradient per entry",
    "The loss's derivative per entry of its input, before the reduction `Graph.loss` declares, is Theta(1): read for a "
    "growing input, and for a law other than cross-entropy (softmax - e_y, never zero) or a traced value (one), whose "
    "derivative vanishes where the target meets the init output's limit (a regression to target 0 from a zero limit: "
    "an example on paper); cross-entropy over a scaled class dim is RMS classes^-1/2 (l1 at most 2).")

AUXILIARY_SELECTOR_OBJECTIVE = Stated(
    "auxiliary selector objective",
    "The auxiliary objective sends a unit-order seed before averaging on a nonvanishing share of rows with "
    "at least two visible competing classes, live selector branches and nondegenerate error. Cross-entropy "
    "reads a visibility-conditioned, parameter-independent target at fixed counts. KL to detached attention "
    "weights has the same order with different first-step constants. FAILED flags a singleton, growing or "
    "unknown visible count.")

VALUES_GRADIENT_INDEPENDENCE = Stated(
    "values-gradient independence",
    "The values' gradient sum_k w_k g_k over a growing number of output gradients (a mix's targets, attention's "
    "queries) is read with the gradients independent of the weights at init (attention: a common part per "
    "value_independence) and completely aligned with them in training.")

ALIGNED_MEMBERS = Stated(
    "aligned members",
    "The row blocks of a weight's grown part that receive a gradient (a broadcast group's members, a routed output's "
    "blocks) act on it along the shared input's past directions, so their contributions to the input's gradient are "
    "aligned (a coherent sum over the active blocks, claims.SPARSE_ALIGNED_SUM attained); blocks trained on unrelated "
    "inputs would add incoherently.")

SUM_TERM_MOMENTS = Stated(
    "sum term moments",
    "A sum a rule reads over a count (`claims.core.read_under`) is read at its terms' scales: each term's mean square "
    "is at most a constant times the product of its factors' mean squares and, where the reading is attained, at least "
    "such a constant times it, with the terms not cancelling. Independent factors meet it; dependent ones need not (a "
    "gradient built from the operand it multiplies). This part binds at every count; what the terms' correlations do "
    "to the count's exponent is the counted regime's and binds only where the count grows.")

PER_BLOCK_ACTION = Stated(
    "per-block grown action",
    "A grown part's backward on a gradient supported on k of its N row blocks is read block by block: each active "
    "block's grown rows act on its own gradient as an update with the fans swapped (`linear.routed_grown`), its top "
    "singular directions spread over every block. Not read for one matrix's flat update, whose whole-matrix operator "
    "norm bounds the blocks' sum; read for separate members (`grouped`).")

DEPTH_COHERENCE = Stated(
    "depth coherence policy",
    "Untied PROP is read independently over depth: assumes a depth-uniform init-map prefix bound (HDEPTH) and each "
    "block's branch orthogonal to its incoming stream at init (HORTH); a sign-flip symmetric init map given history "
    "gives both. For the gain-free pre-norm ReLU MLP, HDEPTH also follows for any history with the alpha = 1/2 gains "
    "and a bounded input from an init-only dyadic Hoelder bound of the blocks' init maps with a constant of bounded "
    "twelfth moment (`hdepth_of_flow`); that init-only bound holds at jointly iid Gaussian block init with eps > 0, "
    "k^2 L, m/n and n (kf sd)^2 = O(1), and HORTH holds at jointly iid Gaussian init independent of the input "
    "(`prenorm_adam_trained_alpha_half_gauss`, which derives both): there only the `PNBase0` premises (an input "
    "bounded at every draw, a fixed number of Adam steps), the joint Gaussian init law and measurability remain; the "
    "event holds with probability -> 1 only where L (9 e^-8)^(n + m) -> 0; upper bounds, exponents only (constant "
    "e^(O(1/eps)), growing with the step count). The changes the blocks' updates build are summed as `trained depth "
    "coherence` states.",
    special_cases=("prenorm_hdepth_from_symmetry", "prenorm_transformer_alpha_half_sym_prefix",
                   "prenorm_adam_trained_alpha_half_gauss"),
)

TRAINED_DEPTH_COHERENCE = Stated(
    "trained depth coherence",
    "For each residual stream, at the tuning horizon T, the changes the blocks' own updates build (each depth unit's "
    "write minus its init write, V_l, in the stream metric before the final norm) have a Gram ratio rho_V (sum_{l != "
    "l'} <V_l, V_l'> = (L - 1) rho_V sum_l ||V_l||^2) bounded below uniformly in L. Then L of them add as L and alpha "
    "+ gamma = 1 (alpha = 1 at gamma = 0), the gradients their transposed grown maps carry back alike; the coherent "
    "sum is also a proven upper bound whatever rho_V (claims.RESIDUAL_DEPTH_SUMS (2)). A per-step coherence of the "
    "updates is a different quantity.")

ASSERTED_DEPTH_COHERENCE = Stated(
    "asserted depth coherence",
    "The user asserts the blocks' update-built changes add over depth as `Assumptions.depth_coherence` reads them "
    "(independent, or a Gram ratio ~ L^-beta: L of them add as L^(1 - beta/2)) in place of `trained depth coherence`; "
    "the coherent sum's proven upper bound no longer covers the reading.")

BUILT_READ_COHERENCE = Stated(
    "built read coherence",
    "A tensor every block reads into a per-block gate zero at init (through no random parameter) gets from each block "
    "the gate's grown part acting on its gradient, a self-product of what the gate's updates read with coefficient "
    "<phi(g_t), g> > 0 (backward alignment): it adds over depth as the trained reads do (L under aligned depth "
    "coherence, not sqrt L), at the init scale too.",
)

RANDOM_READER_CLT = Stated(
    "random reader before a zero gate",
    "A tensor every block reads into a zero gate past a random parameter keeps the CLT depth reading at init (sqrt L), "
    "not derived: the self-product's common part (e.g. W^T W c ~ c) may make it coherent as L grows, and eps sized at "
    "it then reads up to L^-1/2 low (it damps no step, but does not transfer).",
)

GROWN_MAP_ATTAINMENT = Stated(
    "grown-map attainment",
    "Nondegeneracy and non-laziness read the coherent grown-map (PROP_GROWN) depth sum as attained: the blocks' writes "
    "do not cancel.",
)

GROWN_MAP_NEAR_IDENTITY = Stated(
    "grown-map near identity",
    "For one K over every depth L and block l, on one common event, the grown map has ||A_l^(L) - I|| <= K / L "
    "(claims.FORCED_RESPONSE_NEAR_IDENTITY at p = -1); a multi-stream residual requires the same, its transport being "
    "nonexpansive in l1, up to the stream count (claims.COLUMN_SUBSTOCHASTIC_TRANSPORT; for given writes and mixers "
    "I + B_l^T / L with ||B_l||_2 <= K the stream transport's e^K bound is `HyperDepth.hyper_stack_near_identity`, "
    "the branch's state dependence not covered), and does not supply it (an exact consensus mix still compounds "
    "(1 + a)^L). The engine checks only a block's tested change against L^-1, which does not bound the sandwiched "
    "gate term W2^0 (D - D0) W1^0, the init factors or each update's operator (`grown update operator`); "
    "claims.GROWN_STEP_CERTIFICATE's sufficient budgets (first layer 1 / (L sqrt(h))) are not checked. Under a user-asserted fractional depth "
    "coherence the per-block deviation is L^-(1 - beta/2), outside the claim, and the check is not applied. An update "
    "without the applied check states `grown response unchecked`.",
    special_cases=("grown_depth_certificate", "grown_step_certificate", "grown_block_jacobian"),
)

# decided, never stated (`Derivation.decided`): a grown map's update operator certified at its tested gain, or refuted
GROWN_UPDATE_OPERATOR = Stated(
    "grown update operator",
    "A grown map's update RMS operator norm is within a constant of its tested gain: the per-matrix part of `grown-map "
    "near identity`, decided per use or stated by structure (below).")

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
    "is assumed within the transform's tested gain: along a spectrally coherent W it can exceed it by ~sqrt(n). A raw "
    "sphere also needs its iterates to stay on the fixed-radius set; the executed zero-vector handling does not "
    "establish this invariant. A raw Stiefel step also needs equal singular values at the previous iterate; post-step "
    "coordinate scaling can break this invariant even when the stored radius is reset to its new norm.")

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
    "A gradient that is identically zero because a zero-initialised parameter multiplies it (`onset`: the exact saddle "
    "`DegenerateInit`, and the steps before a zero-init's dependents first move) stays exactly 0 under any rounding, "
    "summation order or stochastic rounding, but only while every value is finite (inf * 0 = NaN) and no eps vanishes "
    "in the dtype it is added in, an optimizer state's or a normaliser's input (0 / 0 = NaN, `compounding.vanishes`; "
    "the dtype-free zero analysis reads every eps > 0 as a floor); otherwise the executed state is NaN, not the "
    "saddle. A damped step on it is then exactly 0 / (0 + eps) = 0: no rounding noise for the damping to suppress. "
    "With L2 coupled into a normalised step, lambda W alone reaches the normaliser: a full step from step 1 "
    "(`Optimizer.steps_at_zero_gradient`, where lambda is declared), finite only while eps or (lambda W)^2 does not "
    "vanish in the state dtype.")

# H5 of the onset recurrence (`Proofs/Core/TimeStep.lean`): it reads a stepping parameter's zero-gradient step as mu.
ZERO_GRADIENT_FULL_STEP = Stated(
    "full step on a zero gradient",
    "With L2 coupled into a normalised step, lambda W alone reaches the normaliser on an exactly zero gradient "
    "(`Optimizer.steps_at_zero_gradient`); the onset recurrence reads that step as the full, attained update mu from "
    "step 1, which holds only while eps <= lambda |W| at the init's scale in the executed step (an Adam step is "
    "lr lambda W / (lambda |W| + eps)). Stated, not checked against the base eps, lambda or init.")

EXACT_CANCELLATION = Stated(
    "exact cancellation",
    "A gradient the loss's invariance makes zero in some block of a stream (`onset.block_null`) cancels only in exact "
    "arithmetic: in floats it is a ~u rounding residue, which a scale-invariant update (sign, Lion, Muon; Adam with "
    "eps below it) makes a full-size step. Stated only under an update not linear in the gradient "
    "(`Optimizer.gradient_linear`); a linear one moves it by ~u lr. One ignored at every step is not stepped "
    "(`LOSS_INVARIANT_PARAMETER`).")

CROSS_ENTROPY_SHIFT = Stated(
    "shift-invariant loss",
    "The loss is the cross-entropy over a loss input's one feature dim (its classes) or, for a pairwise one, over its "
    "keys, so it ignores a shift the same at every class (key): logsumexp. A parameter whose gradient is zero only "
    "through that shift is live under another loss (MSE, BCE, a z-loss).")

LOSS_INVARIANT_PARAMETER = Stated(
    "loss-invariant parameter",
    "The gradient is identically zero wherever defined (`onset.invariant_params`: a key bias before a softmax, a shift "
    "the same at every position reaching a per-feature centring over batch / positions (BatchNorm), a one-entry gain "
    "before a normaliser, a router before normalised top-1 weights: there only locally, a finite move re-selects), up "
    "to rounding, so the parameter is not stepped (no lr, eps, decay or beta clocks; one zero at init stays zero, its "
    "op dropped): decay would shrink it, and a scale-invariant step would make the rounding residue full-size (`exact "
    "cancellation`).")

GAUSSIAN_GATE_SEEDS = Stated(
    "Gaussian gate seeds",
    "Gate 1a.1's per-seed coordinates (RMS^power off the law, mapped by the pilot's fixed M) are i.i.d. Gaussian and "
    "independent of the pilot, so n times the Hotelling form of zbar off the true mean's line "
    "(`claims.PROJECTED_FORM`; zbar itself for an exact law) has the central T^2(p, n - 1) law and the lack-of-fit "
    "level is at most its share; RMS^power is positive, so the law is an approximation the level rests on. Likewise "
    "each gated row's y = RMS^q (q its law power, 1 on a row no crossover reaches) is jointly Gaussian across widths, "
    "so each decay bound's contrast (`claims.DECAY_CONTRAST_NULL`, both sides) has its Student-t level on H_slow's "
    "boundary; a skewed y whose spread shrinks with width (few uses per step) inflates that level (simulated: up to 4x "
    "at 30 % CV, n = 6-24): both bounds' levels are calibrated at the design's measured per-seed law before any gate "
    "seed.")

GAUSSIAN_DRIFT_SEEDS = Stated(
    "Gaussian drift seeds",
    "Gate 2.1's compared seeds' latent finite losses (a diverged run's loss missing, whatever made it diverge) are "
    "i.i.d. Gaussian and independent of seed 1: each t cut has its Student-t level at a null point, and each seed's "
    "contrast there is positive with probability at most 1/2, independently (`claims.DRIFT_LEVEL`, "
    "`claims.SIGN_TAIL_DOMINATION`); the losses are not Gaussian, so the level rests on this approximation.")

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
    "constants (computed at one sequence length and init law, and fixed there), and one base lr, eps and weight decay "
    "serve every group. Against the muP rendering this fixes the k - 1 per-group base ratios (a group's lr in "
    "effective-weight units proportional to a, its eps to 1 / a): a choice of O(1) constants, not derived.")

EXACT_COPIES = Stated(
    "bitwise copies",
    "Tensors computed from identical copies (`copies.computed`) are read as identical copies at every step. Executed, "
    "they stay bitwise identical only if every copy is computed by the same operations in the same order: "
    "nondeterministic reduction order (GPU atomics), stochastic rounding, or a kernel whose summation order depends on "
    "the copy's position makes them differ by ~u, a seed that an unstable symmetric state amplifies. Determinism is "
    "not permutation-equivariance, and is kernel-dependent: measured on MKL AVX512 CPU kernels, identical rows and "
    "columns stayed identical at every probed shape while a weight gradient over identical neurons broke at tile "
    "remainders; under MKL AVX2 / SSE4_2 some forward products broke too.")

# Seeded escape (`seeded`): the rounding seed and the saddle it grows from.
ROUNDING_POSITION = Stated(
    "uniform rounding position",
    "Each rounded result sits uniformly within its rounding interval, its significand is log-uniform (Benford), and "
    "the errors of different operations are independent (for two summation orders an upper estimate).")

PAIR_SADDLE = Stated(
    "pair saddle",
    "Both factors are linear in their parameter, the right one also in its path input, and the path between them is "
    "frozen (`seeded.pair_path` checks this from the graph); the state is a fixed point of the symmetric dynamics "
    "whose unstable mode is the copies' zero-sum difference, contracted by the right factor, so the mode Hessian is "
    "[[H_LL, C^T], [C, 0]] (`seeded.blocks`) with one scalar diagonal in the step: both factors share beta1 and the "
    "decoupled decay lr wd (heavy ball, `seeded.momentum_log_growth`); the base point escapes (x0 > (1 - beta0) lr0 "
    "wd0, a base-constant condition the theory leaves open, and which the curvature's sign moves); the top singular "
    "pair of the cross block is aligned (LLN) and spread evenly over both factors' entries; the second derivatives are "
    "task statistics, fixed in batch and duration.")

PATH_CURVATURE = Stated(
    "path curvature",
    "An op between the pair's factors that is not linear in its path input moves its Jacobian, per step, by at most "
    "that input's relative change (a second derivative O(1) at the input's trained scale; at an activation kink, a "
    "bounded input density there, whose population term is of that order, while a finite batch off its kinks has "
    "none); its sign and size are task statistics, so lambda's exponent is determined only where this block is at most "
    "the cross block.")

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
    "At init on the base build, no coordinate of the parameter's gradient (for a column lookup, of the columns its ids "
    "reach) is structurally zero through the graph: on inputs with no exactly zero entry, each is nonzero beyond its "
    "rounding at some seed.",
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
    "A stored sum follows its expected realised increment at the spacing of its mean (`accumulation_path`); its spread "
    "across entries of one increment law is not modelled.")

BUILT_DERIVATIVE_ORDER = Stated(
    "built gradients are first order",
    "Built gradient terms are first order in the perturbation: the expansion point has a nonvanishing first derivative "
    "along every built path (generic operating point).",
)

MOMENTUM_NONCANCELLATION = Stated(
    "momentum numerator noncancellation",
    "The leading exponent of the filtered gradient numerator is the largest exponent in its history; leading "
    "coefficients of different steps do not cancel.",
)

INDEPENDENT_FACTORS = Stated(
    "independent product factors",
    "At init the two entries of an elementwise product are independent. Shared random inputs can violate this "
    "even for projections with independent weights: conditional independence alone does not factor the moments.")

DRAW_ACTION = Stated(
    "independent drawn action",
    "The initial diagonal map has mean zero and is drawn independently per block and of its operand.")

MONOMIAL_DOMAIN = Stated(
    "monomial domain",
    "Each factor has positive finite RMS and every negative-power factor is nonzero almost surely.")

MONOMIAL_MOMENTS = Stated(
    "monomial moments",
    "For some nonnegative weights summing to at most one, the L^(2/w_i) norms of (|X_i|/RMS(X_i))^k_i "
    "are bounded uniformly in width (essential supremum at zero weight).")

MONOMIAL_INTEGRABILITY = Stated(
    "monomial integrability",
    "The normalised product has finite second moment at each width (implied by monomial moments).")

MONOMIAL_SMALL_BALL = Stated(
    "monomial small ball",
    "With probability at least π > 0, simultaneously |X_i| ≥ a_i RMS(X_i) for all k_i > 0, "
    "with π and the positive a_i uniform in width.")

MONOMIAL_SCALES = Stated(
    "monomial scales",
    "For fixed arity and powers each input RMS is between positive constant multiples of N^α_i.")

ROW_QUOTIENT_MOMENTS = Stated(
    "row quotient moments",
    "The floor is nonnegative, the row mean square m has positive finite expectation and E[(m/E[m])^2] "
    "is bounded uniformly in width.")

INIT_SUM_SEPARATION = Stated(
    "init sum separation",
    "A sum of exactly two square-integrable summands X, Y at init has E[XY] ≥ -ρ RMS(X) RMS(Y) for some uniform "
    "0 ≤ ρ < 1. Then noncancel_correlated gives the lower bound without requiring orthogonality (pairwise ρ < 1 does "
    "not keep three or more summands apart: three at pairwise correlation -1/2 can sum to zero). Where the core does "
    "not show orthogonal addends, even where the engine decided them, the certificate reads this weaker premise.")

SUM_SEPARATION = Stated(
    "signed sum separation",
    "The two square-integrable changes satisfy E[XY] ≥ -ρ RMS(X) RMS(Y) for some "
    "uniform 0 ≤ ρ < 1. Then noncancel_correlated gives the lower bound. Only the upper bound uses add_bound; "
    "its separate lower theorem would require nonnegative correlation.")

ORTHOGONAL_ADDENDS = Stated(
    "orthogonal addends",
    "At init the entries X and Y added have E[XY] = 0 (for a fixed offset, E[X] = 0). Independence only "
    "suffices with a centred summand.")

EXP_CHANGE_MOMENTS = Stated(
    "exp change moments",
    "For exp on a sub-Gaussian input x, the changed input x + d also has E exp(±4(x + d)) <= exp(8v) and "
    "E d^4 <= k^2 (E d^2)^2 for nonnegative v, k bounded uniformly in size.")

MOMENT_SUM_DISPERSION = Stated(
    "absolute-moment summand dispersion",
    "The accumulation gain of a p-moment sum uses mean |x|^(2p) = O((mean |x|^p)^2) on each row. "
    "One-signed summands alone give only an upper bound on the sum relative to their RMS.")


HOMOGENEOUS_ROW_MOMENTS = Stated(
    "homogeneous row moments",
    "For m = mean |x|^p: at init and in training each row's RMS and m^(1/p) are comparable to "
    "its nonzero input scale s, with mean |x|^(2p-2) = O(s^(2p-2)); finite changes have comparable Lp "
    "and RMS. These bounds (including inverse moments) hold jointly with the changes and cotangents "
    "weighting rows. On signal reads a live cotangent keeps a nonvanishing share outside the span "
    "of the divisor gradient; changes read as attained stay separated from radial cancellation. "
    "On floor-bound reads eps/(m+eps) is bounded below, retaining even the radial derivative. "
    "All forward and adjoint intermediates stay finite and rounding preserves these "
    "comparisons. RMS prediction alone replaces m by its Gaussian expectation; no unit RMS is implied.")


NONZERO_NORM_ROWS = Stated(
    "nonzero norm rows",
    "Every normalising denominator is positive: with zero epsilon every row has nonzero energy, after "
    "centering for a centred norm (no constant row).")

BALANCED_ROW_ENERGY = Stated(
    "balanced row energy",
    "Each row read at unit RMS has nonzero energy at the last normalisation (columns when balancing out): "
    "its initial norm exceeds tau times the mean. Thresholded rows instead stay zero.")

FLIP_JUMP_BOUNDS = Stated(
    "route flip jump bounds",
    "On flipping tokens the post-step jump has conditional RMS at most the swapped members' routed scale, "
    "with a nonnegative jump envelope. The Gram bracket uses bounded score span on the union of selections "
    "and bounded post-step Gram form on zero-sum weights there (nonnegative upper constant). A positive lower "
    "Gram bound and matching lower jump bounds would be needed for attainment, not read by the upper rule.")


STEP_ATTAINMENT = Stated(
    "step leaf attainment",
    "A step leaf's value and change bounds come from its range (the core's, `Core/Step.lean`) and need no premise as "
    "upper bounds. "
    "Read as attained, its input puts Theta(1) mass on more than one piece (small ball) and its change moves a "
    "Theta(1) fraction of entries across a breakpoint; with no input density law the change bound stays O(1) as the "
    "input change shrinks (a jump law would give Theta(sqrt(change))).",
)


CHART_LAW = Stated(
    "scalar chart law",
    "Squared-multiplier weighted law: bounded 2*growth moment, fixed supported-annulus mass; unit second moments converge to positive Gaussian or signed-atom multiples with tail/inverse control. "
    "FTC holds; signed secant RMS tracks slopes at the larger scale; rounding preserves comparisons, with no extra onset cancellations.",
)


PRODUCT_CHANGE_MOMENTS = Stated(
    "product change moments",
    "Each term of a product's change (da b, a db, da db) has mean square within constant factors of the product of its "
    "factors' mean squares: no magnitude conspiracy between a change and what it multiplies (training correlates them; "
    "this bounds the derived change) and no change concentrated where the other factor is small, as a gate can do "
    "(this makes the largest term attained). In a summed bilinear op Cauchy-Schwarz bounds each kept index's sum, but "
    "the operands typically share kept axes (batch), and the mean over them is this assumption.",
)

def per_op(family: str, op: str, statement: str, check: str = "") -> Stated:
    """A premise stated at op ``op`` (named `<family> at <op>`): the core keys its claims by ``family``
    (`claims.rests.by_family`)."""
    return Stated(f"{family} at {op}", statement, at=(op,), family=family, check=check)


def bounded_input_range(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation's input whose entries the graph bounds (`primitives.base.entry_tail`); ``claims``: its
    forward, Lipschitz and backward claims (`primitives.act.range_claims`)."""
    return per_op(
        "bounded input range", op,
        f"Each {fn} activation's claims ({', '.join(claims)}) hold on a bounded input range |x| <= M. The graph bounds "
        "its input's entries at init (`primitives.base.entry_tail`, derived in Python, not formalised in Lean), with "
        "M = O(1) on every axis, taken to persist through training (a cap holds it at every step). M is the Lipschitz "
        "certificate's max-norm bound of the input; that certificate refuses a constant M reaching the activation's "
        "overflow at the execution dtype (exp: 88.72 in float32, 11.09 in float16), while the derived exponents, "
        "which read no constant, still hold M = O(1).")


def positive_input_floor(op: str, fn: str, claims: tuple[str, ...], *, reduction: bool = False) -> Stated:
    """A floored activation's domain, structural or assumed under the input law for a nonnegative reduction."""
    if reduction:
        return per_op(
            "positive input floor", op,
            f"For {fn} ({', '.join(claims)}), the graph certifies nonnegative summands only. Assume every "
            "reduction is nonempty and the input law bounds every resulting entry below by one fixed m > 0 "
            "across all sizes, draws and steps, including both endpoints of every change and after rounding. "
            "Nonzero energy almost surely is not enough: a fixed number of Gaussian samples has no such floor.")
    return per_op(
        "positive input floor", op,
        f"Each {fn} activation's claims ({', '.join(claims)}) hold on inputs at least a positive m. The graph floors "
        "its input's entries at every size and step (`primitives.base.entry_floor`, e.g. var + eps), with m fixed by "
        "the graph but not derived.")


def nonpositive_input(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation's input the graph bounds above by 0 at every step (`primitives.base.entry_ceiling`) but
    not in range; ``claims``: its claims on a nonpositive input (`Activation.nonpositive`), which its rules
    cite there."""
    return per_op(
        "nonpositive input", op,
        f"Each {fn} activation here takes an input whose entries the graph's structure keeps <= 0 at every size and "
        "step (`primitives.base.entry_ceiling`, derived in Python, not formalised in Lean: e.g. -exp(w) softplus(z), "
        "a nonpositive parameter map times a nonnegative activation), with O(1) mean square (the bounded-input "
        f"requirement) but no derived range below. Its rules cite {', '.join(claims)}: the forward is Theta(1) from "
        "the mean square alone, and so is the gradient's ratio to the output's, per entry in expectation, each entry "
        "of the output gradient independent of the input's (as act_backward_lower reads; exact only where no product "
        "with a function of the same entry or softmax-like normalisation reaches the gradient); the change is bounded "
        "above by the input's (exp is 1-Lipschitz there), its lower bound not derived (entries can sink toward -inf).")


def subgaussian_input(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation's input the graph derives sub-Gaussian at init but does not bound; ``claims`` as
    `bounded_input_range`'s. Its rules cite its sub-Gaussian claims (`primitives.act.subgaussian_claims`), whose
    premises this states."""
    from .primitives.act import subgaussian_claims
    cited = subgaussian_claims(fn)
    return per_op(
        "sub-Gaussian input", op,
        f"Each {fn} activation's range claims ({', '.join(claims)}) need a bounded input range. Its input is derived "
        "sub-Gaussian at init, not bounded (`primitives.base.entry_tail`, derived in Python, not formalised in Lean): "
        "its psi2 norm is O(1) at every size, so E e^(lambda x) <= e^(lambda^2 v / 2) at each fixed |lambda| >= 2 "
        "with one v = O(1) at every size N >= 1, as the Lean links require. The induction over the producers: a "
        "random linear map or gain of a bounded input, or a linear map of a normalised one (a per-position RMS / "
        "layer / l2 norm with a constant gain, over dims the map sums: its mean square is at most the gain's square), "
        "its input independent of its weights, so not a tied one, and Gaussian given it with variance at most M^2 "
        "times the output's squared scale; sums of such terms with bounded or sub-Gaussian ones, products with a "
        "bounded factor, sums over a growing count of entries independent along it (Hoeffding) and activations "
        "|phi(x)| <= a + b |x|. A join (sum, product) keeps independence along a dim only for operands with disjoint "
        "random sources (random parameters, a tied one a single source; noise draws; a residual stream's earlier "
        "layers), so independent as whole vectors given the data: independent coordinates of each do not bound their "
        "product's sum. Never a random map of a sub-Gaussian input (W2 W1 x: E e^(lambda^2 |W1 x|^2 / 2) is infinite "
        "at small sizes, and for W3 W2 W1 x at every size). It rests on i.i.d. zero-mean weight entries at init "
        "(Gaussian or uniform: an orthogonal init's rows are dependent, not covered). "
        f"Its rules cite {', '.join(cited)} instead, proved per entry in expectation under these bounds: the MGF "
        "bound at lambda = 2 "
        "(output, gradient), at lambda = -2 (output, gradient: E x >= -v, so their lower bounds hold whatever the "
        "mean) and at lambda = 4 and -4 for the input and the changed input (change), taken to persist through "
        "training; the change's entry kurtosis E d^4 / (E d^2)^2 <= k^2 (Cauchy-Schwarz, so no decorrelation of the "
        "change from the input is needed); each entry of the output gradient independent of the input's entry "
        "(gradient, as act_backward_lower reads), exactly: downstream nonlinearities make it approximate, and it "
        "fails where the output reaches its own gradient through a product with a function of the same entry or a "
        "division by a sum of the output over a fixed count (a softmax-like normalisation). Typical values reach the "
        "expectation only past a width crossover set by v (exp: N ~ e^(2v)), not derived.")


def bounded_data(name: str) -> Stated:
    """A dense graph input's entries taken bounded, where an entry tail rests on it
    (`primitives.base.data_premises`); a sub-Gaussian law would not do."""
    return Stated(f"bounded data entries at {name}",
                  "The dense data input has entries |x| <= M_data = O(1) at every size (e.g. normalised "
                  "pixels, not Gaussian noise or heavy-tailed raw data). An on-range activation's input premise "
                  "downstream rests on it; a sub-Gaussian law would not do (a random linear map of it is not "
                  "sub-Gaussian at every size).", at=(name,))


MOVING_BETA_STEP_BOUND = Stated(
    "moving-beta step bound",
    "Every transform whose step is sized by a running second moment keeps its step O(1) when its betas move with the "
    "duration rules, for the gradients training produces. Proved over every gradient history while the gaps stay at "
    "most the base's, in the base's ratio, when every beta runs on one clock and the step is a corrected EMA over a "
    "corrected EMA with a second-moment eps (`adam_clock_bound` (d)), at a base eps > 0 given to `parameterize(base=)` "
    "(`sde.parameter_schedules`, which `param_groups` must render at), conditional on the separate representable "
    "second moment premise (at eps = 0 a zero state and gradient step by 0/0). Elsewhere the worst case can be "
    "unbounded (b1 fixed while b2 moves: the bound grows like 1/(1 - b2); different clocks; a warmup moving b2 "
    "alone) or is not derived (an uncorrected step, a corrected numerator with several terms, eps inside the root).",
    special_cases=("adam_clock_bound",),
)

REPRESENTABLE_SECOND_MOMENT = Stated(
    "representable second moment",
    "The executed second-moment recursion tracks the real one at the rendered betas, eps and state dtype: g^2 does not "
    "underflow to zero and relative rounding does not stall the update (b2 v + (1 - b2) g^2 rounding back to v). "
    "Stated, neither checked at execution nor derived. No eps floor sqrt(tiny) / (1 - b2), at the base or the rendered "
    "beta2, discharges it (tests/test_representable_second_moment.py): float16's v still underflows at twice the floor "
    "(the floor bounds that step instead), above it a bfloat16 step leaves every real history's reach at its step, and "
    "float16's floor (0.78 at b2 = 0.99) swamps the gradients `attained step magnitude` needs above eps.",
)

NORMALISATION_FLOOR = Stated(
    "damped normalisation floor",
    "The gradient Y Newton-Schulz normalises, through any linear filter (taps and tails: MARS's correction), keeps "
    "||Y||_F / (||Y||_F + eps) >= v0 with v0 bounded below: the Newton-Schulz damping part of `attained step "
    "magnitude`, which implies it (claim `attained_damping_floor`; dropped beside it, `Stated.deduplicates`) and which "
    "every capture bound carries (claim `capture_frame`). With eps = e c_n, e > 0, on the scale c_n of Y's relative "
    "Frobenius scale s = lim ||Y||_F / c_n (if that limit exists), it holds exactly when s > 0 (eventually v0 = s / (s "
    "+ 2 e); at s = 0 the ratio tends to 0; claim `damping_floor_limit`; zero damping has no such converse); it says "
    "nothing of the frame, filter or overlap premises.", special_cases=("damping_floor_limit",))

ATTAINED_STEP_MAGNITUDE = Stated(
    "attained step magnitude",
    "A damped or gradient-free (sign, normalised) update's derived change reads its step bound as attained: writing "
    "the update over its normalisation basis (entries, a column's or row's norm, eigen- or singular-vector pairs q "
    "p^T), on elements carrying a fixed share of the input energy they act on (x_j^2 for an entry or column j, (p.x)^2 "
    "for a pair; uniform where only the update's norm is used, as in a graft), every damped quantity of the executed "
    "step (each graft part's own, a wrapper's inner and own: a post-moment's eps; the Newton-Schulz normaliser's "
    "buffer Y through any linear filter, taps and tails such as MARS's correction, read at its Frobenius norm: ||Y||_F "
    "> 0 and ||Y||_F >= c eps) is nonzero (an attained step is Theta(its bound) > 0) and not below a fixed share of "
    "its damping, and the numerator keeps a fixed share of it (a coefficient-level `momentum numerator "
    "noncancellation`); a sign or normalised argument is not below a fixed share of its scale (no cancellation to "
    "zero). A normalised step (sphere, update RMS) has an exact total size but needs the same share. Otherwise the "
    "derived change is an upper bound only. At step one (G_ij = "
    "u_i.v_j over the uses, A = E u u^T, B_x = E x^2 v v^T, F the limiting CDF of |G_ij| / rms(G), weighted by x_j^2 / "
    "E x^2) the width-limit entry share 1 - F(0) is positive exactly when tr(A B_x) > 0 (unformalised and not "
    "verified; given rms(G) -> s > 0, E x^2 > 0 and converging moments; uniform over small thresholds in probability, "
    "not almost surely): only its finite form is formalised (`entry_attainment_criterion`), whose witness has a "
    "nonzero gradient on a training input (tr(A B) > 0) and zero share. Spectral attainment implies it (m^T A m <= M "
    "tr(A B_x), formalised); the m^T A m > 0 band criterion is unformalised and not verified. A share eta of entries "
    "with |g| >= c rms(G), eps <= d rms(G), gives the damped magnitude eta (c / (c + d))^2 (`damped_entry_share`).",
    special_cases=("entry_attainment_criterion", "damped_entry_share"),
    entails=((NORMALISATION_FLOOR, "attained_damping_floor"),))

DECAY_EQUILIBRIUM = Stated(
    "decay equilibrium",
    "A derived decay holds the weight at the radius its rule reads (claim `weight_decay_equilibrium`): the update's "
    "decay-weighted coherence K_a = (1 - a^2) R^2 / (eta U)^2, a = 1 - lr wd, is Theta(1) along every axis, "
    "equivalently c_eff = E<W,u> / (R U) = -sqrt(1 - a^2) (K_a - 1) / (2 a sqrt(K_a)) is O(sqrt(1 - a)) "
    "(`decay_coherence_certificate`). Proved for an unweighted one-pole linear step at fixed beta on an exactly "
    "scale-invariant weight (`decay_tangent_momentum`). Not implied by unbiased gradient noise (a sign step's biased "
    "mean, `decay_coherence_certificate` (d)), by W-independent i.i.d. gradients with a nonzero mean (K_a = 1/(1 - a) "
    "for uniform {0, 2} under SGD), by scale invariance under Adam updates (a stationary-buffer orbit, fixed eps > 0 "
    "included, `decay_adam_tangent_orbit`), or by low update rank or Gaussian init (reconciled counterexamples on "
    "paper, unformalised): each admits K_a = Theta(1 / (1 - a)) (radius Theta(N), not sqrt(N), at a = 1 - Theta(1/N)) "
    "or Theta(1 - a), and K_a depends on the decay itself. A small instantaneous |<W_t,u_t>| / (|W_t| |u_t|) is not "
    "the criterion; c_eff (expectations) or the signed radius-weighted time average is.",
    special_cases=("decay_tangent_momentum",),
)

# decided, never stated: `parameterization.parameterize` records it on a rule (`Rule.decided`) where the step is
# `decay_tangent_momentum`'s
DECAY_EQUILIBRIUM_TANGENT = Stated(
    "decay equilibrium on a scale-invariant weight",
    "Decay equilibrium holds where the graph makes the loss exactly invariant under scaling this weight alone, in each "
    "copy (an exact single-parameter gauge that moves no stream, `rescaling.scale_invariant`), and the optimizer steps "
    "an unweighted linear filter with one pole, m_t = beta m_{t-1} + c g_t, beta one of its betas in [0, 1) (not "
    "weight-relative): raw gradients are tangent, so with E|m_t|^2 -> U^2, E<W_t, m_t> -> -beta eta U^2 / (1 - a beta) "
    "and K_a = (1 + a beta) / (1 - a beta) <= (1 + beta) / (1 - beta).",
)

DECAY_STEP_STATIONARITY = Stated(
    "decay step stationarity",
    "A derived decay's equilibrium reads a stationary update size: E|u_t|^2 -> U^2 at the step's derived scale, at a "
    "constant lr over the decay's memory 1 / (1 - a), and 0 < lr wd < 1 at the base constants "
    "(`weight_decay_equilibrium`, `decay_tangent_momentum`). U is a fixed-point self-consistency, not an input: "
    "scale-invariant gradients scale like 1 / R, so a linear step's U depends on the radius it sets.",
)

CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE = Stated(
    "conditionally Gaussian update coherence",
    "A sign-like update's coherence is the actual response mu = E[x sign G] of a tested coordinate to its gradient "
    "entry (P_sign = mu^-2; E y^2 = n + n (n - 1) mu^2 for pairs (x_j, G_j) independent across j with E x_j^2 = 1, a "
    "common mu and G_j != 0 almost surely, `sign_response_sum`; ties, zero-gradient atoms with sign(0) = 0, lower the "
    "n term). The covariance-based P_eff satisfies P_sign = (pi/2) P_eff for conditionally Gaussian coordinates; for "
    "activated coordinates (tanh, ReLU, exact GELU; centred gradients, bounded kurtosis and positive-definite latent "
    "covariance included) covariance can call the action coherent when it is not, incoherent when it is, or give it "
    "the wrong sign, so the general quantity is the actual-transform optimizer-response fraction. With G = c x + R, E "
    "x^2 = 1, E x^4 <= kappa, the two-sided order q_1 |c| / sqrt(v + kappa c^2) <= |mu| <= q_2 |c| / sqrt(v) holds for "
    "R conditionally symmetric with small-ball bounds, or median zero and log-concave (unformalised and not verified); "
    "a nonzero median costs an additive loss, and median zero with radial small-ball bounds alone fails (mu = c^2). "
    "Uniformly over a class of conditional remainder laws (every normalised x), an unformalised result, not verified, "
    "says that order with sign mu = sign c holds iff every law's kernel h(t) = E sign(t + R) has h(0) = 0 and both "
    "h(t) and -h(-t) lie in [q_1 min(1, t/sqrt v), q_2 min(1, t/sqrt v)] for t > 0, up to the constant conversion q_1 "
    "= a/sqrt 2, q_2 = b. v is a variance scale only under a tail-energy bound.",
    special_cases=("sign_update_coherence", "gaussian_effective_positions"),
)


UPDATE_INPUT_ALIGNMENT = Stated(
    "update-input alignment",
    "An update of aligned structure (`Structure.ALIGNED`: rank one, built from past inputs) acts on its tested input "
    "coherently, as on the inputs it was built from: its action sums over fan-in like a law of large numbers (gain "
    "fan_in, claims.ALIGNED_UPDATE_ACTION). It fails if the tested input is unrelated to the update's input side (then "
    "fan_in/2, CLT), and the maximal-update coefficients read from it overstate the update's effect. At many tokens "
    "per step this needs the update's population pairing with the mass-weighted tested input (the data-law average, "
    "given the weights, that the batch average approaches) to have a nonzero width-free limit; where that limit is "
    "zero the exponent depends on how the batch grows with width, and the coefficient is undetermined.",
)


def _row_space_share(op, size, uses: int, degrees) -> float:
    """`ROW_SPACE_SHARE`'s factor at most: (r / s)^1/2, r = min(R, fan_in, fan_out), s = min(R, fan_in), the rank cap R
    at most the uses per step."""
    from .primitives.linear import fan_dims
    fan_in, fan_out = (math.prod(size(d) for d in dims) for dims in fan_dims(op))
    return math.sqrt(min(uses, fan_in, fan_out) / min(uses, fan_in))


ROW_SPACE_SHARE = Stated(
    "row-space share",
    "The update row space contains a width-uniform positive share of the input energy. A flat update has rank "
    "r = min(R, fan_in, fan_out), R the rank cap (the outer-product terms of the step's gradient: the distinct inputs "
    "per step), and holds about r / s (or more) of a training input, s the directions the inputs span (at most "
    "min(R, fan_in)): all of it once r >= s, the asymptote the rules read (claims.FLAT_UPDATE_ACTION's maximum). Since "
    "s <= min(R, fan_in), r < s means fan_out < s; along an axis growing fan_out from such a base the change rises "
    "toward the rule by up to sqrt(s / r), which a base tuned there does not see.",
    rise=_row_space_share)

COPY_TIE_PAIRING = Stated(
    "tied update read whole",
    "The update of a parameter with one dim on a copy axis that is an exact tie (`copies.ties`) is identical across "
    "the copies in exact arithmetic, under `Core/Ties.lean`'s trusted hypotheses (`tied_trajectory`; over two dims it "
    "is only c1 I + c2 11^T, read per copy). Its pairing with an operand's copy "
    "deviation is then zero but not formalised: the copy pass reads it at the whole update, an upper bound (BOUNDED, "
    "`NotMaximal`).",
)

TESTED_USE_NONCANCELLATION = Stated(
    "tested-use noncancellation",
    "Assume a common mean mu = E Z_j across the n terms Z_j = x_j sign G_j. A sign-like matrix update U acting on a "
    "tested input x (fan-in n, coordinates normalised to E x_j^2 = 1, P_sign = mu^-2, infinite at mu = 0) has an "
    "action whose root second moment over the joint law is at least a fixed fraction of the response prediction rms(U) "
    "rms(x) sqrt(n + n^2/P_sign), fluctuation term included, and exceeds a fixed fraction of it with fixed probability "
    "(kappa, tau uniform in width). Not on every draw: independent Rademacher inputs at P_sign = infinity cancel with "
    "probability 1/2 (n = 2). Proved (claims `sign_sum_second_moment`, `sign_sum_small_ball`, `sign_sum_coherent`) for "
    "independent Z_j = x_j sign G_j with tau <= E Z_j^2 <= 1, E Z_j^4 <= kappa, E Z_j E Z_j^3 >= 0 and tau > 0: take s "
    "in {-1, 1} with s mu = |mu|, rho := s mu = |mu| and a = b = 1. Then E y^2 >= tau n + n (n - 1) mu^2 and Pr(y^2 >= "
    "lambda A_* D) >= (1 - lambda)^2 / K_* for 0 < lambda < 1, with D = n + n^2 mu^2, A_* = min(tau/2, 1), K_0 = "
    "(kappa + 3)/tau^2 and K_* = K_0 + 2 sqrt K_0 + 3 (claim `sign_sum_small_ball`). For 0 < delta <= 1, Pr(y^2 >= "
    "D/8) >= 1 - delta holds in the coherent regime n/P_sign >= 4/delta. For G = c x + R, the prose steps from "
    "conditional symmetry to E Z E Z^3 >= 0, and from atomless conditional laws to tau = 1 (or small-ball bounds to "
    "tau = 1/2), are not formalised. Under dependence the bound holds in a conditional-independence setting or with an "
    "aggregate covariance / fourth-moment certificate: scalar marginals, P_sign and a nonzero aggregate gradient do "
    "not imply it. A joint-law assumption on activations, backward signals and any data-dependent mixing weights.",
    special_cases=("sign_sum_second_moment", "sign_sum_small_ball", "sign_sum_coherent"),
)

# Stated per parameter by `solve._use_sum_stated`.
USE_SUM_NONCANCELLATION_BEYOND_SAMPLE = Stated(
    "use-sum noncancellation beyond the sample",
    "A parameter's gradient averaged over its uses per example, a count that grows or is not known not to (positions, "
    "broadcast copies), has a coherent part that keeps a fixed fraction of one use's, at the base build, along the "
    "scaling axes and in training: `rules.param_activation` reads the mean's coherent part as one use's, so the uses' "
    "sum grows as the count. A premise on the mean, not on a nonzero sum (a sum of norm 2 over T uses is a mean of 2/T "
    "of one's). It keeps the coherent part c of `TESTED_USE_NONCANCELLATION`'s split from cancelling across uses. A "
    "joint-law assumption: a degenerate data law cancels it, so the derived step is a bound. The mean loss's share of "
    "the uses' positions (`solve.mean_shares`) scales that coherent part, so it rests on this too. The Z-dot parts of "
    "summed random backward products: `summed backward noncancellation`.")
USE_SUM_NONCANCELLATION = Stated(
    "use-sum noncancellation",
    "At init at the base build, on the declared data and loss, a parameter's gradient contributions from its uses "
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

COMMON_PART_POSITIONS = Stated(
    "common part along a position axis",
    "A matrix use's weight gradient sums coherently over a growing prefix axis (identical copies, or a bound: "
    "`provenance.copy_sums`): the axis is read as one position of its update. Exact for identical copies; for a bound, "
    "an upper bound on the update's gain (a smaller learning rate than maximal).")

SPAN_RANK_POSITIONS = Stated(
    "positions confined to a span",
    "A matrix use's inputs lie in the column span of the weight U producing them (`linear.span_rank`): its gradient "
    "sum_p g_p (U v_p)^T is exactly r = rank U rank-one terms, so a sign step reads r positions "
    "(claims.SIGN_UPDATE_COHERENCE). Reading U's columns as the claim's independent Gaussian inputs is the P_eff "
    "hypothesis (`declared_positions`).")

USE_POSITIONS = Stated(
    "use positions",
    "A parameter's uses sit at as many positions per example as each loss input averages over (each its own mean): its "
    "share of the loss's positions is not derived (`solve.mean_shares`: a count not derived, losses at different "
    "counts, a pairwise use, a broadcast position-free tensor), so its gradient is read as the mean over its uses "
    "(`rules.param_activation`), off by their ratio where they differ.")

USE_TRACE_ROUNDING = Stated(
    "use trace rounding",
    "A use trace tr(A B) (a gradient's variance over its uses) within 2^-48 of its absolute trace tr(|A||B|) but not "
    "exactly 0 is read as a structural zero: the use structures are computed in floats, so a true variance that small "
    "is not told from their rounding and is read as 0 too.")


BALANCED_EXPOSURE = Stated(
    "balanced exposure",
    "Conditional on the realised selector, each member of a top-k selection (a router's expert, a key mask's selected "
    "key) has selection probability k / N, independently across positions (queries), so its gradient sums over 1 + "
    "Binomial(P - 1, k / N) of them (claims.ROUTED_EFFECTIVE_POSITIONS); for a router this also gives each member's "
    "gradient the exposure k / N. No shipped balancer establishes it (realised loads can differ by O(1) under a "
    "shared-mean token law, a constant sign step can two-cycle, one quantile sweep can leave O(1) error; exact "
    "population calibration, or a rule without the sign obstruction (not shipped), can). Symmetry gives only E p_e = k "
    "/ N. Selectors that specialise by sequence or domain, or pick the same keys for every query, raise that count (up "
    "to P); unbalanced selection gives members different exposures (each its own lr / eps requirement), not modelled.")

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
    "tokens per step off the batch with one build's declared: refused). Coupled L2's operand g + lambda W is live on "
    "unselected members, with no law in c: it transfers only between builds of the same counts. The batch and "
    "duration schedule's minibatch statistics at the member's count (normal approximation, every step selecting it) "
    "rest on the same condition as a stated premise only: no check or transfer refusal reads it for them.")

ROUTED_SIGN_COHERENCE = Stated(
    "routed sign coherence",
    "A routed member's sign update has coherence Theta(1 / M) over the M = 1 + Binomial(P - 1, k / N) positions "
    "selecting it (widened by O(1) through a fixed positional window), as a dense sign update has over its P positions, "
    "so P_eff = 1 / E[1 / M] (claims.ROUTED_EFFECTIVE_POSITIONS: Lean proves E[1 / M] and its bounds, this step is "
    "stated). It needs the M summands' sizes, "
    "each scaled by its position's routing weight, to differ by bounded factors: a router whose weight on the member "
    "concentrates on a few positions lowers the effective count below M at any member count N.")

UNSPLIT_ROUTED_UPDATE = Stated(
    "unsplit routed update",
    "A routed member's update whose structure has no derived coherent / own split (`rules.update_gains` reads it whole "
    "as coherent: flat, independent or a fraction) is summed aligned across the selected members by the route: an "
    "upper bound in exponent (the triangle inequality over the k members), approached at a rate not derived.")

RESCALED_ROUTED_UPDATE = Stated(
    "rescaled routed update",
    "A routed member whose sign or aligned step is rescaled by a size of the whole step (`grades.rescaled`) on a route "
    "whose selection is not fixed (k or N grows): the rescale reads only the selected members' positions, so neither "
    "the coherent / own split nor the aligned sum over the selected members is shown a bound for its routed change. "
    "Never stated: its coefficients are refused (`NotDerived`) and the obligation recorded failed "
    "(`Derivation.decided`).")

ROUTER_OWN_DESCENT = Stated(
    "router's own descent",
    "At the init reading the weights' change of a route on member-private values takes its exponents from the router's "
    "own per-position descent step, the case that attains them: each member's dw_e <g^, v_e - u> is one-signed across "
    "the selected members (dw_e = -c_e <g, v_e - u>, c_e >= 0; its k^2 leading term needs the rates comparable, sum "
    "c_e ~ k c) and <g^, v_e - u> a CLT sum over the D value coordinates (coefficient-gradient independence). "
    "claims.ROUTE_WEIGHTS_SPLIT proves its consequence for i.i.d. Gaussian values: raw values (u = 0) with per-member "
    "rates, and values centred at their mean under uniform weights (k - 1 members' worth). Other router updates read "
    "the same exponents as a bound (`summed router update`, `fixed-count router update`) or not at all (their "
    "coefficients not derived).")

# decided, never stated (`Derivation.decided`): the flip term's lower sides, which no rule reads
ROUTE_CROSSING = Stated(
    "route crossing",
    "A step within the margin reverses the cutoff pair with probability bounded below (shown on paper): the flip "
    "term's lower side, which no rule reads.")

EXPERT_CONTRAST = Stated(
    "expert contrast",
    "The post-step members' Gram form is at least lambda > 0 on zero-sum weights over A u B (on paper): the flip "
    "term's lower side, which no rule reads.")

# what a fresh Gaussian read of a route's ranking proves (`defn.selection.fresh_decided`): decided; restated by
# `init_law.stated` under another law
ROUTE_MARGIN_EXPONENT = Stated(
    "route margin exponent",
    "At a fresh Gaussian read (the derivation's init law; `init_law.stated` restates others), on an input independent "
    "of the router, the cutoff gap has the small-gap law with beta = 1 at each position's scale S / m "
    "(`RouteFlips.Gaussian.fresh_margin_one`, `linear_fresh`; `fresh_flip` for any step; through strictly increasing "
    "maps `routeSel_comp_eq_of_strictTopK`, decreasing ones `RouteFlips.Exposure.neg_fresh`): the flip term's default "
    "beta, proved there; reading one RMS scale across positions, and how the scale grows with N, stay "
    "`route margin`'s.")

SELECTION_EXPOSURE_AT_INIT = Stated(
    "selection exposure at init",
    "At a fresh Gaussian read, given a nonzero input independent of the router and through any order-preserving map "
    "of the scores, each member is selected with probability exactly k / N (`RouteFlips.Exposure.linear_rate`, from "
    "member-permutation symmetry and an almost surely strict cutoff, `exact_rate`): the expected share only; its "
    "concentration over positions and in training stays `balanced exposure`.")

ROUTE_MARGIN = Stated(
    "route margin",
    "A route's flip term reads the margin at the ranking tensor (`rules.ranking_tensor`), at its forward scale sigma, "
    "and the step there at its RMS (the lemma on paper that reads it needs its oscillation over the members), "
    "re-selecting a fraction min(1, (r / sigma)^beta) of the k selected: the cutoff gap's power modulus (a result on "
    "paper), beta `Assumptions.route_margin_exponent` (default 1: Gaussian scores at init, any N and k for a step of "
    "oscillation O(r), derived on paper, not formalised; an RMS budget alone allows 2/3; after training beta needs a "
    "quantitative non-collapse certificate, and an analytic non-vanishing contrast can have no power modulus at all, "
    "not verified); a part common to the members makes sigma over-read.")

ROUTER_MAXIMALITY = Stated(
    "router's own maximality",
    "A trained parameter upstream of a route's scores is sized by its own output's Theta(1) step (the per-parameter "
    "maximal update), a convention: the routed output's maximality alone does not force it (shown on paper).")

BOUNDARY_AVOIDANCE = Stated(
    "boundary avoidance",
    "Trained scores keep a positive selection margin almost surely (a theorem on paper assumes it; where `two-scale "
    "selection` is stated, a strict lexicographic (coarse, fine) cutoff, coarse ties allowed): stated, neither "
    "established nor refuted in general (training can collapse the scores onto a boundary: a counterexample on paper). "
    "Known evidence: where the init margin vanishes with N - k >= 2, under a model on paper the k-th slot is contested "
    "by two vanishing-score members, measured on the engine's own router with gap slopes -0.46 SGD / -0.50 Adam "
    "against the derived -1/2. After one step, fixed member values with sigmoid scores, a shared softmax denominator, "
    "a bias after raw scores with an auxiliary loss on those scores, or raw scores with an auxiliary loss on them keep "
    "an uncontested cutoff there (`test_routing`'s counterexamples). Checked at init: a ranking zero or identical "
    "across the members at any query (the first block's included) is refused (`DegenerateInit`; with a selection bias, "
    "while the bias is equal across members). Of that model's certificates, the Gaussian contrast is checkable only at "
    "init, the analytic score difference only partly from structure, the margin exponent not at all. Where `two-scale "
    "selection` is stated it would order that tie; it is not formalised, so this stays stated beside it (without a "
    "selection bias, its replacement is recorded failed in `Derivation.decided`).")

TWO_SCALE_SELECTION = Stated(
    "two-scale selection",
    "Where the ranking's init margin vanishes against its trained scale, a theorem on paper, not verified, makes the "
    "selection the lexicographic top-k of (coarse score, fine field) at a fixed step (of their negations through a "
    "decreasing map), the fine field being each score's deviation from its coarse limit at the fresh readout's scale: "
    "a member never selected keeps its init row and coarse score 0. Checked from the graph: each member's own "
    "parameter row reads a shared input, only strictly monotone entrywise maps lead to the route, nothing else reads "
    "that chain or uses the parameter; from the derivation: the init row's reading of the input's change vanishes too; "
    "from the optimizer: no gradient-coupled L2. Assumed, the result's hypotheses: the coarse and fine fields of every "
    "ranked score, trained rows' included, converge jointly on every frozen selection history (the never-selected "
    "rows' fresh readout worked out for router SGD only); coarse ties need no strict coarse cutoff, the fine field "
    "orders them (`boundary avoidance`, claims.ROUTE_TWO_SCALE); the never-selected rows' init entries are iid "
    "Gaussian, independent of the rest; a zero-state optimizer, whose state and step stay 0 on a row with no gradient "
    "up to a rescaling common to those rows (a sphere retraction's, decoupled weight decay's; not decided from the "
    "descriptor beyond L2, and false for a polar or Stiefel retraction, a spectral ball, a matrix sphere's tangent "
    "step and an eigenbasis-rotated step); the router input's trained RMS positive; a selection bias equal across the "
    "members. Its lr -> 0 limit differs (shown on paper).")

ORDERED_SCORE_RANGE = Stated(
    "ordered score range",
    "At every visited step, the inputs of each map on a route's ranking chain whose executed order holds only up to a "
    "bound (`Primitive.ordered_below`: torch's softplus returns x above 20, below its value at 20) stay within it, so "
    "the executed selection is the ideal score's, which the margin, `two-scale selection` and `boundary avoidance` "
    "read. Stated, not checked: scales bound an RMS, not every entry.")

RESONANT_BASE_CONSTANTS = Stated(
    "resonant base constants",
    "Boundary avoidance, two-scale selection and the margin reading take the base constants off the resonances of a "
    "model on paper (not verified), each a choice of base constants of codimension one, not of exponents, so stated, "
    "not refused: lr * lambda = 1 where decoupled weight decay is on (1 - lr lambda annihilates the scores' initial "
    "random component), a router lr at which a trained contrast is identically zero, and a base lr at which another "
    "trained component sends the stream the scores read to 0 (every score then vanishes at every router lr).")

POLAR_ROUTER_ROWS = Stated(
    "polar router rows",
    "A flat update on a routed output is read on the selected members at its flat gain times sqrt(N / k) "
    "(claims.SELECTED_RMS: all its energy on them), an upper bound at every reading. Attained at init where its R "
    "positions per step are at most about min(fan_in, N) (each position's own descent times a common factor) and in "
    "training where routed inputs align with its row space; with more positions at isotropic init it is max(fan_in - m "
    "/ 2, fan_in / 2), m = R k / N, so the router's lr there is below its maximal one. The grown part's backward reads "
    "the same operator norm on the selected rows' gradient, whose sum over them it bounds.")

SELECTED_BUILT_ROWS = Stated(
    "selected built rows",
    "On a routed output the part of the input change built through W^T is read on the k selected rows at its coherent "
    "gain fan_in - k/2 (claims.SELECTED_RMS on claims.PROPAGATION_SPLIT's built term): the change backpropagation "
    "builds, W^T v with v on those rows, puts W W^T v there and spreads its cross terms over every row at the CLT gain. "
    "Where N > fan_in the same gain bounds the k x fan_in rows' operator norm (sqrt(fan_in) + sqrt(k)).")

SUMMED_ROUTER_UPDATE = Stated(
    "summed router update",
    "A sign, aligned or flat router update keeps the init exponents `router's own descent` attains. The part along the "
    "output gradient is read as an upper bound and the rest as an uncorrelated sum. An aligned update sums the "
    "position-wise descents, a sign update changes their direction, and a polar update recovers the descent at low "
    "rank (`polar router rows`).")

UNSPLIT_ROUTER_UPDATE = Stated(
    "unsplit router update",
    "A router with an independent, fractional or whole-step rescaled sign or aligned update over growing k or N, or a "
    "flat update producing the member dim without the carried selection. The weights' change lacks a derived bound. "
    "Its coefficients are refused (`NotDerived`) and the obligation recorded failed (`Derivation.decided`).")

FIXED_COUNT_ROUTER_UPDATE = Stated(
    "fixed-count router update",
    "A router with an independent, fractional or whole-step rescaled sign or aligned update selecting a fixed k of a "
    "fixed N members. The weights' change is read at the coherent sum over k, the members' term up to a constant. The "
    "bound is attained only without cancellation.")

JOINT_CAPTURE_INDEPENDENCE = Stated(
    "joint capture independence",
    "For a data-dependent selection or weighted sum (including a delta-rule read's signed recurrent scores), the "
    "weights and selected set are jointly independent of the values' centred component conditional on its recorded "
    "common component. For an elementwise product, the centred factors are jointly independent and have width-uniform "
    "nondegenerate bounded fourth and operator moments. These joint laws preserve the recorded capture law; marginal "
    "symmetry or pairwise independence alone does not.")


# stated by the softmax and attend primitives
SPREAD_ATTENTION_BEYOND_SAMPLE = Stated(
    "spread attention beyond the sample",
    "K_eff = 1 / sum_k p_k^2 is Theta(keys) supports only the aggregate reading (weights ~1/keys on average). The "
    "per-entry readings, weights -keys and the softmax derivative v - keys (the softmax and sink_softmax rules), need "
    "every weight in [a/keys, b/keys] with a, b > 0 fixed, i.e. a score range bounded independently of the scaling "
    "axes (at init 2M bounds every weight in [e^-2M / keys, e^2M / keys], claims.SOFTMAX_UNIFORM_INIT), at every size "
    "and row; the derivative's lower bound also needs the output gradient noncancelling, |v - mean(v) 1| >= eps |v| "
    "with eps > 0 fixed independently of the scaling axes. With a sink (K_eff = O(1)) the per-entry readings "
    "under-estimate but the W_q / W_k lrs hold unless 1 - max p -> 0; sharpness learned through q.k is not covered. "
    "Training over a growing key count need not preserve it. In a setting on paper (one head, iid N(0,1) "
    "initialization, averaged-loss score-rate exponent beta > 0), for ordinary attention on frozen tokens under "
    "simultaneous plain SGD at a fixed rate exponent and fixed T, realizable normalised Grams (PSD, unit diagonal, "
    "rank <= width), losses with |l'(0)| <= 1 and a common Lipschitz constant L on l', and keys ~ width^gamma below a "
    "threshold that falls with T are sufficient for the trained scores to reach their fixed-keys limits (not "
    "necessary: identical tokens reach them at any keys), and converged scores need not spread (at the critical "
    "rate the third update concentrates the last rows: `softmax_score_comparison`, `softmax_concentration`, "
    "tests/test_spread_attention.py).",
    special_cases=("softmax_uniform_init",))
# the block softmaxes' spread premises (the pool and feature_softmax primitives): the weight bound every row of the op
# rests on (`solve._premises_by_rule`), and the derivative's, its conditional reading's (`positivity.READINGS`)
SPREAD_POOLING = Stated(
    "spread pooling",
    "Each of a block's n live slots (finite logit) has weight in [a/n, b/n], a, b > 0 fixed. An exponent only along a "
    "growing block size.")
SPREAD_POOLING_DERIVATIVE = Stated(
    "spread pooling derivative",
    "Under spread pooling's weight bounds, each signal the pooling weights' derivative maps (the values, the logits' "
    "change, the positional bias's update) is not concentrated on its mean over the live slots (|v - mean v| >= eps "
    "|v|, eps fixed; not derived from the graph): then |J v| >= (a/n) |v - mean v|.")
CLOSED_ARITHMETIC = Stated(
    "closed scalar arithmetic",
    "A closed exp/log composition of literals is computed finitely and within rounding of its proved exact value "
    "(`Closed.literals_sound`), which replaces it; e.g. log(exp(20)) overflows in float16 and is still folded.")
SPREAD_MEMBERS = Stated(
    "spread feature softmax",
    "Each of the N weights is in [a/N, b/N], a, b > 0 fixed.")
ROW_SLOPE_ARITHMETIC = Stated(
    "row-slope arithmetic",
    "The lowered kernel evaluates the source in real arithmetic; source rounding, overflow and underflow are not reproduced.")
SPREAD_MEMBERS_DERIVATIVE = Stated(
    "spread feature softmax derivative",
    "Under spread feature softmax's weight bounds, the weights' cotangent (the backward row's) is not concentrated on "
    "its mean over the N entries (|v - mean v| >= eps |v|, eps fixed; not derived from the graph); then |J v| >= (a/N) "
    "|v - mean v|.")
SPREAD_ATTENTION = Stated(
    "spread attention",
    "At init on the base build, the scores' variance over each sampled row's unmasked keys, averaged over the rows, is "
    "at most the derivation's predicted score mean square in expectation over the init draw (a one-sided bound over "
    "seeds at the check's level), and every unmasked score is finite.",
    check="spread_attention",
    remainder=SPREAD_ATTENTION_BEYOND_SAMPLE)

VALUE_INDEPENDENCE = Stated(
    "value independence",
    "Attention's values over the keys are a common part plus pairwise-uncorrelated mean-zero noise of equal second "
    "moments, independent of the weights (claims.ATTEND_MEAN_PLUS_NOISE), the common part's relative size T^-beta/2 "
    "for `Assumptions.value_independence` beta. Both bounds rest on it: coherent noise exceeds the identity.")

KEY_COUNT_SCORE_RATE = Stated(
    "key-count score rate",
    "A normalisation of exp-logits (softmax, pooling, Sinkhorn, depth read) over a growing count whose logits are "
    "trained: the lr of the parameters the logits are computed from is undetermined along the count in general, since "
    "the logits' change depends on the input Gram and the loss, which per-op exponents do not see; the derived rate "
    "rests on that reading. Aggregate spread alone can hold at any scores for repeated key classes of positive "
    "frequency (`softmax_repeated_key_spread`); this gives no per-weight lower bound. The rate evidence comes from an "
    "external analysis of attention scores, confirmed only for equicorrelated tokens under a linear loss; the other "
    "normalisations follow by the same structure.")

ALIGNED_HEAD_CHANGE = Stated(
    "aligned head change",
    "The leading trained attention-score change is shared across fixed heads, while their head-specific part remains "
    "at its initialization scale; this width-limit regime is stated, not inferred from the optimizer, and at finite "
    "horizon can depend on the O(1) step-size constant.")

# stated on every read of claims.ATTENTION_SCORE_SCALE_MOMENT (attend's score-value covariance, `Assumptions.across_overlaps`)
SCORE_REMAINDER = Stated(
    "score remainder",
    "Attention's exact output has mean square at most a constant times the bound sigma_v^2 (m + lambda P) on its "
    "linearised moment (upper bound). Regime: scores within M <= M_0 on the attended keys for every draw, with M^4 "
    "P^1/2 <= K (m + lambda P). Proved there: `AttentionScale.attention_exact_moment_dominated`, and for one fixed "
    "input with unit query RMS and explicit moment bounds the rule model's forward overlap hypothesis "
    "(`Rules.fwdHyp_attend_overlap_of_claim`). Cited otherwise for Gaussian maps only under `Gaussian score moment "
    "regime`; the bounded-score theorem does not prove that case.")

# the conditional rows of claims.ATTENTION_SCORE_SCALE_MOMENT's reading (`positivity.ATTAINS`)
ATTAINED_SCORE_SCALE = Stated(
    "attained score scale",
    "An attention output read through its overlap (`Assumptions.across_overlaps`) has mean square at least a constant "
    "times its bound sigma_v^2 (m + lambda P), uniformly along the ray. Its linearised output does wherever m and P "
    "are at their read scales and lambda = O(1) (claims.attention_score_scale_moment (4): (m + lambda P) / (1 + 2 "
    "lambda) <= m + lambda A); assumed: the exact output's softmax remainder (2 e^{2M} M^2 sum_k w_k |v_k|) stays "
    "below a fixed fraction of the linearised output's root mean square, and the common part m and overlap P do not "
    "fall below their read scales.")

GAUSSIAN_SCORE_MOMENT_REGIME = Stated(
    "Gaussian score moment regime",
    "The overlap read assumes fresh independent iid Gaussian W_q, W_k, W_v independent of the shared rows h, "
    "and score covariance prefactor lambda <= s_0 with s_0 fixed along the ray. The cited Gaussian comparison "
    "E[o_j^2 | h] <= K sigma_v^2 (m + lambda P) for exactly normed rows additionally requires "
    "head_dim > 32 s_0 eventually (on paper), not checked from exponents or base constants. Growing head_dim or "
    "vanishing lambda can satisfy it eventually; fixed small heads at nonvanishing lambda need not. Rare concentrated "
    "rows can dominate; the bounded-score Lean theorem supplies no Gaussian tail bound. No exact-output Gaussian "
    "comparison outside this regime is claimed. "
    "With a positive RMS floor, after absorbing constant gain, C = h h^T / d has C_ss = a_s / (a_s + eps) "
    "(a_s the pre-norm mean square). On these actual rows assume the same conditional upper comparison and, "
    "for attainment, lower comparison with sigma_v^2 (m + lambda P), lambda = c^2 head_dim sigma_q^2 sigma_k^2 "
    "C_qq (conditional variance at key s: lambda C_ss). This extension is stated, not proved by the fixed-input, "
    "unit-energy link. For predicted RMS scales V "
    "of values, Z of true logits, common fraction B and overlap R, assume E[sigma_v^2 m] = O(V^2 B^2) and "
    "E[sigma_v^2 lambda P] = O(V^2 Z^2 (R^2 + 1/T)) over rows, with matching order for the sum at attainment. "
    "Marginal floors do not imply these joint bounds; no independence of lambda and P is assumed.")

HEAD_AVERAGED_SCORES = Stated(
    "head-averaged scores",
    "With a growing retained score axis (heads, positions) at a fixed contracted size d, the exponents read scores, "
    "score changes and head shares as averages (mean squares) along it, which converge at a fixed step count (heads, "
    "canonical-rate SGD: shown on paper, not formalised; other optimizers stated). No bound uniform along it holds: "
    "over H heads the max score d^-1/2 q.k is ~ ln(H) / sqrt(d) at init, and after t steps the max score and change is "
    "O_P(ln^k_t H) with k_1 = 3 and k_2 = 5, both attained by examples (t = 1 at a bounded initial readout norm), k_t "
    "= 3 (5^(t-1) + 1) / 2 for t >= 3, not known sharp (2t + 1 given stable raw-query Grams or frozen output layers); "
    "with a positive mean change the max / mean share is O_P(ln^(2 k_t) H), changes alone included. The smallest "
    "weight over heads in a causal row p is, at init, H^(-beta_p + o_P(1)), beta_p = max_{q,r <= p} sqrt(2 (1 - C_qr) "
    "/ d) > 0 for distinct tokens, so no per-head softmax constant is uniform; after t steps it is at least (p + 1)^-1 "
    "exp(-O_P(ln^k_t H)), and in the attaining examples -log P_min = Theta_P(ln^3 H) at t = 1 and Theta_P(ln^5 H) at t "
    "= 2. These results hold at fixed positions S, d and T, on frozen tokens of Gram C, under canonical-rate SGD with "
    "Lipschitz loss derivatives.")

FIRST_STEP_COHERENCE_RATIOS = Stated(
    "first-step coherence ratios",
    "The function-space coherence factors read ratios of random quadratic forms (gamma^2 / w, the Wishart anisotropy) "
    "as ratios of their expectations, and a spectral step's response through the Daleckii-Krein divided differences; "
    "not proved, not exact at a fixed number of uses.")

INDEPENDENT_INPUT_COORDINATES = Stated(
    "independent input coordinates",
    "A first step's action on its own input (`action.action_ratio`) reads the input's coordinates as independent, each "
    "with the uses' correlation S: ties between them (a fixed norm, a covariance along fixed axes) are not read, and "
    "non-Gaussian entries at partially correlated uses take Gaussian moments beyond their own kurtosis.")

GAUSSIAN_PROBE_INPUT = Stated(
    "Gaussian probe input",
    "A one-use first step's action (`action.action_ratio`) on an input of declared covariance spectrum s "
    "(`SpectralProbe`, mean 1) reads it as Gaussian of that covariance, or as independent coordinates of its "
    "kurtosis and those variances: linear in the gradient, R = n + (kurtosis - 1) mean(s^2).")

LOOKUP_COLUMN_ACTION = Stated(
    "lookup column action",
    "A first step on a lookup's gradient without a closed action (`action.action_ratio`: no declared map, a polar step "
    "on fewer rows than columns, a linear map scaled by a norm of G) reads the column a use selects at the active "
    "columns' average energy, R = 1: the size bias of a column many uses select (E c^2 / E c of the counts over their "
    "mean, which SGD's closed form reads) is omitted.")

UNDRAWN_ACTION = Stated(
    "undrawn action",
    "A first step's action on its own inputs (`action.action_ratio`) that has no closed form and that the gradient's "
    "draw cannot read (a gradient over the draw's cap of entries, or correlated uses that a draw of many uses does not "
    "keep) is read as isotropic, R = 1: the step's concentration on its own inputs is omitted, not bounded (R - 1 is "
    "of order cols / uses for uncorrelated uses, of order cols times the uses' shared share for correlated ones).")

# the dropped cross term is E[(p_a - E y_a)^T M (p_b - E y_b)] (M the two Jacobians' product), the overlap of the
# population parts: positive at O(1) logits, of their order; related targets (multi-token heads) break independence
SUMMED_LOSS_COTANGENTS = Stated(
    "summed loss cotangents",
    "Two loss inputs' cotangents meeting at a tensor add in mean square: targets are drawn independently across the "
    "losses and the overlap of their population parts is negligible (exact only as the logits vanish).")


# stated by the concat primitive (its training backward)
INPUT_PROPORTIONAL_UPDATE = Stated(
    "input-proportional consumer update",
    "A feature concatenation's training backward reads each part's gradient slice as its readers' updates build it; "
    "stated where the engine does not decide those slices; the slices are read as the whole gradient's scale.")


# stated by `defn.premises.upstream_stated` (the concat's backward at any gradient scale)
CONTRACTED_CONCAT_AXIS = Stated(
    "contracted concat axis",
    "A feature concatenation's backward reads each part's gradient slice from the whole gradient (at init alike, in "
    "training as `INPUT_PROPORTIONAL_UPDATE` reads it): that holds where every reader contracts the joined axis "
    "against a weight, whose parts mix the rows; a reader passing the axis through (a position-wise op, a matrix over "
    "another axis) leaves each part's slice to the downstream rows' gradients, which can differ by any power.")

# stated by `parameterize` for training scales on a graph with a positions axis
PER_TOKEN_POSITIONS = Stated(
    "per-token positions",
    "The graph's `positions` (the sign-step P_eff's declared growth) is not grown with the tokens per step B: grown "
    "with B the lr counts B^1/2 twice (lr ~ B where sqrt(B) holds); P_eff's own B-dependence need not be a power (a "
    "target mean shared across uses makes it fall with B toward that mean's limit, `effective_positions.collisions`).")

# stated by `update_norms.UnitRMS(by="shape")` over an inner with no shape-fixed RMS (`Transform.full_rank_rms` None)
NOMINAL_SHAPE_RMS = Stated(
    "nominal shape RMS",
    "A shape-matched update RMS over a step whose RMS the shape does not fix divides by rho read as the inner's "
    "full-rank entry scale (`Transform.full_rank`): the rule's exponents rest on that reading, which no executed step "
    "realises (the transform does not execute).")

LOADED_SAMPLING_SDS = 3     # an axis's two-sided false-refusal level, in standard deviations, for a table's RMS drift
# per comparison (an axis's pair and third build): Bonferroni over the two keeps the axis's level
LOADED_COMPARISON_SDS = NormalDist().inv_cdf(1 - NormalDist().cdf(-LOADED_SAMPLING_SDS) / 2)

# stated by the bias and add primitives
SHIFTED_ZEROS = Stated(
    "shifted zero weights",
    "A bias, or a summand that is not itself restricted, added to attention weights that are zero outside their "
    "visible keys is nonzero at the hidden keys, so every key counts as visible (a bias still at its zero init shifts "
    "nothing: the count is then an upper bound).")

# stated by the offset and scale primitives
LOADED_TABLE_ENTRIES = Stated(
    "loaded table entries",
    "A table read from the module's buffer at each scale (its shape may grow with a scaling axis) has Theta(1) "
    f"entries: at the pair and third builds its RMS is within {LOADED_COMPARISON_SDS:.2f} sampling sds of the base "
    "build's (sd sqrt(1 / (2 n)) per build: Gaussian entries, which refuses heavier tails more often; Bonferroni over "
    f"the two keeps a {LOADED_SAMPLING_SDS}-sd level per axis). A drift inside that noise passes: across a factor-2 "
    "pair a width^-1 drift up to 3 base entries, width^-1/2 up to 13. Every table gets this band; the offset's "
    "max(x, 1) is then exact, an upper bound if the table is smaller (a running mean is 0 at init); a multiplied "
    "table is bounded away from zero; a table under an inverse square root (a running variance) is nonnegative. "
    "Three builds do not determine these laws. A table is held fixed between training steps (an eval-mode running "
    "statistic); a buffer updated between them (a selection bias, `SELECTION_BIAS`) is read as moving "
    "(`term.Buf.moving`), never as fixed.")


_FLOOR_OUTPUT = (
    "Each row is attenuated by A = m / D^2 <= min(1, m / eps), m its normalising second moment. The rule reads it on "
    "the branch E m selects at the base build: eps-free above eps, (E m / eps)^1/2 of that at or below. Each is an "
    "upper bound under every row law (E A <= min(1, E m / eps): averaging keeps it), attained iff E A is of the "
    "order min(1, E m / eps), which E m does not give (m = N with probability 1/N: E m = 1, E A ~ 1/N). Read as "
    "attained: a share of rows bounded below along the scaling axes keeps m at least a constant times E m")
_FLOOR_GRADIENT = (
    "The backward is (u_perp + rho u_par) / D, rho = eps / (m + eps), u the output gradient times the gain; an input "
    "change passes the same way. The rule reads the one factor 1 / D at E m, or at eps on the floor-bound branch. "
    "Under the rows' joint law of (u, m) that is no upper bound (the cotangent may weight rows of small m: "
    "m = N^a Z^2 gives E 1/(m + eps) ~ N^(-a/2), not N^-a), nor given by a floor on most rows' output (two floored "
    "factors need E[s_q^2 s_k^2], not their marginals); where eps dominates a radial cotangent passes at the full "
    "1 / D even with no tangential part. Read as the gradient's order: E[(|u_perp|^2 + rho^2 |u_par|^2) / (m + eps)] "
    "is of the order E |u|^2 / (E m + eps)")
FLOOR_SIDES = ("output", "gradient")


def floor_attained(side: str, name: str) -> Stated:
    """What reading op ``name``'s floored divisor on ``side`` (`FLOOR_SIDES`) as attained rests on at init; its
    `Stated.remainder`: in training."""
    init, training = ", on the rows of the init law.", ", on the rows of every training step."
    if side == "output":
        trained = Stated("floored divisor attenuation attained in training", _FLOOR_OUTPUT + training, at=(name,))
        return Stated("floored divisor attenuation attained at init", _FLOOR_OUTPUT + init, at=(name,),
                      remainder=trained)
    if side == "gradient":
        trained = Stated("floored divisor gradient at its mean moment in training", _FLOOR_GRADIENT + training,
                         at=(name,))
        return Stated("floored divisor gradient at its mean moment at init", _FLOOR_GRADIENT + init, at=(name,),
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


_AT_BOTH_BUILDS = ("read at init at the base build and at the build applying it (there the value moved by its derived "
                   "exponent), on the inputs read; it places this crossover's location only, and nothing past those "
                   "builds or past init is shown")


def sinkhorn_logits_bounded(name: str, premises: list) -> Stated:
    """What placing ``name``'s crossover location from a multi-stream residual's mean rests on
    (`primitives.stream.Stream.base_value`): each mixing's logits within its derived bound H*, where the stream's mean
    keeps at least 1/2 of its start's mean square (claims.STREAM_MEAN_RETENTION, claims.SINKHORN_ROW_DEFECT)."""
    return Stated("sinkhorn logits within the retention bound",
                  "Every executed mixing logit Z of the listed sources has |Z| <= H*, the edge of the range where the "
                  "spread invariant holds and the stream's mean keeps at least half its start's mean square over the "
                  "base build's blocks (claims.STREAM_MEAN_RETENTION, claims.SINKHORN_ROW_DEFECT), so the stream's "
                  f"base value is at least its start's times sqrt(1/2), held as executed, {_AT_BOTH_BUILDS}.",
                  at=(name,), reasons=tuple(f"{p.source}: H* = {p.bound:.6g}" for p in premises),
                  check=SINKHORN_RANGE_CHECK)


def pool_output_floored(name: str, premises: list) -> Stated:
    """What placing ``name``'s crossover location from a softmax pool's lower base value rests on
    (`primitives.pool.Pool.base_value`): its executed output's RMS. claims.POOLED_BASE_LOWER bounds a population moment
    over Gaussian logit-map entries, which no sampled input RMS certifies for the executed weights."""
    from .defn.init import LOGIT_SHARE
    return Stated("pool output at its premised base value",
                  "The listed executed pooled outputs have RMS at least the lower base value read, "
                  f"claims.POOLED_BASE_LOWER at values and logits keeping a declared share {LOGIT_SHARE:g} of their "
                  "base RMS. That claim bounds a population moment over Gaussian logit-map entries (the logits given "
                  "the input Gaussian; under another init law only this check confirms it), which no sampled input RMS "
                  f"certifies for the executed weights; {_AT_BOTH_BUILDS}.",
                  at=(name,), reasons=tuple(f"{p.source}: RMS >= {p.bound:.6g}" for p in premises),
                  check=POOL_OUTPUT_CHECK)


DIVISOR_ROWS_AT_BUILD = Stated(
    "divisor rows above eps at the build",
    "A floored divisor whose crossover has no derived location is on its eps-free base branch at a build where every "
    "row of it, read at init on the user's module built there and its example inputs, has its normalising moment above "
    "its epsilon: rows after an update, in training mode or on unseen inputs are not read.",
    check="divisor_rows")


def floor_rows_above_eps(name: str, sources: list[str]) -> Stated:
    """What placing ``name``'s crossover location from its ``sources``' (floored norms upstream) output base values
    rests on (`primitives.base.Base.lower`): no exponent reads it. Read at init at the build applying it."""
    return Stated("upstream floored rows above eps",
                  "Every row of the listed floored norms has its normalising second moment above its eps at the trace "
                  "and target sizes, so each row's attenuation is at least 1/2 (a clamp's 1) and their output base "
                  "value, else only an upper bound, bounds it from below too; it places this crossover's location "
                  "only, read at init at the build applying it on the inputs read, and nothing past them or past init "
                  "is shown.",
                  at=(name,), reasons=tuple(f"{source}: a floored norm upstream" for source in sources),
                  check=FLOOR_ROWS_CHECK)


def floor_branch(name: str, bound: bool, bases: str) -> Stated:
    """The side of its floor op ``name``'s mean base moment is read on (`primitives.base.floor_bound`), wherever its
    rules read the floor (`floor_read`); ``bases``: what it is read from. The core keys it by the rules' reading
    (`floor_reading`, `claims.rests.by_reading`)."""
    side, branch = ("at most", "floor-bound") if bound else ("above", "eps-free")
    statement = (f"At the base build the mean of its rows' normalising moment is {side} its epsilon: the "
                 f"rules read the {branch} branch, along the axes the moment moves on up to its recorded crossover "
                 f"(past it undetermined). Read from {bases}, with the data's scale, the init constants and every "
                 "other base constant the rules leave open at 1.")
    if bound:
        return per_op("floored divisor floor-bound branch", name, statement, check="floor_branch")
    return per_op("floored divisor eps-free branch", name, statement, check="floor_branch")


def floor_reading(bound: bool) -> str:
    """The rules' reading of a floored divisor's branch, as the core keys its premise (`Core/Linear.lean`'s
    `floorReading`)."""
    return f"floor_bound={int(bound)}"


# What reading a floored normaliser as a scale symmetry rests on (`primitives.norm.Norm.exactly_scale_free`).
NORM_EPS_NEGLIGIBLE = Stated(
    "norm eps negligible",
    "On every row this reading uses, at init and in training, the normaliser's floor is negligible beside its "
    "normalising moment m. An added epsilon passes the share rho = eps / (m + eps) of a rescaling of its input "
    "(x. dF/dx = rho F(x)); a clamp is degree 0 only on rows strictly above it. The reading takes rho = 0: the output "
    "unchanged by the rescaling, the gradient along it zero (m >= eps would only bound rho by 1/2).")
ZERO_SLICES_TRACKED = Stated(
    "zero slices tracked",
    "At a zero input these ops' normalisers are read as not set by their epsilon (renormalising, scale-invariant), on "
    "the word of `Primitive.eps_dominated`: the scalar core's zero-slice tracking (or, for an interpolation, a zero "
    "numerator jet). The tracking is partial: it carries the slices of zero inputs through the transfer rules, but a "
    "slice an op creates (x - x, a function of a nonzero input that hits zero) is missed, and none of it is proved "
    "against executions. A missed zero slice would leave the normaliser at its eps.")
# The TP limit's reading of a normaliser over a fixed statistic (`norm._tail_guard`): d > 4 is checked, this is the rest
NORMALISER_TAIL = Stated(
    "normaliser input tail",
    "A normaliser over a fixed statistic of d free entries with no eps in the width limit (eps is zero or the "
    "statistic outgrows it) reads its input law near 0: a bounded density there is assumed, not checked from the "
    "particles, so its leading gradient's mean square (E ||x||^-2) and that mean square's particle estimate (variance "
    "E ||x||^-4) are finite at the checked d > 4 (d > 8 under a step linear in the gradient, whose b reads that "
    "gradient twice); a lower order's order-k derivative term needs d > 2k for its mean square and d > 4k for its "
    "estimate, unchecked.")
ACT_ZEROS_IN_RANGE = Stated(
    "activation zeros in range",
    "An activation's vanishing order is read from its certified zero set on inputs in [-8, 8] (`vanish`): none there "
    "reads as infinite, one simple zero at 0 as its input's order. A zero or a decay toward 0 beyond 8 (in the "
    "activation's input units; sigmoid, exp and softplus below -8) would add the input law's mass there to the "
    "small-ball probability; that mass is assumed negligible, unchecked.")
# `norm._tail_guard` where the limit keeps eps (a statistic of width order 0) and the input's order is at most the threshold
FIXED_EPS_PARTICLES = Stated(
    "fixed-eps particles",
    "A normaliser over a fixed statistic whose rows are particles, at width order 0, keeps its executed eps in the "
    "limit: eps bounds its derivatives (||DF|| <= eps^-1/2), so the pulled-back gradient's moments are finite; where "
    "its input's vanishing order is at most 4 (8 under a step linear in the gradient) or underived they are bounded "
    "only by eps^-p E A^p / (E Z)^p (Z the particle statistic, A its producer tangents' envelope). Its particle error "
    "is not bounded. Not derived.")
# `norm._clamped_l2` where the clamp's branch reads an input whose particle noise the tape does not track
CLAMP_BRANCH_PARTICLES = Stated(
    "clamp branch particles",
    "An L2 clamp x / max(||x||, eps), eps > 0, decides each row's branch on an input carrying untracked particle error "
    "d (`select.UNTRACKED`): its branches agree on the threshold (x / eps), so its leading value moves by O(d) as a "
    "smooth map's; its Jacobian jumps by -u u^T / eps (u = x / ||x||) on the rows d carries across. Assumed, not "
    "derived: the signed, cotangent-weighted effect of those jumps on what is read is O(1/V), as a smooth map's "
    "particle bias. A smooth density of ||x0|| and a centred d of RMS O(V^-1/2) do not imply it: d = +-V^-1/2 radially "
    "below eps and 0 above is centred, yet every crossing is outward and the mean jump is of order V^-1/2 / eps.")

# `DeltaRule.radial_inputs`: which delta-rule positions may be degenerate, and why some inputs stay readable there
DELTA_RULE_ROWS = Stated(
    "delta-rule output rows",
    "The delta rule's output at position t, o_t = V_t w with w_s = beta_s q_t. P(t, s) k_s, vanishes with order at "
    "least min(t + 1, dk, dv) (bounded densities of the query, key and value rows near the zero set), the value matrix "
    "V_t of t + 1 <= dv rows is injective almost surely with finite conditioning moments (E sigma_min(V_t)^-p), the "
    "decay is bounded away from 0 and beta has finite inverse moments: so on the positions of order at most the "
    "normaliser's threshold a change of v, of a per-head decay or of beta (with erasure too) moves o_t by O(|o_t|).")

FIXED_NORM_GROUP_ENTRIES = Stated(
    "fixed norm group entries",
    "A norm statistic over a fixed group whose extent the graph does not declare has at least two entries per group "
    "(three when centred), so its backward keeps a tangential part and the change through it is attained; a group of "
    "one entry is a declared count, which the engine reads as zero, never this premise.")

SOFTPLUS_RARE_STRADDLE = Stated(
    "rare threshold straddles",
    "The expected fraction of a softplus / sqrt_softplus input's entries whose step crosses torch's threshold 20 (x_i "
    "<= 20 < x_i + d_i or the reverse) is O(E ms(d)), so the delta rule's [dx] is claims.ACT_SOFTPLUS_LIPSCHITZ's "
    "bound without a floor; a straddling entry moves by up to tau = log(1 + e^-20) ~ 2e-9 whatever d. With an "
    "unbounded input (a Gaussian pre-activation, a nonzero change) entries straddle with positive probability at every "
    "N, adding about tau^2 p_X(20) E|d| ~ N^delta to E ms(Delta) (~2e-105 E|d| for unit variance): the hypothesis "
    "fails for delta < 0, where the [dx] exponent drops that floor, an approximation. In float32 log1p(e^20) rounds to "
    "20.0: the jump exists only over R and in float64.")

ACT_CHANGE_IN_RANGE = Stated(
    "activation change in range",
    "At each tanh / sigmoid input, a share rho > 0 of the change's mean square lies on entries that stay in a range "
    "|x| <= R before and after the step (rho, R independent of N): ms(d 1[|x|, |x + d| <= R]) >= rho ms(d). Then "
    "claims.ACT_SATURATING_CHANGE bounds ms(Delta) below by c(R)^2 rho ms(d), c(R) = 1 - tanh(R)^2 (tanh), sigma(R) (1 "
    "- sigma(R)) (sigmoid), so the delta rule's [dx] is attained. Not derived from the graph: it holds with rho = 1 "
    "where the input's entries are bounded, and for an O(1) input whose O(1) change does not concentrate on its "
    "saturated or largest entries; it fails where training drives the input into saturation (|x| growing with N) or "
    "the change sits on a vanishing share of the entries.")

RELU_CHANGE_UNMASKED = Stated(
    "relu change unmasked",
    "At each relu input x with change d, relu does not mask a vanishing share of the change: either (x, d) has, entry "
    "by entry, the joint law of (-x, -d) (claims.ACT_RELU_CHANGE: E Delta^2 >= E d^2 / 4), or a share rho > 0 "
    "(independent of N) of ms(d) lies on entries active before and after the step, ms(d 1[x >= 0, x + d >= 0]) >= rho "
    "ms(d) (Delta = d there); so the delta rule's [dx] is attained. Not derived from the graph: the init's sign "
    "symmetry of x (`measurable.symmetric_input`) does not carry over to (x, d), since flipping the weight that "
    "produces x is no symmetry of training (relu is not odd: the flipped network's readout and its gradients, masked "
    "by relu'(-x) in place of relu'(x), differ). It fails where the change sits on the inactive half (x, x + d < 0), "
    "which relu removes.")

UNCORRELATED_WRITES = Stated(
    "normalised-stream writes uncorrelated",
    "a normalised (nGPT) stream's writes b are uncorrelated with the stream x they are interpolated with (independent "
    "random branches at init), so renormalising (1 - c) x + c b restores the -c x shrink to first order and the stream "
    "forgets its past over 1/c^2 blocks (at most the depth); writes aligned with the stream forget over 1/c, so the "
    "declared length is then an upper bound; the init moments of the interpolation (its predicted RMS and position "
    "correlation, `defn.laws`) read them as independent")

NORMALIZED_STREAM_TRANSPORT = Stated(
    "normalised-stream transport",
    "For every normalised residual, at every interpolation point of a fixed number of optimizer steps, initialization "
    "included, evaluated at the streams the training inputs execute: the operator norm of every stream Jacobian D h_m "
    "/ D h_l (where it exists, else the Lipschitz constant of the block composition: ReLU kinks are crossed along the "
    "interpolation), restricted from the tangent space at h_l to the tangent space at h_m, is at most K for all l < m; "
    "the block average (not the minimum) of K_l Lambda_l is at most K, K_l the branch's Lipschitz constant and "
    "Lambda_l <= min(1 / sqrt(eps_b), 2 / sqrt(ms + eps_b)) the local constant of the floored normaliser ending it, ms "
    "the mean square it divides by at the realised states (eps_b > 0; the raw branch RMS is not bounded below at fixed "
    "width in general); and every pre-normalisation sum has RMS at least 1/K. K is free of "
    "depth at each fixed width, with high probability over a random initialization and uniformly over a bounded range "
    "of the base learning rate, and grows at most subpolynomially in width. Special case: at alpha = 1 the transport "
    "bound follows from the K_l Lambda_l average clause (`ngpt_transport_local`); that average is open. Risks: over "
    "the whole sphere the bound can fail polynomially in width for activations whose derivative grows polynomially. "
    "Trained it is refuted as stated (refereed on paper, not formalised), asymptotically: one Adam step, a "
    "specific C^3 activation (not every smooth one), a readout and loss fixed before the init, and inputs within "
    "O(1/n) of each other give S >~ sqrt(n), V >~ n with probability bounded below in n; the width threshold is "
    "~1e190 at the proof's constants, the mechanism checked at larger constants in 320-bit arithmetic. The engine "
    "enforces none of these restrictions.",
    special_cases=("ngpt_transport_local",))

INIT_STREAM_BRANCH_ORTHOGONALITY = Stated(
    "init stream/branch orthogonality",
    "A normalised residual's stream and branch, whose product a per-layer random weight flips, are read at their "
    "width-limit cross moment 0 (width before depth): at width n it is O(n^-1/2) per layer, so at a fixed width a deep "
    "enough stack can break the depth-uniform lower bound on the stream (`normalized_residual_forward_lower`).")

SYMMETRIC_ACT_INPUT = Stated(
    "symmetric activation input",
    "An activation's pre-activation is symmetric at init (z and -z alike in law): the lower bounds of silu, gelu, "
    "gelu_tanh, hardswish and hardsigmoid pair phi(z) with phi(-z), so a skewed or shifted input (a bias, a mean) can "
    "put the output below the bound (relu's, silu's and gelu's backward bounds pair phi'(z) with phi'(-z) alike: the "
    "gradient); relu6's also reads E z^4 = 3 v^2, a centred Gaussian's. Discharged for the paired ones where each "
    "input entry's sign flips alone under a law-preserving slice flip, the slices growing along every axis the input "
    "grows along, so a width average reads the symmetric law (`measurable.symmetric_input`).")

OFFSET_MEAN_KEPT = Stated(
    "offset mean not cancelled",
    "An offset x + c is read attaining both x and c (`offset_lower`: E[(x + c)^2] >= E[x^2] + c^2) only where its "
    "constant does not oppose its input's mean, c E[x] >= 0; against an opposite mean it can cancel down to x's "
    "fluctuation (c = -E[x]: sigmoid(z) - 1/2 or exp(z) - 1 of a vanishing z). Decided where the input's mean is "
    "derived (`measurable.offset_mean`): kept where it is zero or of c's sign, the terms read unattained where it "
    "opposes c.")

NONCANCELLING_CHANGE_TERMS = Stated(
    "change terms not anticorrelated",
    "The terms a sum's, a product's or a linear's change rule adds (an input's change beside another's, a factor's "
    "change on the other factor, their second-order product: `add_bound`, `mul_delta`, `gain_delta`; a linear's own "
    "update dW x beside the grown part acting on the input's change, and their product; a norm gain's own update "
    "y dG beside the gain acting on the normalised entries' change) are pairwise nonnegatively "
    "correlated, so each is attained (`noncancel_sum`); a tie between anticorrelated terms can cancel below it.")

NONCANCELLING_SUM_TERMS = Stated(
    "summed terms not anticorrelated",
    "A sum's CLT term K v (`equicorrelated_sum`'s sqrt(K) term) is attained only where its K terms' off-diagonal "
    "products sum to at least zero (sum_{i != j} E[X_i X_j] >= 0): anticorrelated terms cancel below it (a layer "
    "norm's coordinates sum to exactly 0). Decided from the graph (`measurable.summed_terms`): held where a sign flip "
    "makes the summed coordinates uncorrelated at init, failed where an input's sums over them are fixed "
    "(`Primitive.fixed_sums`), stated otherwise.")

# the typed upper_only rows of non-UPPER claims (`claims.positivity.type_upper_only`): what each attainment rests on;
# the claims the rows make conditional name it in `Claim.rests`, at the rows' op kinds (``kinds``; a test checks both;
# their product can over-state, demanding a premise at a pair no row reads: sound)
ATTAINED_STEP_ACTION = Stated(
    "attained step action",
    "One step's update of a linear use (or of a depth read's pseudo-query, read as a readout's by `query update as a "
    "readout`) acts on the layer's input at its structure's reading up to a constant uniform in N, at every step read. "
    "The Pairing area proves only that the first step pairs with its gradient (nonzero whenever G != 0): no constant "
    "uniform in N (that needs the step-k coefficient certificates), no pairing at t >= 2 with momentum "
    "(`momentum_late_step_no_pairing`).",
    kinds=("depth_read", "grouped", "linear"))

ATTAINED_ACCUMULATED_UPDATE = Stated(
    "attained accumulated update",
    "A grown part (a zero-init or pretrained weight's accumulated updates, a zero-init bias's, a depth read's grown "
    "pseudo-query) reaches the size `grown` reads and acts on the current input as one update of its structure, up to "
    "a constant uniform in N: the steps do not cancel one another. `linear_zero_init_grown` proves only W x = sum_s "
    "dW_s x and the aligned case of past inputs proportional to the current one; a later step need not pair with its "
    "gradient (`momentum_late_step_no_pairing`).",
    kinds=("bias", "depth_read", "grouped", "linear", "score_bias"))

ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR = Stated(
    "attained grown action on a new vector",
    "A grown part or one step's update (of a linear use or a depth read's pseudo-query) acting on a vector it was not "
    "built from (the input's change, the gradient) reaches its structure's reading up to a constant uniform in N: that "
    "vector keeps a constant share in the grown part's row (column) space. The update claims read an update acting on "
    "the input it was built from; no Lean statement bounds that share below.",
    kinds=("depth_read", "grouped", "linear"))

ATTAINED_ALIGNMENT = Stated(
    "attained alignment",
    "Where `activation_alignment` is aligned, the changed sums reach the coherent gain K up to a constant: training "
    "correlates them, uniformly in N. `activation alignment` itself reads aligned as an upper bound only.",
    kinds=("attend", "contract", "delta_rule", "hyper_residual", "mix", "pool"))

ATTAINED_TRAINING_GRADIENT_SUM = Stated(
    "attained training-scale gradient sum",
    "At `gradient_scale` training the backward sums over copies, consumers or members add coherently, so the aligned "
    "reading is attained up to a constant, not only an upper bound.",
    kinds=("bias", "delta_rule", "expand", "score_bias"))

# the conditional rows of the delta rule's memory sums and gradient paths (claims.recurrence, `positivity.ATTAINS`)
ATTAINED_MEMORY_SUM = Stated(
    "attained memory sum",
    "A delta rule's sums over its memory's positions reach their read scale up to a constant, uniformly along the "
    "ray: the read sum_s a_s v_s (and the query and value gradients' sums) its Cauchy-Schwarz bound where read "
    "aligned and its CLT second moment where read uncorrelated (claims.delta_rule_readout_moment), and the state "
    "||S_t|| its bound b min(t, 1 / (1 - a)) (claims.delta_rule_state_bound): the writes over the effective memory do "
    "not cancel below the reading, and Phi(t, s) carries each k_s at its own norm up to a constant (no contraction "
    "below delta_rule_contraction's bound). Exact in mean square under readout_moment (2)'s hypothesis; assumed "
    "elsewhere.",
    kinds=("delta_rule",))

ATTAINED_GATE_CHANGE = Stated(
    "attained gate change",
    "A decay gate's change exp(-5 sigmoid(x + dx)) - exp(-5 sigmoid(x)) reaches its Lipschitz bound (|dx| / 4 times 5, "
    "claims.act_lipschitz) up to a constant, uniformly along the ray: a fixed fraction of the input change's mean "
    "square sits on entries where x and x + dx lie in [-2, 2], where the gate's slope is at least 5 e^-5 / 11 "
    "(act_bounded_decay_backward_lower's bound; mean value theorem)")    # read on the gate's change row (READINGS)

BOUNDED_INPUT_GRADIENT_MASS = Stated(
    "gradient mass on bounded inputs",
    "At every backward read, a fixed fraction ρ > 0 of the incoming gradient's squared mass lies on entries "
    "whose activation input is at most M, with M > 0 fixed across sizes, draws and steps. For a square root "
    "on positive inputs this retains at least ρ/(4 M) of the mean square without gradient independence.")

ATTAINED_GATE_GRADIENT = Stated(
    "attained gate gradient",
    "A decay gate's input x has mean square at most 1 and its incoming gradient is independent of x, so its backward "
    "reaches the [g] term (act_bounded_decay_backward_lower: E[g^2 phi'(x)^2] >= c (1 - E x^2 / 4) E g^2). The "
    "BOUNDED_INPUT requirement fixes only x's exponent (<= 0), not this constant: an O(1) input on the gate's cap (x "
    "<= -19, e.g. tanh(.) - 25) has phi' = 0 there and passes no gradient.")

ATTAINED_SCAN_GRADIENT = Stated(
    "attained scan gradient",
    "A delta rule's key, write-strength and decay gradients reach the larger of their write- and erasure-path "
    "readings up to a constant, uniformly along the ray (claims.delta_rule_backward_key / _beta / _decay bound "
    "them above by sqrt(2) times it): each path's pairing of the state gradient with the state, key and value over "
    "the key and value channels does not cancel below its read channel sums, and with erasure the two paths do not "
    "cancel each other (write/erasure path noncancellation). Likewise a key's or write strength's change through the "
    "state reaches the larger of its two paths' readings up to a constant (no cancellation between them).",
    kinds=("delta_rule",))

ACT_GRADIENT_INDEPENDENCE = Stated(
    "activation gradient independence",
    "At init, per entry in expectation: an activation's incoming gradient entry is independent of its pre-activation "
    "entry, so E[vjp(g, x)^2] = E[g^2] E[phi'(x)^2]; and the pre-activation is a centred Gaussian N(0, v) (v <= 1 for "
    "the saturating tanh, sigmoid, relu6 and hardsigmoid), which the bounds E[phi'(x)^2] >= c read; exp reads only "
    "the independence. A pre-activation shifted off phi's active range (relu of a vanishing W x plus a bias -1) has "
    "phi' = 0 on almost every entry.")

GAUSSIAN_ACT_INPUT = Stated(
    "Gaussian activation input",
    "At init a tanh or sin pre-activation is a centred Gaussian N(0, v), v <= 1, per entry in expectation: their "
    "forward lower bounds (E tanh(z)^2 >= v/4, E sin(z)^2 >= v/2 - v^2/4) are Gaussian statements; a heavy-tailed "
    "input can fall below tanh's (its moment form needs E x^4 / (E x^2)^2 bounded), a shifted one below sin's.")

LAYER_NORM_UNCORRELATED = Stated(
    "LayerNorm uncorrelated coordinates",
    "A LayerNorm input's feature coordinates have off-diagonal products summing to zero in expectation (sum_{i != j} "
    "E[x_i x_j] = 0), so centring multiplies its expected mean square by 1 - 1/n; correlations, including those created "
    "by an earlier LayerNorm, violate this, as does a common mean unless derived (its fluctuations are then read). The "
    "first-step rule plugs this expected mean square into ms / (ms + eps) and 1 / sqrt(ms + eps) (a concentration "
    "step, O(1/sqrt n) at fixed width), as does its backward's (1 + r(2 - r))/n (`layer_norm_backward_lower_init`).")

# Stated by every non-centred norm (`primitives.norm.Norm`), read by its backward rule.
BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE = Stated(
    "bounded radial share beyond the sample",
    "The output gradient's radial share stays below a constant c < 1 along the scaling axes and in training, so the "
    "input gradient is the output gradient times the gain over the divisor (exact in exponent); a consumer reading the "
    "output's magnitude at a higher order than its direction (a loss on it) breaks this: over-estimate, stable. At "
    "init, in the width limit of a finite Gaussian-init Tensor Program (i.i.d. Gaussian matrices, pseudo-Lipschitz "
    "nonlinearities, fixed length and fan ratios) whose output feeds a fixed set of matrices w each used forward "
    "before transposed, a result on paper (not verified; Lean proves only the algebraic core `radial_share_bound`, "
    "given orthogonalities the limit is not shown to supply) bounds the share by 1 - prod_w (1 + fan_out_w / "
    "fan_in_w)^-1; a consumer's backward built from its own forward output (a loss on W y) can make it Theta(1), not "
    "~1/n (measured: tests/test_transpose_bounds.py, width 512).")
FIRST_STEP_ROW_SPACE = Stated(
    "first step row space",
    "A first step running another rank than its rules read acts on the measured inputs with the update's gain at that "
    "rank (`rules.update_gains`): exact where those inputs lie in the first update's row space, its rank set by the "
    "rows per step (r = B T uses <= the fans), as the first step's own inputs do; not derived where a fan sets it.")
FIRST_STEP_ALIGNMENT = Stated(
    "first-step alignment",
    "An aligned or sign-coherent first update of a matrix whose fan-in grows (`Structure.ALIGNED`, `Structure.SIGN`) "
    "is a sum over the r rows x_p of the step (B T per use), and acts on its own inputs with the gain its rules read "
    "(`rules.update_gains`, a sum over fan-in: LLN) to within sqrt(1 + nu), nu = sum_{p != q} (<x_p, x_q> - m)^2 / "
    "sum_q |x_q|^4 the other rows' overlaps over the own terms (m their mean: a mean the rows share acts coherently; "
    "nu ~ r / fan_in for independent rows). Premise: that factor's exponent along the axis stays within the "
    "conformance allowance; it fails where B T reaches a growing fan (the overlaps lead and fall, a CLT sum). The "
    "rows' weights (output gradients) are read as incoherent; one base build reads nu, not its exponent (`nu >= 1`: "
    "partial).",
    check="first_step_alignment")
SMALL_POLAR_RETRACTION = Stated(
    "small polar retraction",
    "A first step retracted onto a Stiefel manifold (s x polar) moves the weight no farther than the step itself to "
    "within the conformance allowance: the polar map's excess over the step is second order in the step over s, and is "
    "not derived (a sphere's radial one is).")
BOUNDED_RADIAL_SHARE = Stated(
    "bounded radial share",
    "At init, on the statistics sampled at the base build, the output gradient times the gain is not radial: its part "
    "orthogonal to the normalised input exceeds the rounding floor (what follows reads the output's direction, not "
    "only its magnitude).",
    check="bounded_radial_share",
    remainder=BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE)

BOUNDED_CENTRED_SHARE = Stated(
    "bounded centred share",
    "The centred input keeps a nonvanishing share of its RMS, so its RMS gives the divisor's order. "
    "The gain-weighted cotangent keeps a nonvanishing share outside the constant and radial directions "
    "(centring removes the first; eps / (ms + eps) attenuates the second).")

SHARED_BATCH_MEAN = Stated(
    "shared batch mean",
    "A batch-statistics norm's input entries of one feature share a nonzero mean across examples and positions (what "
    "the norm removes), so their sum is aligned (gain K); for centred entries this is an upper bound, so the "
    "round-to-nearest swamping size read from it is early there.")

BATCH_COUPLED_STATISTICS = Stated(
    "batch-coupled statistics",
    "A norm's batch statistic couples the examples. Width and depth rules read a fixed batch, the backward's "
    "batch-mean and radial parts below a fixed fraction of the gradient; batch and duration rules read the step as a "
    "mean of B per-example gradients, at leading order in B only (O(1/B) cross-example covariances, an O(1/(B "
    "positions)) shift of the loss).")

IN_BATCH_SCORES = Stated(
    "in-batch scores",
    "A contraction across the batch (e.g. CLIP's in-batch logits) reads the batch's examples as the positions of one "
    "sequence, at the traced batch size: width and depth rules hold at a fixed batch. Each example's scores read every "
    "other example at O(1), so batch and duration rules, which read the step as a mean of independent per-example "
    "gradients, are not derived.")


# stated by `precision.accumulation`
MEAN_INDEPENDENT_ROUNDING = Stated(
    "mean-independent rounding",
    "Round-to-nearest accumulation errors satisfy Connolly-Higham-Mary's Model 4.7: each addition's relative error "
    "delta (|delta| <= u) has zero mean given the earlier ones and the operands. Round to nearest is deterministic, so "
    "this is a model; it fails for repeated terms and once terms fall below half the spacing at the partial sum "
    "(stagnation), `docs/papers/higham_mary.md`.")

BOUNDED_PARTIAL_SUMS = Stated(
    "bounded partial sums",
    "Every partial sum of a recursively computed sum has second moment at most the whole sum's (true, in any order, "
    "when the terms' uncentered products E[x_i x_l] are nonnegative, e.g. the `rules.sum_gains` model); the computed "
    "partial sums are read as the exact ones, to first order in u K.")

SWAMPING_AT_RMS_VALUES = Stated(
    "swamping read at RMS values",
    "Round-to-nearest swamping compares the result's RMS with a typical term's: the partial sums are read as reaching "
    "the result's size (`BOUNDED_PARTIAL_SUMS` only bounds them above) and every term as its RMS. Terms with mass near "
    "zero are absorbed earlier; smaller partial sums let terms through later. A size read from it is where absorption "
    "of a typical term becomes possible (the `move` bound) or happens (the `stall` bound), under that reading.")

GAUSSIAN_ENTRIES = Stated(
    "gaussian entries",
    "A stored tensor's entries are i.i.d. N(0, rms^2) rounded to the format (exact for a weight at a Gaussian init).")
TRAINED_GAIN_READING = Stated(
    "trained gain reading",
    "A sum's gain |result| / |term| is read at the derivation's trained scales or training gradients, where training "
    "has made it as coherent as it gets: an upper bound at init, so the round-to-nearest swamping size read from it "
    "is early there.")

VISIBLE_TOKEN_VARIATION = Stated(
    "visible token variation",
    "Where a masked score read needs competition, the visible token IDs (or token blocks for pooled keys) "
    "are not all equal on the rows used to place the gradient. Repeated IDs can make distinct slots give "
    "identical keys and cancel the query gradient.")


DROPOUT_EVAL_SUPPORT = Stated(
    "dropout read in eval mode",
    "a read through a dropout map is of the eval-mode network: each dropped entry is read as if kept. A training step "
    "zeroes the gradient of the entries a fresh mask drops, which no read the analysis states places.")

SCALED_REGROUP_DIVISIBLE = Stated(
    "grown regroup cells divide",
    "a growing dim a feature regroup merges or splits (its major) has at every shape an extent that is a multiple "
    "of the gcd of its extents over the traced builds, the cells the regroup declares; a shape off the builds' lattice (build "
    "widths 8 and 16, width 9) breaks it.")

READER_TOUCHES_SHOWN = Stated(
    "reader touches a shown slot",
    "a read certain through a masked score rests on its downstream reader touching, in each row it reads, a slot the "
    "mask shows (a row-wide use: a softmax, a weighted sum), not only masked ones: `ReadsMask.mask_shows`'s `hneed`.")

TERM_READ_FIELDS = Stated(
    "term reads hold of the executed op",
    "an op's reads composed from its term (`defn.reads`, the core's `reads.term`) hold of its executed run where no "
    "theorem gives them. `readings_sound` proves pointwise position bounds (identity, prefix, pick, slice, table, "
    "part), identity and prefix key bounds and, on a dense term only, a live path to each read entry; "
    "`keyReading_lag` that a key row's lag rests on a shift free of the input; `keyRow_reads` and `keyReading_varies` "
    "that a key normalizer reading the input through logits it does not recognise leaves the keys unknown and unsure. "
    "Unproved: certain reads of a non-dense term (a mask, a guard, a recurrence), a window's, block's, permute's or "
    "regroup's position laws, a gather's functional law (one input position per output one), the lag, feature links, "
    "moves, detached and through flags, consumed key, locality verdicts and row count. Tested on the conformance "
    "sites only: `soundness.check_index_map` checks the pulled positions (may and must, so the lag), feature parts, "
    "every-ness and all-key and causal key reads against the executed backward, skipping reads through other ops; "
    "`check_local_along` the locality verdicts; `check_extents` the position counts, a gather's functional law and "
    "own-position rows. Moves, detached flags, the consumed key and the row count are tested by none.")

EXTENTS_AT_LEAST_ONE = Stated(
    "input extents at least one",
    "an input whose position count is not derived (`index_maps._Count`) has at least one position: a read certain to "
    "reach some position rests on it, and holds from the length `index_maps.certified_from` on.")

FIXED_ID_LAW = Stated(
    "fixed id law",
    "Every size in the sweep trains on the same tokenizer and data mix, so each lookup row's token frequency is the "
    "same at every size. Check: declare each size's token frequencies and confirm they are one law.",
    check="fixed_id_law")

ROW_MEMORY = Stated(
    "row memory",
    "Every lookup row the data reads is hit many times within the memory of the statistic normalising its step and "
    "within the run: batch x sequence length x p / (1 - beta) >> 1 (beta: Adam's beta2, Lion's or Muon's momentum; "
    "plain SGD has no such term) and training tokens x p >> 1, p the least-read row's frequency, at every swept batch. "
    "Check: compute both from the declared token frequencies; below one hit a row's drift grows linearly with the "
    "batch.",
    check="row_memory")

ROW_STEP_HITS = Stated(
    "row step hits",
    "Every lookup row the data reads is hit many times in each step: batch x sequence length x p >> 1, p the "
    "least-read row's frequency, at every swept batch, so a read row's stored gradient is a mean over its hits. Check: "
    "compute it from the declared token frequencies; below one hit a read entry falls like 1 / batch, not 1 / "
    "sqrt(batch).",
    check="row_step_hits")

DISTINCT_POSITIONS = Stated(
    "distinct positions",
    "A position index is read at distinct positions within an example: each row by at most one of its uses (no "
    "broadcast copies, repeated or clamped ids). So no two uses hold one row (its Gram across positions, `overlap`; "
    "rows differing for the row analysis, `index_maps`) and, where the rows and the uses grow, a row's share of the "
    "uses is 1 / uses. Refuted where the uses outgrow a fixed table, which is then read on no premise.")

UNIFORM_GROWTH = Stated(
    "uniform id growth",
    "Where the vocabulary grows along the sweep, token ids stay uniform over it, so a row's share of them falls as 1 / "
    "vocabulary (Zipf ids with s >= 1 keep the top row's share fixed).")

WINDOW_IDS = Stated(
    "window ids",
    "A lookup at ids computed from the token ids reads them independently of the other lookups' ids (a shifted id adds "
    "terms as an independent use would). An enumerated map (`graph.IdMap`) is exact at the traced builds, replayed "
    "elsewhere and refused where its rows leave its count's law; the buffers it reads held fixed in training; the "
    "derivation reads each reached row a 1 / rows share.")

SPREAD_IDS = Stated(
    "spread ids",
    "Computed ids not enumerated (several positions, e.g. an n-gram hash; a map reading other values; tokens no table "
    "reads) spread over Theta(table) rows; refused where a map of the tokens alone reaches rows growing slower than "
    "its table.")


INDEPENDENT_TOKENS = Stated(
    "independent tokens and targets",
    "Token inputs i.i.d. over positions and targets independent of the inputs: the first-step constants' model of the "
    "data, approximate for text, whose next token depends on its context (`DataLaw`).")


@dataclass(frozen=True)
class DataLaw:
    """The data's own laws, a structural input of the first-step constants (`step_constants.step_constants`): not derivable
    from the graph, so stated, and measured by a probe where they matter (as SOAP's spectral decay).

    ``tokens``: the unigram law of the one-hot token inputs, i.i.d. over positions (None: uniform over the vocabulary).
    ``targets``: the law of the targets, drawn independently of the inputs (None: uniform, a *random target*: every use's
    cross-entropy gradient is independent of the others'); a skewed law gives every use the same mean gradient 1/V - pi, whose
    shared part sums coherently across uses (measured: text unigram laws move the gains against the random-target law).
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
        return Stated("squared-error targets", "Your squared-error targets are zero-mean Gaussian (kurtosis 3, "
                      "mean absolute value sqrt(2 / pi) times the RMS) with RMS "
                      f"{self.gaussian_target_rms:g}, independent of the inputs and across entries (other target laws, "
                      "e.g. +-1, are not declarable).")

    def statements(self) -> tuple[Stated, ...]:
        """What the constants assume about the data, for the report."""
        def describe(law):
            if law is None:
                return "a uniform law"
            return f"a given law (collision probability {sum(p * p for p in law):.3g})"
        targets = "the tokens' law (filled in)" if self.targets_filled else describe(self.targets)
        stated = Stated("data law", f"Token inputs follow {describe(self.tokens)}, and targets follow {targets}.")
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
    of Muon by 10-35% on a GPT's hidden matrices (measured). Not derivable from the graph."""
    forward: dict = field(default_factory=dict, compare=False)
    backward: dict = field(default_factory=dict, compare=False)


# The desiderata the solver enforces on top of stability ("scale <= 1"), by name (`Assumptions.desiderata`), in
# canonical serialization order. Enforcement is all-or-nothing: if the requested requirements cannot all hold,
# the solver keeps its upstream-first stability solution and reports the unmet requirements. Stability
# alone leaves rescaling gauges and the residual multiplier against the block's learning rates undetermined; these
# two are what the solver's upstream-first order used to supply silently. This order does not define a priority or
# minimize violations.
DESIDERATA = ("non_lazy", "nondegenerate")

def nondegenerate_read(tensor: str, op: str, index: int | None, what: str) -> Stated:
    """One enforced read (`solve._decide_desiderata`), named by its slot and role, not just its tensor (the core's
    member premise, `Core/Cert.lean`'s `regimePremise`)."""
    from .rulecheck_fields import token
    slot = "parameter" if index is None else f"input {index}"
    premise = per_op("nondegenerate read", f"{token(tensor)} ({slot}, {token(what)}) at {op}",
                     "Each listed read has trained scale Theta(1) after the gain at its op; not derived here.")
    return replace(premise, at=(tensor,), reasons=(f"{tensor}: {slot} ({what}) at {op}",))


def non_lazy_tensor(tensor: str) -> Stated:
    return per_op("non-lazy tensor", tensor,
                  "Each listed tensor's total change reaches its init scale capped at 1. Where its own update "
                  "is compared, that update times its budget also reaches this scale; not derived here.")


@dataclass(frozen=True)
class Assumptions:
    """Modelling choices that the derivation depends on. They are config, not truths.

    structures: each parameter's `Structure` of matrix updates (or a coherence beta), set by `solve.derive_for` from
        its optimizer (`Optimizer.structure_for`). ALIGNED fits SGD and Adam; FLAT orthogonalised updates (Muon,
        MuonH), whose same Frobenius size acts sqrt(min(fan_in, fan_out)) more weakly; INDEPENDENT acts like a
        random matrix. update_alignment: the structure of a parameter with no entry (a bare `derive`).
    transforms: each such parameter's transform descriptor (`calculus.Transform.descriptor`), whose structure and
        rank the verified core decides; only certificates read it (their `xf` lines). A structure or rank set
        otherwise has none.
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
        smaller = correlated (repeated tokens, shared context). Values whose position mean no declared sign flip
        cancels (ids, fixed maps) are read coherent by derivation (`provenance.position_mean`), whatever beta. At init
        (uniform attention) the output is then ~ T^(-beta/2) of the value scale; their change is read the same way
        (`VALUE_CHANGE_COHERENCE`).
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
        (`defn.alternating.copy_backward`).
        Default: fixed K, the defect keeps the gradient's scale. A stated modelling choice, not derived; each axis
        must be a scaling axis of the graph and the graph must have a Sinkhorn with eps > 0 (else `resolve_assumptions`
        raises). On the reachable fixed-size path only whether it is declared matters (the centered part dominates the
        maximum), the exponents gamma only through `defn.alternating._source_constant`.
    broadcast_means: per-use overrides for broadcast parameter-gradient means. Missing uses derive exact zeros from
        loss invariances and otherwise state a Theta(1) loss/data mean (`provenance.broadcast_parameter_means`).
    desiderata: the requirements the solver enforces on top of stability, a subset of `DESIDERATA`: "nondegenerate"
        (a tensor read by a saturating op has trained scale Theta(1)) and "non_lazy" (no computed tensor outside a
        residual stream is lazy). Where the order meets the necessary bounds, witness shortages are open:
        the order is kept without enforcing a stronger solution. An upper failure can trigger enforcement.
        `Derivation.open_rays` records skipped or unsuccessful searches with sufficient upper bounds;
        `Derivation.desiderata_at` checks the actual members on a ray, including at supplied scales.
        Conditional members remain in `stated`. A conflict requires infeasibility even allowing
        upper-only paths and names any unchecked coverage assumption. ``()`` is the pure upstream-first order.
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
        graph's structure by `derive` (`provenance.coherent_reads`; an undecided sum coherent,
        `provenance.UNDECIDED_SUMS`); a tuple overrides it, naming dims of
        `rules.coherence_dims` (`provenance.CopySum.over` for a sum over copies) and, for a linear use or a delta rule's
        keys (one verdict), every growing summed one; one leaving out a bounded copy sum, the averaged count of a
        meeting average or an undecided sum refuses.
    across_overlaps: per coherent average reading its score-value covariance (`RuleSet.reads_logits`), the exponent of
        the structural contribution to P^1/2 of its input's Gram (the finite-count diagonal is covered separately
        by the noise term; `provenance.GRAM_ACROSS_POSITIONS`). None (default): derived
        (`provenance.across_overlaps`); a tuple overrides the Gram only (requires coherence and verified logits).
        Exact-output reads retain the stated remainder and Gaussian head-bound hypotheses; the Gram is not their proof.
    mean_collisions: per average whose shared input is a lookup of ids (`overlap.decide`), the exponent of the chance two
        positions hold one id, which caps the mean term of its overlap read from below (`across_overlaps`). None
        (default): derived by the core (`Core/Overlap.lean`); a tuple overrides it.
    hidden_diagonals: per pairwise contraction whose keymask hides its self-contraction's coherent diagonal
        (`keymask.hidden_diagonal`), the exponent of P^1/2 of its first operand's Gram (claims.keymask_hidden_diagonal).
        None (default): derived by the core; a tuple overrides it.
    held_selection: the change rules read every top-k selection held over the step, as conformance's measured passes
        execute them (`validate.HeldSelection`): no re-selection, so no flip term (claims.ROUTE_FLIP). Default: a step
        re-selects.
    route_margin_exponent: beta > 0 of the routes' margin law (`ROUTE_MARGIN`): a step r at the ranking tensor
        re-selects a fraction min(1, (r / sigma)^beta). Default 1, the Gaussian scores' (a lemma on paper); a stated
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
    transforms: tuple[tuple[str, str], ...] = field(default=(), metadata={"names": "param"})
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
    mean_collisions: tuple[tuple[str, Mono], ...] | None = field(default=None, metadata={"names": "tensor"})
    hidden_diagonals: tuple[tuple[str, Mono], ...] | None = field(default=None, metadata={"names": "tensor"})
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
        for name in ("across_overlaps", "mean_collisions", "hidden_diagonals", "broadcast_means", "init_coherent",
                     "structures", "activation_alignments"):    # one entry per output or parameter (as Lean reads)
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

    @functools.cached_property
    def _overlaps(self) -> dict[str, Mono]:
        return dict(self.across_overlaps or ())

    def overlap_of(self, name: str) -> Mono | None:
        return self._overlaps.get(name)

    @functools.cached_property
    def _collisions(self) -> dict[str, Mono]:
        return dict(self.mean_collisions or ())

    def collision_of(self, name: str) -> Mono | None:
        return self._collisions.get(name)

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


@functools.cache          # pure in the class declarations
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


DENSE_RANK_ONE_FACTOR = Stated(
    "dense rank-one factor",
    "A rank-one gradient a b^T's factor along the last-normalised side (b for side=\"in\", a for \"out\") has no zero "
    "entries, and no entry of the other factor is at most tau x its mean magnitude (zeroed rows): the balanced step is "
    "then exactly sign(a) sign(b)^T at unit RMS (claims.BALANCED_RANK_ONE_SIGN). n_b < n nonzero entries dilute its "
    "action by sqrt(n_b / n) and the kept rows by sqrt(kept / m): a smaller step than the sign rule reads when the "
    "input is sparse.", gradient_rank=True)


CLIP_AS_MULTIPLIER = Stated(
    "clip_as_multiplier",
    "QK-Clip's repeated rescaling of a score's two factors acts on training like a fixed score multiplier of the "
    "clip's factor (claims.QK_CLIP, (3)): exact for the forward at the step it fires, approximate for the dynamics "
    "after it (a normalising optimizer's steps keep their size while the clipped weights shrink, so the clipped "
    "factors move relatively faster than under a multiplier).")


CENTRED_RESPONSE_LAW = Stated(
    "centred fixed-memory response law",
    "Conditional exponent algebra, assumed: the readout's homogeneity does not imply it (a centred degree-0 readout "
    "can respond cubically, E cos(3 arg(Z + r e1)) = E|Z|^3 r^3 / 48 + O(r^5), on paper). If its mean response is "
    "linear in the force with nonzero susceptibility at its states' scales, its integrated covariance is nonzero at "
    "the scale below and the limit theorem holds, then a readout of grade p_a in its filtered state f = b + gamma + "
    "v/2 (gamma its filter's DC-gain exponent, v its squared-weight ratio's) and p_b in states at b has m = A + gamma "
    "+ (p_a - 1) f + p_b b and, by the delta method at that state, Gamma <= 2 (p_a f + p_b b - b + s) - v, s the "
    "step's noise sigma B^-1/2 and b the dominant moment (on a fixed clock m = A + (q - 1) b, Gamma <= 2 (q - 1) b + "
    "2 s). Noise-dominated (b = s) it is an equality, Gamma = 2 (p_a f + p_b b) - v. Mean-dominated (b = A) it is one "
    "iff the readout's first-order noise response at the mean state has a nonzero DC gain chi: by Euler chi = "
    "(p_a + p_b) phi / A for an entrywise readout, zero at total grade 0 (zero-eps Adam, sign), where only the bound "
    "holds and the drift alone is matched. Matching requires 2m - Gamma = h, which the equality gives at every b on "
    "the iso-horizon family: 2m - Gamma = 2 (A - s).",
)


BETA_CLOCK_KEPT = Stated(
    "beta clock kept",
    "The clock is a chosen convention, not a model fact, stated because it sets the transferred betas: each 1 - beta "
    "transfers by its clock's factor r'/r, keeping heavy ball's gain 1/(1 - beta) exactly and the memory rate -log "
    "beta to within a factor 1/beta (claim sde_beta_clock); beta^(r'/r) (not verified) would keep the rate exactly "
    "instead. Neither is proved to give the same nonlinear limit, at any rate: on a clock 1 - beta ~ h^a, h = B/D, the "
    "two differ by O(h^(2a)) in beta, but no nonlinear weak-error rate is established. The rate follows the clock's "
    "exponent while beta stays off 0 (automatic on a moving clock); at beta = 0 the rate has no clock.",
)


FILTERED_RMS = Stated(
    "filtered step RMS",
    "One step's RMS is read (an exponent reading, not an identity: a state's RMS does not substitute into a nonlinear "
    "readout) as lr times the transform output at its states' RMS; the bias-corrected first moment's RMS^2 as its "
    "mean^2 plus independent per-step noise times the step-scale filter's squared-weight ratio over the run, mean and "
    "noise compared at the dominance's base A/sigma; an uncorrected filter times its partial sum (heavy ball: "
    "min(steps, 1/(1 - beta))).")


COHERENT_AVERAGE = Stated(
    "coherent averages",
    "averages over a growing count whose operands meet at init (`Assumptions.init_coherent`: their averaged count): "
    "their cross moment "
    "at one position (E[p_s v_s], a delta rule's E[(q . k_s) v_s]; across positions for `Dependence.across` pairs) "
    "does not vanish with the count, so the sum is read as coherent (LLN), its Cauchy-Schwarz bound "
    "(claims.ATTEND_COHERENT_BOUND, WEIGHTED_SUM_COHERENT, DELTA_RULE_READOUT_MOMENT (1)): a "
    "normalised average keeps the values' scale, an unnormalised sum gains the count. The bound holds on every draw; "
    "it bounds the expected square at the product of the operands' scales where the logits are within O(1) on every "
    "draw, so the weights O(1/T) (attention, pool, route; a causal row "
    "also needs T <= c (q + 1), which leaves out the first ~T/c rows; weights <= 1 alone give only T^2 ms(P) <= T), "
    "and for the delta rule's unbounded scores under a fourth-moment reading E[(a_s v_s)^2] <~ E[a_s^2] E[v_s^2]; so "
    "the derived multipliers and lrs are on the stable side."
    " It is attained while that cross moment is Theta(1) with one sign across the averaged positions, each term's"
    " second moment within a constant of its square (`coherent_sum_lower`: means of alternating sign cancel), and the"
    " effective count is the declared one (a decayed memory averages O(1) positions: the read is smaller). The cross"
    " moment's size is a statistic of the data and init laws,"
    " not derived: the constants read from it refuse. Sums the backward takes through such an average are still read "
    "as CLT sums at the init gradient scale (executed flatter); the training scale reads them aligned")


GRAM_ACROSS_POSITIONS = Stated(
    "a shared input's Gram across positions",
    "Averages whose operands meet across positions through one graph input (`Dependence.across`) are read coherent, "
    "attained while that input's Gram across positions is Theta(1) in mean square: exact in rank through linear and "
    "per-position-scaled maps of a fixed-size input (one-hot ids: E[C_sr^2] = sum_v p_v^2, a constant; the delta "
    "rule's bound, claims.DELTA_RULE_SHARED_PROJECTION), and through a nonlinear map an assumption on the data and the "
    "kernel, E[K(x_s, x_r)^2] = Theta(1); a vanishing kernel leaves an upper bound. A score-value covariance read "
    "(`Assumptions.across_overlaps`; claims.attention_score_scale_moment) needs one shared input (actual attenuated "
    "rows under a positive floor: `Gaussian score moment regime`) of fresh i.i.d. "
    "Gaussian q, k, v maps, every op from it declared (`overlap`; m = w^T C w, P = w^T (C o C) w, C its Gram / d, "
    "w baseline weights, o entrywise product; the noise term covers the 1/T diagonal separately from the "
    "structural contribution to P through a "
    "lookup max(pi, 1 / width), pi the ids' collision chance, 1 / vocab for uniform ids, any fixed law a constant at a "
    "fixed vocab), lambda <= s_0, head_dim > 32 s_0 eventually (stated, not checked from exponents), "
    "and a stated common-part law B = max(T^(-beta/2), sqrt(pi)) for T keys (beta = value_independence; omit pi "
    "without a collision floor), not derived from independent noise with exogenous weights. It holds along a ray, "
    "exponents only (at Theta(1) scores, zeta = 0, no "
    "unit-scaling constant comes from m + lambda P: it needs a further integral), the crossover (the values' common "
    "part against var(scores) P) at a constant the theory leaves undetermined. An average whose init moment carries "
    "the meeting or its terms' shared position mean (`Dependence.across_moment`: attend, pool; a mean only from inputs "
    "whose law gives rho, ids and position indices) reads E|o|^2 = |v|^2 ((1 - rho) E sum_s p_s^2 + rho E M^2), rho "
    "the values' mean correlation across positions and M the row mass: exact for exchangeable positions and weights "
    "independent of the values' Gram (`softmax.SCORE_ROWS`); repeated ids repeat their scores, which that law drops, "
    "and it omits the score-value covariance. A keymask hiding a self-contraction's diagonal "
    "(`keymask.hidden_diagonal`) reads its P from the maps' input (Theta(1) for a dense Gram, max(pi, 1 / width) for "
    "ids), resting on fresh maps (`defn.queries.carries`) whose entries are zero-mean, uncorrelated and of equal "
    "variance, a lookup's i.i.d. of fixed kurtosis (not an orthogonal table).")


BOUNDED_LOGITS = Stated(
    "bounded sinkhorn logits",
    "|Z_ij| <= H with H bounded independently of the scaling axes and 4 exp(8 H) eps <= 1: entries are Theta(1/n) "
    "uniformly in the iteration count (claims.SINKHORN_EXECUTED); the step derivative's constant is uniform in the "
    "iteration count (claims.SINKHORN_STEP_DERIVATIVE) and reads row sums <= 1 (eps > 0 leaves 1 - eps / (sum x + "
    "eps)); the "
    "column-sum defect follows claims.SINKHORN_COLUMN_SENSITIVITY (eps <= 1/2, real arithmetic); a growing logit "
    "range (sharpening) makes these rules under-estimates")


SPREAD_ROUTING = Stated(
    "spread routing weights",
    "the selected members' scores are comparable (their ratio bounded, as for positive router scores of O(1) logits "
    "at init): each normalised weight is Theta(1/k) and an unnormalised one Theta(score) (claims.ROUTE_NORMALIZER's "
    "bounds); a router that has sharpened onto fewer than k members (one weight ~ 1) makes the rules under-estimate "
    "the routed output and its gradients. Stated unless decided (`spreads`): over a fixed N, scores selected "
    "without a bias in a bracket [a, b] of fixed ratio (floored at a positive constant and capped) keep every "
    "selected weight in [a / (k b), b / (k a)] (claims.ROUTE_NORMALIZER); a selection bias may select scores far "
    "below their RMS, signed or zero-able scores' S may cancel or vanish, an uncapped growing part or logits of a "
    "growing signed sum spread the selected ratio with width")


UNCORRELATED_MEMBERS = Stated(
    "uncorrelated selected members",
    "at init the selected members' outputs are uncorrelated given the input (independent member weights; the "
    "selection and the weights depend on the router only), claims.ROUTE_FORWARD's hypothesis; members that share "
    "weights, or outputs correlated with their scores (in training), add more coherently")


UNCORRELATED_OWN_CHANGES = Stated(
    "uncorrelated members' own changes",
    "member-private values (`member_values`): each selected member's own change (its init's CLT action; on a "
    "member-private input its update's and grown map's fluctuations, mean zero given what the members share) and, at "
    "the init reading, the weights' terms off the output gradient are uncorrelated across the members, so each adds "
    "as sqrt(k)")


NORMALIZER_EPS = Stated(
    "normaliser eps",
    "a constant eps > 0 in w = s / (S + eps), S the selected scores' sum: the exponents read S + eps = Theta(S), which "
    "holds while S does not vanish (a selected mass shrinking on some ray is refused, `defn.selection.upstream`). No "
    "rule reads the eps-free weights' exact identities: their invariance under a scale of the scores, the constant "
    "weight of one selected member, the centred change (`selected-mean centering`); with eps far below S these hold "
    "up to eps / S, which the exponents do not see")


SELECTION_BIAS = Stated(
    "selection bias",
    "a route selecting on s + b (b a balancing bias without gradient, a buffer loaded from each target) reads its flip "
    "term's margin where the scores' order is formed (`rules.ranking_tensor`), at its scale: the bias's own "
    "differences are not read; a bias updated between steps (aux-free balancing) re-selects with no counterpart in "
    "the graph")


INDEPENDENT_POSITIONS = Stated(
    "position-reduction initialization independence and trained-change coherence",
    "At init, positions entering a reduction over a growing count are pairwise orthogonal in uncentered second moment "
    "where their entries are odd under a sign-symmetric data input read position-wise (`provenance.position_mean`): "
    "zero-mean, and no upstream op mixes positions. Other entries are read coherent: exact for a mean of such data, an "
    "upper bound otherwise. Trained changes are aligned across every growing reduced position axis, adding with the "
    "full count",
    kinds=("position_reduce",))


MASK_INDEPENDENCE = Stated(
    "fresh masks",
    "a dropout mask is drawn fresh every step, independently per block and of the inputs and weights; per coordinate "
    "(independent across coordinates, positions and examples) or per example (one value per example, shared over "
    "its positions and features). Scales are second moments: for a growing ratio r (keep probability -> 0) the kept "
    "entries are rare and large, and an RMS reading of 'entries O(1)' says less")


MASK_INDEPENDENT_GRADIENT = Stated(
    "mask-independent gradient",
    "the backward rule reads the input gradient m g / q with claims.DROPOUT_FORWARD, which needs the mask independent "
    "of the output gradient g; in a real backward pass g = dL/dy depends on the mask through the downstream "
    "computation, so this is an approximation (exact for a loss linear in y, and asymptotically when the mask's "
    "effect on g is spread over many coordinates)")


EFFECTIVE_MEMORY = Stated(
    "effective memory",
    "The state holds min(sequence, decay horizon, erasure horizon) past positions (the op's ``memory`` unless "
    "declared). The decay's horizon is read Theta(1), certified only for a gate whose rule establishes a contraction "
    "gap (`defn.scan.issues`); a decay -> 0 shortens it (an over-estimate). The erasure's is read Theta(dk), certified "
    "(on paper; tests/test_delta_rule_memory_laws.py) for keys i.i.d. across positions, centred and isotropic of rank "
    "r = dk, theta = beta ||k||^2 in (0, 2) bounded away from 0 and 2: with h = theta (2 - theta) the response R_T to "
    "a common value change has E||R_T||^2 -> r / h, with a scalar decay rho (1 - gamma^T) / (1 - gamma), gamma = rho^2 "
    "(1 - h / r). Centred keys of second-moment rank r < dk (a span-preserving map of a fixed-size input) hold r / h "
    "whatever dk (on paper and in tests/test_delta_rule_memory_laws.py): reading dk then over-estimates the horizon, "
    "which can only refuse an erasing memory that is in fact fixed (the key's rank is not derived from the graph). "
    "Reading these energies as positions of memory is a modelling convention. Not covered: biased keys, a per-channel "
    "decay, and trained keys (no dimension-only ceiling: perpendicular keys reach T), read at the init horizon. An "
    "erasing scan's decay horizon also needs theta in [0, 2] (claims.DELTA_RULE_DECAY_WEIGHTS (2)).")


OWN_ROW = Stated(
    "own-row readout",
    "a linear use whose input carries its weight's own rows from the weight's use in the other orientation (a tied "
    "head on a stream holding its token's embedding, `own_rows`): its input read as c times that use's output plus "
    "parts independent of the row, c deterministic (exact in the width limit; a norm's spread and LayerNorm's "
    "centring are O(1/n)); its init mean square is `claims.LINEAR_INIT_COHERENT`'s, averaged over the outputs")


DECAY_BOX = Stated(
    "decay box",
    "One copy's step is a share X^-rho < 1 of what it stores (`Rule.step_share`). Three things are kept apart: (1) the "
    "steady-state cap: a step bound U gives |W_t - a^t W_0| <= lr U (1 - a^t) / (lr wd) (claim `decay_box`), a box "
    "falling as X^-rho against the init under the horizon reading; (2) remnant dominance: which of the init's remnant "
    "a^t W_0 and the learned part is larger, which the box decides only as a bound (an admissible history can have no "
    "learned part at all); (3) loss-optimal transfer, which neither establishes. The engine's reading choice is a "
    "conditional policy on (2) with ||W_0|| and U read at 1 in base units: the general base edge is (1 - q) / q <= wd "
    "||W_0|| / U, q = (1 - lr wd)^steps, with U a uniform step bound (an equilibrium step RMS is not one). Past the "
    "remnant the weight's mean is the stationary displacement lr E u / (lr wd), carrying lr's X^-rho only for a "
    "stationary gradient above eps; a zero-mean step adds an RMS fluctuation instead.",
)


DECAY_FIXED_POINT = Stated(
    "decay fixed point",
    "The fixed-point reading (lr wd ~ step share) holds the box lr U / (lr wd) at every size because the learned part "
    "is mean-dominated at every transferred size (Rr = |E L|^2 / E|L - E L|^2 >> 1 for the learned part "
    "L = W_T - a^T W_0), with the mean step's share s = |E u|^2 / E|u|^2 the same at every size; it then holds "
    "lr |E u| / (lr wd) = s^1/2 times the box, within a factor (1 + 1 / Rr)^-1/2: the user's assertion "
    "(`DecayRun.coherent`), which must hold for every affected group at every transferred size; the engine neither "
    "derives nor checks it. A constant step has K_a = (1 + a) / (1 - a), so this reading replaces `decay equilibrium` "
    "(K_a = Theta(1)) for its groups. An incoherent learned part's level lr U / sqrt(lr wd) falls as "
    "step_share^(1/2) under it; an exactly scale-invariant weight has no fixed point and never takes this reading. "
    "The step share it scales by is the derivation's one-step reading: measured on the shipped path it holds for "
    "residual blocks along depth, not for routed MoE members along granularity (a listed known miss).",
)


OWN_FRAME_GAP = Stated(
    "own-frame gap",
    "The update's own inputs satisfy C >= c (tr C / r) P_S on a bounded-rank range S, with c bounded below.")


DICTIONARY_GAP = Stated(
    "dictionary frame gap",
    "Every positive-probability item in the fixed dictionary has a width-uniform Gram gap at the parameter input.")


DEPTH_CONE_GEOMETRY = Stated(
    "depth cone geometry",
    "The positive block maps have condition number <= Q*, comparable size, order-one stripped transport to the "
    "output, and momentum preserves their common cone.")


FLAT_SPECTRUM = Stated(
    "orthogonal_flat_spectrum",
    "The counted rank r = min(R, fan_in, fan_out) has r comparable singular values; a decaying spectrum instead sets "
    "the effective rank by its decay (gradient singular values i^-1 at n = 2048: 75% of the executed output's below "
    "0.68, the lower end of the saturated branch's [0.68, 1.21]). For `Ops.orthogonalise` ||O||_F^2 ~ r is proved in "
    "part (the upper half for any spectrum, `RankCap.orthogonalise_frobenius_le`; the lower half under the saturated "
    "branch's hypothesis); nothing is proved for calculus.Rotated.",
    gradient_rank=True)


FLAT_GRADIENT_SPECTRUM = Stated(
    "flat_gradient_spectrum",
    "A gradient block of rank R has its Frobenius norm spread evenly over its r = min(R, b_in, b_out) singular values "
    "(claims.FLAT_SINGULAR_VALUE), which Shampoo maps (s -> s^p, p != 0); a decaying gradient spectrum breaks it like "
    "Muon's flat spectrum.", gradient_rank=True)


SPECTRUM_SIZED_EPS = Stated(
    "spectrum_sized_eps",
    "A step mapping every undamped singular value to one (two-sided SOAP, U diag(s / (s + eps)) V^T; Shampoo at "
    "e_left + e_right = 1/2) reads no spectrum, but its eps is sized at the singular value of a gradient block whose "
    "Frobenius norm spreads evenly over its r singular values (claims.FLAT_SINGULAR_VALUE): a decaying spectrum moves "
    "which singular values it damps (tests/test_soap_premises.py).")


NONZERO_SIGN_ARGUMENTS = Stated(
    "sign arguments nonzero",
    "a sign step (sign descent, Lion) reads its entries as +-1 (claims.SIGN_STEP): a constant fraction of its "
    "argument's entries (Lion's b1 m + (1 - b1) g) is nonzero at every step; a coordinate with a structurally zero "
    "gradient steps by 0, and where most do the step's RMS falls below N^0")

EIGENBASIS_DIAGONAL_GRADIENT = Stated(
    "eigenbasis_diagonal_gradient",
    "The gradient is diagonal in the statistics' eigenbases to within eps: signal-dominated over the second moment's "
    "1 / (1 - beta2) steps and the refresh window (`every`). Off-diagonal rotated noise above eps makes SOAP's step "
    "dense, sqrt(r) above U V^T in the operator, and a cached inverse root (Shampoo) amplifies a fresh direction; that "
    "noisy regime is not derived (tests/test_soap_premises.py). Shampoo's bound (`shampoo_step_bound`, fresh roots) "
    "also needs, within a refresh window, the statistics in use to stay within an O(1) factor of the current ones "
    "along every gradient direction (a direction outside their span is the extreme: the step is ~eps^-(e_left + "
    "e_right)); the default `every` = 10 rests on it.", gradient_rank=True)

CONTRACTION_PREMISE = Stated(
    "erasure within its contraction",
    "an erasing delta rule's 0 <= beta and beta ||k||^2 <= 2 at every step (claims.DELTA_RULE_CONTRACTION's premise; "
    "the rule's beta ||k||^2 = O(1) alone does not give it), taken without proof: derived only for a unit-L2 key and "
    "a write strength a rule bounds in [0, 2] (or none), each read along held values (`defn.scan.erasure_contracts`)")

STREAM_GRADIENT_INDEPENDENCE = Stated(
    "stream-gradient independence",
    "the branch's gradient sum_k c_k g_k over the streams is read with the output gradient independent of the write c "
    "at init (claims.WEIGHTED_SUM_ORTHOGONAL) and fully aligned with it in training (claims.WEIGHTED_SUM_COHERENT)")

ORTHOGONAL_TERMS = Stated(
    "orthogonal mixed terms",
    "a weighted sum read as not coherent at init (the weights' and values' product odd under some random source, or a "
    "multi-stream residual's branch gradient sum_k c_k g_k) takes its terms w_i x_i pairwise orthogonal "
    "(E[w_i x_i w_j x_j] = 0 for i != j, claims.WEIGHTED_SUM_ORTHOGONAL), as a contraction takes its coordinates; the "
    "parity analysis shows only E[w_i x_i] = 0, and terms built from rows of one random matrix are orthogonal, others "
    "need not be: correlated stream gradients under a positive write add coherently")

STREAM_CONSENSUS = Stated(
    "stream consensus",
    "The mixing's entry floor (its mixing bound) gives a contraction gap bounded below, so the streams' disagreement "
    "stays within O(one block's write) plus the column sums' spread times the mean (geometric memory, "
    "claims.HYPER_STREAM_DEVIATION), not accumulated over depth; at leading order in depth the mixing's parameters "
    "then reach the consensus only through its column and row sums' defects (a theorem on paper, not verified).")


NEAR_IDENTITY_SKIP = Stated(
    "near-identity mixing",
    "the mixing is the identity (its recorded table, checked) plus a learned part D, whose solved init scale times "
    "the depth is checked O(1) (`defn.premises.post_solve_premises`); at every step the mixing before the step has "
    "stream cost n (u + v) (entry bound u, stream sensitivity v, HyperDepth.Dynamic.Cost) and the scaled writes "
    "stream Lipschitz constants g, summed over the blocks to O(1) (the budget row reads D's typical change and "
    "response to stream changes, not these sup bounds), and the comparison path stays bounded with bounded prefix "
    "defects; then the executed stack's deviation is at most e^C (initial difference + prefix defect) "
    "(HyperDepth.Dynamic.hyper_stack_dynamic), forward; the transport and backward reads "
    "(claims.COLUMN_SUBSTOCHASTIC_TRANSPORT's exponent) take that e^C bound, the backward one as the adjoint of the "
    "e^C-Lipschitz forward map (not formalised)")

MIXER_ROW_BOUND = Stated(
    "mixer row bound",
    "the learned part of a near-identity mixing is W rmsnorm(stream) + b, whose per-step change has cost n (B + 2 K) "
    "for K = max_jk sqrt(m) ||dW_jk||_2 (dW_jk the step of the row giving entry jk, m the stream's coordinates) and "
    "B = max |db| (HyperDepth.Dynamic.projected_cost); the rows' step is taken aligned with the normalised stream, so "
    "K is the change's entry scale (an unaligned step's entry change can be below K by up to sqrt(m))")

MIXER_STREAM_SENSITIVITY = Stated(
    "mixer stream sensitivity",
    "the learned part of a near-identity mixing changes, per step, by a function of the stream whose stream "
    "sensitivity is at most its entry change (n (u' + v') at most its entry scale, HyperDepth.Dynamic.Cost); proved "
    "given row bounds for an RMS-normalised affine producer, W rmsnorm(stream) + b (HyperDepth.Dynamic."
    "projected_cost: n (B + 2 K)), not this one")

ORTHOGONAL_BLOCK_DEVIATIONS = Stated(
    "orthogonal block deviations",
    "At init under near-identity mixing, for untied blocks passing `roles.centered_additions` we assume that "
    "given earlier blocks the learned perturbation has zero mean and a law-preserving local flip gives the "
    "recorded parities making the write times the branch odd. We also assume pairwise orthogonality across "
    "blocks of the actual added copy deviations after transport, despite within-block reuse and possible "
    "dependence of later mixings on earlier writes (claims.HYPER_DEVIATION_SUM); otherwise we sum coherently.")

FORCING_ALONG_THE_MEAN = Stated(
    "forcing along the mean",
    "a near-identity mixing's column-sum forcing moves copy k by s_k m_l along block l's input mean; a reader blind to "
    "the scale of the copies' combination (a norm after a mix over them) sees it only through m_l's part off the "
    "read's mean. We assume this site's ratio (`copies.mean_drift`: coherent writes over full depth relative to the "
    "stream at init, in training the larger of that and the relative stream change) bounds all relevant later drift, "
    "including other updates' writes. We read that drift in full off the read's mean, times s_k (`copies.projected`).")

TYPICAL_MASK_COUNTS = Stated(
    "typical masked counts",
    "a window's or block causality's counts (claims.KEYMASK_VISIBLE_COUNTS, KEYMASK_ATTENDING_COUNTS) are read at a "
    "typical query and key: none exceeds them and a constant fraction attains them (later queries, earlier keys); "
    "an early query or a late key sees or is seen by fewer")

PER_SAMPLE_NOISE = Stated(
    "independent per-sample noise",
    "A minibatch gradient is the mean of B per-sample gradients whose noise parts are independent, mean zero and of "
    "one second moment across the compared batch sizes (claims.SDE_GRADIENT_NOISE); packed or correlated samples "
    "break it.",
)

AT_LEAST_ONE_STEP = Stated(
    "at least one full step",
    "The schedule reads K = D/B steps at every size it is applied at, so B <= D there (the executed ceil(D/B) is in "
    "[D/B, 2D/B] only then; for B > D a run is one step, not D/B < 1). `TrainingScale` holds size ratios, with no "
    "absolute B and D to decide it from.",
)

STEP_DIFFUSION_RESPONSE = Stated(
    "linear step-diffusion response",
    "One step's batch noise moves the parameter over the rest of the run by lr times the update's response in law "
    "(not its pathwise derivative) times its filter's lifetime weight, truncated at the run's end (claim "
    "sde_step_diffusion); an update linear in its first moment (slow, hybrid) reads the batch noise times the second "
    "moment's factor and a bias-corrected EMA's weight as one (a log factor for steps inside the first filter "
    "memory); a fixed or declared response reads the root of its integrated covariance, which already sums the filter "
    "(a reading, not an identity: no theorem covers every memory class and readout).",
)
