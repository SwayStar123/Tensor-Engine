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
class Stated:
    """A named assumption a rule makes that is not a modelling choice: fixed, owned by the primitive or transform
    that makes it, and reported with the derivation that used it (e.g. a softmax derivative read for spread
    attention, K_eff ~ K; an orthogonalised update with a flat singular spectrum over its rank).

    ``consequence``: claims (`Claim.name`) whose engine reading rests on this assumption (as a hypothesis, or as the
    value of a parameter the claim leaves free). ``special_cases``: claims proving the
    assumption itself in a narrower setting their statements name. Neither discharges it;
    `tools/formalization_map.py` reports both with the flag. ``entails``: (child, claim) pairs, the claim declaring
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
    ``statement`` reads the same at each (`format_stated` lists them). ``reasons``: why the engine states it there
    (e.g. a verdict per parameter), free text shown after the statement. ``convention``: engine bookkeeping, not a
    premise on the user's model or data: a derivation records it in `Derivation.conventions`, never in ``stated``,
    and a rule never rests on it; not part of its identity."""
    name: str
    statement: str
    consequence: tuple[str, ...] = ()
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
    reasons: tuple[str, ...] = ()
    family: str | None = field(default=None, compare=False, repr=False)
    convention: bool = field(default=False, compare=False, repr=False)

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
        return "untestable: no validate check"

    def refused_by(self, error: Exception) -> Stated:
        """This statement read where an evaluation was refused, with the refusal's message (an engine limit, e.g. the
        scale cap, is no derived result)."""
        return replace(self, statement=f"{self.statement} Read so because an evaluation was refused: "
                                       f"{type(error).__name__}: {error}")


def format_stated(stated) -> str:
    """One line per assumption, those stated at several ops merged by (family or name, statement, evidence) with the
    ops listed, and how to check it."""
    groups: dict[tuple[str, str, str], tuple[list[str], list[str]]] = {}
    for item in stated:
        ops, reasons = groups.setdefault((item.family or item.name, item.statement, item.evidence), ([], []))
        ops += [op for op in item.at if op not in ops]
        reasons += [reason for reason in item.reasons if reason not in reasons]
    return "\n".join(f"{name}{_at(ops)}: {statement}{_why(reasons)} [{how}]"
                     for (name, statement, how), (ops, reasons) in groups.items())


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


# exchange certificates prove identities of real update formulas; finite inputs and outputs do not establish these
EXCHANGE_EXECUTION_ARITHMETIC = Stated(
    "exchange execution arithmetic",
    "Where two parameterisations are proved to train alike (an identity of real update formulas), your "
    "finite-precision runs keep every intermediate and state representable without losing nonzero contributions to "
    "underflow, and rounding commutes with the rescaling between them; the derivation checks neither, and finite "
    "inputs and outputs or validation at another dtype or scale do not establish them.")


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


def attained_divisors(names) -> Stated:
    """Forward scales read negatively whose claimed upper bound is not known to be attained (`solve.build`); ``names``
    in graph order."""
    return Stated("attained divisors",
                  "The forward scales that rules divide by, which rest on a claim whose upper bound is not shown "
                  "attained, reach that bound (where one falls below it, the quotient is larger than derived).",
                  at=tuple(names))


def attained_change_uncancelled(uses) -> Stated:
    """Readings of an attained change (a read, or a tensor found non-lazy) whose unattained part is not shown smaller
    on every axis (`solve.unattained_below`, `Derivation.unattained_delta`); ``uses``: a description of each."""
    return Stated("attained change not cancelled",
                  "Each reading takes the attained part of a change as a lower bound of the whole, whose unattained "
                  "part (a claim, update or input part, or the blocks' writes beside a stream start's change) is not "
                  "shown strictly below it on every axis: that part does not cancel it (where it does, the change can "
                  "fall below its attained part).", at=tuple(sorted(uses)))


ONE_SIDED = "one-sided gradient coefficients"


def consumer_sum_noncancellation(sums) -> Stated:
    """Gradients summed over several consumers with no witness of attainment (`solve._state_consumer_sums`: neither
    strict dominance, `noncancel_strict_dominance`, nor fresh weights, `fresh_weight_conditioning_sum`); ``sums``: a
    description of each, sorted (independent of op order)."""
    return Stated("consumer-sum noncancellation",
                  "A tensor's gradient summed over its consumers, read at the largest contribution with no witness of "
                  "attainment (one contribution strictly above the others on every axis, or at init every "
                  "contribution but one through its own fresh sign-symmetric weight), does not cancel below it (else "
                  "it and the coefficients read from it upstream are upper bounds).", at=tuple(sorted(sums)))


# why a gradient is only an upper bound (`Derivation.unattained_grads`)
UNREACHED_GRADIENT = ("no attained backward path reaches its order (`solve._attained_by_order`): each path of it rests "
                      "on an unattained claim reading (`attainment.Unattained`), a sum over copies read coherent as a "
                      "bound (`provenance.bounded_copy_sums`) or passes a weight that is exactly zero at init, or the "
                      "attained part's envelope is incomparable with it (read unattained)")


def one_sided_gradient_coefficients(readers) -> Stated:
    """Coefficients read from a gradient that is only an upper bound (`Derivation.unattained_grads`, by order:
    `solve._attained_by_order`: `UNREACHED_GRADIENT`); ``readers`` maps a parameter to those coefficients. The solve's
    desiderata read the structural attainment (`solve.unattained_gradients`), the reported bounds this one."""
    return Stated(ONE_SIDED,
                  "These parameters' gradients are only upper bounds, no attained backward path reaching their "
                  "order, and are read as reaching them: where one falls short, a gradient-scaled step and the decay "
                  "derived from its lr or from the gradient (coupled L2) are off by the shortfall and eps exceeds the "
                  "gradient it tracks; the solve counts such an update as meeting its desideratum where the graph's "
                  "structure alone attains it.",
                  at=tuple(sorted(readers)),
                  reasons=tuple(f"{name}: {', '.join(coefficients)}" for name, coefficients in sorted(readers.items())))


def previous_solve_fixed_point(saturations, trained, off: dict) -> Stated:
    """Rows of the final solve built from the previous solve's scales (`solve.Frozen`); ``off``: the reads whose scale
    at the returned point differs from the one held (`frozen_reads.mismatched`). Self-consistent, not proved maximal or
    start-independent."""
    reads = [f"{label} {name}" for label, names in (("saturation divisor", saturations), ("trained scale", trained))
             for name in sorted(names)]
    return Stated("previous-solve fixed point",
                  "These reads, held at the previous solve's value, form a self-consistent fixed point that is not "
                  "proved maximal or independent of where the solve starts.", at=tuple(reads),
                  reasons=tuple(f"not exact for {name}: held at {read}, its scale at the returned point is {returned}"
                                for name, (read, returned) in off.items()))


PRODUCT_KEPT = "per-axis product kept, joint optimality is not checked"
# what a coefficient qualified by a premise (`solve.QUALIFYING_KINDS`) is
MAXIMALITY_UNCHECKED = "per-axis product kept or built share bounded: maximality is not checked"


# the statements `solve._held_stated` makes of the unexact kinds (`joint_rule` adds their owners and reasons)
# each rule is a min or max of linear pieces, read by finite differences on sampled rays or summed from axis groups
SAMPLED_COUPLED_RULES = Stated(
    "coupled rules sampled",
    "Where several axes grow together, each of these rules (a min or max of linear pieces, read by finite "
    "differences on sampled rays where no certified atlas covers its axes, or summed from its axis groups' rules) is "
    "checked only at sampled rays' certificates, not along every direction its axes grow together.")
# decided, never stated (`Derivation.decided`): a held crossed-fan init, a `NotMaximal` (`solve._crossed_init_held`)
CROSSED_FAN_INITS = Stated(
    "crossed-fan inits held",
    "An init whose fan grows along two axes is held at the product of its per-axis rules, which is stable and below "
    "its joint stable bound (where it is not below it, the parameter is refused).")
PER_AXIS_PRODUCT_KEPT = Stated(
    "per-axis product kept",
    "Where several axes grow together, these rules return the product of their per-axis rules, whose joint "
    "maximality is not checked.")
# every size is monotone in a built share (`provenance.derive_propagation`, `solve._derived_propagation`)
BUILT_SHARE_BOUNDED = Stated(
    "built shares bounded",
    "Each share of an input's change built through the weight's own transpose is read at an upper bound (every size is "
    "monotone in a share), so the rules resting on it are stable but their maximality is not checked.")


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
    """The premise of the built shares below 1 (`solve._derived_propagation`) read by the uses of ``names``; ``given``:
    shares the assumptions give, not derived. The built sweep reads a share not monotone in the change: not derived."""
    what = ("as Assumptions.propagation gives them, not checked against the shares they imply" if given
            else "as fixed points or bounds of the shares they imply")
    return Stated(NESTED_BUILT_SHARE,
                  f"The shares of these uses' input changes built through their own weights stay below 1 ({what}), "
                  f"and they bound the sizes reached from no change only where {NESTED_SHARE}, which is not derived "
                  "(the built sweep reads it at that share, not monotone in the change).", at=tuple(names))


READOUT_COHERENCE = "readout coherence"
READOUT_COHERENCE_GENERIC = "readout coherence, generic constants"


def readout_coherence(readouts: dict[str, tuple[str, ...]]) -> tuple[Stated, ...]:
    """The coherence condition of the readouts read with the coherent gain (`provenance.coherent_readouts`: parameter ->
    why a term's sign can flip): at every base constant for those with no reason, generically for the others. The
    coherent reading (claims.PROPAGATION_SPLIT) is attained, and W's init maximal, only under Lean
    `Soundness.Coherence k` (claims.SOUNDNESS_STAGE1)."""
    condition = ("Each readout's init weight W acts coherently on its input's change dx: the coefficient (1/n) sum_j "
                 "W_j dx_j stays bounded away from zero")
    covered = tuple(name for name, reasons in sorted(readouts.items()) if not reasons)
    generic = {name: reasons for name, reasons in sorted(readouts.items()) if reasons}
    out = []
    if covered:
        # a sign argument (`Primitive.coherence_sign`, `Transform.keeps_sign`) for the first step on one sample;
        # proved for the bias-free MLP (claims.SOUNDNESS_STAGE1), checked in tests/test_readout_coherence.py
        out.append(Stated(READOUT_COHERENCE, condition + " at every base constant, for the first step on one sample "
                          "at one position with one use per matrix (a batch, a reused matrix or later steps are not "
                          "covered), checked numerically only on a small grid of cases and otherwise resting on a "
                          "sign argument.", at=covered, special_cases=("soundness_stage1",)))
    if generic:
        # where it vanishes a larger init of W is stable (docs/findings_log.md 2026-10-31)
        out.append(Stated(READOUT_COHERENCE_GENERIC, condition + " for generic base constants only (no sign argument "
                          "covers every constant; where it vanishes a larger init of W is stable).", at=tuple(generic),
                          reasons=tuple(f"{name}: {'; '.join(reasons)}" for name, reasons in generic.items())))
    return tuple(out)


def traced_power_law(axis: str, values: tuple) -> Stated:
    """What the frontend reads along a width-like axis from its builds (`frontend._Builder.exponents`); setup refuses
    one a target's shapes, FX operations or traced values break (`Traced.check_forward`)."""
    return Stated(f"traced power laws along {axis}",
                  f"Every extent, scalar and RMS your model computes along {axis} follows one power law across the "
                  f"traced builds at {axis} = {', '.join(map(str, values))} (integers and scalars exact over the pair; "
                  "at the third build integers within one rounding, scalars exact or an exact power of a traced "
                  "integer extent; loaded tables within their sampling noise), so a clamp outside these builds is not "
                  "seen; setup refuses a break in the target's parameter shapes, FX operations or a value read in "
                  "every build at its example input, not one in a branch taken only for other input shapes.")


def structural_depth(axis: str, witness: float | None = None) -> Stated:
    """What the frontend reads along a depth axis (`frontend.repeated_blocks`, ``stacks``); ``witness``: the deeper
    build the graph's repeated block was executed against (None: none, a declared stack or an unchecked trace)."""
    checked = (f"checked against the {axis}={witness:g} build" if witness is not None
               else "no deeper build was executed")
    return Stated(f"structural depth {axis}",
                  f"Every block of the stack repeats the traced block's operations at every {axis}, read from the "
                  "stack structure rather than as a power law over builds, so a dependence on it is not seen; setup "
                  "refuses one that changes a block's FX operations or a value the trace reads in every build "
                  f"({checked}).")


def declared_positions(positions: Mono) -> Stated:
    """The P_eff a sign-like update's gain reads (`rules.update_gains`), as declared rather than derived. For jointly
    Gaussian positions it is the covariance count; in general the gain reads mu^-2 of the sign response."""
    return Stated("declared P_eff",
                  f"A sign-like update's weight gradient sums P_eff = {positions} effective independent positions per "
                  "step, as declared by the graph's or the use's positions rather than read from the data, fixed "
                  "along every axis it does not name. Independent positions make it Theta(P) if the contributions "
                  "|g_p| sigma_p stay comparable; partial independence alone does not establish this, nor does "
                  "vanishing covariance, and in general the gain reads mu^-2 for the actual sign response "
                  "mu = E[x sign G] rather than the covariance count.")


# aligned (LLN, gain K) overstates the change of unrelated activations; independent (CLT) understates aligned ones
ACTIVATION_ALIGNMENT = Stated(
    "activation alignment",
    "Activations and their changes contracted over a growing count K (e.g. dq . k in attention) are as correlated as "
    "Assumptions.activation_alignment declares: aligned (the default) adds them like K terms, an upper bound that "
    "overstates the change where they are unrelated, and independent like sqrt(K) terms, which understates it where "
    "training aligns them.")


# a typical reading, not a bound (`rules.value_change_gains`)
VALUE_CHANGE_COHERENCE = Stated(
    "value-change coherence",
    "A change of the values an average reads (attention over keys, pooling over a block) carries only their common "
    "part over the positions, a typical reading rather than a bound, which under-estimates a change shared by every "
    "position (a value bias, an input shift common to every position) unless activation_alignment is \"aligned\".")


# the exact init moment of W x needs it; decided where W is a fresh draw its input does not depend on
# (`measurable.independent_where_read`)
RANDOM_FORWARD_INDEPENDENCE = Stated(
    "random forward independence",
    "At init, each random weight row is independent of the input vector it multiplies (or their joint second moments "
    "factorise); a noncoherent contraction proves neither this nor CLT-sized fluctuations, since even functions of a "
    "reused weight can retain dependence.",
    consequence=("linear_init_forward",),
)

# a `Propagation` share of None: exact for a fresh mask at init; in training the change's history depends on W
UNBUILT_CHANGE_INDEPENDENCE = Stated(
    "unbuilt change independence",
    "A change of a weight's input not built through that weight's transpose (e.g. dropout mask noise) is independent "
    "of the weight, so its init acts on it with the CLT gain over a growing fan-in: exact for a fresh mask on an input "
    "independent of the weight at init, while in training the change's history depends on the weight through the "
    "forward pass.",
    consequence=("linear_init_forward",),
)

# every Z-dot coefficient E dZ^x / dZhat^{W^T y} vanishes (docs/papers/tp3.md 9b); decided where W is a fresh draw
VANISHING_Z_DOT = Stated(
    "vanishing Z-dot",
    "At init, the expected derivative of a random weight's input with respect to the backpropagated signal through "
    "that weight is zero, so their product has the size of a sum of independent terms.",
    consequence=("linear_init_forward",),
    special_cases=("propagation_zdot", "netsor_transpose_zdot"),
)

# a constant W x = c sum_j x_j exceeds the random reading by sqrt(fan_in) on inputs of nonzero mean
UNDRAWN_INIT_READING = Stated(
    "undrawn init read as a draw",
    "A weight whose init is not an i.i.d. zero-mean random draw (a constant, or a module's kept tensor) acts on its "
    "input at init like such a draw, which a constant weight exceeds by sqrt(fan_in) on inputs of nonzero mean.",
)

# claims.TRANSPOSE_EVENT_PROGRAM bounds each transposed vector, not their sums; one use's coherent part: `use-sum
# noncancellation`
SUMMED_BACKWARD_NONCANCELLATION = Stated(
    "summed backward noncancellation",
    "Where a parameter gradient sums a random init matrix's backward products W0^T g (over batch, positions or a "
    "shared or depth-tied weight's uses), the parts due to g's dependence on W0 neither cancel the summed CLT parts "
    "nor add coherently beyond a constant, at init and at training gradient scale; the per-vector bound does not give "
    "this for the sum.",
)

# `backward_scale` certifies only the whole vector's scale, for a fixed query count at the base build; the skip-branch
# cross moment is `attained change not cancelled`'s
PRODUCT_SCALE_COEFFICIENT = Stated(
    "product scale coefficient",
    "The backward product W0^T g at a certified use is read at its CLT size s^2 fan_out ms(g) with coefficient 1, "
    "every coordinate and slice alike: only the whole vector's scale is certified (on paper, not in Lean), so the "
    "coefficient and that delocalisation are assumed. The certificate holds for a Gaussian source tall on the whole "
    "family (any g, any training); otherwise through causal products with Q queries per orientation fixed along the "
    "traced axes and d* >= 4Q - 2 at the base build, where in training Q counts your stated run length "
    "(Assumptions.steps), so that branch also needs the run length to stay fixed across the sizes you transfer to (not "
    "checked); or at init per token, for a source used once whose downstream is token-separable into per-entry loss "
    "laws, with ln(3Q / delta) / fan nonincreasing along every family axis and eps < 1 from the base build up, where a "
    "batch transfer at fixed width is not checked. The skip-branch cross moment is not covered.",
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)

# claims.LINEAR_BACKWARD_RANDOM at training scale, where `backward_scale` does not certify the use; past the query
# budget constructed losses refute it, natural training measured it within [0.58, 3.6]
TRAINED_RANDOM_BACKWARD_INDEPENDENCE = Stated(
    "trained random backward independence",
    "In training, a random init matrix's backward product W0^T g keeps its CLT size over fan-out although training "
    "correlates g with W0; past the query budget at fan_out / fan_in >= 1 it is refuted in general (constructed losses "
    "drive the gain to d^-2 or into W0^T's kernel), and natural training's keeping it within [0.58, 3.6] is unproved.",
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)


def buffer_law(law: str) -> Stated:
    """The joint law a fixed buffer's declared width family is read under (`tp.program`'s particles sample it)."""
    return Stated("joint buffer law", f"A fixed buffer's entries across its declared width family follow the joint "
                                      f"law {law}.")


# Lean bounds each transposed vector only in one ordered pass and at widths far beyond realistic ones
# (claims.TRANSPOSE_EVENT_PROGRAM); measured in tests/test_transpose_bounds.py, tests/test_backward_chronology.py
RANDOM_BACKWARD_INDEPENDENCE = Stated(
    "random backward independence",
    "At init, a random init matrix's backward product W0^T g has its CLT size over fan-out: the dependence of g on W0 "
    "neither cancels it nor exceeds it by more than a constant. The proved per-vector bound holds only for one ordered "
    "pass (not across steps, a tied embedding or checkpointing) at widths unsatisfiable in practice, a fan ratio "
    "growing with width has only the operator-norm upper bound, and out of order a square W0 can cancel it or exceed "
    "1 + fan_out / fan_in. It is stated where the backward-scale certificate does not cover its source at one snapshot, in any order; "
    "where it does, only the product scale coefficient is. At the training gradient's scale it is trained random "
    "backward independence.",
    special_cases=("netsor_transpose_master_theorem", "netsor_transpose_zdot", "propagation_zdot",
                   "transpose_sandwich_limit", "transpose_event_program"),
    trained=TRAINED_RANDOM_BACKWARD_INDEPENDENCE,
    summed=SUMMED_BACKWARD_NONCANCELLATION,
)

# measured, not proved (tests/test_backward_chronology.py): above 1 for the ordered tanh head, 1 + rho for the identity
# head
BACKWARD_CLT_CONSTANT = Stated(
    "backward CLT constant",
    "At init, a random linear map's backward product has exactly the mean square of an independent sum (k^2 sigma^2 "
    "fan_out ms(g)), not only its order: measured, not proved, with the ratio above 1 for an ordered tanh head and at "
    "1 + rho in the width limit for the identity head.",
)

# the claims give these sums' second moments only (`step_constants.gaussian_read`)
GAUSSIAN_BACKWARD_LAW = Stated(
    "gaussian backward law",
    "The formed gradients read as Gaussian in a step constant (W^T g, sums over features, keys or copies, a softmax's "
    "or rotation's backward) are Gaussian, although the claims give only their second moment.",
)

# the scatter is at most r times the injective one's mean square (Cauchy-Schwarz), read as attained
REPEATED_SELECTION = Stated(
    "repeated selection",
    "Where a fixed position table selects a position more than once, the gradients its copies accumulate there do not "
    "cancel, so the scatter's exponent, an upper bound (at most the largest multiplicity times the injective scatter's "
    "mean square), is attained.",
    consequence=("reshape_backward_scatter",),
)

# a renormalised stream keeps no depth sum of its writes (`Primitive.depth_share`): not derived
UNDERIVED_DEPTH_SUM = Stated(
    "underived depth sum",
    "On a history stream whose update keeps no depth sum of its writes (a renormalised stream), a read whose scale the "
    "loss ignores has its own parameter's gradient read at the stream's state, where it sees only the writes, which is "
    "not derived.",
)

# a sign-flip certificate (`measurable.uncorrelated_along`) reads zero raw cross moments
FINITE_PRODUCT_MOMENTS = Stated(
    "finite init product moments",
    "At init, the products of the operand coordinates a sign-flip certificate reads as uncorrelated have finite second "
    "moments (not checked).",
    consequence=("slice_flip_zero_cross_moment", "rope_pair_zero_cross_moment"))
# each is odd in its own draw only up to the readout's r^-1/2 Stein term; identical copies are derived coherent
UNCORRELATED_COPY_GRADIENTS = Stated(
    "uncorrelated copy gradients",
    "Gradients of copies that a random weight or the data separates, and a readout reads, are pairwise uncorrelated, "
    "so their sum is K s^2, the readout's coherent Stein terms being dropped: they sum to at most the CLT size where "
    "the fixed loss inputs are first order in each copy's draw and the loss's curvature times its inputs stays of the "
    "order of its gradient (cross-entropy or MSE against targets independent of the init outputs). Identical copies "
    "are derived coherent and do not rest on it.",
    consequence=("broadcast_backward_sum", "gain_param_gradient", "convex_mean_plus_noise",
                 "grouped_member_sum"),
)

# claims.LINEAR_BACKWARD_ALIGNED
BACKWARD_ALIGNMENT = Stated(
    "backward alignment",
    "A grown weight part's update acts on the backward signal g with its declared structure as it acts on its tested "
    "input, fan-in and fan-out swapped, which fails if the update's output side does not relate to g as its input side "
    "relates to the tested input.",
)

# a multiplier's RMS alone does not give the two-sided RMS scale: zeros can erase a vector's support (`Scale.stated`)
MULTIPLIER_SCALE_BOUNDS = Stated(
    "multiplier scale bounds",
    "Every entrywise multiplier applied with a multiplier exponent (to activations, input changes and backward "
    "gradients: a learned gain, a loaded table, a zero or non-finite factor or recorded entry) satisfies c N^(2 sigma) "
    "<= w_i^2 <= C N^(2 sigma) with 0 < c <= C fixed on every coordinate and scale; its own RMS does not establish "
    "this, since zeros can erase a vector's support.",
    consequence=("gain_forward", "gain_backward"),
)

# derived where each operand's own weights are independent draws (`contract._distinct_sources`)
CONTRACT_FORWARD_PRODUCT_LAW = Stated(
    "contraction forward product law",
    "At init, the two rows of a contraction have a joint representation A(x, p), B(x, w) with measurable coordinates, "
    "the common input x and the two sources p and w mutually independent, so all dependence between them runs through "
    "x; noncoherent sign parity does not establish it.",
    consequence=("contract_init_forward",),
)

# marginal RMS scales imply neither these conditional moments nor the two-sided bounds
CONTRACT_FORWARD_MOMENTS = Stated(
    "contraction forward moments",
    "At init, given each common input x, both contraction rows are square-integrable, the first with second-moment "
    "matrix sa(x)^2 I and the second with second-moment trace d sb(x)^2, sa^2 sb^2 is integrable, and sa(x)^2 and "
    "sb(x)^2 have positive lower and finite upper bounds uniform in x of orders N^(2a) and N^(2b), with constants "
    "independent of N; marginal RMS scales alone imply neither.",
    consequence=("contract_init_forward",),
)

# keys and values from one width-D input add T_eff / D to dq's mean square: off under gradient_scale=INIT once T_eff > D
CONTRACT_GRADIENT_INDEPENDENCE = Stated(
    "gradient independence",
    "A contraction's score gradient is independent of its operands' noise, and the operands' common part is repeated "
    "content; keys and values from one width-D input add T_eff / D to the query gradient's mean square, which the "
    "init-gradient reading misses by (T_eff / D)^1/2 once T_eff > D (SGD lr overstated, Adam or Muon eps understated).",
    consequence=("contract_backward_keys", "contract_backward_queries"))

COEFFICIENT_GRADIENT_INDEPENDENCE = Stated(
    "coefficient-gradient independence",
    "The gradient of a coefficient (a mix weight, a multi-stream mixing or write entry, an attention probability, a "
    "routing weight), a sum over a growing number of coordinates, reads the output gradient as independent of the "
    "noise of the vector the coefficient multiplies; in training they are correlated, which the training reading takes "
    "as complete alignment.",
    consequence=("coefficient_gradient", "attend_backward_probs"))

# P: the largest gradient over both brackets of the onset recurrence (`onset.peak_gradients`); also stated where the
# readings rest on a premise (`provenance.gradient_premises`)
SGD_PEAK = Stated(
    "sgd sized by its largest gradient",
    "A step linear in the gradient (SGD-like) is sized by its run's peak gradient (the largest of its training-scale "
    "gradient and every onset step's), so no step exceeds its derived update and it reaches that update only where the "
    "peak does not exceed the training-scale gradient (else it falls short by their ratio); where the readings rest on "
    "a premise and it fails, another step may set the peak.")

# decided, never stated (`Derivation.decided`): the steps before a peak-sized step is attained (`solve._peak_onset`)
# exact at step 1, bounded after by `onset.Orders.lower`
PEAK_STEP_ONSET = Stated(
    "gradient-linear step onset",
    "A step linear in the gradient, sized at its run's peak P, falls short of its derived update at step k by "
    "(G_k / P)^e, G_k that step's gradient: exact at step 1 (its gradient is the init state's), at most by the smaller "
    "bracket's after (aligned, under the non-cancellation the recurrence reads); derived where it is 1 at every step, "
    "bounded otherwise (a refused or cut recurrence leaves the derivation unsettled).")

# `solve._premises_by_rule`: a premise no row's rule logs (`claims.core.regimes_read`) goes on all its op's rows
BROAD_PREMISE_EXPORT = Stated(
    "premises read broadly",
    "An op premise that no row's rule records is placed on every row of its op, so every rule reading any of those "
    "rows carries it, a superset of the rules whose exponents read it.", convention=True)

# assumed where the core certifies no position (`index_maps.fitted_blocks`) and a read rests on it
BLOCKS_FIT = Stated(
    "blocks fit their positions",
    "Each block map's block fits in its input's positions (r <= T), which holds at your operating shapes but fails "
    "once r outgrows T along a scaled axis.")

# the training-scale gradient exceeds the init one on some ray, does not settle, or rests on a premise
INIT_SIZED_STEP = Stated(
    "step sized at the init gradient",
    "With gradient_scale=INIT, a gradient-linear step is sized by its init-scale gradient, so where the training-scale "
    "gradient exceeds it on some ray (or does not settle, or either reading rests on a premise) the same lr over-steps "
    "the derived update by their ratio once training grows the gradient: the rules hold only before then.")

# eps is sized at the run's smallest gradient (`solve.size_eps`); stated where a reading is refused, unsettled or zero,
# a falling step keeps eps (`calculus.FALLING_STEP`), or a damped step lowers another's gradient
EPS_DAMPED_ONSET = Stated(
    "eps-damped onset",
    "Each eps stays below the gradient it is added to at every step of the run (it is sized at the run's smallest "
    "gradient), where a reading is refused, unsettled or exactly zero, a falling step keeps eps at its sizing "
    "gradient, unread column blocks feed it, or a damped step lowers another's gradient below its eps; a step it damps "
    "reaches its derived update only once its gradient grows back, which is not derived (a closed loop of damped steps "
    "stays damped at every fixed step in the width limit).")

# eps's share falls as n^(e_min - e_trained) once the gradient grows to its trained order (`solve.size_eps`)
EPS_BELOW_TRAINED_GRADIENT = Stated(
    "eps below the trained gradient",
    "An eps sized at an early gradient below the trained one falls relative to the trained gradient along width, its "
    "share of the damped quantity falling as n^(e_min - e_trained), so a base eps tuned in training does not transfer "
    "(a stated departure from eps tracking the quantity it is added to), and a premise reading eps against the "
    "gradient holds only up to a width ratio, which is not derived.")

# `kernel_regularity`: past a kernel that is not pseudo-Lipschitz the Master Theorem's moment bound is implied only for
# linear-growth kernels and degree-2 moments; not checked
RANK_STABLE_LIMIT = Stated(
    "rank-stable limit",
    "At each two-sided hidden matrix the program reads through a kernel that is not pseudo-Lipschitz (a kink's "
    "derivative below a trained parameter, or a sign-type step), where the moment bound is implied only for "
    "linear-growth kernels and degree-2 moments, the limit Grams of the Gram-Schmidt residuals of its forward and "
    "backward query families are nonsingular after structural zeros (not checked).")

# `kernel_regularity`: eps is compared with the live gradient, not the dead entries' smaller one; larger batches not
# analysed
KINKED_NORM_STEP = Stated(
    "sign-type step through a norm and a kink",
    "Under a sign-type step, a parameter feeding a normalisation and then a kink with dead entries moves each dead "
    "entry by a full step on only the norm's CLT-scale projection y_i <y, dy> / n, with one global sign, so its first "
    "update and the readings through it are random variables at batch 1 (larger batches not analysed), not the "
    "deterministic values the first-step rules read; eps is compared with the live gradient, not the dead entries' "
    "smaller one.")

ONSET_EPS_SCHEDULE = Stated(
    "onset eps under the batch law",
    "An eps sized at an early gradient below the trained one takes the training noise's batch and duration factor, "
    "although those early gradients may be dominated by their mean, whose batch law differs, which is not derived.")

UNIT_LOSS_GRADIENT = Stated(
    "unit loss gradient per entry",
    "The loss's derivative per entry of its growing input, before the declared reduction, is of order 1 (cross-entropy "
    "over a scaled class dim has RMS classes^-1/2, l1 at most 2).")

# every loss input gets a unit seed per entry; FAILED flags a singleton, growing or unknown visible count
AUXILIARY_SELECTOR_OBJECTIVE = Stated(
    "auxiliary selector objective",
    "Every loss input gets a unit seed per entry before averaging, and each selector gets an order-1 gradient from its "
    "own objective over a fixed visible count with nonzero error: cross-entropy to a visibility-conditioned, "
    "parameter-independent target, or KL to detached attention weights (same order, other first-step constants); a "
    "singleton, growing or unknown visible count fails it.")

# attention: a common part per value_independence
VALUES_GRADIENT_INDEPENDENCE = Stated(
    "values-gradient independence",
    "The values' gradient, a sum over a growing number of output gradients (a mix's targets, attention's queries) "
    "weighted by the averaging weights, has those gradients independent of the weights at init (for attention, a "
    "common part per value_independence) and fully aligned with them in training.",
    consequence=("attend_backward_values",))

# claims.SPARSE_ALIGNED_SUM attained; blocks trained on unrelated inputs would add incoherently
ALIGNED_MEMBERS = Stated(
    "aligned members",
    "The row blocks of a weight's grown part that receive a gradient (a group's members, a routed output's blocks) act "
    "along the shared input's past directions, so their contributions to the input's gradient add coherently over the "
    "active blocks; blocks trained on unrelated inputs would add incoherently.")

# `linear.routed_grown`; a flat update reads (N / k)^1/2 below its spectral bound, an open under-read (`polar router
# rows`)
PER_BLOCK_ACTION = Stated(
    "per-block grown action",
    "A grown weight's backward on a gradient supported on k of its N row blocks acts block by block, each active "
    "block's grown rows acting on its own gradient as an update with the fans swapped; for a flat (Muon) update its "
    "top singular directions are taken to spread evenly over every block, (N / k)^1/2 below the whole matrix's "
    "spectral bound, which a later step's gradient on the same rows can exceed.")

# HDEPTH and HORTH; a sign-flip symmetric init gives both, proved for the pre-norm ReLU MLP and Adam under joint
# Gaussian init (`prenorm_adam_trained_alpha_half_gauss`), exponents only
DEPTH_COHERENCE = Stated(
    "depth coherence policy",
    "At init, an untied residual stack's init maps have a depth-uniform prefix bound and each block's branch is "
    "orthogonal to its incoming stream, which a sign-flip symmetric init map given the history gives; for the "
    "gain-free pre-norm ReLU MLP both follow at jointly i.i.d. Gaussian init, with an input bounded at every draw and "
    "a fixed number of Adam steps, with probability tending to 1 only where L (9 e^-8)^(n + m) -> 0, as upper bounds "
    "on exponents only (a constant growing with the step count). The changes the blocks' updates build are summed as "
    "trained depth coherence states.",
    special_cases=("prenorm_hdepth_from_symmetry", "prenorm_transformer_alpha_half_sym_prefix",
                   "prenorm_adam_trained_alpha_half_gauss"),
)

# the coherent sum is also a proven upper bound whatever rho_V (claims.RESIDUAL_DEPTH_SUMS (2)); the whole writes' ratio
# rho_T is smaller by the learned share and tends to 0 at alpha < 1: `depth_law`'s finite-depth factor reads it only
# where every write carries the depth factor
TRAINED_DEPTH_COHERENCE = Stated(
    "trained depth coherence",
    "For each residual stream, the changes the blocks' own updates build by your tuning horizon (each block's write "
    "minus its init write, in the stream's metric before the final norm) have a Gram ratio rho_V bounded below "
    "uniformly in depth L, so L of them add like L and alpha + gamma = 1, the gradients their transposed grown maps "
    "carry back alike; the whole writes' ratio is smaller by the learned share and tends to 0 at alpha < 1, and a "
    "per-step coherence of the updates is a different quantity.")

# replaces `trained depth coherence`; the coherent sum's proven upper bound no longer covers it
ASSERTED_DEPTH_COHERENCE = Stated(
    "asserted depth coherence",
    "The blocks' update-built changes add over depth as your Assumptions.depth_coherence says (independent, or a Gram "
    "ratio ~ L^-beta: L of them add as L^(1 - beta/2)), in place of trained depth coherence, and the coherent sum's "
    "proven upper bound no longer covers the reading.")

# a self-product of what the gate's updates read, coefficient <phi(g_t), g> > 0 (backward alignment)
BUILT_READ_COHERENCE = Stated(
    "built read coherence",
    "A tensor every block reads, through no random parameter, into a per-block gate that is zero at init gets from "
    "each block the gate's grown part acting on its gradient with a positive self-product coefficient, so these "
    "contributions add coherently over depth (like L under aligned depth coherence, not sqrt(L)), at the init scale "
    "too.",
)

# the self-product's common part (W^T W c ~ c) may make it coherent: eps sized at it then reads up to L^-1/2 low
RANDOM_READER_CLT = Stated(
    "random reader before a zero gate",
    "A tensor every block reads into a zero gate through a random parameter adds over depth like sqrt(L) at init, "
    "which is not derived: the self-product's common part may make it coherent as L grows, and an eps sized at it then "
    "reads up to L^-1/2 low (it damps no step, but does not transfer).",
)

# nondegeneracy and non-laziness read the coherent grown-map (PROP_GROWN) depth sum as attained
GROWN_MAP_ATTAINMENT = Stated(
    "grown-map attainment",
    "The blocks' writes to a residual stream do not cancel each other over depth, so the coherent grown-map depth sum "
    "is attained.",
)

# claims.FORCED_RESPONSE_NEAR_IDENTITY at p = -1; the engine checks only a block's tested change against L^-1, not the
# sandwiched gate term, init factors or update operators (`grown update operator`), nor GROWN_STEP_CERTIFICATE's budgets
GROWN_MAP_NEAR_IDENTITY = Stated(
    "grown-map near identity",
    "Each block's grown map stays near the identity, ||A_l^(L) - I|| <= K / L for one constant K over every depth L "
    "and block l on one common event; a multi-stream residual needs the same and does not supply it. The engine checks "
    "only a block's tested change against L^-1, which bounds neither the sandwiched gate term, the init factors nor "
    "each update's operator, and under an asserted fractional depth coherence the check is not applied.",
    consequence=("forced_response_near_identity",),
    special_cases=("grown_depth_certificate", "grown_step_certificate", "grown_block_jacobian"),
)

# decided, never stated (`Derivation.decided`): a grown map's update operator certified at its tested gain, or refuted
# decided per use (`solve._decide_grown_operators`) or stated by structure (below)
GROWN_UPDATE_OPERATOR = Stated(
    "grown update operator",
    "A grown map's update has an RMS operator norm within a constant of its tested gain, the per-matrix part of the "
    "grown-map near-identity premise.")

# The update-operator part of `GROWN_MAP_NEAR_IDENTITY`, per update structure (`rules.grown_operator`)
# a Gaussian sign-model theorem (not formalised) bounds ||S||_op by max(sqrt(m n / P_*), sqrt(m) + sqrt(n)) per matrix,
# not on the common event over depths
SIGN_UPDATE_OPERATOR = Stated(
    "grown update operator: sign",
    "A sign-like update's RMS operator norm is within a constant of its tested gain n / sqrt(t), t = min(P_eff, n), "
    "which needs t no larger in order than the best-direction coherence P_* <= P_eff and than the fan-out; tested "
    "positions do not certify it, and the Gaussian sign model's bound (not formalised) holds per matrix with high "
    "probability, not on the common event over depths that the grown-map near-identity premise assumes.",
    special_cases=("normalized_update_operator",),
)

# Bai-Yin (not formalised): sqrt(n) (1 + sqrt(n / m)) in distribution, not samplewise
INDEPENDENT_UPDATE_OPERATOR = Stated(
    "grown update operator: independent",
    "An independent update's RMS operator norm is within a constant of its tested gain sqrt(n), which needs fan-in no "
    "larger in order than fan-out (for i.i.d. Rademacher or normalised Gaussian entries it is sqrt(n) (1 + sqrt(n / "
    "m)) in distribution, not formalised, and neither a samplewise bound nor the common event over depths); entries "
    "drawn i.i.d. and then normalised can be heavy-tailed and outgrow it.",
    special_cases=("normalized_update_operator",),
)

# The parts of an executed step outside its transform's (`solve._descriptor_operators` states them)
# along a spectrally coherent W the retraction can exceed the tested gain by ~sqrt(n); zero-vector handling and post-
# step coordinate scaling do not keep the iterates on the set
RETRACTED_UPDATE_OPERATOR = Stated(
    "grown update operator: retraction",
    "A constrained step's retraction term (a sphere's multiple of W) has RMS operator norm within the transform's "
    "tested gain, which along a spectrally coherent W it can exceed by ~sqrt(n). A raw sphere step also needs its "
    "iterates to stay on the fixed-radius set, and a raw Stiefel step equal singular values at the previous iterate; "
    "the executed step establishes neither.")

# lr wd = Theta(1) sizes it by the init, ~sqrt(L) over an update at depth L; a coherent W adds ~sqrt(n)
DECAYED_UPDATE_OPERATOR = Stated(
    "grown update operator: decay",
    "Decoupled weight decay's step term -lr wd W has RMS operator norm lr wd ||W||_R within the transform's tested "
    "gain, although lr wd = Theta(1) sizes it by the init rather than the update (~sqrt(L) over an update at depth L) "
    "and a spectrally coherent W adds ~sqrt(n).")

# only max(sqrt(n), n / sqrt(m)) <= ||U||_R <= n is proved
FRACTIONAL_UPDATE_OPERATOR = Stated(
    "grown update operator: fractional coherence",
    "An update read with a fractional coherence has RMS operator norm within a constant of its tested gain (only "
    "max(sqrt(n), n / sqrt(m)) <= ||U||_R <= n is proved).",
    special_cases=("normalized_update_operator",),
)

# Exact arithmetic (`copies.exact_copies`, `solve.derive_for`). A zero that is a product with an exact zero (the zero-init
# deadlock, claim `zero_gradient_fixed_point`) needs no exact-cancellation or exact-copies assumption, only the finiteness
# and eps condition stated here.
# inf * 0 and 0 / 0 are NaN (`compounding.vanishes`); with L2 coupled into a normalised step lambda W alone reaches the
# normaliser
ZERO_PRODUCTS = Stated(
    "exact zero products",
    "Gradients that are exactly zero because a zero-initialised parameter multiplies them stay exactly 0 under any "
    "rounding, summation order or stochastic rounding, which needs every value finite and no eps vanishing in the "
    "state dtype (else the executed state is NaN, not the saddle); with L2 coupled into a normalised step, lambda W "
    "alone then takes a full step from step 1, finite only while eps or (lambda W)^2 does not vanish in the state "
    "dtype.")

# `onset.block_null`; stated only under an update not linear in the gradient (`Optimizer.gradient_linear`)
EXACT_CANCELLATION = Stated(
    "exact cancellation",
    "A gradient that the loss's invariance makes zero in part of a stream stays exactly zero under this update, which "
    "is not linear in the gradient, although floats leave a rounding residue of order u that a scale-invariant update "
    "(sign, Lion, Muon, Adam with eps below it) turns into a full-size step (a linear update would move it only by ~u "
    "lr).")

# `validate._objective`: logsumexp ignores a shift common to every class (key)
CROSS_ENTROPY_SHIFT = Stated(
    "shift-invariant loss",
    "Your loss is cross-entropy over the loss input's classes (or keys), so a parameter that only shifts every class "
    "alike is frozen, whereas under another loss (MSE, BCE, a z-loss) it would train.")

# `onset.invariant_params`: e.g. a key bias before a softmax, a gain before a normaliser, a router before normalised
# top-1 weights (only locally)
LOSS_INVARIANT_PARAMETER = Stated(
    "loss-invariant parameter",
    "The loss is invariant to this parameter, so its gradient is zero up to rounding wherever defined (for a router "
    "before normalised top-1 weights only locally, since a finite move re-selects), and it is not stepped (no lr, eps, "
    "decay or beta clocks), since decay would shrink it and a scale-invariant step would make the rounding residue "
    "full-size.")

# a skewed per-seed law inflates the level (simulated up to 4x at 30 % CV); calibrated at the design's measured law
GAUSSIAN_GATE_SEEDS = Stated(
    "Gaussian gate seeds",
    "The conformance gate's per-seed coordinates are i.i.d. Gaussian across seeds and independent of the pilot, and "
    "each gated row's per-seed y = RMS^q is jointly Gaussian across widths, the approximation its significance levels "
    "rest on (RMS^q is positive); a skewed y whose spread shrinks with width inflates the decay bound's level "
    "(simulated: up to 4x at 30 % CV), so both levels are calibrated at the design's measured per-seed law before any "
    "gate seed.",
    consequence=("two_cone_level", "certified_rejection_level", "exact_law_level", "decay_contrast_null"))

# claims.DRIFT_LEVEL, claims.SIGN_TAIL_DOMINATION
GAUSSIAN_DRIFT_SEEDS = Stated(
    "Gaussian drift seeds",
    "The drift gate's compared seeds' latent finite losses (a diverged run's missing) are i.i.d. Gaussian and "
    "independent of the first seed, so each seed's contrast at a null point is positive with probability at most 1/2, "
    "independently; the losses are not Gaussian, so the significance level rests on this approximation.",
    consequence=("drift_level", "sign_tail_domination", "sign_reach_level"))

# `onset.gradient_free`
GRADIENT_CUT_PARAMETER = Stated(
    "gradient-cut parameter",
    "Every gradient path from the loss to this parameter is cut or passes something the loss is invariant to, so its "
    "gradient is zero only in exact arithmetic; it is not stepped (no lr, eps, decay or beta clocks; no step reads the "
    "float residue) and keeps its init.")

UNREACHED_PARAMETER = Stated(
    "unreached parameter",
    "No loss or returned tensor is computed from this parameter, so it gets no gradient and no rule, is left out of "
    "the optimizer, gets no multiplier and keeps the module's own init.")

# `UnitInit`: stored entries at unit scale, each use's multiplier carries its base gain a and unit scaling's op
# constants
UNIT_BASE_RATIOS = Stated(
    "unit base ratios",
    "Under unit scaling stored entries start at unit scale (the module's own init std unread), each use's forward "
    "multiplier carries its base gain a and unit scaling's op constants (computed at one sequence length and init law "
    "and fixed there), and one base lr, eps and weight decay serve every group, fixing the per-group base ratios (lr "
    "in effective-weight units proportional to a, eps to 1 / a) as a choice of O(1) constants, not derived.")

# measured on MKL AVX512 CPU kernels: a weight gradient over identical neurons broke at tile remainders
EXACT_COPIES = Stated(
    "bitwise copies",
    "Tensors computed from identical copies stay bitwise identical at every step, which needs every copy computed by "
    "the same operations in the same order: nondeterministic reduction order (GPU atomics), stochastic rounding or a "
    "kernel whose summation order depends on the copy's position makes them differ by ~u, a seed an unstable symmetric "
    "state amplifies, and kernels differ (on MKL AVX512 a weight gradient over identical neurons broke at tile "
    "remainders).")

# Seeded escape (`seeded`): the rounding seed and the saddle it grows from.
# for two summation orders an upper estimate
ROUNDING_POSITION = Stated(
    "uniform rounding position",
    "Each rounded result lies uniformly within its rounding interval with a log-uniform significand, and different "
    "operations' rounding errors are independent (for two summation orders an upper estimate).")

# `seeded.pair_path` checks the frozen path from the graph; the mode Hessian [[H_LL, C^T], [C, 0]] (`seeded.blocks`)
PAIR_SADDLE = Stated(
    "pair saddle",
    "Both factors are linear in their parameter, the right one also in its path input, and the path between them is "
    "frozen; the symmetric state is a fixed point whose unstable mode is the copies' zero-sum difference; both factors "
    "share beta1 and the decoupled decay lr wd; the base point escapes (x0 > (1 - beta0) lr0 wd0, a base-constant "
    "condition the theory leaves open, which the curvature's sign moves); the top singular pair of the cross block is "
    "aligned (LLN) and spread evenly over both factors' entries; and the second derivatives are task statistics, fixed "
    "in batch and duration.")

# its sign and size are task statistics: lambda's exponent is determined only where this block is at most the cross
# block
PATH_CURVATURE = Stated(
    "path curvature",
    "An op between the pair's factors that is nonlinear in its path input moves its Jacobian per step by at most that "
    "input's relative change (a second derivative O(1) at the input's trained scale; at an activation kink, a bounded "
    "input density there), and lambda's exponent is determined only where this block is at most the cross block.")

# What reads a parameter's declared gradient support (full, or a lookup's columns) rests on (`param_geometry`).
# `Primitive.gradient_support` reads no per-coordinate structural zeros; read by the entrywise batch law, range rows and
# compounding's onsets
DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE = Stated(
    "dense gradient support beyond the sample",
    "Every coordinate of the parameter's gradient (for a column lookup, of the columns it reads) receives signal on "
    "your data at every size beyond the base build: your inputs have no always-zero coordinate, no coordinate of what "
    "its applications pair it with is structurally zero (the input a weight or gain multiplies; for an offset such as "
    "a bias or a sink logit, the backward signal where it is added), and its outputs' downstream reads cover every "
    "coordinate; this is not derived.")
DENSE_GRADIENT_SUPPORT = Stated(
    "dense gradient support",
    "At init on the base build, no coordinate of a parameter's gradient (for a column lookup, of the columns its ids "
    "reach) is structurally zero: on inputs with no exactly zero entry, each is nonzero beyond its rounding at some "
    "seed.",
    check="dense_gradient_support",
    remainder=DENSE_GRADIENT_SUPPORT_BEYOND_SAMPLE)

# Compounding rounding bias of stored low-precision states (`compounding`).
# `ratchet_drift`, `flushed_fraction`
GAUSSIAN_GRADIENT_ENTRIES = Stated(
    "Gaussian gradient entries",
    "Each gradient entry is a centred Gaussian of the stated variance, independent across steps and across the "
    "entries one second-moment statistic adds.")

# `ratchet_path`
MEAN_FIELD_RATCHET = Stated(
    "mean-field ratchet",
    "Each entry's stored second moment follows its expected one-step rise from a grid point; its spread across entries "
    "of one variance and its off-grid mean are not modelled.")

# `update_bias`
GAUSSIAN_WEIGHTS = Stated(
    "Gaussian weight entries at init scale",
    "Weight entries are centred Gaussians at the rule's init RMS (the updates have not moved them off it).")

# noise in it dithers the rounding (`rounded_mean`)
STRUCTURED_STEP = Stated(
    "structured step",
    "An entry's step keeps its value and sign across steps, as a sign-like or normalised step of a steady gradient "
    "does, noise in it dithering the rounding.")

# `accumulation_path`
MEAN_FIELD_SUM = Stated(
    "mean-field sum",
    "A stored sum follows its expected realised increment at the spacing of its mean; its spread across entries of one "
    "increment law is not modelled.")

BUILT_DERIVATIVE_ORDER = Stated(
    "built gradients are first order",
    "The operating point has a nonzero first derivative along every built gradient path (built terms are first "
    "order).",
)

MOMENTUM_NONCANCELLATION = Stated(
    "momentum numerator noncancellation",
    "In a momentum-filtered gradient the numerator's leading exponent is the largest in its history: the leading "
    "coefficients of different steps do not cancel.",
)

# Cauchy-Schwarz bounds a kept index's sum, but operands typically share kept axes (batch)
PRODUCT_CHANGE_MOMENTS = Stated(
    "product change moments",
    "Each term of a product's change (da b, a db, da db) has mean square within constant factors of its factors' mean "
    "squares: no magnitude conspiracy between a change and what it multiplies (training correlates them, so this "
    "bounds the derived change) and no change concentrated where the other factor is small, as a gate can do (which "
    "makes the largest term attained); in a summed bilinear op whose operands share kept axes (batch), the mean over "
    "them is this premise.",
)

def per_op(family: str, op: str, statement: str, consequence: tuple[str, ...]) -> Stated:
    """A premise stated at op ``op`` (named `<family> at <op>`): the core keys its claims by ``family``
    (`claims.rests.by_family`)."""
    return Stated(f"{family} at {op}", statement, consequence=consequence, at=(op,), family=family)


def bounded_input_range(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation ``fn`` whose input entries the graph bounds at init (`primitives.base.entry_tail`,
    derived in Python, not in Lean); ``claims``: its forward, Lipschitz and backward claims
    (`primitives.act.range_claims`). The Lipschitz certificate refuses an M reaching the activation's overflow at the
    execution dtype; the exponents read no constant."""
    return per_op("bounded input range", op,
                  f"The input entries of each {fn} activation stay within a fixed bound |x| <= M at init and through "
                  "training.",
                  claims)


def positive_input_floor(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """A floored activation (``fn``, `Activation.floored`) whose input entries the graph bounds below by a positive
    constant, not derived (`primitives.base.entry_floor`, e.g. var + eps); ``claims``: its forward, Lipschitz and
    backward claims."""
    return per_op("positive input floor", op,
                  f"The input entries of each {fn} activation stay above a fixed positive floor at every size and "
                  "step.", claims)


def nonpositive_input(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation (``fn``) whose input the graph bounds above by 0 at every step
    (`primitives.base.entry_ceiling`, derived in Python, not in Lean) with O(1) mean square, but not below; ``claims``:
    its claims on a nonpositive input (`Activation.nonpositive`). The change's lower bound is not derived."""
    return per_op("nonpositive input", op,
                  f"The input entries of each {fn} activation stay <= 0 with order-1 mean square, and each entry of "
                  "its output gradient is independent of its input entry (no product with a function of the same entry "
                  "or softmax-like normalisation reaches the gradient).", claims)


def subgaussian_input(op: str, fn: str, claims: tuple[str, ...]) -> Stated:
    """An on-range activation (``fn``) whose input the graph derives sub-Gaussian at init but does not bound
    (`primitives.base.entry_tail`, derived in Python, not in Lean); ``claims`` as `bounded_input_range`'s. Its rules
    cite its sub-Gaussian claims (`primitives.act.subgaussian_claims`), whose premises this states: the MGF bounds,
    persisting through training, need i.i.d. zero-mean init weights (not orthogonal); typical values reach the
    expectation only past a width crossover set by v, not derived."""
    from .primitives.act import subgaussian_claims
    return per_op("sub-Gaussian input", op,
                  f"The input of each {fn} activation stays sub-Gaussian with an order-1 variance proxy at every size "
                  "and through training (i.i.d. zero-mean weight entries at init, not an orthogonal init), and each "
                  "output-gradient entry is independent of its input entry.", subgaussian_claims(fn))


def bounded_data(name: str) -> Stated:
    """A dense graph input's entries taken bounded, where an entry tail rests on it
    (`primitives.base.data_premises`); a sub-Gaussian law would not do."""
    return Stated(f"bounded data entries at {name}",
                  "The dense data input's entries are bounded by a fixed constant at every size (e.g. normalised "
                  "pixels, not Gaussian noise or heavy-tailed raw data). An on-range activation's input premise "
                  "downstream rests on it; a sub-Gaussian law would not do (a random linear map of it is not "
                  "sub-Gaussian at every size).", at=(name,))


# proved for Adam on one clock from 0 <= b1 < b2 < 1, eps > 0 (`adam_clock_bound`), and through the run's steps on the
# step clock (`adam_horizon_bound`); unbounded e.g. at b1^2 >= b2 past the run
MOVING_BETA_STEP_BOUND = Stated(
    "moving-beta step bound",
    "An optimizer whose step is sized by a running second moment keeps its step O(1) for the gradients your training "
    "produces when beta2 moves with the duration rules and beta1 differs from it (as a clock or a base value; equal "
    "betas need eps > 0 and a representable second moment). It is proved, given a representable second moment, over "
    "every gradient history for Adam on one clock from base betas 0 <= b1 < b2 < 1 with base eps > 0, and through the "
    "run's own steps when both betas run on the step clock from betas in [1/2, 1); elsewhere (b1^2 >= b2 past the "
    "run's steps, different clocks, b1 fixed, a warmup moving beta2 alone) the worst case can be unbounded.",
    special_cases=("adam_clock_bound", "adam_horizon_bound"),
)

# no eps floor discharges it (tests/test_representable_second_moment.py)
REPRESENTABLE_SECOND_MOMENT = Stated(
    "representable second moment",
    "The executed second-moment update tracks the exact one at your betas, eps and state dtype: g^2 does not underflow "
    "to zero and relative rounding does not stall it (b2 v + (1 - b2) g^2 rounding back to v); this is neither checked "
    "at execution nor derived, and no eps floor sqrt(tiny) / (1 - b2) discharges it.",
)

# `adam_horizon_bound` holds only through them; past them the step is unbounded when b2 <= b1^2
RUN_WITHIN_STEPS = Stated(
    "run within its declared steps",
    "Your run takes at most its declared D / B optimizer steps, with betas constant from its first step (no resumed or "
    "longer run, no betas changed within it); past them Adam's step is unbounded when b2 <= b1^2, and neither the "
    "schedule nor the rendered groups can check it.",
)

# implied by `attained step magnitude` (claim `attained_damping_floor`); exact iff s > 0 (`damping_floor_limit`)
NORMALISATION_FLOOR = Stated(
    "damped normalisation floor",
    "The buffer Y that Newton-Schulz normalises, through any linear filter (taps and tails such as MARS's correction), "
    "keeps ||Y||_F / (||Y||_F + eps) >= v0 with v0 bounded below; with eps = e c_n on Y's scale c_n this holds exactly "
    "when Y's relative Frobenius scale lim ||Y||_F / c_n is positive. It says nothing of the frame, filter or overlap "
    "premises.",
    consequence=("capture_frame",), special_cases=("damping_floor_limit",))

# else the change is an upper bound (docs/research/gain_cotangent_nondegeneracy.md); the step-one criterion tr(A B_x) >
# 0 is formalised only finitely (`entry_attainment_criterion`)
ATTAINED_STEP_MAGNITUDE = Stated(
    "attained step magnitude",
    "A damped or normalised update (Adam, sign, Muon) reaches its step bound: written over its normalisation basis "
    "(entries, a column's or row's norm, eigen- or singular-vector pairs), on elements carrying a fixed share of the "
    "input energy they act on, every damped quantity of the executed step (a post-moment's eps; Newton-Schulz's buffer "
    "at its Frobenius norm) is nonzero and not below a fixed share of its damping, its numerator keeps a fixed share "
    "of it, and a sign or normalised argument is not below a fixed share of its scale (no cancellation to zero); "
    "otherwise the derived change is an upper bound only. A normalised step (sphere, update RMS) has an exact total "
    "size but needs the same share.",
    consequence=("adam_step_bound",),
    special_cases=("entry_attainment_criterion", "damped_entry_share"),
    entails=((NORMALISATION_FLOOR, "attained_damping_floor"),))

# claim `weight_decay_equilibrium`, `decay_coherence_certificate`; not implied by unbiased noise, scale invariance under
# Adam, low rank or Gaussian init
DECAY_EQUILIBRIUM = Stated(
    "decay equilibrium",
    "Weight decay holds each weight at the radius its rule reads: the update's decay-weighted coherence K_a = (1 - "
    "a^2) R^2 / (eta U)^2, a = 1 - lr wd, is Theta(1) along every axis, equivalently E<W, u> / (R U) is O(sqrt(1 - "
    "a)). It is not implied by unbiased gradient noise, W-independent i.i.d. gradients with a nonzero mean, scale "
    "invariance under Adam, low update rank or Gaussian init, each of which admits K_a of order 1 / (1 - a) or 1 - a, "
    "and a small instantaneous |<W_t, u_t>| / (|W_t| |u_t|) is not the criterion.",
    consequence=("weight_decay_equilibrium",),
    special_cases=("decay_tangent_momentum",),
)

# decided, never stated: `parameterization.parameterize` records it on a rule (`Rule.decided`) where the step is
# `decay_tangent_momentum`'s
# raw gradients are tangent: K_a = (1 + a beta) / (1 - a beta) (`decay_tangent_momentum`)
DECAY_EQUILIBRIUM_TANGENT = Stated(
    "decay equilibrium on a scale-invariant weight",
    "The loss is exactly invariant to scaling this weight alone, in each copy, and its optimizer steps an unweighted "
    "one-pole linear filter m_t = beta m_{t-1} + c g_t (beta one of its betas in [0, 1), not weight-relative), so raw "
    "gradients are tangent and decay holds it at its equilibrium radius, K_a = (1 + a beta) / (1 - a beta) <= (1 + "
    "beta) / (1 - beta).",
)

# U is a fixed-point self-consistency: scale-invariant gradients scale like 1 / R
DECAY_STEP_STATIONARITY = Stated(
    "decay step stationarity",
    "A decayed weight's update size is stationary at its derived scale, at a constant lr over the decay's memory 1 / "
    "(lr wd), with 0 < lr wd < 1 at your base constants.",
)

# `sign_response_sum`; for activated coordinates covariance can misjudge coherence and its sign
CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE = Stated(
    "conditionally Gaussian update coherence",
    "A sign-like update's coherence is its actual sign response mu = E[x sign G] (P_sign = mu^-2), which equals the "
    "covariance count (P_sign = pi/2 P_eff) only for conditionally Gaussian coordinates: for activated ones (tanh, "
    "ReLU, exact GELU) covariance can call the action coherent when it is not, incoherent when it is, or give it the "
    "wrong sign. With gradient G = c x + R its order |mu| ~ |c| / sqrt(v) with sign mu = sign c holds uniformly over "
    "remainder laws if and only if each kernel h(t) = E sign(t + R) has h(0) = 0 and both h(t) and -h(-t) within "
    "constant multiples of min(1, t / sqrt v) for t > 0 (not proved), v being a variance scale only under a "
    "tail-energy bound.",
    consequence=("sign_response_sum", "sign_update_coherence"),
    special_cases=("sign_update_coherence", "gaussian_effective_positions"),
)


# claims.ALIGNED_UPDATE_ACTION; an unrelated input gives fan_in^1/2 (CLT) and overstated coefficients
UPDATE_INPUT_ALIGNMENT = Stated(
    "update-input alignment",
    "An aligned update (rank one, built from past inputs) acts on its tested input as on the inputs it was built from, "
    "so its action sums over fan-in coherently (gain fan-in); if the tested input is unrelated to the update's input "
    "side it sums like a CLT (gain fan-in^1/2) and the derived coefficients overstate the update's effect. At many "
    "tokens per step this needs its population pairing with the mass-weighted tested input to have a nonzero "
    "width-free limit; where that limit is zero the exponent depends on how the batch grows with width and the "
    "coefficient is undetermined.",
    consequence=("aligned_update_action", "aligned_readout_exponent"),
)

# decided, never stated (`Derivation.decided`): a tied update's copy difference read whole (`solve._tied_updates`);
# the tie is exact under `Core/Ties.lean`'s trusted hypotheses (`tied_trajectory`), the zero pairing not formalised
COPY_TIE_PAIRING = Stated(
    "tied update read whole",
    "The update of a parameter whose copies are an exact tie is identical across them in exact arithmetic, so its "
    "pairing with an operand's copy deviation is zero, which the copy pass reads at the whole update as an upper "
    "bound.",
)

# proved for independent terms (`sign_sum_second_moment`, `sign_sum_small_ball`, `sign_sum_coherent`); a joint-law
# assumption under dependence
TESTED_USE_NONCANCELLATION = Stated(
    "tested-use noncancellation",
    "With a common mean mu = E[x_j sign G_j] across the terms (P_sign = mu^-2, infinite at mu = 0), a sign-like "
    "update's action on a tested input of fan-in n with E x_j^2 = 1 has root second moment at least a fixed fraction "
    "of rms(U) rms(x) sqrt(n + n^2 / P_sign), and exceeds a fixed fraction of it with fixed probability, uniformly in "
    "width; not on every draw (independent Rademacher inputs at P_sign = infinity cancel with probability 1/2 at n = "
    "2). It is a premise on the joint law of activations, backward signals and any data-dependent mixing weights: "
    "under dependence it needs conditional independence or an aggregate covariance or fourth-moment certificate, and "
    "scalar marginals, P_sign and a nonzero aggregate gradient do not imply it.",
    special_cases=("sign_sum_second_moment", "sign_sum_small_ball", "sign_sum_coherent"),
)

# Stated per parameter by `solve._use_sum_stated`.
# `rules.param_activation` reads the mean's coherent part as one use's; the loss's share of positions
# (`solve.mean_shares`) rests on it
USE_SUM_NONCANCELLATION_BEYOND_SAMPLE = Stated(
    "use-sum noncancellation beyond the sample",
    "A parameter's gradient averaged over its uses per example (positions, broadcast copies; a count that grows or is "
    "not known not to) keeps a coherent part of a fixed fraction of one use's, at the base build, along the scaling "
    "axes and in training, so the uses' sum grows as the count; this is a premise on the mean, not on a nonzero sum, "
    "and a degenerate data law cancels it, so the derived step is a bound (the mean loss's share of the uses' "
    "positions rests on it too).")
USE_SUM_NONCANCELLATION = Stated(
    "use-sum noncancellation",
    "At init on the base build, on the declared data and loss, a parameter's gradient contributions from its uses "
    "within each example (positions, broadcast copies and ops, pooled) are positively aligned beyond sign-symmetric "
    "contributions: ||sum_u g_u||^2 / sum_u ||g_u||^2 exceeds its sign-flip null.",
    check="use_sum_noncancellation",
    remainder=USE_SUM_NONCANCELLATION_BEYOND_SAMPLE)

# `counts.positions_at`: capped by its count
USE_EFFECTIVE_POSITIONS = Stated(
    "use effective positions",
    "A parameter use whose positions are neither the sequence's, a fixed count, nor declared independent sums its "
    "weight gradient over the graph's declared P_eff positions, capped by its count (correlated positions in "
    "contiguous groups), which is not derived, so its batch and duration coherence rests on it.")

# `provenance.copy_sums`: exact for identical copies, else an upper bound on the gain
COMMON_PART_POSITIONS = Stated(
    "common part along a position axis",
    "A matrix use's weight gradient sums coherently over a growing prefix axis, the axis read as one position of its "
    "update: exact for identical copies, and for a bound an upper bound on the update's gain (a smaller lr than "
    "maximal).")

# `linear.span_rank`, claims.SIGN_UPDATE_COHERENCE; U's columns as independent Gaussian inputs is the P_eff hypothesis
SPAN_RANK_POSITIONS = Stated(
    "positions confined to a span",
    "A matrix use's inputs lie in the column span of the weight U producing them, so its gradient is exactly rank(U) "
    "rank-one terms and a sign step reads rank(U) positions, U's columns read as independent Gaussian inputs (the "
    "declared-positions premise).")

# `solve.mean_shares` derives no share here; off by their ratio where counts differ
USE_POSITIONS = Stated(
    "use positions",
    "A parameter's uses sit at as many positions per example as each loss input averages over (each its own mean), a "
    "share of the loss's positions that is not derived, so its gradient is read as the mean over its uses, off by "
    "their ratio where they differ.")

# use structures are computed in floats (`use_kernels._variance`)
USE_TRACE_ROUNDING = Stated(
    "use trace rounding",
    "A use trace tr(A B) (a gradient's variance over its uses) within 2^-48 of its absolute trace tr(|A| |B|) is read "
    "as a structural zero, since the use structures are computed in floats and a true variance that small is not told "
    "from their rounding.")


# claims.ROUTED_EFFECTIVE_POSITIONS; symmetry gives only E p_e = k / N; unbalanced selection is not modelled
BALANCED_EXPOSURE = Stated(
    "balanced exposure",
    "Given the realised selector, each member of a top-k selection (a router's expert, a selected key) is selected "
    "with probability k / N independently across positions (queries), so its gradient sums over 1 + Binomial(P - 1, k "
    "/ N) of them and a router's member sees exposure k / N. No shipped load balancer guarantees it (symmetry gives "
    "only E p_e = k / N); selectors that specialise by sequence or domain, or pick the same keys for every query, "
    "raise that count (up to P), and unbalanced selection, giving members different exposures, is not modelled.",
    consequence=("routed_effective_positions",))

# no rule reads the falling chance: its change rows are crossed (`route.selection_crossovers`)
ROUTED_SELECTION = Stated(
    "routed member selected every step",
    "Each member of a top-k route is selected at every step, which holds with probability 1 - (1 - k / N)^P under "
    "balanced exposure (between 1 - e^-c and min(1, c), c = P k / N); where c falls along an axis the member's "
    "expected change falls with it, which no rule reads.")

# `LIMITING_MEMBER_TAIL`'s delta and eta, read by `route.SelectionTail`
TAIL_SHORTFALL, TAIL_CHANCE = Fraction(1, 2), Fraction(1, 100)
LIMITING_MEMBER_TAIL = Stated(
    "limiting member tail",
    "A routed member's eps operand reads its base regime at every step of the run where every member's count at every "
    "step, Binomial(P, k / N) under balanced exposure, is at least (1 - delta) of its mean c = P k / N: by the "
    "Chernoff lower tail and a union over the N members and the run's T = D / B steps it fails with chance at most "
    "N T exp(-delta^2 c / 2), at most eta wherever c >= (2 / delta^2) ln(N T / eta) (delta = "
    f"{TAIL_SHORTFALL}, eta = {TAIL_CHANCE}, so c >= {2 / TAIL_SHORTFALL ** 2} ln({1 / TAIL_CHANCE} N T): stated, not "
    "derived), and never where k = N. Holding at every step at once, it covers a statistic carried over steps (a "
    "running moment). An eps transfers between two builds of the same counts over the same steps, else only where "
    "both lie there, each with the steps its trainer executes (floor or ceil of D / B; undeclared, a moved D / B with "
    "no declared rule, or a change of the tokens per step off the batch with one build's declared: refused). Coupled "
    "L2's operand g + lambda W is live on unselected members, with no law in c: it transfers only between builds of "
    "the same counts.")

# claims.ROUTED_EFFECTIVE_POSITIONS proves the count's law; this step is stated
ROUTED_SIGN_COHERENCE = Stated(
    "routed sign coherence",
    "A routed member's sign update has coherence Theta(1 / M) over the M = 1 + Binomial(P - 1, k / N) positions "
    "selecting it (widened by O(1) through a fixed positional window), which needs their sizes, each scaled by its "
    "routing weight, to differ by bounded factors: a router whose weight on the member concentrates on a few positions "
    "lowers the effective count below M.")

# `rules.update_gains` reads it whole as coherent: the triangle inequality over the k members
UNSPLIT_ROUTED_UPDATE = Stated(
    "unsplit routed update",
    "A routed member's update whose structure has no derived coherent / own split is read whole as coherent and summed "
    "aligned across the selected members by the route, an upper bound in exponent (the triangle inequality over the k "
    "members) approached at a rate not derived.")

# never stated: refused (`NotDerived`), the obligation recorded failed (`Derivation.decided`)
RESCALED_ROUTED_UPDATE = Stated(
    "rescaled routed update",
    "A routed member whose sign or aligned step is rescaled by a size of the whole step, on a route whose k or N "
    "grows, has a rescale that reads only the selected members' positions and so no derived bound on its routed "
    "change: its coefficients are refused.")

# claims.ROUTE_WEIGHTS_SPLIT proves its consequence for i.i.d. Gaussian values
ROUTER_OWN_DESCENT = Stated(
    "router's own descent",
    "At init, a route's weight change on member-private values takes its exponents from the router's own per-position "
    "descent step, the case that attains them: each member's change is one-signed across the selected members at "
    "comparable rates, and its pairing with the value contrast is a CLT sum over the value coordinates "
    "(coefficient-gradient independence); other router updates read these exponents as a bound or not at all.",
    consequence=("route_weights_split",))

# decided, never stated (`Derivation.decided`): the flip term's lower sides, which no rule reads
# the flip term's lower side, which no rule reads
ROUTE_CROSSING = Stated(
    "route crossing",
    "A step within the selection margin swaps the cutoff pair with probability bounded below, the flip term's lower "
    "side, which no rule reads.")

# the flip term's lower side, which no rule reads
EXPERT_CONTRAST = Stated(
    "expert contrast",
    "After a step, the members' Gram form is at least a positive lambda on zero-sum weights over the two member sets, "
    "the flip term's lower side, which no rule reads.")

# the cutoff gap's power modulus; after training beta needs a non-collapse certificate; a common part over-reads sigma
ROUTE_MARGIN = Stated(
    "route margin",
    "A step of RMS r re-selects a fraction min(1, (r / sigma)^beta) of a route's k selected members, sigma the "
    "ranking's forward scale and beta = Assumptions.route_margin_exponent (default 1, for Gaussian scores at init and "
    "a step of oscillation O(r); an RMS budget alone allows 2/3, after training beta needs a quantitative non-collapse "
    "certificate, and an analytic non-vanishing contrast can have no power modulus at all); a part common to the "
    "members makes sigma over-read.",
    consequence=("route_flip",))

# the routed output's maximality alone does not force it
ROUTER_MAXIMALITY = Stated(
    "router's own maximality",
    "A trained parameter upstream of a route's scores is sized by its own output's order-1 step, a choice the routed "
    "output's maximality alone does not force.")

# checked at init: a degenerate ranking is refused (`DegenerateInit`); training can collapse scores onto a boundary
BOUNDARY_AVOIDANCE = Stated(
    "boundary avoidance",
    "Trained route scores keep a positive selection margin almost surely: no two members tie at the cutoff. This is "
    "neither established nor refuted in general (training can collapse the scores onto a boundary); only at init is a "
    "ranking zero or identical across the members refused, and where two-scale selection is stated it would order such "
    "a tie but is not formalised.")

# partly checked from the graph, derivation and optimizer; false for a polar or Stiefel retraction, a spectral ball or
# an eigenbasis-rotated step
TWO_SCALE_SELECTION = Stated(
    "two-scale selection",
    "Where the ranking's init margin vanishes against its trained scale, selection at a fixed step is the "
    "lexicographic top-k of (coarse score, fresh readout) (of their negations through a decreasing map), a "
    "never-selected member keeping its init row and coarse score 0 (not formalised). This needs: the coarse and fresh "
    "fields converge jointly on every frozen selection history; the never-selected rows' init entries are i.i.d. "
    "Gaussian, independent of the rest; the optimizer's state and step stay 0 on a row with no gradient, up to a "
    "rescaling common to those rows (as a sphere retraction or decoupled weight decay applies); the router input's "
    "trained RMS is positive; the coarse cutoff is strict where a trained row ties; and the selection bias is equal "
    "across the members. Its lr -> 0 limit differs.",
    consequence=("route_two_scale",))

# each resonance is a codimension-one choice of base constants
RESONANT_BASE_CONSTANTS = Stated(
    "resonant base constants",
    "Your base constants avoid the resonances, each a codimension-one choice of base constants rather than of "
    "exponents, where route scores collapse: lr * wd != 1 under decoupled decay (1 - lr wd annihilates the scores' "
    "initial random component), no router lr at which a trained contrast is identically zero, and no base lr at which "
    "another trained component sends the stream the scores read to 0 (not formalised).")

# claims.SELECTED_RMS; with more positions at isotropic init the lr there is below its maximal one
POLAR_ROUTER_ROWS = Stated(
    "polar router rows",
    "A flat (Muon) update on a routed output is read on the selected members at its flat gain times sqrt(N / k), all "
    "its energy on them, an upper bound at every reading: attained at init while its positions per step are at most "
    "about min(fan_in, N) and in training while the routed inputs align with its row space; with more positions at "
    "isotropic init the router's lr there is below its maximal one, and a later gradient on the same rows can exceed "
    "the spread rows the grown part's backward reads.")

# the part along the output gradient an upper bound, the rest an uncorrelated sum
SUMMED_ROUTER_UPDATE = Stated(
    "summed router update",
    "A sign, aligned or flat router update keeps the init exponents of the router's own descent, its part along the "
    "output gradient read as an upper bound and the rest as an uncorrelated sum.")

# refused (`NotDerived`), recorded failed (`Derivation.decided`)
UNSPLIT_ROUTER_UPDATE = Stated(
    "unsplit router update",
    "A router with an independent, fractional or whole-step rescaled sign or aligned update over a growing k or N, "
    "or with a flat update producing the member dim without the carried selection, has no derived bound on its "
    "weights' change, so its coefficients are refused.")

FIXED_COUNT_ROUTER_UPDATE = Stated(
    "fixed-count router update",
    "A router with an independent, fractional or whole-step rescaled sign or aligned update selecting a fixed k of a "
    "fixed N members changes its weights at the coherent sum over k, the members' term up to a constant, which is "
    "attained only without cancellation.")

# marginal symmetry or pairwise independence alone does not preserve the capture law
JOINT_CAPTURE_INDEPENDENCE = Stated(
    "joint capture independence",
    "For a data-dependent selection or weighted sum (a delta-rule read's signed recurrent scores included), the "
    "weights and selected set are jointly independent of the values' centred part given its recorded common part, and "
    "an elementwise product's centred factors are jointly independent with width-uniform nondegenerate bounded fourth "
    "and operator moments; marginal symmetry or pairwise independence alone does not suffice.")


# stated by the softmax and attend primitives (docs/findings.md 2026-10-02 "Two unstated assumptions found by
# formalization")
# K_eff = Theta(keys) supports only the aggregate reading; claims.SOFTMAX_UNIFORM_INIT; training over a growing key
# count need not preserve it (findings 2026-11-10)
SPREAD_ATTENTION_BEYOND_SAMPLE = Stated(
    "spread attention beyond the sample",
    "Every attention weight stays within [a / keys, b / keys] for a, b > 0 fixed independently of the scaling axes (a "
    "bounded score range) at every size, row and step, and the output gradient is not concentrated on its mean (|v - "
    "mean(v) 1| >= eps |v|, eps fixed); K_eff = Theta(keys) alone supports only the aggregate reading. Training over a "
    "growing key count need not preserve it; with a sink the per-entry readings underestimate but the query and key "
    "lrs hold unless 1 - max p -> 0, and sharpness learned through q.k is not covered.",
    consequence=("softmax_derivative", "softmax_derivative_noncancellation", "softmax_uniform_init",
                 "sink_softmax_normalisation"),
    special_cases=("softmax_uniform_init",))
# the block softmaxes' spread premises (the pool and feature_softmax primitives): the weight bound every row of the op
# rests on (`solve._premises_by_rule`), and the derivative's, its conditional reading's (`positivity.READINGS`)
SPREAD_POOLING = Stated(
    "spread pooling",
    "Each of a pooling block's n live slots (finite logit) has weight within [a / n, b / n] for fixed a, b > 0, an "
    "exponent only along a growing block size.",
    consequence=("convex_mean_plus_noise", "block_softmax_weights"))
# then |J v| >= (a / n) |v - mean v|
SPREAD_POOLING_DERIVATIVE = Stated(
    "spread pooling derivative",
    "Each signal the pooling weights' derivative maps (the values, the logits' change, the positional bias's update) "
    "is not concentrated on its mean over the live slots (|v - mean v| >= eps |v|, eps fixed), which is not derived "
    "from the graph.",
    consequence=("block_softmax_derivative",))
SPREAD_MEMBERS = Stated(
    "spread feature softmax",
    "Each of a feature softmax's N weights is within [a / N, b / N] for fixed a, b > 0.",
    consequence=("block_softmax_weights",))
# then |J v| >= (a / N) |v - mean v|
SPREAD_MEMBERS_DERIVATIVE = Stated(
    "spread feature softmax derivative",
    "The feature softmax weights' backward signal is not concentrated on its mean over the N entries (|v - mean v| >= "
    "eps |v|, eps fixed), which is not derived from the graph.",
    consequence=("block_softmax_derivative",))
SPREAD_ATTENTION = Stated(
    "spread attention",
    "At init on the base build, the scores' variance over each sampled row's unmasked keys, averaged over the rows, is "
    "at most the predicted score mean square in expectation over the init draw (a one-sided bound over seeds at the "
    "check's level), and every unmasked score is finite.",
    check="spread_attention",
    remainder=SPREAD_ATTENTION_BEYOND_SAMPLE)

# aggregate spread gives no per-weight bound (`softmax_repeated_key_spread`); evidence only for equicorrelated tokens
# under a linear loss
KEY_COUNT_SCORE_RATE = Stated(
    "key-count score rate",
    "Along a growing key count, the lr of the parameters computing trained normalised exp-logits (softmax, pooling, "
    "Sinkhorn, depth read) is undetermined in general, since the true rate depends on your inputs' Gram and loss, "
    "which per-op exponents do not see, so the derived rate rests on the per-op reading of the logits' change. "
    "Aggregate spread gives no per-weight lower bound, and the rate is confirmed only for attention scores on "
    "equicorrelated tokens under a linear loss, the other normalisations following by the same structure.")

# not inferred from the optimizer; at finite horizon it can depend on the step-size constant
ALIGNED_HEAD_CHANGE = Stated(
    "aligned head change",
    "The leading trained attention-score change is shared across fixed heads, each head's own part staying at its init "
    "scale: a width-limit regime stated, not inferred from the optimizer, that at a finite horizon can depend on the "
    "O(1) step-size constant.")

# stated on every read of claims.ATTENTION_SCORE_SCALE_MOMENT (attend's score-value covariance, `Assumptions.across_overlaps`)
# `AttentionScale.attention_exact_moment_dominated` for bounded scores; Gaussian maps only under `Gaussian score moment
# regime`
SCORE_REMAINDER = Stated(
    "score remainder",
    "Attention's exact output has mean square at most a constant times its linearised bound sigma_v^2 (m + lambda P) "
    "(an upper bound), proved for scores within M <= M_0 on the attended keys for every draw with M^4 P^1/2 <= K (m + "
    "lambda P), and for Gaussian maps only under the Gaussian score moment regime.",
    consequence=("attention_score_scale_moment",))

# the conditional rows of claims.ATTENTION_SCORE_SCALE_MOMENT's reading (`positivity.ATTAINS`)
# claims.attention_score_scale_moment (4) gives the linearised output's lower bound
ATTAINED_SCORE_SCALE = Stated(
    "attained score scale",
    "An attention output read through its overlap has mean square at least a constant times sigma_v^2 (m + lambda P), "
    "uniformly along the ray: the exact output's softmax remainder stays below a fixed fraction of the linearised "
    "output's root mean square, and the common part m and overlap P do not fall below their read scales.",
    consequence=("attention_score_scale_moment",))

# the bounded-score Lean theorem supplies no Gaussian tail bound; rare concentrated rows can dominate otherwise
GAUSSIAN_SCORE_MOMENT_REGIME = Stated(
    "Gaussian score moment regime",
    "The query, key and value weights are fresh i.i.d. Gaussian, independent of the exactly normed shared input, with "
    "score variance lambda <= s_0 for an s_0 fixed along the ray and head_dim > 32 s_0 eventually; growing head_dim or "
    "vanishing lambda can satisfy it eventually, a fixed small head_dim at nonvanishing lambda need not, and without "
    "it the overlap read can be false (rare concentrated rows can dominate the mean square).")

# no bound uniform over H heads holds: the max score grows like ln(H) / sqrt(d) at init
HEAD_AVERAGED_SCORES = Stated(
    "head-averaged scores",
    "With a growing retained score axis (heads, positions) at a fixed contracted size, scores, score changes and head "
    "shares matter only through their averages (mean squares) along it, which converge at a fixed step count (shown "
    "for canonical-rate SGD, not formalised; other optimizers stated); no bound uniform along the axis holds (the max "
    "score over H heads grows like ln(H) / sqrt(d) at init), and no per-head softmax constant is uniform.")

# Daleckii-Krein divided differences for a spectral step; not exact at a fixed number of uses
FIRST_STEP_COHERENCE_RATIOS = Stated(
    "first-step coherence ratios",
    "The first-step coherence factors read ratios of random quadratic forms (gamma^2 / w, the Wishart anisotropy) as "
    "ratios of their expectations, and a spectral step's response through its divided differences: not proved, and not "
    "exact at a fixed number of uses.",
    consequence=("step_function_space_coherent", "readout_coherence"))


# stated by the concat primitive (its training backward)
# stated where `solve._concat_built` does not decide those slices
INPUT_PROPORTIONAL_UPDATE = Stated(
    "input-proportional consumer update",
    "A feature concatenation's part gradient in training is the slice its readers' updates build (stated where the "
    "engine does not decide those slices).")


# stated by `Concat.upstream_stated` (the concat's backward at any gradient scale)
# a reader passing the axis through leaves each slice to the downstream rows' gradients
CONTRACTED_CONCAT_AXIS = Stated(
    "contracted concat axis",
    "Every reader of a feature concatenation contracts the joined axis against a weight, so each part's gradient slice "
    "is read from the whole gradient; a reader passing the axis through (a position-wise op, a matrix over another "
    "axis) would leave each slice to the downstream rows' gradients, which can differ by any power.")

# stated by `parameterize` for training scales on a graph with a positions axis
# grown with B the lr counts B^1/2 twice (`effective_positions.collisions`)
PER_TOKEN_POSITIONS = Stated(
    "per-token positions",
    "The graph's declared positions (the sign step's P_eff) do not grow with the tokens per step B: grown with B, the "
    "lr would count B^1/2 twice (lr ~ B where sqrt(B) holds), and P_eff's own dependence on B need not be a power.")

# stated by `update_norms.UnitRMS(by="shape")` over an inner with no shape-fixed RMS (`Transform.full_rank_rms` None)
# `Transform.full_rank`; the transform does not execute
NOMINAL_SHAPE_RMS = Stated(
    "nominal shape RMS",
    "A shape-matched update RMS over a step whose RMS the shape does not fix reads the inner step at its full-rank "
    "entry scale, a reading no executed step realises (the transform does not execute).")

LOADED_SAMPLING_SDS = 3     # an axis's two-sided false-refusal level, in standard deviations, for a table's RMS drift
# per comparison (an axis's pair and third build): Bonferroni over the two keeps the axis's level
LOADED_COMPARISON_SDS = NormalDist().inv_cdf(1 - NormalDist().cdf(-LOADED_SAMPLING_SDS) / 2)

# stated by the bias and add primitives
SHIFTED_ZEROS = Stated(
    "shifted zero weights",
    "A bias or unrestricted summand added to attention weights that are zero outside their visible keys makes them "
    "nonzero at the hidden keys, so every key counts as visible (an upper bound while a bias is still at its zero "
    "init).")

# stated by the offset and scale primitives
# a Gaussian-entry band: a drift inside it passes (across a factor-2 pair up to 3 base entries at width^-1); three
# builds do not determine the laws
LOADED_TABLE_ENTRIES = Stated(
    "loaded table entries",
    "Each fixed table read from the module's buffer (its shape may grow with a scaling axis) has order-1 entries at "
    f"every scale: at the pair and third builds its RMS is within {LOADED_COMPARISON_SDS:.2f} sampling sds of the base "
    "build's (sds of Gaussian entries), a band a drift inside the noise passes (across a factor-2 pair a width^-1 "
    "drift up to 3 base entries), and three builds do not determine these laws.")


# The lower side of the rule of a divisor D = sqrt(m + eps) or max(sqrt(m), eps) (`primitives.norm.through_floor`),
# stated per op where a consumer reads that side (`primitives.base.floor_read`); the eps crossovers
# (`solve._eps_crossovers`) place where the branch the rule reads ends. Output: the attenuation A = m / D^2 <=
# min(1, m / eps) is an upper bound under every row law, attained iff E A ~ min(1, E m / eps), which E m does not give.
# Gradient: the backward (u_perp + rho u_par) / D read at E m is no upper bound under the rows' joint law of (u, m).
_FLOOR_OUTPUT = ("The floored norm's attenuation A = m / D^2, read on the branch E m selects at the base build, is "
                 "attained, not only an upper bound: a share of its rows, bounded below along the scaling axes, keeps "
                 "its normalising second moment m at least a constant times E m")
_FLOOR_GRADIENT = ("The floored norm's input gradient has the order read at its mean normalising moment (at eps on "
                   "the floor-bound branch): E[(|u_perp|^2 + rho^2 |u_par|^2) / (m + eps)] ~ E|u|^2 / (E m + eps), "
                   "rho = eps / (m + eps), so rows of small moment do not dominate it")
FLOOR_SIDES = ("output", "gradient")


def floor_attained(side: str, name: str) -> Stated:
    """What reading op ``name``'s floored divisor on ``side`` (`FLOOR_SIDES`) as attained rests on at init; its
    `Stated.remainder`: in training."""
    init, training = ", at init.", ", at every training step."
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


# where a base value's premise is read (`validate.premise_readings`): nothing past these builds or past init is shown
_AT_BOTH_BUILDS = ("read at init at the base build and at the build applying it (there the value moved by its derived "
                   "exponent), on the inputs read; it places this crossover's location only, and nothing past those "
                   "builds or past init is shown")


def sinkhorn_logits_bounded(name: str, premises: list) -> Stated:
    """What placing ``name``'s crossover location from a multi-stream residual's mean rests on
    (`primitives.stream.Stream.base_value`): each mixing's logits within its derived bound H*, where the stream's mean
    keeps at least 1/2 of its start's mean square (claims.STREAM_MEAN_RETENTION, claims.SINKHORN_ROW_DEFECT)."""
    bounds = ", ".join(f"{p.source} (H* = {p.bound:.6g})" for p in premises)
    return Stated("sinkhorn logits within the retention bound",
                  f"Every executed mixing logit Z of {bounds} has |Z| <= H*, the edge of the range where the spread "
                  "invariant holds and the stream's mean keeps at least half its start's mean square over the base "
                  "build's blocks, so the stream's base value is at least its start's times sqrt(1/2), held as "
                  f"executed, {_AT_BOTH_BUILDS}.", at=(name,), check=SINKHORN_RANGE_CHECK)


def pool_output_floored(name: str, premises: list) -> Stated:
    """What placing ``name``'s crossover location from a softmax pool's lower base value rests on
    (`primitives.pool.Pool.base_value`): its executed output's RMS. claims.POOLED_BASE_LOWER bounds a population moment
    over Gaussian logit-map entries, which no sampled input RMS certifies for the executed weights."""
    from .primitives.pool import LOGIT_SHARE
    floors = ", ".join(f"{p.source} (RMS >= {p.bound:.6g})" for p in premises)
    return Stated("pool output at its premised base value",
                  f"The executed pooled outputs {floors} have RMS at least the lower base value read, a population "
                  f"moment bound for values and logits keeping a share {LOGIT_SHARE:g} of their base RMS under "
                  "Gaussian logit-map entries (under another init law only this check confirms it) that no sampled "
                  f"input RMS certifies for the executed weights, {_AT_BOTH_BUILDS}.",
                  at=(name,), check=POOL_OUTPUT_CHECK)


DIVISOR_ROWS_AT_BUILD = Stated(
    "divisor rows above eps at the build",
    "Every row of a floored divisor without a derived crossover has its normalising moment above eps at init on your "
    "module and example inputs at the build, which puts it on its eps-free base branch there; rows after an update, in "
    "training mode or on unseen inputs are not read.",
    check="divisor_rows")


def floor_rows_above_eps(name: str, sources: list[str]) -> Stated:
    """What placing ``name``'s crossover location from its ``sources``' (floored norms upstream) output base values
    rests on (`primitives.base.Base.lower`): no exponent reads it. Read at init at the build applying it."""
    return Stated("upstream floored rows above eps",
                  f"Every row of {', '.join(sources)} has its normalising second moment above its eps at the trace and "
                  "target sizes, so each row's attenuation is at least 1/2 (a clamp's 1) and their output base value, "
                  "else only an upper bound, bounds it from below too; it places this crossover's location only, read "
                  "at init at the build applying it on the inputs read, and nothing past them or past init is shown.",
                  at=(name,), check=FLOOR_ROWS_CHECK)


def floor_branch(name: str, bound: bool, bases: str) -> Stated:
    """The side of its floor ``name``'s mean base moment is read on (`primitives.base.floor_bound`), stated where the
    branches' exponents differ (`floor_read`); ``bases``: what it is read from (the data's scale, init constants and
    other base constants left at 1)."""
    side, branch = ("at most", "floor-bound") if bound else ("above", "eps-free")
    return Stated("floored divisor base branch",
                  f"At the base build, the mean of its rows' normalising second moment is {side} its epsilon, read "
                  f"from {bases} with the data's scale, the init constants and every other base constant the rules "
                  f"leave open at 1, so the rules read the {branch} branch, whose exponents differ from the other's "
                  "along the axes the moment moves on, up to its recorded crossover (past it undetermined).",
                  at=(name,), check="floor_branch")


# What reading a floored normaliser as a scale symmetry rests on (`primitives.norm.Norm.exactly_scale_free`).
# an added eps passes the share rho = eps / (m + eps) of a rescaling; the reading takes rho = 0
NORM_EPS_NEGLIGIBLE = Stated(
    "norm eps negligible",
    "On every row this reading uses, at init and in training, a normaliser's eps is negligible beside its normalising "
    "second moment m (an added eps passes the share eps / (m + eps) of a rescaling of its input, which the reading "
    "takes as 0; a clamp is degree 0 only on rows strictly above it).")
# The TP limit's reading of a normaliser over a fixed statistic (`norm._tail_guard`): d > 4 is checked, this is the rest
# keeps E ||x||^-2 and its particle estimate finite at the checked d > 4 (d > 8 under a gradient-linear step)
NORMALISER_TAIL = Stated(
    "normaliser input tail",
    "A normaliser over a fixed statistic of d free entries with no eps in the width limit (eps zero or outgrown) has "
    "an input law with bounded density near zero, not checked from the particles, so its leading gradient's mean "
    "square and its particle estimate are finite at the checked d > 4 (d > 8 under a step linear in the gradient); a "
    "lower order's order-k derivative term needs d > 2k and d > 4k, unchecked.")
# `Act.vanishing_order` reads the certified zero set (`vanish`) on inputs in [-8, 8] only: none there reads as
# infinite, one simple zero at 0 as its input's order; a zero or decay toward 0 beyond adds the input's mass there
ACT_ZEROS_IN_RANGE = Stated(
    "activation zeros in range",
    "The input law puts negligible mass where an activation has a zero or decays toward 0 outside inputs in [-8, 8] "
    "(in its input units; sigmoid, exp and softplus below -8), which is not checked: the activation's vanishing order "
    "is read from its certified zero set on [-8, 8] alone.")
# `norm._tail_guard` where the limit keeps eps (a statistic of width order 0) and the input's order is at most the threshold
# eps bounds its derivatives (||DF|| <= eps^-1/2); not derived
FIXED_EPS_PARTICLES = Stated(
    "fixed-eps particles",
    "A normaliser over a fixed statistic whose rows are particles, at width order 0, keeps its executed eps in the "
    "limit, so its pulled-back gradient's moments are finite (bounded only by eps^-p E A^p / (E Z)^p where its input's "
    "vanishing order is at most 4, 8 under a step linear in the gradient, or underived); its particle error is not "
    "bounded, and this is not derived.")
# `norm._clamped_l2` where the clamp's branch reads an input whose particle noise the tape does not track
# a smooth density of ||x0|| and a centred error do not imply it
CLAMP_BRANCH_PARTICLES = Stated(
    "clamp branch particles",
    "An L2 clamp x / max(||x||, eps), eps > 0, deciding each row's branch on an input with untracked particle error "
    "has its Jacobian jumps on the rows that error carries across the threshold add an effect of O(1 / V), as a smooth "
    "map's particle bias, to what is read; this is not derived, and a smooth density of ||x0|| with a centred error of "
    "RMS O(V^-1/2) does not imply it.")

# `DeltaRule.radial_inputs`: which delta-rule positions may be degenerate, and why some inputs stay readable there
# then a change of v, a decay or beta moves o_t by O(|o_t|) on the normaliser's positions
DELTA_RULE_ROWS = Stated(
    "delta-rule output rows",
    "The delta rule's output at position t vanishes with order at least min(t + 1, dk, dv) (its query, key and value "
    "rows having bounded densities near the zero set), its value matrix of t + 1 <= dv rows is injective almost surely "
    "with finite moments E sigma_min^-p of its smallest singular value, its decay is bounded away from 0 and beta has "
    "finite inverse moments, so on positions of order at most the normaliser's threshold a change of the values, a "
    "per-head decay or beta moves the output by O(|o_t|).")

# a group of one entry is a declared count, read as zero
FIXED_NORM_GROUP_ENTRIES = Stated(
    "fixed norm group entries",
    "A norm statistic over a fixed group whose extent the graph does not declare has at least two entries per group "
    "(three when centred), so its backward keeps a tangential part and the change through it is attained.")

# a straddling entry moves by ~2e-9; in float32 log1p(e^20) rounds to 20.0
SOFTPLUS_RARE_STRADDLE = Stated(
    "rare threshold straddles",
    "The expected fraction of a softplus input's entries whose step crosses torch's threshold 20 is of the order of "
    "the change's mean square, each straddling entry moving by up to log(1 + e^-20) ~ 2e-9; with an unbounded input "
    "entries straddle with positive probability at every size, so where the change's exponent is negative this floor "
    "is dropped as an approximation (the jump exists only over the reals and in float64).",
    consequence=("act_softplus_lipschitz",))

# at alpha = 1 the transport bound follows (`ngpt_transport_local`); refuted asymptotically for a constructed activation
# and inputs at widths ~1e190 (findings 2026-11-18)
NORMALIZED_STREAM_TRANSPORT = Stated(
    "normalised-stream transport",
    "On every normalised residual, at every interpolation point of a fixed number of optimizer steps (init included) "
    "and at the streams the training inputs execute, every stream Jacobian between layers, restricted to the tangent "
    "spaces, has operator norm at most K (else the block composition's Lipschitz constant), the block average (not the "
    "minimum) of K_l Lambda_l (a branch's Lipschitz constant times its floored normaliser's local constant) is at most "
    "K, and every pre-normalisation sum has RMS at least 1 / K, where K is free of depth at each fixed width with high "
    "probability over the init, uniformly over a bounded range of the base lr, and grows at most subpolynomially in "
    "width. It can fail polynomially in width over the whole sphere for activations whose derivative grows "
    "polynomially, is refuted in training only asymptotically (one Adam step, a specific smooth activation, nearly "
    "equal inputs, widths far past any practical one), and the engine enforces none of these restrictions.",
    special_cases=("ngpt_transport_local",))

# `normalized_residual_forward_lower` reads width before depth
INIT_STREAM_BRANCH_ORTHOGONALITY = Stated(
    "init stream/branch orthogonality",
    "A normalised residual's stream and branch are read at their width-limit cross moment 0 at init (width before "
    "depth): at width n it is O(n^-1/2) per layer, so at a fixed width a deep enough stack can break the depth-uniform "
    "lower bound on the stream.")

# silu, gelu, hardswish, hardsigmoid pair phi(z) with phi(-z); discharged by a law-preserving slice flip
# (`measurable.symmetric_input`)
SYMMETRIC_ACT_INPUT = Stated(
    "symmetric activation input",
    "Each activation's pre-activation is symmetric at init (z and -z alike in law), so a skewed or shifted input (a "
    "bias, a mean) can put its output or gradient below the bounds read; relu6's also reads a centred Gaussian's E z^4 "
    "= 3 v^2.",
    consequence=("act_hardsigmoid_forward",))

# `noncancel_sum`
NONCANCELLING_CHANGE_TERMS = Stated(
    "change terms not anticorrelated",
    "The terms a sum's or a product's change adds (one input's change beside another's, a factor's change times the "
    "other factor, their second-order product) are pairwise nonnegatively correlated, so each is attained; a tie "
    "between anticorrelated terms can cancel below it.")

# the conditional rows of the delta rule's memory sums and gradient paths (claims.recurrence, `positivity.ATTAINS`)
# claims.delta_rule_readout_moment, claims.delta_rule_state_bound
ATTAINED_MEMORY_SUM = Stated(
    "attained memory sum",
    "A delta rule's sums over its memory positions reach their read scale up to a constant, uniformly along the ray: "
    "the read sum (and the value gradient's) its Cauchy-Schwarz bound where read aligned and its CLT second moment "
    "where read uncorrelated, and the state its bound b min(t, 1 / (1 - a)), its writes over the effective memory not "
    "cancelling below the reading.",
    consequence=("delta_rule_readout_moment", "delta_rule_state_bound"))

# the gate's slope is at least 5 e^-5 / 11 on [-2, 2]
ATTAINED_GATE_CHANGE = Stated(
    "attained gate change",
    "A decay gate's change exp(-5 sigmoid(x + dx)) - exp(-5 sigmoid(x)) reaches its Lipschitz bound up to a constant, "
    "uniformly along the ray: a fixed fraction of the input change's mean square sits on entries where x and x + dx "
    "both lie in [-2, 2], where the gate's slope is at least 5 e^-5 / 11.",
    consequence=("act_lipschitz",))

# act_bounded_decay_backward_lower; an input on the gate's cap (x <= -19) passes no gradient
ATTAINED_GATE_GRADIENT = Stated(
    "attained gate gradient",
    "A decay gate's input has mean square at most 1 and its incoming gradient is independent of the input, so its "
    "backward reaches the incoming gradient's order; an O(1) input on the gate's cap (x <= -19) passes no gradient.",
    consequence=("act_bounded_decay_backward_lower",))

# claims.delta_rule_backward_key / _beta / _decay bound them above
ATTAINED_SCAN_GRADIENT = Stated(
    "attained scan gradient",
    "A delta rule's key, write-strength and decay gradients reach, up to a constant, the larger of their write- and "
    "erasure-path readings, neither path cancelling below its read channel sums nor, with erasure, the two paths "
    "cancelling each other.",
    consequence=("delta_rule_backward_key", "delta_rule_backward_beta", "delta_rule_backward_decay"))

# centring multiplies the expected mean square by 1 - 1/n (`layer_norm_backward_lower_init`)
LAYER_NORM_UNCORRELATED = Stated(
    "LayerNorm uncorrelated coordinates",
    "A LayerNorm input's feature coordinates are uncorrelated, sum_{i != j} E[x_i x_j] = 0, so centring multiplies its "
    "expected mean square by 1 - 1/n; a common mean or correlations, including those an earlier LayerNorm creates, "
    "break it, and the first-step rule reads this expected mean square as concentrated (O(1 / sqrt n) at fixed width).",
    consequence=("centred_mean_square",))

# Stated by every non-centred norm (`primitives.norm.Norm`), read by its backward rule.
# proved only at init in a Gaussian Tensor Program's width limit (algebraic core `radial_share_bound`); measured in
# tests/test_transpose_bounds.py
BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE = Stated(
    "bounded radial share beyond the sample",
    "Each norm's output gradient keeps its radial share below a constant c < 1 along the scaling axes and in training, "
    "so the input gradient is the output gradient times the gain over the divisor; a consumer reading the output's "
    "magnitude at a higher order than its direction (a loss on it, or a backward built from its own forward output) "
    "breaks this, an over-estimate, and at init only the algebraic core of the width-limit bound is proved.")
# `rules.update_gains`; not derived where a fan sets the rank
FIRST_STEP_ROW_SPACE = Stated(
    "first step row space",
    "A first step running another rank than its rules read acts on the measured inputs with the update's gain at that "
    "rank, exact where those inputs lie in the first update's row space (its rank set by the rows per step, at most "
    "the fans), as the first step's own inputs do; not derived where a fan sets it.")
# nu = the other rows' overlaps over the own terms; fails once B T reaches a growing fan
FIRST_STEP_ALIGNMENT = Stated(
    "first-step alignment",
    "An aligned or sign-coherent first update of a matrix with growing fan-in, a sum over the step's rows, acts on its "
    "own inputs with the gain its rules read to within sqrt(1 + nu), nu the other rows' overlaps over the own terms, "
    "and that factor's exponent stays within the conformance allowance; it fails where the rows per step reach a "
    "growing fan, and the rows' weights (output gradients) are read as incoherent.",
    check="first_step_alignment")
# a sphere's radial excess is derived (`validate._update_checks`)
SMALL_POLAR_RETRACTION = Stated(
    "small polar retraction",
    "A first step retracted onto a Stiefel manifold moves the weight no farther than the step itself, within the "
    "conformance allowance: the polar map's excess over the step, second order in the step over the radius, is not "
    "derived.")
BOUNDED_RADIAL_SHARE = Stated(
    "bounded radial share",
    "At init, on the statistics sampled at the base build, each norm's output gradient times its gain is not radial: "
    "its part orthogonal to the normalised input exceeds the rounding floor.",
    check="bounded_radial_share",
    remainder=BOUNDED_RADIAL_SHARE_BEYOND_SAMPLE)

# `layer_norm_backward` annihilates the constant part and shrinks the output's by eps / (ms + eps)
BOUNDED_CENTRED_SHARE = Stated(
    "bounded centred share",
    "A centred norm's output gradient keeps its share in the span of the constant vector and the normalised output "
    "below a constant c < 1, so the input gradient is it over the centred input's divisor; a consumer summing or "
    "averaging the output over the centred entries, or reading its magnitude (a loss on it), breaks this, an "
    "over-estimate.")

# for centred entries an upper bound: its stagnation size (`breaks`) is early there
SHARED_BATCH_MEAN = Stated(
    "shared batch mean",
    "A batch-statistics norm's input entries of one feature share a nonzero mean across examples and positions, so "
    "their sum is aligned; for centred entries this is an upper bound, so its rounding stagnation size is early there.")

# O(1/B) cross-example covariances are dropped
BATCH_COUPLED_STATISTICS = Stated(
    "batch-coupled statistics",
    "A norm's batch statistic couples the examples, so width and depth rules read a fixed batch whose backward's "
    "batch-mean and radial parts stay below a fixed fraction of the gradient, and batch and duration rules read the "
    "step as a mean of B per-example gradients, keeping its leading order in B and dropping the O(1/B) cross-example "
    "covariances and the O(1/(B positions)) shift of the loss.")

# each example's scores read every other at O(1): batch and duration rules are not derived
IN_BATCH_SCORES = Stated(
    "in-batch scores",
    "A contraction across the batch (e.g. in-batch contrastive logits) reads the batch's examples as the positions of "
    "one sequence at the traced batch size, so width and depth rules hold at a fixed batch, while batch and duration "
    "rules, which read the step as a mean of independent per-example gradients, are not derived.")


# stated by `precision.accumulation`
# Connolly-Higham-Mary Model 4.7 (docs/papers/higham_mary.md)
MEAN_INDEPENDENT_ROUNDING = Stated(
    "mean-independent rounding",
    "Round-to-nearest accumulation errors have zero mean given the earlier ones and the operands, a model for a "
    "deterministic rounding, false for repeated terms and once terms fall below half the spacing at the partial sum "
    "(stagnation).")

# true when the terms' products E[x_i x_l] are nonnegative
BOUNDED_PARTIAL_SUMS = Stated(
    "bounded partial sums",
    "Every partial sum of a recursively computed sum has second moment at most the whole sum's (true in any order "
    "when the terms' uncentred products E[x_i x_l] are nonnegative), the computed partial sums being read as the "
    "exact ones, to first order in u K.")

# exact for a weight at a Gaussian init
GAUSSIAN_ENTRIES = Stated(
    "gaussian entries",
    "A stored tensor's entries are i.i.d. Gaussian at its RMS, rounded to its format (exact for a weight at a Gaussian "
    "init).")
# an upper bound at init: its stagnation size (`breaks`) is early there
TRAINED_GAIN_READING = Stated(
    "trained gain reading",
    "A sum's gain |result| / |term| is read at the derivation's trained scales or training gradients, where training "
    "has made it as coherent as it gets: an upper bound at init, so its rounding stagnation size is early there.")

# `param_geometry.LOOKUP_ENCODINGS`, `vocabulary.read_share`; Zipf frequencies are allowed, as long as fixed
FIXED_ID_LAW = Stated(
    "fixed id law",
    "Every size in the sweep trains on the same tokenizer and data mix, so each lookup row's token frequency is the "
    "same at every size.",
    check="fixed_id_law")

# below one hit within the memory a row's drift grows linearly with the batch
ROW_MEMORY = Stated(
    "row memory",
    "Every lookup row the data reads is hit many times within the memory of the statistic normalising its step and "
    "within the run, at every swept batch: batch x sequence length x p / (1 - beta) >> 1 and training tokens x p >> 1, "
    "p the least-read row's frequency and beta Adam's beta2 or Lion's or Muon's momentum (plain SGD has no such term); "
    "below one hit a row's drift grows linearly with the batch.",
    check="row_memory")

# below one hit a read entry falls like 1 / batch, not 1 / sqrt(batch)
ROW_STEP_HITS = Stated(
    "row step hits",
    "Every lookup row the data reads is hit many times in each step, batch x sequence length x p >> 1 for the "
    "least-read row's frequency p at every swept batch, so a read row's stored gradient is a mean over its hits; below "
    "one hit a read entry falls like 1 / batch, not 1 / sqrt(batch).",
    check="row_step_hits")

UNIFORM_GROWTH = Stated(
    "uniform id growth",
    "Where the vocabulary grows along the sweep, token ids stay uniform over it, so a row's share of them falls as "
    "1 / vocabulary (Zipf ids with s >= 1 would keep the top row's share fixed).")

# an enumerated map (`graph.IdMap`) is exact at the traced builds, replayed elsewhere
WINDOW_IDS = Stated(
    "window ids",
    "A lookup at ids computed from the token ids (e.g. a shifted window) reads them independently of the other "
    "lookups' ids, an enumerated id map being exact at the traced builds, replayed elsewhere, its buffers held fixed "
    "in training and each reached row read at a 1 / rows share.")

# refused where a map of the tokens alone reaches rows growing slower than its table
SPREAD_IDS = Stated(
    "spread ids",
    "Computed ids that are not enumerated (several positions, e.g. an n-gram hash; a map reading other values; tokens "
    "no table reads) spread over a number of rows proportional to the table.")


# the first-step constants' model of the data (`DataLaw`)
INDEPENDENT_TOKENS = Stated(
    "independent tokens and targets",
    "Token inputs are i.i.d. over positions and targets independent of the inputs (the first-step constants' model of "
    "the data), which is only approximate for text, whose next token depends on its context.")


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

def desideratum_members(open_members, failed) -> dict[str, tuple[str, ...]]:
    """`Stated.at` and `Stated.reasons` of a desideratum: its members not shown to hold (`solve._decide_desiderata`),
    then those the derived point violates, each given that reason."""
    return {"at": (*sorted(open_members), *sorted(failed)),
            "reasons": tuple(f"{name} failed" for name in sorted(failed))}


def nondegenerate_reads(open_reads, failed) -> Stated:
    """Enforced reads not shown nondegenerate (open: `solve._decide_desiderata`) or found vanishing (failed); an op's
    own O(1) scale: `rules._regime`. Not derived."""
    return Stated(
        "nondegenerate reads",
        "Each input an op reads against an order-1 scale of its own (an activation's knee, a softmax's temperature, a "
        "norm's eps) has trained scale of order 1, so the op is not linearised in training.",
        **desideratum_members(open_reads, failed))


def non_lazy_tensors(open_names, failed) -> Stated:
    """Tensors not shown non-lazy (open: `solve._decide_desiderata`) or `Derivation.lazy` (failed). Not derived."""
    return Stated(
        "non-lazy tensors",
        "Each tensor changes under its own parameters' updates at least as much as its init scale (the layer is not "
        "linear in its parameters).", **desideratum_members(open_names, failed))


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
        (uniform attention) the output is then ~ T^(-beta/2) of the value scale; their change is read the same way (`VALUE_CHANGE_COHERENCE`). See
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
        graph's structure by `derive` (`provenance.coherent_reads`; an undecided sum coherent,
        `provenance.UNDECIDED_SUMS`); a tuple overrides it, naming dims of
        `rules.coherence_dims` (`provenance.CopySum.over` for a sum over copies) and, for a linear use or a delta rule's
        keys (one verdict), every growing summed one; one leaving out a bounded copy sum, the averaged count of a
        meeting average or an undecided sum refuses.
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
