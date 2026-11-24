"""Bound types: a rule's result split into the part its claim readings witness (a lower bound, `lo`) and the part that
rests on an upper-only reading (`attainment.Unattained.terms`), by re-running the rule with each such claim term tagged
by a fresh axis (`claims.core.shifted`)."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import NamedTuple

from .claims.attainment import Unattained
from .claims.core import shifted
from .errors import DerivationError
from .exponents import Affine, Mono, axes_carried, carries_axis, mono_max, mono_min, without_axes
from .graph import Op

UPPER_MARK = "?upper"      # the axis prefix an upper-only claim term's reading is tagged with


def _scale(term):
    return term.const if isinstance(term, Affine) else term


def marked(term) -> bool:
    return carries_axis(_scale(term), UPPER_MARK)


def upper_only(term):
    """``term`` typed upper-only (tagged, as `typed_run` tags a claim term): `lower` drops it."""
    return term + Mono.of(**{UPPER_MARK: 1})


def typed(terms: Iterable, upper: bool) -> list:
    """``terms`` typed upper-only where ``upper``, else as they are."""
    return [upper_only(t) for t in terms] if upper else list(terms)


def unmarked(term):
    if isinstance(term, Affine):
        return Affine(without_axes(term.const, UPPER_MARK), term.coeffs)
    return without_axes(term, UPPER_MARK)


def _tags(term) -> frozenset[str]:
    return axes_carried(_scale(term), UPPER_MARK)


def _groups(term):
    scale = _scale(term)
    return scale.groups if not isinstance(scale, Mono) else ((scale,),)


def _witnessed(term):
    """A tagged term's witnessed part: the max of its groups (mins) none of whose members is tagged; None if none."""
    if isinstance(term, Affine) or isinstance(_scale(term), Mono):
        return None if marked(term) else term
    kept = [mono_min(list(g)) for g in _groups(term) if not any(carries_axis(m, UPPER_MARK) for m in g)]
    return mono_max(kept)


def _upper(term):
    """A tagged term's upper-only part, untagged: the max of its groups with a tagged member; None if none."""
    if isinstance(term, Affine) or isinstance(_scale(term), Mono):
        return unmarked(term) if marked(term) else None
    kept = [unmarked(mono_min(list(g))) for g in _groups(term) if any(carries_axis(m, UPPER_MARK) for m in g)]
    return mono_max(kept)


class Typed(NamedTuple):
    """A rule's result by key (a list of terms each, their max the value): ``hi`` as the rule returned it, ``lo`` its
    witnessed parts, ``rest`` its upper-only parts (untagged); ``tagged``: whether it read an upper-only term."""
    hi: dict
    lo: dict
    rest: dict
    tagged: bool


def tagging(unattained: Unattained, op: Op, direction: str, power: int, issued: list) -> Callable:
    """The `shifted` hook tagging each upper-only claim term read at op (`Unattained.terms`) by a fresh axis to the
    ``power``, its name appended to ``issued``."""
    def tag(claim, inputs, out):
        cut = unattained.terms(claim, op, direction)
        marked_out = []
        for index, t in zip(claim.term_indices or range(len(out)), out):
            if index in cut:            # one fresh axis per term
                issued.append(f"{UPPER_MARK}{len(issued)}")
                t = t + Mono.of(**{issued[-1]: power})
            marked_out.append(t)
        return marked_out
    return tag


def typed_run(unattained: Unattained, op: Op, direction: str, run: Callable[[], dict]) -> Typed | None:
    """``run()`` (a rule call of ``direction`` at op, by key a list of terms) typed by its claim readings. A tag survives
    sums, scalings and the maxes and minimums a rule takes while they keep its member; None where the tags moved the
    rule's result (a branch read a tagged term, a term count read two tagged terms apart) or a tag was lost where the result may rest on it (a minimum against a
    cap, a tagged divisor under a maximum: the lowered term, tagged by the axis's inverse, reaches the result), so no
    part is witnessed. A term lost at both signs reaches no result (e.g. a gain on no change)."""
    plain = run()

    def tagged(power: int) -> tuple[dict, list, set] | None:
        issued = []
        try:
            with shifted(tagging(unattained, op, direction, power, issued)):
                out = run()
        except ValueError:      # the tags split terms the rule reads as one (a term count): they moved its result
            return None
        if {k: [unmarked(t) for t in v] for k, v in out.items()} != plain:
            return None
        return out, issued, set(issued) - {axis for v in out.values() for t in v for axis in _tags(t)}
    raised = tagged(1)
    if raised is None:
        return None
    terms, issued, lost = raised
    if not issued:
        return Typed(plain, plain, {k: [] for k in plain}, False)
    lowered = tagged(-1)
    if lowered is None or lowered[1] != issued or lost - lowered[2]:
        return None

    def parts(out: dict, read) -> dict:
        return {k: [p for p in map(read, v) if p is not None] for k, v in out.items()}
    # the witnessed part from the run with every tagged term lowered (a tie under a max is then its untagged member's),
    # the upper-only part from the run with every tagged term raised
    return Typed(plain, parts(lowered[0], _witnessed), parts(terms, _upper), True)


_BUILT = "bound_types.lower"      # `lower`'s token: a `Lowered` is built nowhere else


@dataclass(frozen=True)
class Lowered:
    """Witnessed lower-bound terms one consumer reads (``use``), built only by `lower`: a row that needs a lower bound
    (`desiderata.WITNESSED`) holds one, so it cannot read an upper-typed term unwitnessed."""
    terms: tuple
    use: str
    token: str = field(default="", repr=False, compare=False)

    def __post_init__(self):
        if self.token is not _BUILT:
            raise DerivationError(f"{self.use}: a lower bound is built only by `bound_types.lower`")


class Divisors(dict):
    """Tensor name -> its exact affine forward scale as one witnessed term (`lower`): what a negative read takes
    (`solve._LPContext.read_values`); any other value raises."""

    def __setitem__(self, name: str, value: Lowered):
        if not isinstance(value, Lowered) or len(value.terms) != 1:
            raise DerivationError(f"divisor {name}: an exact scale is one witnessed term (`bound_types.lower`)")
        super().__setitem__(name, value)


def lower(terms: Iterable, use: str, required: bool = False) -> Lowered | None:
    """The witnessed terms among ``terms`` (an upper-only tag, `typed_run`, marks the others) as one consumer's lower
    bound; None where none is, or a `DerivationError` where the consumer ``required`` one."""
    kept = tuple(t for t in terms if not marked(t))
    if not kept:
        if required:
            raise DerivationError(f"{use}: no witnessed lower bound")
        return None
    return Lowered(kept, use, _BUILT)
