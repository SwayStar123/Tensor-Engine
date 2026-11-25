"""Bound types: a rule's result split into the part its claim readings witness (a lower bound, `lo`) and the part that
rests on an upper-only reading (`attainment.Unattained.terms`), by re-running the rule with each such claim term tagged
by a fresh axis (`claims.core.shifted`); and a derived quantity's type per axis (`quantity_types`), what `bounds` reads."""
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


@dataclass(frozen=True)
class QuantityType:
    """A derived exponent's bound type (`quantity_types`): along an axis EXACT (two-sided) where its witnessed part
    ``lo`` reaches its value ``hi``, UPPER where it falls short or none is witnessed. ``count``: UPPER only along the
    axes it grows on (a depth sum's block count); ``discounted``: EXACT along the axes each of these grows or shrinks on
    (the gradient scale's discount of a counted `Claim.unattained` reading, `rules.gradient_common`: its independence
    reading, below the claim's bound); ``rest``: the upper-only part, a floor's condition; ``given``: the assumption
    whose failure the open side allows."""
    hi: Mono | None
    lo: Mono | None
    why: str
    given: object = None
    rest: Mono | None = None
    count: Mono | None = None
    discounted: tuple[Mono, ...] = ()

    def upper(self, axis: str) -> bool:
        if self.count is not None and self.count.get(axis) <= 0:
            return False
        if self.discounted and all(m.get(axis) != 0 for m in self.discounted):
            return False
        return self.lo is None or self.lo.get(axis) < self.hi.get(axis)

    def floor(self, axis: str) -> Mono | None:
        """The witnessed part where the upper-only rest is shown strictly below it along ``axis`` (so it cannot cancel
        the leading term), else None."""
        if self.rest is None:
            return self.lo
        return self.lo if self.lo is not None and self.rest.get(axis) < self.lo.get(axis) else None


_UNREACHED = ("no attained backward path reaches its order (`solve._attained_by_order`): each path of it rests on an "
              "unattained claim reading (`attainment.Unattained`), a sum over copies read coherent as a bound "
              "(`provenance.coherent_copy_sums`) or passes a weight that is exactly zero at init, or the attained "
              "part's envelope is incomparable with it (read unattained)")


def quantity_types(d, quantities: Iterable[str]) -> dict[tuple[str, str], tuple[QuantityType, ...]]:
    """(quantity, name) -> the bound types of a derivation's ``quantities`` ("delta", "grad", "param") that are not
    EXACT on every axis: a change above its attained part (`Derivation.attained_delta`) or a residual stream's change
    summed aligned over depth; a gradient or a parameter's gradient no attained path reaches (`Derivation.
    unattained_grads`)."""
    found: dict[tuple[str, str], tuple[QuantityType, ...]] = {}
    if "delta" in quantities:
        for key, t in [*_depth_sums(d), *_changes(d)]:
            found[key] = found.get(key, ()) + (t,)
    found.update({key: (t,) for key, t in _gradients(d, quantities)})
    return found


def _changes(d):
    for name, delta in d.delta.items():
        if delta is not None and (d.attained_delta.get(name) != delta or d.unattained_delta.get(name) is not None):
            yield ("delta", name), QuantityType(delta, d.attained_delta.get(name),
                                                "its change rests on an unattained claim or update above its attained "
                                                "part (`Derivation.attained_delta`)", rest=d.unattained_delta.get(name))


def _depth_sums(d):
    from . import primitives
    from .assumptions import GROWN_MAP_ATTAINMENT
    from .rules import Channel
    for op in d.graph.ops:
        if primitives.of(op).stream_role != "update":
            continue
        start = d.graph.stream_of(op.output)
        channels = d.streams.get(start.name, {})
        grown = channels.get(Channel.PROP_GROWN)
        if grown is not None:
            yield ("delta", op.output.name), QuantityType(
                grown, channels.get(Channel.PROP), "the stream's change is its blocks' grown channel summed aligned over "
                "depth (`rules.depth_coherence`), the triangle inequality's bound", GROWN_MAP_ATTAINMENT, rest=grown,
                count=primitives.of(start.producer).stream_depth(start.producer))


def _gradients(d, quantities):
    from .rules import gradient_common
    from .solve import unattained_paths
    weak, tensors = d.unattained_grads
    if "grad" in quantities and tensors:
        zero = {n for n, p in d.graph.params.items() if p.zero_init}
        uncounted = unattained_paths(d.graph, d.assumptions, zero).uncounted
        for name in sorted(tensors):
            counts = _independence_counts(d, name, uncounted)
            yield ("grad", name), QuantityType(d.grad.get(name), None, _UNREACHED, discounted=tuple(
                gradient_common(count, d.assumptions) for count in counts))
    if "param" in quantities:
        for name in sorted(weak):
            yield ("param", name), QuantityType(r.grad if (r := d.params.get(name)) else None, None, _UNREACHED)


def _independence_counts(d, name: str, uncounted: frozenset[tuple[int, int]]) -> tuple[Mono, ...]:
    """The counts of the unattained claims ``name``'s readers read it by, where those are its only cut: each reader's
    own gradient is attained, and it reads ``name`` by unattained claims over counts (`_unattained_counts`) and by no
    other unattained source (``uncounted``, `solve.unattained_paths`: an upper-only term, a coherent copy sum, a weight
    zero at init). Along an axis the gradient scale discounts every count on (`rules.gradient_common`: sqrt(count) at
    init) the gradient is the rule's stated independence reading, below the claim's bound (the full count): EXACT.
    None (an empty tuple) where a reader fails that."""
    readers = [(op, i) for op in d.graph.ops for i, t in enumerate(op.inputs) if t.name == name]
    counts = []
    for op, i in readers:
        if (op.output.name in d.unattained_grads[1] or (id(op), i) in uncounted
                or not (found := _unattained_counts(d.graph, op, i))):
            return ()
        counts += found
    return tuple(counts)


def _unattained_counts(graph, op: Op, i: int) -> tuple[Mono, ...]:
    """The counts (`Claim.counts`) of the unattained claims ``op``'s backward rule reads for input ``i`` where they fail
    (`Primitive.unattained_inputs`); none where one of them has no count or the op has no rule set."""
    from . import claims, primitives, rulelang
    primitive = primitives.of(op)
    if primitive.rule_set is None:
        return ()
    counts = []
    for node in rulelang.walk(primitive.rule_set.backward[i]):
        if not isinstance(node, rulelang.Claim):
            continue
        claim = getattr(claims, node.name)
        if claim.unattained and i in primitive.unattained_inputs(op, claim, graph):
            if not claim.counts:
                return ()
            counts += [rulelang.semantics.quantity(e, op) for arg, e in node.args if arg in claim.counts]
    return tuple(counts)
