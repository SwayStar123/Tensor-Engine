"""Bound types: a rule's result split into the part its claim readings witness (a lower bound, `lo`) and the part that
rests on an upper-only reading (`attainment.Unattained.terms`), by re-running the rule with each such claim term tagged
by a fresh axis (`claims.core.shifted`); and a derived quantity's type per axis (`quantity_types`), read by `bounds`."""
from __future__ import annotations

from collections.abc import Callable, Iterable, MutableMapping
from dataclasses import dataclass, field
from typing import NamedTuple

from .assumptions import UNREACHED_GRADIENT
from .claims.attainment import Unattained
from .claims.core import shifted
from .errors import DerivationError, ScaleTooComplex, TermCount
from .exponents import Affine, Mono, axes_carried, carries_axis, mono_max, mono_min, representation, without_axes
from .graph import Op

UPPER_MARK = "?upper"      # the axis prefix an upper-only claim term's reading is tagged with


def _scale(term):
    return term.const if isinstance(term, Affine) else term


# The tags are bookkeeping, read off the representation (each monomial's): the same on every slice of swept axes, where
# a slice dropping a tagged member leaves the value on the members kept (`_witnessed` keeps untagged groups only)
def marked(term) -> bool:
    return any(carries_axis(m, UPPER_MARK) for g in _groups(term) for m in g)


def upper_only(term):
    """``term`` typed upper-only (tagged, as `typed_run` tags a claim term): `lower` drops it."""
    return term + Mono.of(**{UPPER_MARK: 1})


def typed(terms: Iterable, upper: bool, weak: frozenset = frozenset()) -> list:
    """``terms`` typed upper-only where ``upper`` or one of them reads a variable in ``weak`` (an update whose gradient
    is only an upper bound: the scale it grows may cancel the rest), else as they are."""
    terms = list(terms)
    if any(isinstance(t, Affine) and any(c and v in weak for v, c in t.coeffs) for t in terms):
        upper = True
    return [upper_only(t) for t in terms] if upper else terms


def unmarked(term):
    if isinstance(term, Affine):
        return Affine(without_axes(term.const, UPPER_MARK), term.coeffs)
    return without_axes(term, UPPER_MARK)


def _tags(term) -> frozenset[str]:
    return frozenset().union(*(axes_carried(m, UPPER_MARK) for g in _groups(term) for m in g))


def _groups(term):
    return representation(_scale(term))


def _witnessed(term):
    """A tagged term's witnessed part: the max of its groups (mins) none of whose members is tagged; None if none."""
    if isinstance(term, Affine):
        return None if marked(term) else term
    return mono_max([mono_min(list(g)) for g in _groups(term) if not any(carries_axis(m, UPPER_MARK) for m in g)])


def _upper(term):
    """A tagged term's upper-only part, untagged: the max of its groups with a tagged member; None if none."""
    if isinstance(term, Affine):
        return unmarked(term) if marked(term) else None
    return mono_max([unmarked(mono_min(list(g))) for g in _groups(term) if any(carries_axis(m, UPPER_MARK) for m in g)])


class Typed(NamedTuple):
    """A rule's result by key (a list of terms each, their max the value): ``hi`` as the rule returned it, ``lo`` its
    witnessed parts, ``rest`` its upper-only parts (untagged); ``uncertain``: outputs with no upper reading."""
    hi: dict
    lo: dict
    rest: dict
    tagged: bool
    uncertain: frozenset


def _fresh(issued: list) -> str:
    """A new tag axis, appended to ``issued``; no tag's name is a prefix of another's (`without_axes` drops one)."""
    issued.append(f"{UPPER_MARK}{len(issued)}#")
    return issued[-1]


def _dropped(term, axes):
    """``term`` with the tag ``axes`` dropped."""
    for axis in axes:
        term = (Affine(without_axes(term.const, axis), term.coeffs) if isinstance(term, Affine)
                else without_axes(term, axis))
    return term


def tagging(unattained: Unattained, op: Op, direction: str, power: int, issued: list, unlisted: dict,
            scopes: dict) -> Callable:
    """The `shifted` hook tagging each upper-only claim term read at op (`Unattained.terms`) by a fresh axis to the
    ``power``, its name appended to ``issued``; every term of a reading with no ATTAINS entry, its axis -> the error in
    ``unlisted`` (a reading whose terms reach no result, e.g. a sum's with an absent part, needs none); a tag that cuts
    only some keys, its axis -> those in ``scopes`` (`Unattained.scope`)."""
    def tag(claim, inputs, out):
        cut, scope = unattained.terms(claim, op, direction), unattained.scope(claim, op, direction)
        marked_out = []
        for index, t in zip(claim.term_indices or range(len(out)), out):
            if cut is None or index in cut:            # one fresh axis per term
                t = t + Mono.of(**{_fresh(issued): power})
                if cut is None:
                    unlisted[issued[-1]] = unattained.unlisted(claim, op, direction)
                if scope is not None:
                    scopes[issued[-1]] = scope
            marked_out.append(t)
        return marked_out
    return tag


def typed_run(unattained: Unattained, op: Op, direction: str, run: Callable[..., dict],
              operands: tuple | None = None) -> Typed | None:
    """``run()`` (a rule call of ``direction`` at op: key -> terms) typed by its claim readings, re-run with each
    upper-only claim term tagged raised (its upper-only part) and lowered (its witnessed part). None where the tags
    moved the result (a branch or term count read them; an unlisted reading's too: None reads unattained) or a tag
    was lost where the result may rest on it."""
    plain = run() if operands is None else run([None if r is None else r.value for r in operands])

    def tagged(power: int) -> tuple[dict, list, set, set] | None:
        issued, unknown, unlisted, scopes = [], set(), {}, {}
        try:
            values = []
            for r in operands or ():
                value = None if r is None else r.value
                if r is not None and r.status != "exact":
                    value = value + Mono.of(**{_fresh(issued): power})
                    if not r.has_upper:
                        unknown.add(issued[-1])
                values.append(value)
            with shifted(tagging(unattained, op, direction, power, issued, unlisted, scopes)):
                out = run() if operands is None else run(values)
        except (TermCount, ScaleTooComplex):      # the tags split terms or moved a branch
            return None
        out = {k: [_dropped(t, [a for a, keys in scopes.items() if k not in keys]) for t in v] for k, v in out.items()}
        if {k: [unmarked(t) for t in v] for k, v in out.items()} != plain:
            return None
        reached = {axis for v in out.values() for t in v for axis in _tags(t)}
        if gaps := sorted(reached & unlisted.keys()):
            raise DerivationError(unlisted[gaps[0]])
        lost = set(issued) - reached
        uncertain = {k for k, v in out.items() for t in v for group in _groups(t) for m in group
                     if any(axis in unknown or power * m.get(axis) < 0 for axis in axes_carried(m, UPPER_MARK))}
        return out, issued, lost, uncertain
    raised = tagged(1)
    if raised is None:
        return None
    terms, issued, lost, uncertain = raised
    if not issued:
        return Typed(plain, plain, {k: [] for k in plain}, False, frozenset())
    lowered = tagged(-1)
    if lowered is None or lowered[1] != issued or lost - lowered[2]:
        return None

    def parts(out: dict, read) -> dict:
        return {k: [p for p in map(read, v) if p is not None] for k, v in out.items()}
    # the witnessed part from the run with every tagged term lowered (a tie under a max is then its untagged member's),
    # the upper-only part from the run with every tagged term raised
    uncertain |= lowered[3]
    supported = parts(lowered[0], _witnessed)
    return Typed(plain, {k: [] if k in uncertain else v for k, v in supported.items()},
                 parts(terms, _upper), True, frozenset(uncertain))


class _Built:
    """`lower`'s private token: its one instance, kept by copies and pickles; a `Lowered` is built nowhere else."""

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return "_BUILT"


_BUILT = _Built()


@dataclass(frozen=True)
class Lowered:
    """Witnessed lower-bound terms one consumer reads (``use``), built only by `lower`: a row that needs a lower bound
    (`desiderata.WITNESSED`) holds one, so it cannot read an upper-typed term unwitnessed."""
    terms: tuple
    use: str
    token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.token is not _BUILT:
            raise DerivationError(f"{self.use}: a lower bound is built only by `bound_types.lower`")


class Divisors(MutableMapping):
    """Tensor name -> its exact affine forward scale as one witnessed term (`lower`): what a negative read takes
    (`solve._LPContext.read_values`); storing any other value, by any mutation, raises."""

    def __init__(self):
        self._held: dict[str, Lowered] = {}

    def __setitem__(self, name: str, value: Lowered):
        if not isinstance(value, Lowered) or len(value.terms) != 1:
            raise DerivationError(f"divisor {name}: an exact scale is one witnessed term (`bound_types.lower`)")
        self._held[name] = value

    def __getitem__(self, name: str) -> Lowered:
        return self._held[name]

    def __delitem__(self, name: str):
        del self._held[name]

    def __iter__(self):
        return iter(self._held)

    def __len__(self):
        return len(self._held)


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
    """A derived exponent's bound type (`quantity_types`): per axis EXACT where the witnessed part ``lo`` reaches the
    value ``hi``, else UPPER; UPPER only along the axes ``count`` grows on (a depth sum's blocks), EXACT along those
    each ``discounted`` count moves on (`rules.gradient_common`'s independence reading). ``rest``: the upper-only
    part (a floor's condition); ``given``: the assumption whose failure the open side allows."""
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


def change_type(d, name: str) -> QuantityType:
    """``name``'s change typed by its attained part (`Derivation.attained_delta`), its unattained rest upper-only."""
    reading = d.change_read(name)
    attained = d.attained_delta.get(name) if reading is not None and reading.has_upper else None
    return QuantityType(d.delta.get(name), attained, "its change rests on an unattained claim or "
                        "update above its attained part (`Derivation.attained_delta`)",
                        rest=d.unattained_delta.get(name))


def _changes(d):
    for name, delta in d.delta.items():
        if delta is not None and (d.change_read(name).status != "exact" or d.unattained_delta.get(name) is not None):
            yield ("delta", name), change_type(d, name)


def _depth_sums(d):
    from . import primitives
    from .assumptions import GROWN_MAP_ATTAINMENT
    from .rules import Channel
    from .solve import _accumulation_checked
    for op in d.graph.ops:
        if primitives.of(op).stream_role != "update":
            continue
        start = d.graph.stream_of(op.output)
        channels = d.streams.get(start.name, {})
        grown = channels.get(Channel.PROP_GROWN)
        # the init-map part floors it only where the stream's summands do not cancel (`solve._accumulation_checked`)
        floor = channels.get(Channel.PROP) if _accumulation_checked(d.graph, start.name) else None
        if grown is not None:
            yield ("delta", op.output.name), QuantityType(
                grown, floor, "the stream's change is its blocks' grown channel summed aligned "
                "over depth (`rules.depth_coherence`), the triangle inequality's bound", GROWN_MAP_ATTAINMENT,
                rest=grown, count=primitives.of(start.producer).stream_depth(start.producer))


def _gradients(d, quantities):
    from .rules import gradient_common
    from .solve import unattained_paths
    weak, tensors = d.unattained_grads
    if "grad" in quantities and tensors:
        from .onset import gradient_reach
        from .primitives.base import backward_cuts
        zero = {n for n, p in d.graph.params.items() if p.zero_init}
        uncounted = unattained_paths(d.graph, d.assumptions, zero).uncounted
        gradients, _ = gradient_reach(d.graph)
        readers: dict[str, list] = {}       # the reads sending a gradient (to a reached output, through no cut)
        for op in d.graph.ops:
            if op.output.name in gradients:
                for i, (t, cut) in enumerate(zip(op.inputs, backward_cuts(op)[0])):
                    if not cut:
                        readers.setdefault(t.name, []).append((op, i))
        for name in sorted(tensors):
            counts = _independence_counts(d, readers.get(name, ()), uncounted)
            yield ("grad", name), QuantityType(d.grad.get(name), None, UNREACHED_GRADIENT, discounted=tuple(
                gradient_common(count, d.assumptions) for count in counts))
    if "param" in quantities:
        for name in sorted(weak):
            r = d.params.get(name)
            yield ("param", name), QuantityType(None if r is None else r.grad, None, UNREACHED_GRADIENT)


def _independence_counts(d, readers, uncounted: frozenset[tuple[int, int]]) -> tuple[Mono, ...]:
    """The counts of the unattained claims a tensor's ``readers`` (op, input) read it by, where those are its only cut
    (a reader sending it no gradient, `onset.gradient_reach` or `primitives.base.backward_cuts`, is none): each reader's
    own gradient is attained, and it reads ``name`` by unattained claims over counts (`_unattained_counts`) and by no
    other unattained source (``uncounted``, `solve.unattained_paths`: an upper-only term, a coherent copy sum, a weight
    zero at init). Along an axis the gradient scale discounts every count on (`rules.gradient_common`: sqrt(count) at
    init) the gradient is the rule's stated independence reading, below the claim's bound (the full count): EXACT.
    None (an empty tuple) where a reader fails that."""
    counts = []
    for op, i in readers:
        if (op.output.name in d.unattained_grads[1] or (id(op), i) in uncounted
                or not (found := _unattained_counts(d.graph, op, i))):
            return ()
        counts += found
    return tuple(counts)


def _unattained_counts(graph, op: Op, i: int) -> tuple[Mono, ...]:
    """The counts (`Claim.counts`) of the unattained claims ``op``'s backward rule reads for input ``i`` where they fail
    (`Primitive.unattained_inputs`); none where one of them has no count or the op has no backward rule for input i."""
    from . import claims, primitives, rulelang
    primitive = primitives.of(op)
    if primitive.rule_set is None or i >= len(primitive.rule_set.backward):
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
