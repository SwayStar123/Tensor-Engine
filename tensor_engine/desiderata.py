"""Desiderata, their case-split enforcement, and derivation reporting."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction

from .bound_types import Lowered
from .exponents import ONE, Affine, Mono, Var, freed, is_mono, mono_max, ray_label, sweeping, witness
from .errors import CaseSplitLimitError, DerivationError
from . import lp

# the families whose alternatives are lower bounds (`Desideratum.witness`)
WITNESSED = ("nondegenerate", "non_lazy", "imposed_scale")


def desideratum_level(alternatives, point):
    """Largest residual of a desideratum's alternatives (exact rows) at a certified point (nonnegative: it holds)."""
    return max(bound - lp.dot(form, point) for form, bound in alternatives)


@dataclass(frozen=True)
class Read:
    """An op reading an input against an O(1) scale of its own (`rules._regime`)."""
    op: str                     # the op's output
    kind: str                   # the op's kind
    tensor: str                 # the input
    what: str                   # its role in the rule ("input", "logits", ...)
    saturates: bool             # above that scale the op saturates (else it is scale-free there, as a norm)
    gain: Mono                  # the op reads the input times this (`rules._regime`)
    # the input's forward and change scales' witnessed terms (`bound_types.lower`), None if upper-only: what the read
    # rests on, not what it is (one per op, input and role)
    forward: Lowered | None = field(compare=False, repr=False)
    change: Lowered | None = field(compare=False, repr=False)
    parameter: bool = False     # the read is the op's own parameter (``tensor`` its name): its init scale and update
    ratio: bool = False         # the read is the tensor's init scale over its trained scale (``gain`` applied)
    diagnostic: bool = False    # report separately from derivation failures
    desideratum: bool = False   # not saturating, yet a nondegeneracy desideratum (`RegimeRead.desideratum`)
    change_seen: bool = True    # False: the op ignores all of the input's change (`absorption`)
    change_open: bool = False   # the op may ignore part of the input's change: not known attained, still read

    @property
    def attained(self) -> bool:
        """Whether at least one trained-scale alternative is witnessed."""
        return self.forward is not None or self.change is not None

    @property
    def enforced(self) -> bool:
        """Whether this saturating (or `desideratum`) read has an attained scale, or a change not known attained
        (`change_open`), and is therefore a nondegeneracy desideratum."""
        return (self.saturates or self.desideratum) and (self.attained or self.change_open)

    def _scales(self, derivation):
        """(forward, change) upper bounds: a tensor's, or a parameter's init (grown if zero-init) and update scale."""
        if self.parameter:
            s = derivation.scales[self.tensor]
            return (s.grown if s.sigma is None else s.sigma), s.mu
        return derivation.forward[self.tensor], derivation.delta[self.tensor] if self.change_seen else None

    def scale(self, derivation):
        """The read's upper-bound envelope of forward/change alternatives, including its gain."""
        if self.ratio:
            return derivation.forward[self.tensor] - derivation.trained(self.tensor) + self.gain
        return mono_max([v for v in self._scales(derivation) if v is not None]) + self.gain

    def attained_scale(self, derivation):
        """The read's envelope of alternatives known to be attained, including its gain."""
        if self.ratio:
            return self.scale(derivation) if self.forward is not None else None
        alternatives = []
        if self.parameter:
            s = derivation.scales[self.tensor]
            init = s.sigma if s.sigma is not None else (s.grown if s.mu is None else None)
            alternatives += [v for v, witness in ((init, self.forward), (s.mu, self.change))
                             if witness is not None and v is not None]
            return mono_max(alternatives) + self.gain if alternatives else None
        if self.forward is not None:
            alternatives.append(derivation.forward[self.tensor])
        if self.change is not None and derivation.attained_delta.get(self.tensor) is not None:
            alternatives.append(derivation.attained_delta[self.tensor])
        return mono_max(alternatives) + self.gain if alternatives else None


@dataclass(frozen=True)
class Below:
    """A `Desideratum.form`: a witness term t's alternative ``offset - t``, ``-t`` without one (picklable, as a
    derivation is)."""
    offset: Affine | None = None

    def __call__(self, term) -> tuple:
        return (-term if self.offset is None else self.offset - term,)


@dataclass(frozen=True)
class _Mapped:
    """A form's alternatives mapped by ``fn`` (`Desideratum.mapped`)."""
    form: Callable
    fn: Callable

    def __call__(self, term) -> tuple:
        return tuple(map(self.fn, self.form(term)))


@dataclass(frozen=True)
class Desideratum:
    """A requirement beyond stability: at least one of ``alternatives`` holds (each an `Affine` that must be <= 0, as
    the rows are). A lower bound on the scale of a tensor is a lower bound on a max of terms, which is true as soon
    as any term attains it; the alternatives are those terms. One alternative is a plain row."""
    family: str                 # an entry of `assumptions.DESIDERATA`
    alternatives: tuple[Affine, ...]
    why: str
    frozen: bool = False        # a stability split on `Frozen` term rows (`solve._frozen_note`)
    witness: Lowered | None = field(default=None, compare=False)    # what a `WITNESSED` family's alternatives read
    form: Callable | None = field(default=None, compare=False, repr=False)  # a witness term -> its alternatives
    subject: object = field(default=None, compare=False)    # what `violates` checks it on: its `Read` or tensor name
    upper: bool = False     # its necessary condition: every term, the upper-only ones at their bound (`at_bound`)

    @property
    def partial(self) -> bool:
        """Whether its witness dropped upper-only terms (`Lowered.rest`): its alternatives suffice for it, but it can
        hold with none of them, so their infeasibility does not refute it (`solve._necessary_retry`)."""
        return self.family in WITNESSED and not self.upper and bool(self.witness.rest)

    @property
    def at_bound(self) -> Desideratum:
        """A partial row's necessary condition: its form over every term, the upper-only ones too."""
        alternatives = tuple(a for term in self.witness.terms + self.witness.rest for a in self.form(term))
        return replace(self, alternatives=alternatives, upper=True)

    @staticmethod
    def of(family: str, why: str, witness: Lowered, form: Callable, subject) -> Desideratum:
        """The row of a requirement read through ``witness`` (`bound_types.lower`): its witnessed form, or with no
        witnessed term its necessary condition, so a requirement is asked at its bound whether or not a witness
        exists (`solve._necessary_retry`)."""
        return Desideratum(family, tuple(a for term in witness.terms or witness.rest for a in form(term)), why,
                           witness=witness, form=form, subject=subject, upper=not witness.terms)

    def __post_init__(self):
        if self.family not in WITNESSED:
            return
        if self.witness is None or self.form is None:
            raise DerivationError(f"{self.why}: a {self.family} row reads only witnessed terms (`bound_types.lower`)")
        terms = self.witness.terms + (self.witness.rest if self.upper else ())
        derived = {a for term in terms for a in self.form(term)}
        if not self.alternatives or not set(self.alternatives) <= derived:
            raise DerivationError(f"{self.why}: its alternatives are not built from its witnessed terms")

    def mapped(self, fn: Callable, **changes) -> Desideratum:
        """This row with every alternative (and its form, so they stay derived from the witness) mapped by ``fn``."""
        form = None if self.form is None else _Mapped(self.form, fn)
        return replace(self, alternatives=tuple(map(fn, self.alternatives)), form=form, **changes)


class DesiderataReport:
    """Mixin of `solve.Derivation` (fields `reads`, `exempt`, `enforced`, `desiderata_conflicts`, `desiderata_builder`,
    `desiderata_built`, `uniqueness_report` are declared there): what the derivation says about the desiderata."""

    @property
    def desiderata(self) -> tuple[Desideratum, ...]:
        """The requirements beyond stability (`Assumptions.desiderata`) over the final solve's LP variables: the LP
        rows of `uniqueness` are the final solve's; these are what its solutions must also satisfy."""
        if self.desiderata_built is None:
            self.desiderata_built = self.desiderata_builder() if self.desiderata_builder else ()
        return self.desiderata_built

    def uniqueness(self):
        """The uniqueness analysis of this derivation (`uniqueness.report`, computed on first use: it re-runs the final
        solve's linear programs): which objectives the constraints determine, the gauge that remains (certified
        symmetry directions) and the choices the priority order makes."""
        if self.uniqueness_report is None:
            from . import uniqueness       # (it imports this module)
            self.uniqueness_report = uniqueness.report(self)
        return self.uniqueness_report

    def undetermined(self):
        """The choices the priority order made that the constraints, the desiderata included, do not: trade-offs
        (`uniqueness.Tradeoff`) between an objective lowered and one raised."""
        return self.uniqueness().undetermined()

    def gauge(self):
        """The rescaling symmetries the derivation fixes by convention (`uniqueness.GaugeDirection` per axis): the
        upstream-most scale of each is set at its largest allowed value."""
        return self.uniqueness().gauge()

    def regimes(self) -> dict[Read, dict[str, Fraction] | None | str]:
        """Classify reads as a vanishing-ray witness, nondegenerate (`None`), or `"unknown"`."""
        self._structure()
        result = {}
        for read in self.reads:
            ray = _vanishing_ray(read.scale(self))
            attained = read.attained_scale(self)
            result[read] = ray if ray is not None else (None if attained is not None and ONE.le(attained) else "unknown")
        return result

    def _read(self, r: Read):
        return r.scale(self)

    def _nondegenerate_violations(self) -> dict[Read, Mono]:
        """Enforced reads lacking an attained Theta(1) alternative."""
        return {read: scale for read in self.reads if read.enforced
                and (scale := read.attained_scale(self)) is not None and _vanishing_ray(scale) is not None}

    def degenerate(self) -> dict[Read, Mono]:
        """The enforced reads `regimes` finds vanishing, with their read scale. Empty for a derived parameterization
        unless nothing stable avoids it (`Assumptions.desiderata`)."""
        return {r: self._read(r) for r, ray in self.regimes().items()
                if r.enforced and ray not in (None, "unknown")}

    def degenerate_issues(self) -> list[str]:
        """An issue per ordinary or enforced read `regimes` finds vanishing, naming a ray where it does."""
        return self._regime_messages(diagnostic=False)

    def diagnostic_issues(self) -> list[str]:
        """A diagnostic per unenforced read `regimes` finds vanishing, naming a ray where it does."""
        return self._regime_messages(diagnostic=True)

    def _regime_messages(self, *, diagnostic: bool) -> list[str]:
        return [f"degenerate: {r.kind} {r.op} reads its {r.what} {r.tensor} below "
                f"{'its trained scale' if r.ratio else 'its own O(1) scale'} on the ray {ray_label(ray)}: the read "
                f"({'init / trained' if r.ratio else 'trained: init scale or change'}) {self._read(r)} vanishes there"
                for r, ray in self.regimes().items() if r.diagnostic is diagnostic and ray not in (None, "unknown")]

    def _structure(self) -> None:
        """Fill `reads` and `exempt` where the derivation was built by `evaluate` (not solved): read them off the
        graph."""
        if self.reads is None or self.exempt is None:
            zero = {name for name, p in self.graph.params.items() if p.zero_init}
            from . import solve
            built = solve.build(self.graph, solve.resolve_assumptions(self.graph, self.assumptions), {}, zero, {})
            self.reads, self.exempt = built.reads, built.exempt

    def unmet(self) -> dict[str, dict]:
        """The stated desiderata (`Assumptions.desiderata`) this derivation violates, as the checks that report them
        (``"nondegenerate"``: `degenerate`, ``"non_lazy"``: `lazy`), restricted to the enabled and violated ones; a
        read left open (`opened`) is among them, met only at its upper bound. ``"coupled"``: the rays where enforcement
        fell back to the order's solution (case split abandoned at its limit, its maximum failing the exact check, or
        its evaluation not settling), with the reason. ``"conflict"``: the rays where stability proves the
        desiderata infeasible (a forced tradeoff, not a failed derivation), with the reason."""
        self._structure()
        found = {"nondegenerate": self._nondegenerate_violations(),
                 "non_lazy": {t: c for t, c in self.lazy().items() if t not in self.exempt}}
        result = {name: bad for name, bad in found.items() if name in self.assumptions.desiderata and bad}
        if self.coupled_unmet:
            result["coupled"] = {ray: unresolved.why for ray, unresolved in self.coupled_unmet.items()}
        if self.desiderata_conflicts:
            result["conflict"] = {ray: str(conflict) for ray, conflict in self.desiderata_conflicts.items()}
        return result



def attained(item: Desideratum, d, weights: dict[str, Fraction]) -> bool:
    """Whether the evaluated ``d`` meets ``item`` along ``weights`` (axis -> rate) through attained terms, not only at
    an upper bound: a read's attained scale (`Read.attained_scale`), a tensor's attained change and own part."""
    if item.family == "nondegenerate":
        scale = item.subject.attained_scale(d)
        return scale is not None and scale.at(weights) >= 0
    name = item.subject
    natural = min(d.forward[name].at(weights), Fraction(0))
    change, own = d.attained_delta.get(name), d.attained_own.get(name)
    return (change is not None and change.at(weights) >= natural
            and (d.own[name] is None or own is not None and (own + d._own_budget(name)).at(weights) >= natural))


def met(item: Desideratum, d, weights: dict[str, Fraction]) -> bool:
    """Whether the evaluated order's point ``d`` meets ``item`` along ``weights`` as `violates` reads it there: a read
    at its attained scale where it has one, else its upper bound (`Read.scale`); a tensor at its change bounds."""
    if item.family == "nondegenerate":
        attained = item.subject.attained_scale(d)
        return (item.subject.scale(d) if attained is None else attained).at(weights) >= 0
    return not _lazy(d, item.subject, weights, d._own_budget(item.subject))


def _lazy(d, name: str, weights: dict[str, Fraction], budget: Mono) -> bool:
    """Whether ``name``'s change bound, or its own channels' with ``budget`` (`solve._own_budget`), falls below its
    natural scale along ``weights`` (`Derivation.lazy`)."""
    total, own = d.delta[name], d.own[name]
    if total is None:
        return False
    natural = min(d.forward[name].at(weights), Fraction(0))
    return total.at(weights) < natural or own is not None and (own + budget).at(weights) < natural


MAX_CASES = 10000     # LP solves a desideratum case split may spend (`enforce`) before giving up


class SearchRows:
    """Ordered rows and disjunctions on one ray. Project and group only when that stage of the search is reached."""
    def __init__(self, rows, choices, index, weights):
        self.rows, self.choices = rows, choices
        self.index, self.weights = index, weights
        self._standalone_entries = {}
        self._derive_entries = {}
        self._groups = None

    def _projection_cache(self):
        from .solve import _solve_memo
        if freed() or sweeping():
            return {}
        return self._standalone_entries if _solve_memo.get() is None else self._derive_entries

    def _remember(self, cache, d, exprs, entries):
        # Semantic envelope comparisons in the derive memo can charge a normal-form search on every lookup.
        if cache is self._standalone_entries or (cache is self._derive_entries and all(is_mono(e.const) for e in exprs)):
            cache[d] = entries
        return entries

    def alternatives(self, remaining):
        from .solve import _row_entries
        cache = self._projection_cache()
        options = {d: cache.get(d) for d in remaining}
        missing = [d for d, entries in options.items() if entries is None]
        if missing:
            entries = iter(_row_entries([expr for d in missing for expr in self.choices[d].alternatives],
                                        self.index, self.weights))
            for d in missing:
                exprs = self.choices[d].alternatives
                options[d] = self._remember(cache, d, exprs, [next(entries) for _ in exprs])
        return options

    def groups_left(self, alternatives):
        # The first split sees every choice. Children remove whole equivalence classes in the original order.
        if self._groups is None:
            self._groups = lp.merged([[row for _, row in entries] for entries in alternatives.values()])
        return [group for group in self._groups if group[0] in alternatives]

    def unbounded_group(self, remaining, ray):
        groups = self.groups_left(self.alternatives(remaining))
        return next((group for group in groups if any(v in ray for d in group for alt in self.choices[d].alternatives
                                                      for v, _ in alt.coeffs)), groups[0])

    def rows_at(self, path):
        return self.rows + [(self.choices[d].alternatives[k], self.choices[d].why) for d, k in path]

    def entries_at(self, path):
        from .solve import _row_entries
        cache = self._projection_cache()
        base = cache.get(None)
        if base is None:
            exprs = [expr for expr, _ in self.rows]
            base = self._remember(cache, None, exprs, _row_entries(exprs, self.index, self.weights))
        return base + [cache[d][k] if d in cache else
                       _row_entries([self.choices[d].alternatives[k]], self.index, self.weights)[0] for d, k in path]

    def children(self, path, remaining, chosen):
        rest = [d for d in remaining if d not in chosen]
        for k in range(len(self.choices[chosen[0]].alternatives)):
            yield path + [(d, k) for d in chosen], rest

    def complete(self, path, remaining, order, pinned, solution, point):
        """``point`` (the piece's exact attaining point) where an alternative of every remaining desideratum holds there
        exactly; else an exact point of the piece and the alternatives nearest to holding at ``point``, at the same
        objectives; None where HiGHS finds none or its point is not made exact (the split goes on)."""
        alternatives = self.alternatives(remaining)
        if all(_held(entries, point) for entries in alternatives.values()):
            return point
        base = self.entries_at(path)
        selected = [max(entries, key=lambda entry: desideratum_level([entry[1]], point))
                    for entries in alternatives.values()]
        exact = [row for _, row in base + selected]
        fixed = {self.index[v]: x for v, x in solution.items() if v in self.index and (v in order or v in pinned)}
        floats = [(form, bound) for (_, _, form, bound), _ in base + selected]
        feasibility = lp.Polyhedron(exact, len(self.index), floats).maximize({}, fixed)
        if not feasibility.optimal:
            return None
        try:
            return lp.rational_point(exact, fixed, feasibility.x)
        except lp.Inexact:
            return None


def enforce(rows, variables: list[Var], order: list[Var], axis: str | dict[str, Fraction],
            pinned: dict[Var, Fraction], desiderata: tuple[Desideratum, ...]) -> dict[Var, Fraction]:
    """The lexicographic maximum over the rows and the desiderata (at least one alternative of each holds): the largest
    of the maxima over the polyhedra of one choice of alternatives, split on a group of desiderata one
    of which has no alternative holding at the solution. A term that is only an upper bound makes it a relaxation: the
    maximum is exact only if it passes `violates`, which the caller checks."""
    from . import solve
    pending = list(desiderata)
    plain = [(d.alternatives[0], d.why) for d in pending if len(d.alternatives) == 1]
    choices = [d for d in pending if len(d.alternatives) > 1]
    budget = MAX_CASES
    what = "stability and desiderata constraints"

    def infeasible(path, solve_rows, remaining) -> solve.Infeasible:
        rows_now = list(solve_rows if path else rows)
        pending_now = tuple(choices[d] for d in remaining) if path else tuple(pending)
        pinned_now = dict(pinned)
        return solve.Infeasible(
            f"no stable parameterization exists: every case of the {what} is infeasible",
            axis=axis if isinstance(axis, str) else ray_label(axis),
            find=lambda: solve._named_conflict(rows_now, variables, axis, pinned_now, pending_now,
                                               f"the case split over the {what} reported infeasible"))

    def split(path, remaining, search=None):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise CaseSplitLimitError("the case split over the desiderata's alternatives is too large")
        if search is None:
            index = {v: i for i, v in enumerate(variables)}
            weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
            search = SearchRows(rows + plain, choices, index, weights)
        solve_rows = search.rows_at(path)
        point: list = []

        try:
            # Check each completion, retaining only the certificates of the later replay.
            emitted = None if solve._solve_certificates.get() is None else []
            token = solve._solve_certificates.set(emitted)
            try:
                solution = solve._lexicographic_max(solve_rows, variables, order, axis, pinned, point, what)
                completion = search.complete(path, remaining, order, pinned, solution, point)
            finally:
                solve._solve_certificates.reset(token)
            if completion is not None:
                if emitted is not None:
                    (certificate,) = emitted
                    certificate.point = completion
                    problems = solve.verify_certificate(certificate)
                    if problems:
                        raise solve.CertificateValidationError(
                            f"[{axis}] invalid completed certificate: {'; '.join(problems)}")
                return solution
            alternatives = search.alternatives(remaining)        # (some does not hold exactly at ``point``)
            chosen = next(group for group in search.groups_left(alternatives)
                          if not all(_held(alternatives[d], point) for d in group))
        except solve.Infeasible:
            raise infeasible(path, solve_rows, remaining) from None
        except solve.Unbounded as unbounded:
            if not remaining:
                raise
            solution = None
            chosen = search.unbounded_group(remaining, unbounded.ray)
        best = None
        for child, rest in search.children(path, remaining, chosen):
            try:
                result = split(child, rest, search)
            except solve.Infeasible:
                continue
            key = [result[v] for v in order if v not in pinned]
            if best is None or key > best[0]:
                best = (key, result)
        if best is None:
            raise infeasible(path, solve_rows, remaining)
        return best[1]

    return split([], range(len(choices)))


def _vanishing_ray(scale) -> dict[str, Fraction] | None:
    """A ray on which ``scale`` vanishes (an axis where one does), or None."""
    if ONE.le(scale):
        return None
    axis = next((a for a in sorted(scale.axes) if scale.get(a) < 0), None)
    return {axis: Fraction(1)} if axis is not None else witness(ONE, scale)


def _held(entries, point) -> bool:
    """Whether an alternative of a projected desideratum (`SearchRows.alternatives`) holds exactly at ``point``."""
    return desideratum_level([row for _, row in entries], point) >= 0


def violates(d, reads: tuple[Read, ...], exempt: tuple[str, ...], a, weights: dict[str, Fraction],
             opened: tuple[Desideratum, ...] = ()) -> tuple[str, ...]:
    """The enabled desiderata (`Assumptions.desiderata`) the evaluated derivation ``d`` violates along ``weights``
    (axis -> rate): `Derivation.degenerate` and `lazy` read exactly on those axes' exponents; a row ``opened``
    (`solve.Build.opened`) at its necessary condition: a read's upper bound (`Read.scale`), an `exempt` tensor's
    change bounds as `lazy` reads every other tensor's. A read with no attained scale is read at its upper bound too."""
    from . import roles
    from .solve import _in_stream, _own_budget
    maps = roles.stream_maps(d.graph)
    upper = {item.subject for item in opened if item.family == "nondegenerate"}
    bounded = {item.subject for item in opened if item.family == "non_lazy"}

    def at(m: Mono) -> Fraction:
        return m.at(weights)

    def lazy() -> bool:
        return any(_lazy(d, t.name, weights, _own_budget(t.producer, maps)) for t in d.graph.tensors.values()
                   if t.producer is not None and not _in_stream(t.producer)
                   and (t.name not in exempt or t.name in bounded))

    def scale(r: Read):
        attained = None if r in upper else r.attained_scale(d)
        return r.scale(d) if attained is None else attained

    def degenerate() -> bool:
        return any(at(scale(r)) < 0 for r in reads if r.enforced)

    checks = {"non_lazy": lazy, "nondegenerate": degenerate}
    return tuple(name for name in a.desiderata if checks[name]())
