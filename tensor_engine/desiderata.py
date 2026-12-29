"""Desiderata, their case-split enforcement, and derivation reporting.

For a lower target b on a scale X, let L be the witnessed maximum and U the all-terms maximum.
L <= X <= U under the recorded premises: L >= b suffices, U < b refutes, and the gap is open.
Intersect over comparisons: the witness search may find a solution, but only infeasibility of the
necessary system establishes a conflict. This comparison assumes the supplied witness terms are
attained; it does not prove the replay's input premises. The extra refutation terms never select coefficients.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property
from urllib.parse import quote

from .bound_types import Lowered
from .checks import Fired
from .core import available as core_available, le as core_le
from .exponents import ONE, Affine, Mono, Var, freed, is_mono, mono_max, ray_label, sweeping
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
    input_index: int | None     # None for the parameter or a diagnostic ratio
    ratio: bool = False         # the read is the tensor's init scale over its trained scale (``gain`` applied)
    diagnostic: bool = False    # report separately from derivation failures
    desideratum: bool = False   # not saturating, yet a nondegeneracy desideratum (`RegimeRead.desideratum`)
    change_seen: bool = True    # False: the op ignores all of the input's change (`absorption`)
    change_open: bool = False   # the op may ignore part of the input's change: not known attained, still read

    @property
    def parameter(self) -> bool:
        return self.input_index is None and not self.ratio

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

    def witnessed_scale(self, derivation):
        """`attained_scale` with an open change (`change_open`) as an alternative, as the read's nondegenerate row
        has it: what the solver checks that row against."""
        found = [self.attained_scale(derivation)]
        if self.change_open and (change := derivation.attained_delta.get(self.tensor)) is not None:
            found.append(change + self.gain)
        found = [s for s in found if s is not None]
        return mono_max(found) if found else None


@dataclass(frozen=True)
class Below:
    """An alternative t suffices if it reaches the target offset (zero by default). For a capped target
    min(offset, cap), reaching either suffices. Both alternatives are derived from the same t."""
    offset: Affine | None = None
    cap: Affine | None = None

    def __call__(self, term) -> tuple:
        primary = -term if self.offset is None else self.offset - term
        return (primary,) if self.cap is None else (primary, self.cap - term)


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
    # Additional alternatives for refutation only. Never lower bounds or used to select coefficients.
    possible: tuple[Affine, ...] = field(default=(), repr=False)

    def necessary(self) -> Desideratum:
        """Allow every term, including upper-only paths."""
        if not self.possible:
            return self
        return Desideratum("necessary", self.alternatives + self.possible, self.why)

    def __post_init__(self):
        if self.family not in WITNESSED:
            return
        if self.witness is None or self.form is None:
            raise DerivationError(f"{self.why}: a {self.family} row reads only witnessed terms (`bound_types.lower`)")
        derived = {a for term in self.witness.terms for a in self.form(term)}
        if not self.alternatives or not set(self.alternatives) <= derived:
            raise DerivationError(f"{self.why}: its alternatives are not built from its witnessed terms")

    def mapped(self, fn: Callable, **changes) -> Desideratum:
        """This row with every alternative (and its form, so they stay derived from the witness) mapped by ``fn``."""
        form = None if self.form is None else _Mapped(self.form, fn)
        return replace(self, alternatives=tuple(map(fn, self.alternatives)), form=form,
                       possible=tuple(map(fn, self.possible)), **changes)


@dataclass(frozen=True)
class RayScale:
    """A diagnostic known only on one face ray. Never extrapolate it to other directions."""
    rates: tuple[tuple[str, Fraction], ...]
    exponent: Fraction

    @classmethod
    def projected(cls, scale, rates):
        return cls(tuple(sorted((a, Fraction(q)) for a, q in rates.items() if q)), scale.get("t"))

    def at(self, rates):
        axis, rate = self.rates[0]
        factor = rates.get(axis, 0) / rate
        if (factor <= 0 or any(not isinstance(q, (int, Fraction)) for q in rates.values())
                or {a: q for a, q in rates.items() if q} != {a: q * factor for a, q in self.rates}):
            raise DerivationError("the scale is known only on its reported ray")
        return factor * self.exponent

    def __str__(self):
        return f"{Mono.of(t=self.exponent)} at " + ", ".join(f"{quote(a, safe='')}={q}" for a, q in self.rates)


class DesiderataReport:
    """Mixin of `solve.Derivation` (fields `reads`, `exempt`, `attained_compared`, `enforced`, `desiderata_conflicts`,
    `desiderata_built`, `uniqueness_report` are declared there): what the derivation says about the desiderata."""

    @property
    def desiderata(self) -> tuple[Desideratum, ...]:
        """The requirements beyond stability (`Assumptions.desiderata`) over the final solve's LP variables: the LP
        rows of `uniqueness` are the final solve's; these are what its solutions must also satisfy."""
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

    @cached_property
    def _face_regimes(self):
        """A sampled face can refute the read or make an otherwise witnessed reading uncertain."""
        from .assumptions import nondegenerate_read
        reads = {nondegenerate_read(r.tensor, r.op, r.input_index, r.what).name: r for r in self.reads}
        found, gaps = {}, {}
        for rates, members in self._face_samples.values():
            for name, read in reads.items():
                m = members.get(name)
                outcome = m.at({"t": Fraction(1)}) if m else "undetermined"
                if outcome == "failed":
                    found.setdefault(read, (rates, RayScale.projected(m.comparisons[0][1], rates)))
                if m and m.row_witness is not None and core_le(ONE, m.row_witness) is False:
                    gaps.setdefault(read, RayScale.projected(m.row_witness, rates))
        return found, gaps

    def regimes(self) -> dict[Read, dict[str, Fraction] | None | str]:
        """Classify reads as a vanishing-ray witness, nondegenerate (`None`), or `"unknown"`."""
        self._require_comparison_point()
        self._structure()
        result = {}
        for read in self.reads:
            ray = self._admitted_failure(ONE, read.scale(self))
            attained = read.attained_scale(self)
            # A product proof cannot establish coverage over independently solved faces.
            covered = self.face_readings is None and attained is not None and core_le(ONE, attained) is True
            result[read] = ray if ray is not None else (None if covered else "unknown")
        if self.face_readings is not None:
            failures, _ = self._face_regimes
            result.update({r: ray for r, (ray, _) in failures.items()})
        return result

    def _read(self, r: Read):
        if self.face_readings is not None and r in self._face_regimes[0]:
            return self._face_regimes[0][r][1]
        return r.scale(self)

    def degenerate(self) -> dict[Read, Mono | RayScale]:
        """The enforced reads whose upper bounds vanish at this point, with their read scales."""
        return {r: self._read(r) for r, ray in self.regimes().items()
                if r.enforced and ray not in (None, "unknown")}

    def unwitnessed(self) -> dict[Read, Mono | RayScale]:
        """The reads whose witness falls short on a ray. This alone does not establish degeneracy."""
        self._require_comparison_point()
        self._structure()
        found = {r: s for r in self.reads if (s := r.witnessed_scale(self)) is not None
                 and (ray := self._admitted_failure(ONE, s)) is not None and unwitnessed(r, self, ray)}
        if self.face_readings is not None:
            found.update({r: s for r, s in self._face_regimes[1].items() if r.enforced})
        return found

    def degenerate_issues(self) -> list[str]:
        """An issue per ordinary or enforced read `regimes` finds vanishing, naming a ray where it does."""
        return self._regime_messages(diagnostic=False)

    def diagnostic_issues(self) -> list[str]:
        """A diagnostic per unenforced read `regimes` finds vanishing, naming a ray where it does."""
        return self._regime_messages(diagnostic=True)

    def _regime_messages(self, *, diagnostic: bool) -> list[str]:
        if self.outside_domain is not None or not self.settled:
            return []
        return [f"degenerate: {r.kind} {r.op} reads its {r.what} {r.tensor} below "
                f"{'its trained scale' if r.ratio else 'its own O(1) scale'} on the ray {ray_label(ray)}: the read "
                f"({'init / trained' if r.ratio else 'trained: init scale or change'}) {self._read(r)} vanishes there"
                for r, ray in self.regimes().items() if r.diagnostic is diagnostic and ray not in (None, "unknown")]

    def _structure(self) -> None:
        """Fill `reads`, `exempt` and `attained_compared` where the derivation was built by `evaluate` (not solved):
        read them off the graph's desiderata build, which makes the non-lazy rows."""
        if self.reads is None or self.exempt is None or self.attained_compared is None:
            from . import provenance, solve
            zero = {name for name, p in self.graph.params.items()
                    if (self.scales[name].sigma is None if name in self.scales else p.zero_init)}
            grown = {name: s.grown for name, s in self.scales.items() if s.mu is None and s.grown is not None}
            with provenance.scoped(dict.fromkeys(zero, "zero")):
                resolved = solve.resolve_assumptions(self.graph, self.assumptions)
                built = solve.build(self.graph, resolved, {}, zero, grown, True)
            self.reads, self.exempt, self.attained_compared = built.reads, built.exempt, built.attained_compared
            self.carried_reads, self.met = built.carried_reads, built.met

    def unmet(self) -> dict[str, dict]:
        """The stated desiderata (`Assumptions.desiderata`) this derivation violates, as the checks that report them
        (``"nondegenerate"``: `degenerate`, ``"non_lazy"``: `lazy`), restricted to the enabled and violated ones.
        ``"coupled"``: enforcement fell back without proving impossibility. ``"conflict"``: the necessary
        system is infeasible, subject to the reported qualifications. A witness shortage alone is open.
        An exempt own update is still diagnosed in lazy() and desiderata_at(), but only the total is enforced."""
        self._require_comparison_point()
        self._structure()
        found = {"nondegenerate": self.degenerate(),
                 "non_lazy": self.lazy(reported=True)}
        result = {name: bad for name, bad in found.items() if name in self.assumptions.desiderata and bad}
        if self.coupled_unmet:
            result["coupled"] = dict(self.coupled_unmet)
        if self.desiderata_conflicts:
            result["conflict"] = {ray: str(conflict) for ray, conflict in self.desiderata_conflicts.items()}
        return result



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


def _held(entries, point) -> bool:
    """Whether an alternative of a projected desideratum (`SearchRows.alternatives`) holds exactly at ``point``."""
    return desideratum_level([row for _, row in entries], point) >= 0


def unwitnessed(read: Read, d, weights: dict[str, Fraction]) -> Fired:
    """Whether an enforced read has a witness but that witness vanishes along ``weights``."""
    from .solve import _project_reads
    point, along = d._comparison_point(weights)
    if point is not d:
        read, = _project_reads((read,), weights)
    return _short_witness(read, point, along)


def _short_witness(read, d, weights):
    from .solve import _projected_le
    return (read.enforced and (s := read.witnessed_scale(d)) is not None
            and _projected_le(ONE, s, weights) is False)


def violates(d, a, weights: dict[str, Fraction], seek_witness: bool = False) -> tuple[str, ...]:
    """Failures at the upper bound. With ``seek_witness``, also return shortages worth a witness search."""
    point, along = d._comparison_point(weights)
    return point_violations(point, a, along, seek_witness)


def point_violations(d, a, weights, seek_witness=False):
    """The solver has already projected to its own ray. Even a constant projected graph
    (no remaining scaling axes) can have a comparison to check on that ray."""
    from .solve import _projected_le
    d._require_comparison_point()
    if not core_available():
        return ()    # no order comparison: retain the order point and state the members
    if a.desiderata:
        d._structure()

    def lazy() -> bool:
        return any(d._lazy_change(t.name, weights, attained=seek_witness and t.name in d.attained_compared,
                                  reported=True) for t in d._learning())

    def degenerate() -> bool:
        return any(r.enforced and (_projected_le(ONE, r.scale(d), weights) is False
                                   or seek_witness and _short_witness(r, d, weights)) for r in d.reads)

    checks = {"non_lazy": lazy, "nondegenerate": degenerate}
    return tuple(name for name in a.desiderata if checks[name]())
