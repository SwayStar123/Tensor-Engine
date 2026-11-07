"""Desiderata, their case-split enforcement, and derivation reporting."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

from .assumptions import Refuted
from .exponents import ONE, Affine, Mono, Var, mono_max, ray_label, witness
from .errors import CaseSplitLimitError


@dataclass(frozen=True)
class Read:
    """An op reading an input against an O(1) scale of its own (`rules._regime`)."""
    op: str                     # the op's output
    kind: str                   # the op's kind
    tensor: str                 # the input
    what: str                   # its role in the rule ("input", "logits", ...)
    saturates: bool             # above that scale the op saturates (else it is scale-free there, as a norm)
    gain: Mono                  # the op reads the input times this (`rules._regime`)
    forward_attained: bool      # the input's forward scale rests on attained claims
    change_attained: bool       # the input's change scale rests on attained claims
    parameter: bool = False     # the read is the op's own parameter (``tensor`` its name): its init scale and update
    ratio: bool = False         # the read is the tensor's init scale over its trained scale (``gain`` applied)
    diagnostic: bool = False    # report separately from derivation failures
    desideratum: bool = False   # not saturating, yet a nondegeneracy desideratum (`RegimeRead.desideratum`)

    @property
    def attained(self) -> bool:
        """Whether at least one trained-scale alternative is attained."""
        return self.forward_attained or self.change_attained

    @property
    def enforced(self) -> bool:
        """Whether this saturating (or `desideratum`) read has an attained scale and is therefore a nondegeneracy
        desideratum."""
        return (self.saturates or self.desideratum) and self.attained

    def _scales(self, derivation):
        """(forward, change) upper bounds: a tensor's, or a parameter's init (grown if zero-init) and update scale."""
        if self.parameter:
            s = derivation.scales[self.tensor]
            return (s.grown if s.sigma is None else s.sigma), s.mu
        return derivation.forward[self.tensor], derivation.delta[self.tensor]

    def scale(self, derivation):
        """The read's upper-bound envelope of forward/change alternatives, including its gain."""
        if self.ratio:
            return derivation.forward[self.tensor] - derivation.trained(self.tensor) + self.gain
        return mono_max([v for v in self._scales(derivation) if v is not None]) + self.gain

    def attained_scale(self, derivation):
        """The read's envelope of alternatives known to be attained, including its gain."""
        if self.ratio:
            return self.scale(derivation) if self.forward_attained else None
        alternatives = []
        if self.parameter:
            s = derivation.scales[self.tensor]
            init = s.sigma if s.sigma is not None else (s.grown if s.mu is None else None)
            alternatives += [v for v, attained in ((init, self.forward_attained), (s.mu, self.change_attained))
                             if attained and v is not None]
            return mono_max(alternatives) + self.gain if alternatives else None
        if self.forward_attained:
            alternatives.append(derivation.forward[self.tensor])
        if self.change_attained and derivation.attained_delta.get(self.tensor) is not None:
            alternatives.append(derivation.attained_delta[self.tensor])
        return mono_max(alternatives) + self.gain if alternatives else None


@dataclass(frozen=True)
class Desideratum:
    """A requirement beyond stability: at least one of ``alternatives`` holds (each an `Affine` that must be <= 0, as
    the rows are). A lower bound on the scale of a tensor is a lower bound on a max of terms, which is true as soon
    as any term attains it; the alternatives are those terms. One alternative is a plain row."""
    family: str                 # an entry of `assumptions.DESIDERATA`
    alternatives: tuple[Affine, ...]
    why: str
    frozen: bool = False        # a stability split on `Frozen` term rows (`solve._frozen_note`)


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

    def refuted_issues(self) -> list[Refuted]:
        """Boundary avoidance refuted (`assumptions.BOUNDARY_AVOIDANCE`) at each re-selecting op whose margin read
        (`primitives.base.margin_reads`: its ranking's init over trained scale) vanishes on a ray along which at least
        two members stay unselected in the limit (`_unselected`): there the tie survives training (task 86's addendum,
        measured in task 95), so the selection's limit is singular. Rays tried: each axis the read vanishes along,
        alone and with every axis along which it does not grow and N - k does, and `_vanishing_ray`'s; each checked
        exactly. The search is not complete (a ray using an axis the read grows along is not tried): a miss keeps the
        assumption stated, never refutes it falsely."""
        from . import rules
        from .findings import nearest_params
        issues = []
        for op in filter(rules.reselects, self.graph.ops):
            ranking = rules.operands(op)[-1].name
            ratio = self.forward[ranking] - self.trained(ranking)
            over = rules.ranked(op).dims[-1]
            axes = sorted(ratio.axes | over.size.axes | op.attrs["top"].axes)
            vanishing = [{a: Fraction(1)} for a in axes if ratio.at({a: Fraction(1)}) < 0]
            growing = {a: Fraction(1) for a in axes
                       if ratio.at({a: Fraction(1)}) <= 0 and _unselected(op, {a: Fraction(1)}) == math.inf}
            rays = vanishing + [{**growing, **ray} for ray in vanishing] + [_vanishing_ray(ratio)]
            left = [(ray, n) for ray in rays
                    if ray is not None and ratio.at(ray) < 0 and (n := _unselected(op, ray)) >= 2]
            if left:
                ray, n = left[0]
                count = "a growing number of" if n == math.inf else n
                issues.append(Refuted(
                    f"refuted: boundary avoidance at {op.output.name!r} on the ray {ray_label(ray)}: its ranking "
                    f"{ranking!r} reads {ratio} of its trained scale there, with {count} members unselected (N - k), "
                    "so the tie survives training and the selection's limit is singular",
                    nearest_params(self.graph, ranking)))
        return issues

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
            built = solve._build(self.graph, solve.resolve_assumptions(self.graph, self.assumptions), {}, zero, {})
            self.reads, self.exempt = built.reads, built.exempt

    def unmet(self) -> dict[str, dict]:
        """The stated desiderata (`Assumptions.desiderata`) this derivation violates, as the checks that report them
        (``"nondegenerate"``: `degenerate`, ``"non_lazy"``: `lazy`), restricted to the enabled and violated ones.
        ``"coupled"``: the rays where enforcement fell back to the order's solution (case split abandoned at its limit,
        or its maximum fails the exact check), with the reason. ``"conflict"``: the rays where stability proves the
        desiderata infeasible (a forced tradeoff, not a failed derivation), with the reason."""
        self._structure()
        found = {"nondegenerate": self._nondegenerate_violations(),
                 "non_lazy": {t: c for t, c in self.lazy().items() if t not in self.exempt}}
        result = {name: bad for name, bad in found.items() if name in self.assumptions.desiderata and bad}
        if self.coupled_unmet:
            result["coupled"] = dict(self.coupled_unmet)
        if self.desiderata_conflicts:
            result["conflict"] = {ray: str(conflict) for ray, conflict in self.desiderata_conflicts.items()}
        return result



MAX_CASES = 10000     # LP solves a desideratum case split may spend (`enforce`) before giving up


def _alternative_forms(choices, index: dict[Var, int], weights) -> list[list[tuple]]:
    """Each desideratum's alternatives as `solve._row_forms` rows (``index`` numbers the LP's variables)."""
    from .solve import _row_forms
    forms = iter(_row_forms([alt for d in choices for alt in d.alternatives], index, weights))
    return [[next(forms) for _ in d.alternatives] for d in choices]


def _holds(alternatives: list[tuple], point: list) -> bool:
    """Whether some alternative (`_alternative_forms`) of a desideratum holds at ``point``."""
    return any(_value(form, point) <= 1e-9 for form in alternatives)


def enforce(rows, variables: list[Var], order: list[Var], axis: str | dict[str, Fraction],
            pinned: dict[Var, Fraction], desiderata: tuple[Desideratum, ...]) -> dict[Var, Fraction]:
    """The lexicographic maximum over the rows and the desiderata (at least one alternative of each holds): the largest
    of the maxima over the polyhedra of one choice of alternatives, split on a group of desiderata (`split_groups`) one
    of which has no alternative holding at the solution. A term that is only an upper bound makes it a relaxation: the
    maximum is exact only if it passes `violates`, which the caller checks."""
    return split(rows, variables, order, axis, pinned, list(desiderata), [MAX_CASES])


def split_groups(choices, index: dict[Var, int], weights) -> list[list[tuple[Desideratum, list[tuple]]]]:
    """The desiderata (with their `_alternative_forms`) in `lp.merged` groups: one split covers a group, its k-th case
    holding every member's k-th alternative."""
    from .lp import merged
    forms = _alternative_forms(choices, index, weights)
    return [[(choices[k], forms[k]) for k in group]
            for group in merged([[(form, bound) for form, bound, *_ in alternatives] for alternatives in forms])]


def split(rows, variables, order, axis, pinned, pending: list[Desideratum], budget: list[int]):
    """One piece of the case split: the lexicographic maximum over the rows and ``pending`` desiderata, ``budget``
    (a one-element list) LP solves left. It splits on a group of desiderata (`split_groups`)."""
    from . import solve
    plain = [(d.alternatives[0], d.why) for d in pending if len(d.alternatives) == 1]
    choices = [d for d in pending if len(d.alternatives) > 1]
    budget[0] -= 1
    if budget[0] < 0:
        raise CaseSplitLimitError("the case split over the desiderata's alternatives is too large")
    point: list = []
    what = "stability and desiderata constraints"
    index = {v: i for i, v in enumerate(variables)}
    weights = {axis: Fraction(1)} if isinstance(axis, str) else axis

    def infeasible() -> solve.Infeasible:
        rows_now, pinned_now, pending_now = list(rows), dict(pinned), tuple(pending)
        return solve.Infeasible(
            f"no stable parameterization exists: every case of the {what} is infeasible",
            axis=axis if isinstance(axis, str) else ray_label(axis),
            find=lambda: solve._named_conflict(rows_now, variables, axis, pinned_now, pending_now,
                                               f"the case split over the {what} reported infeasible"))

    try:
        # a node's certificate is kept only where a completion returns (`_certify_branches` certifies the tree of a
        # returned solve); the others only steered the search
        certificates = solve._solve_certificates.get()
        emitted = None if certificates is None else []
        token = solve._solve_certificates.set(emitted)
        try:
            solution = solve._lexicographic_max(rows + plain, variables, order, axis, pinned, point, what)
            completion = complete(rows + plain, index, weights, order, pinned, choices, solution, point)
        finally:
            solve._solve_certificates.reset(token)
        if completion is not None:
            if emitted is not None:
                (certificate,) = emitted
                certificate.point = completion
                problems = solve.verify_certificate(certificate)
                if problems:
                    raise solve.CertificateValidationError(f"[{axis}] invalid completed certificate: {'; '.join(problems)}")
                certificates.append(certificate)
            return solution
        chosen = next((group for group in split_groups(choices, index, weights)
                       if not all(_holds(alternatives, point) for _, alternatives in group)), None)
    except solve.Infeasible:
        raise infeasible() from None
    except solve.Unbounded as unbounded:
        if not choices:
            raise
        # an alternative may bound it (the union is unbounded only if every piece is): split on a group that reads a
        # variable the unbounded direction moves
        solution = None
        groups = split_groups(choices, index, weights)
        chosen = next((group for group in groups if any(v in unbounded.ray for d, _ in group for alt in d.alternatives
                                                        for v, _ in alt.coeffs)), groups[0])
    if chosen is None:
        return solution
    members = [d for d, _ in chosen]
    rest = [d for d in choices if all(d is not member for member in members)]
    best = None
    for k in range(len(members[0].alternatives)):
        try:
            result = split(rows + plain + [(d.alternatives[k], d.why) for d in members], variables, order, axis, pinned,
                           rest, budget)
        except solve.Infeasible:
            continue
        key = [result[v] for v in order if v not in pinned]
        if best is None or key > best[0]:
            best = (key, result)
    if best is None:
        raise infeasible()
    return best[1]


def _unselected(op, ray: dict) -> Fraction | float:
    """A re-selecting op's members left unselected along ``ray`` in the limit, N - k (``math.inf`` where it grows): N
    the ranked input's last dim, k growing as ``attrs["top"]`` from k / N = ``attrs["exposure_constant"]`` at the base
    build (`rulelang.RuleSet.ranks`)."""
    from . import rules
    over = rules.ranked(op).dims[-1]
    a = over.size.at(ray)
    gap = over.base_size * (1 - op.attrs["exposure_constant"] if op.attrs["top"].at(ray) == a else 1)
    return gap if a == 0 else (math.inf if a > 0 and gap > 0 else 0)


def _vanishing_ray(scale) -> dict[str, Fraction] | None:
    """A ray on which ``scale`` vanishes (an axis where one does), or None."""
    if ONE.le(scale):
        return None
    axis = next((a for a in sorted(scale.axes) if scale.get(a) < 0), None)
    return {axis: Fraction(1)} if axis is not None else witness(ONE, scale)


def complete(rows, index: dict[Var, int], weights, order, pinned, choices, solution, point):
    """Complete the relaxed maximum in selected pieces without changing its objectives (``index`` numbers the LP's
    variables; ``weights``: the ray)."""
    from .lp import Polyhedron, rational_point, satisfies
    from .solve import _row_forms
    forms = _row_forms([expr for expr, _ in rows], index, weights)
    forms += [min(alternatives, key=lambda form: _value(form, point))
              for alternatives in _alternative_forms(choices, index, weights)]
    exact = [(form, bound) for form, bound, *_ in forms]
    fixed = {index[v]: value for v, value in solution.items() if v in index and (v in order or v in pinned)}
    pins = {index[v]: value for v, value in pinned.items() if v in index}
    candidate = rational_point(exact[:len(rows)], pins, point)       # it satisfies those rows
    if (all(candidate[i] == value for i, value in fixed.items())
            and satisfies(exact[len(rows):], candidate)):
        return candidate
    feasibility = Polyhedron(exact, len(index), [(floats, bound) for _, _, floats, bound in forms]).maximize({}, fixed)
    return rational_point(exact, fixed, feasibility.x) if feasibility.optimal else None


def _value(form: tuple, point: list) -> float:
    """The left side of an alternative (its `solve._row_forms` row) at a numeric LP point."""
    _, _, floats, bound = form
    return -bound + sum(coefficient * point[i] for i, coefficient in floats.items())


def violates(d, reads: tuple[Read, ...], exempt: tuple[str, ...], a, weights: dict[str, Fraction]) -> tuple[str, ...]:
    """The enabled desiderata (`Assumptions.desiderata`) the evaluated derivation ``d`` violates along ``weights``
    (axis -> rate): `Derivation.degenerate` and `lazy` read exactly on those axes' exponents."""
    from .solve import _in_stream

    def at(m: Mono) -> Fraction:
        return m.at(weights)

    def lazy() -> bool:
        for t in d.graph.tensors.values():
            if t.producer is None or _in_stream(t.producer) or t.name in exempt:
                continue
            total, own = d.delta[t.name], d.own[t.name]
            if total is None:
                continue
            natural = min(at(d.forward[t.name]), Fraction(0))
            if at(total) < natural or (own is not None and at(own) < natural):
                return True
        return False

    checks = {"non_lazy": lazy, "nondegenerate": lambda: any(at(r.attained_scale(d)) < 0 for r in reads if r.enforced)}
    return tuple(name for name in a.desiderata if checks[name]())
