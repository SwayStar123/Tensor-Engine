"""The desiderata the solver imposes beyond stability, and the case split that enforces them.

Stability is "scale <= 1" (upper bounds), which leaves rescaling gauges and the residual multiplier against the blocks'
learning rates undetermined. `Assumptions.desiderata` adds lower bounds on scales: nondegenerate reads (a tensor an op reads
through a saturating function has init scale Theta(1)) and non-lazy tensors (no computed tensor's own change is below its
init scale). A lower bound on a max of terms is a disjunction over the terms (`Desideratum`), so the feasible set is a
union of polyhedra; `enforce` takes the lexicographic maximum over it by case split, and `solve._solve` keeps the result only
where the exact check (`violates`) passes. `DesiderataReport` is what a `solve.Derivation` reports about them
(`degenerate`, `unmet`, `undetermined`, `gauge`, `uniqueness`)."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .exponents import ONE, Affine, Mono, Var
from .errors import CaseSplitLimitError


@dataclass(frozen=True)
class Desideratum:
    """A requirement beyond stability: at least one of ``alternatives`` holds (each an `Affine` that must be <= 0, as
    the rows are). A lower bound on the scale of a tensor is a lower bound on a max of terms, which is true as soon
    as any term attains it; the alternatives are those terms. One alternative is a plain row."""
    family: str                 # an entry of `assumptions.DESIDERATA`
    alternatives: tuple[Affine, ...]
    why: str


class DesiderataReport:
    """Mixin of `solve.Derivation` (fields `reads`, `exempt`, `enforced`, `desiderata_builder`, `desiderata_built`,
    `uniqueness_report` are declared there): what the derivation says about the desiderata."""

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
        (`uniqueness.Tradeoff`) between an objective lowered and one raised. Empty: the derivation is order independent
        up to the gauge on every axis."""
        return self.uniqueness().undetermined()

    def gauge(self):
        """The rescaling symmetries the derivation fixes by convention (`uniqueness.GaugeDirection` per axis): the
        upstream-most scale of each is set at its largest allowed value."""
        return self.uniqueness().gauge()

    def degenerate(self) -> dict[str, Mono | tuple[Mono, ...]]:
        """Complete nonlinear inputs that are not Theta(1), keyed by their diagnostic subject."""
        self._structure()
        return {requirement.subject: (requirement.alternatives[0] if len(requirement.alternatives) == 1
                                      else requirement.alternatives)
                for requirement in self.active_nonlinear_requirements()
                if not requirement.satisfied}

    def active_nonlinear_requirements(self):
        """Requirements whose primitive rules rest only on attained claims."""
        self._structure()
        return tuple(requirement for requirement in self.nonlinear_requirements
                     if requirement.output not in self.exempt)

    def nonlinear_violations(self) -> set[tuple[str, str, str, tuple[Mono, ...]]]:
        """Exact primitive requirements whose complete inputs are not identically Theta(1)."""
        return {(requirement.op, requirement.output, requirement.what, requirement.alternatives)
                for requirement in self.active_nonlinear_requirements()
                if not requirement.satisfied}

    def _structure(self) -> None:
        """Fill `reads` and `exempt` where the derivation was built by `evaluate` (not solved): read them off the
        graph."""
        if self.reads is None or self.exempt is None:
            zero = {name for name, p in self.graph.params.items() if p.zero_init}
            from . import solve
            _, _, self.reads, self.exempt = solve._build(
                self.graph, solve.resolve_assumptions(self.graph, self.assumptions), {}, zero, {})

    def unmet(self) -> dict[str, dict]:
        """The stated desiderata (`Assumptions.desiderata`) this derivation violates, as the checks that report them:
        ``{"nondegenerate": degenerate(), "non_lazy": lazy()}`` restricted to the enabled ones and to the violated.
        ``"coupled"`` records sampled rays where joint enforcement failed, with the fallback reason; these can be
        unmet even when each individual axis satisfies the requirements."""
        self._structure()
        found = {"nondegenerate": self.degenerate(),
                 "non_lazy": {t: c for t, c in self.lazy().items() if t not in self.exempt}}
        result = {name: bad for name, bad in found.items() if name in self.assumptions.desiderata and bad}
        if self.coupled_unmet:
            result["coupled"] = dict(self.coupled_unmet)
        return result



MAX_CASES = 500       # LP solves a desideratum case split may spend (`enforce`) before giving up


def _holds(desideratum: Desideratum, variables: list[Var], point: list, axis) -> bool:
    """Whether some alternative of the desideratum holds at ``point`` (values of ``variables``), along ``axis``."""
    weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
    index = {v: i for i, v in enumerate(variables)}
    for alt in desideratum.alternatives:
        const = float(sum(w * alt.const.get(a) for a, w in weights.items()))
        if const + sum(float(c) * point[index[v]] for v, c in alt.coeffs) <= 1e-9:
            return True
    return False


def enforce(rows, variables: list[Var], order: list[Var], axis: str | dict[str, Fraction],
            pinned: dict[Var, Fraction], desiderata: tuple[Desideratum, ...]) -> dict[Var, Fraction]:
    """The lexicographic maximum over the rows and the desiderata (at least one alternative of each holds).

    The feasible set is a union of polyhedra, one per choice of alternatives, and the lexicographic maximum over a
    union is the lexicographically largest of the maxima over the pieces. So: solve over the rows with the
    single-alternative desiderata as rows; if some other desideratum has no alternative holding at the solution, split
    on it (one subproblem per alternative, each a row) and keep the lexicographically largest feasible result.

    The alternatives read the LP's bound variables where no exact expression exists, so the set is a relaxation of the
    exact requirement: its maximum is the exact one only if it satisfies the exact check (`violates`), which the
    caller makes."""
    return split(rows, variables, order, axis, pinned, list(desiderata), [MAX_CASES])


def split(rows, variables, order, axis, pinned, pending: list[Desideratum], budget: list[int]):
    """One piece of the case split: the lexicographic maximum over the rows and ``pending`` desiderata, ``budget``
    (a one-element list) LP solves left."""
    from . import solve
    plain = [(d.alternatives[0], d.why) for d in pending if len(d.alternatives) == 1]
    choices = [d for d in pending if len(d.alternatives) > 1]
    budget[0] -= 1
    if budget[0] < 0:
        raise CaseSplitLimitError("the case split over the desiderata's alternatives is too large")
    point: list = []
    try:
        solution = solve._lexicographic_max(rows + plain, variables, order, axis, pinned, point,
                                            "stability and desiderata constraints")
        chosen = next((d for d in choices if not _holds(d, variables, point, axis)), None)
    except solve.Unbounded as unbounded:
        if not choices:
            raise
        # an alternative may bound it (the union is unbounded only if every piece is): split on a desideratum that reads
        # a variable the unbounded direction moves
        solution = None
        chosen = next((d for d in choices if any(v in unbounded.ray for alt in d.alternatives for v, _ in alt.coeffs)),
                     choices[0])
    if chosen is None:
        return solution
    rest = [d for d in choices if d is not chosen]
    best = None
    for alt in chosen.alternatives:
        try:
            result = split(rows + plain + [(alt, chosen.why)], variables, order, axis, pinned, rest, budget)
        except solve.Infeasible:
            continue
        key = [result[v] for v in order if v not in pinned]
        if best is None or key > best[0]:
            best = (key, result)
    if best is None:
        raise solve.Infeasible(f"[{axis}] no alternative of the desideratum '{chosen.why}' is attainable")
    return best[1]


def violates(d, reads: tuple[str, ...], exempt: tuple[str, ...], a, weights: dict[str, Fraction]) -> bool:
    """Whether the evaluated derivation ``d`` violates an enabled desideratum (`Assumptions.desiderata`) along
    ``weights`` (axis -> rate): `Derivation.degenerate` and `lazy` read exactly on those axes' exponents."""
    from .solve import _in_stream

    def at(m: Mono) -> Fraction:
        return sum((w * m.get(axis) for axis, w in weights.items()), Fraction(0))

    if "nondegenerate" in a.desiderata and any(
            requirement.exponent(weights) != 0 for requirement in d.nonlinear_requirements
            if requirement.output not in exempt):
        return True
    if "non_lazy" in a.desiderata:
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
