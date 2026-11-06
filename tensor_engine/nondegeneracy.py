"""Nondegeneracy of a derivation: when each rate switches on, and which LP rows witness it.

The solver's exponents are maxima under "scale <= 1" rows. They are the true (attained) rates only if a
binding row is attained: the tensor that stops mu from growing really reaches c N^0 with c > 0. This module
supplies the two engine-side pieces of that argument (docs: the nondegeneracy plan, D1 and D5):

* **Onset** ("Theta(1) from step k"): the structural-zero analysis of `tensor_engine.onset`,
  which `solve.derive` also runs to reject exact zero-init saddles.
* **Witness paths.** For every maximised variable of every lexicographic solve, an optimal LP dual (its support
  is the chain of binding rows that stops the variable from growing). The LPs are degenerate, so the dual face
  is re-solved with a penalty on hard row classes (local / propagated / grown / stream rows) to get short
  witnesses made of init-forward rows, one own-update row and a stability row. Rows are classified by their
  channel and the structure of their term, never by tensor or layer names. Each row cites the claims its rule
  used (recorded while the engine built the LP), and the lower-bound table `claims.positivity.ATTAINS` (if
  present) says whether that claim term is attained, assumed, or an upper bound only.

`report` joins both per parameter: the rule's exponents, its onset step, and its witness path with flags for
rows whose lower bound rests on an assumption (e.g. residual multipliers that bind only through the
grown-map attainment assumption) or is an upper bound only.

Nothing here feeds a derivation: positivity-table classification shared with the solver lives in
``claims.attainment``; this module captures completed derivations and reports on them.
"""
from __future__ import annotations

import dataclasses
import re
import sys
from contextlib import ExitStack
from dataclasses import dataclass, field
from fractions import Fraction
from unittest import mock

from . import primitives, rules, solve
from .assumptions import GROWN_MAP_ATTAINMENT
from .claims import CLAIMS
from .claims import core as claims_core
from .claims import solver_certificates as sc
from .claims import attainment
from .claims.attainment import ClaimRef, MATCHES, attains_table
from .exponents import ONE, Affine, Var
from .graph import Op
from .lp import Polyhedron, solve_exact
from .onset import Onset, onset, zero_at_init

# =============================================================================================================
# Witness paths: preferred LP duals
# =============================================================================================================

# Row classes, easiest to witness first; the penalty of a row in the dual re-solve.
PENALTY = {"stability": 1, "init": 1, "update": 2, "requirement": 3, "local": 10, "prop": 10, "noise": 10,
           "definition": 10, "grown": 20, "stream": 50, "desideratum": 100}

_CHANGE_KINDS = frozenset({"S", *("D" + channel for channel in rules.CHANGE_CHANNELS)})
_TERM = re.compile(r"^term of (\w+)\[(.*)\]$")
_STREAM = re.compile(r"^(init-map|grown-map) change of stream (.*)$")
_STABLE = re.compile(r"^(?:stream (.+?)(?:'s (?:init-map|grown-map) change)? is O\(1\) per step"
                     r"|(.+) (?:is O\(1\) at init|changes by O\(1\) per step))$")


# How a claim term relates to a row's term, most specific first:
#   "term":     the row's term is this claim term's output;
#   "shifted":  it is the claim term plus a constant (e.g. a gain the rule adds after the claim);
#   "coef":     the rule read this claim term's coefficient (``Claim.coef``), e.g. an update's action gain;
#   "constant": the row's constant part is this claim term's output (a gain computed through ``exponent``);
#   "used":     the rule invoked the claim for the op, but none of the above ties it to this row.
# Gains ("coef", "constant") are tied to a row only if they come from the same side of the weight: a term
# carrying a parameter's update exponent (mu) takes its gain from the update action (`rules.update_gains`),
# any other term from the other claims.
UPDATE_SCOPE = "update_gains"


@dataclass
class RowInfo:
    index: int
    why: str
    cls: str                      # a key of PENALTY
    channel: str | None           # F / delta channel / stream channel; None for stability or requirement rows
    owner: str | None             # the tensor (or stream) the row bounds
    op: str | None                # the op whose rule emitted the row (its output's name)
    op_kind: str | None
    init: bool                    # an init (forward) row; else a training (per-step change) row
    term: str = ""                # the bounded term, for term rows
    claims: tuple[ClaimRef, ...] = ()
    assumption: str | None = None  # structural assumption the row's attainment rests on
    # the term's dependence on its op's inputs, in `claims.positivity`'s role names (x<i>, dx<i>, sigma, mu,
    # factor; "?<var>" for a variable that is none of them), with coefficients; and an activation's function
    symbols: tuple[tuple[str, Fraction], ...] = ()
    fn: str | None = None
    emitted: bool = False         # a term another channel's call sent here ("emit local" / "emit shared")
    holds: frozenset[str] = frozenset()   # the op's structural side conditions at init (`InitStructure.met`)

    @property
    def cited(self) -> tuple[ClaimRef, ...]:
        """The claim terms the row's term comes from: those of the most specific match found (alternatives:
        any one of them attains the term)."""
        for how in MATCHES:
            refs = tuple(c for c in self.claims if c.how == how)
            if refs:
                return refs
        return ()


@dataclass
class Witness:
    target: str                   # e.g. "mu[W_out]"
    value: Fraction
    dual: dict[int, Fraction]     # multipliers by row index (the witness path is their support)
    preferred: bool               # False: the penalised re-solve failed and HiGHS's dual was kept
    highs: dict[int, Fraction] = field(default_factory=dict)   # the engine certificate's dual, for comparison

    @property
    def rows(self) -> list[int]:
        return sorted(self.dual)


@dataclass
class WitnessSet:
    """Witnesses for one lexicographic solve (one `_solve_axis` call)."""
    label: str
    axis: str | dict
    certificate: sc.Certificate   # the engine's certificate with the preferred duals as its steps
    rows: list[RowInfo]
    witnesses: dict[str, Witness]


# ----- recording the rows' provenance while the engine builds its LP ----------------------------------------

class _Recorder:
    def __init__(self):
        self.building = False
        self.builds: dict[int, tuple] = {}
        self.reset()

    def reset(self):
        self.op: Op | None = None
        self.phase = ""
        self.calls: dict[tuple[int, str], list] = {}   # (id(op), phase) -> [(claim, term, outputs, update)]
        self.current: list | None = None
        self.emitted: dict[tuple[int, str], list[str]] = {}  # (id(op), to channel) -> phases that emitted
        self.row_ops: list[tuple[Op | None, str]] = []
        self.grown: dict[int, list[tuple[Affine, Fraction, Affine]]] = {}   # id(op) -> `_grown_terms`

    def record(self, claim: str, term: int | None, outputs) -> None:
        if self.building and self.current is not None:
            self.current.append((claim, term, outputs, _in_update_scope()))


def _in_update_scope() -> bool:
    """Whether the claim is being evaluated inside `rules.update_gains` (an update's action on its input)."""
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_globals is rules.__dict__ and frame.f_code.co_name == UPDATE_SCOPE:
            return True
        frame = frame.f_back
    return False


def _original_term(claim, j: int) -> int | None:
    """Index of ``claim.terms[j]`` in the registered claim (`rules._present` evaluates a sub-claim)."""
    full = CLAIMS.get(claim.name)
    if full is None or j >= len(claim.terms):
        return None
    try:
        return full.terms.index(claim.terms[j])
    except ValueError:
        return None


def _capture(run) -> tuple[list[sc.LexSolve], dict[int, tuple]]:
    """`solver_certificates.capture`, also recording for every LP row which op emitted it and which claims the
    op's rule used (by phase: "forward" or a delta channel)."""
    rec = _Recorder()
    exponent, coef, value = claims_core.Claim.exponent, claims_core.Claim.coef, claims_core.Claim.value
    forward, delta, build = rules.forward, rules.delta, solve._build
    le, emit = solve._LPContext.le, solve._Channels.emit

    def rec_exponent(self, **inputs):
        out = exponent(self, **inputs)
        rec.record(self.name, None, [(_original_term(self, j), o) for j, o in enumerate(out)])
        return out

    def rec_coef(self, term, name):
        rec.record(self.name, term, None)
        return coef(self, term, name)

    def rec_value(self, name):
        rec.record(self.name, None, None)
        return value(self, name)

    def phase(op, name, call):
        if not rec.building:
            return call()
        key = (id(op), name)
        outer = rec.current
        rec.op, rec.phase = op, name
        rec.current = rec.calls.setdefault(key, [])     # forward runs twice (bounds, exact scales): both emit rows
        result = call()
        rec.current = outer
        return result

    def rec_forward(op, xs, p, ctx):
        terms = phase(op, "forward", lambda: forward(op, xs, p, ctx))
        if rec.building and p is not None and p.grown is not None:
            rec.building = False
            try:
                rec.grown.setdefault(id(op), []).extend(_grown_terms(forward, op, xs, p, ctx))
            finally:
                rec.building = True
        return terms

    def rec_delta(op, xs, dxs, p, ctx):
        return phase(op, ctx.channel, lambda: delta(op, xs, dxs, p, ctx))

    def rec_emit(self, channel, term):
        if rec.building and rec.op is not None:
            rec.emitted.setdefault((id(rec.op), channel), []).append(rec.phase)
        return emit(self, channel, term)

    def rec_le(self, expr, bound, why):
        if rec.building:
            rec.row_ops.append((rec.op, rec.phase))
        return le(self, expr, bound, why)

    def rec_build(*args, **kwargs):
        rec.reset()
        rec.building = True
        try:
            built = build(*args, **kwargs)
        finally:
            rec.building = False
        rows = built.rows
        rec.builds[id(rows)] = (rows, list(rec.row_ops), dict(rec.calls), dict(rec.emitted), dict(rec.grown))
        return built

    patches = [(claims_core.Claim, "exponent", rec_exponent), (claims_core.Claim, "coef", rec_coef),
               (claims_core.Claim, "value", rec_value), (rules, "forward", rec_forward), (rules, "delta", rec_delta),
               (solve, "_build", rec_build), (solve._LPContext, "le", rec_le),
               (solve._LPContext, "require_le", rec_le), (solve._Channels, "emit", rec_emit)]
    with ExitStack() as stack:
        for owner, attr, replacement in patches:
            stack.enter_context(mock.patch.object(owner, attr, replacement))
        calls = sc.capture(run)
    return calls, rec.builds


def _grown_terms(forward, op: Op, xs: list, p, ctx) -> list[tuple[Affine, Fraction, Affine]]:
    """The forward terms that carry the parameter's grown scale (a pretrained weight's grown part, held at its pinned
    value in the LP), as (term, the grown scale's coefficient in it, the grown scale): the rule re-run with the grown
    scale symbolic, in a scratch context, then evaluated at the value it was given."""
    var = Var("grown", op.param.name)
    grown = p.grown if isinstance(p.grown, Affine) else Affine(p.grown)
    scratch = solve._LPContext(ctx.assumptions, ctx.known)
    symbolic = forward(op, xs, dataclasses.replace(p, grown=Affine.var(var)), scratch)
    out = []
    for term in symbolic:
        term = term if isinstance(term, Affine) else Affine(term)
        coefficient = dict(term.coeffs).get(var, Fraction(0))
        if coefficient:
            out.append((solve._substitute(term, {var: grown}), coefficient, grown))
    return out


def _vars(term: Affine) -> list[Var]:
    return [v for v, _ in term.coeffs]


def _classify(why: str, term: Affine | None, op: Op | None) -> tuple[str, str | None, str | None, str | None]:
    """(class, channel, owner, structural assumption) of a row, from its channel and its term's variables."""
    m = _TERM.match(why)
    if m:
        channel, owner = m.groups()
        kinds = {v.kind for v in _vars(term)}
        changes = kinds & _CHANGE_KINDS
        if channel == "T":                           # a tensor's trained scale: the max of its own F and D terms
            return "definition", channel, owner, None
        if channel == "F":
            return ("grown" if "mu" in kinds else "init"), channel, owner, None
        if channel == "Dshared" or (channel == "Dlocal" and "mu" in kinds):   # Dlocal: a routed update's fluctuation
            return ("grown" if "mu" in kinds and changes else "update"), channel, owner, None
        if channel.startswith("N"):                  # a fresh-per-step noise channel (`rules.NOISE_CHANNELS`)
            return "noise", channel, owner, None
        return ("local" if channel == "Dlocal" else "prop"), channel, owner, None
    m = _STREAM.match(why)
    if m:
        route, owner = m.groups()
        if route == "init-map":
            return "prop", "Sprop", owner, None     # propagated stream change: a random (CLT) sum
        return "stream", "S", owner, GROWN_MAP_ATTAINMENT.name   # grown-map changes add coherently over depth
    m = _STABLE.match(why)
    if m:
        return "stability", None, m.group(1) or m.group(2), None
    return "requirement", None, (op.output.name if op else None), None


def _claim_refs(term: Affine | None, records: list, carries_update: bool) -> tuple[ClaimRef, ...]:
    """Claims recorded for a row's rule, each with how it relates to the row's term (most specific first); gains read
    in an update's scope relate only to a term that ``carries_update``."""
    refs = []
    for claim, term_index, outputs, update in records:
        same_side = update == carries_update
        if outputs is None:
            how = "coef" if term_index is not None and same_side and term is not None else "used"
            refs.append(ClaimRef(claim, term_index, how))
        else:
            refs += [ClaimRef(claim, j, attainment.match(term, out, same_side)) for j, out in outputs]
    order = {how: i for i, how in enumerate(MATCHES + ("used",))}
    best: dict[tuple, ClaimRef] = {}
    for ref in refs:
        key = (ref.claim, ref.term)
        if key not in best or order[ref.how] < order[best[key].how]:
            best[key] = ref
    return tuple(sorted(best.values(), key=lambda r: order[r.how]))


def _row_infos(call: sc.LexSolve, build: tuple, init: attainment.InitStructure) -> list[RowInfo]:
    rows, row_ops, calls, emitted, grown_terms = build
    producers = {op.output.name: op for op, _ in row_ops if op is not None}
    infos = []
    for r, (expr, why) in enumerate(call.rows):
        op, phase = row_ops[r]
        m, s = _TERM.match(why), _STREAM.match(why)
        term = None
        if m:
            op = producers.get(m.group(2), op)
            term = expr + Affine.var(Var(m.group(1), m.group(2)))
        elif s:
            route, owner = s.groups()
            term = expr + Affine.var(Var("Sprop" if route == "init-map" else "S", owner))
        cls, channel, owner, assumption = _classify(why, term, op)
        phases: list[str] = []
        if channel == "F":
            phases = ["forward"]
        elif channel in ("Dshared", "Dlocal", "Dprop", "Dprop_grown"):
            c = channel[1:]
            phases = [c] + [p for p in emitted.get((id(op), c), []) if p != c]
        elif channel is not None and channel.startswith("N"):
            phases = [channel[1:]]                   # the noise channel's own delta rule (the op's noise terms)
        elif channel == "Sprop":
            phases = [solve.Channel.PROP]
        elif channel == "S":
            phases = [solve.Channel.PROP_GROWN, solve.Channel.SHARED, solve.Channel.LOCAL]
        elif cls == "requirement":       # a rule's own `require_le(x, 1)`: x is the bounded quantity
            term, phases = expr, [phase]
        records = [rec for p in phases for rec in calls.get((id(op), p), [])] if op is not None else []
        refs = _claim_refs(term, records, term is not None and any(v.kind == "mu" for v in _vars(term)))
        symbols = attainment.symbols(term, op) if term is not None and op is not None else ()
        regrown = _grown_refs(term, records, grown_terms.get(id(op), ())) if channel == "F" else None
        if regrown is not None:
            refs, coefficient = regrown
            symbols = tuple(sorted(dict(symbols, grown=coefficient).items()))
        if term is not None and not any(ref.how in MATCHES for ref in refs):
            refs += _pseudo_source(term, symbols)
        infos.append(RowInfo(r, why, cls, channel, owner, op.output.name if op else None, op.kind if op else None,
                             channel == "F" or (channel is None and phase == "forward"),
                             str(term) if term is not None else "", refs, assumption, symbols,
                             primitives.of(op).variant(op) if op is not None else None,
                             _emitted(channel, term),
                             init.met(op) if op is not None else frozenset()))
    return infos


def _emitted(channel: str | None, term: Affine | None) -> bool:
    """Whether the other update-driven channel's call emitted a change row's term: it reads that channel's change, or
    it is in "local" and reads an update acting on no change (live only in the "shared" call; a grown map acting on
    the local change is the local call's own term)."""
    other = {"Dlocal": "Dshared", "Dshared": "Dlocal"}.get(channel)
    kinds = {v.kind for v in _vars(term)} if term is not None else set()
    return other is not None and (other in kinds or (channel == "Dlocal" and "mu" in kinds
                                                     and not kinds & _CHANGE_KINDS))


def _grown_refs(term: Affine, records: list, grown_terms) -> tuple[tuple[ClaimRef, ...], Fraction] | None:
    """A forward term that carries a pinned grown scale (`_grown_terms`) is a pretrained weight's grown part acting as
    an update (`rules.forward`): its claims are the update's, matched with the grown part taken out. (refs, the grown
    scale's coefficient), or None where the term carries none or no claim matches it so."""
    for concrete, coefficient, grown in grown_terms:
        if concrete == term:
            refs = _claim_refs(term - grown * coefficient, records, True)
            return (refs, coefficient) if any(ref.how in MATCHES for ref in refs) else None
    return None


def _pseudo_source(term: Affine, symbols: tuple) -> tuple[ClaimRef, ...]:
    """A term no claim produced: a rule passing one input's exponent (or a parameter's own update) through unchanged:
    `claims.positivity.ATTAINS`'s "passthrough". ``symbols``: the term's roles (`attainment.symbols`); a variable that
    is none of the op's inputs or parameter scales ("?<var>") is no passthrough."""
    if (term.const != ONE or len(term.coeffs) != 1 or term.coeffs[0][1] != 1 or not symbols
            or symbols[0][0].startswith("?")):
        return ()
    return (ClaimRef("passthrough", 0, "term"),)


def _preferred_dual(cert: sc.Certificate, fixed: dict[int, Fraction], target: int,
                    penalty: list[float]) -> dict[int, Fraction] | None:
    """Optimal dual multipliers for max x_target with ``fixed`` held, chosen on the optimal face to minimise the
    penalty (short, easy witness paths). Exact: rationalised and solved exactly on their support, with dual
    objective = the certified optimum x*[target]. None if that fails."""
    rows, n = cert.rows, len(cert.names)
    free = [i for i in range(n) if i not in fixed]
    col = {i: k for k, i in enumerate(free)}
    cost = [bound - sum(c * fixed[i] for i, c in form.items() if i in fixed) for form, bound in rows]
    equations: list[dict[int, Fraction]] = [{} for _ in free]
    for r, (form, _) in enumerate(rows):
        for i, c in form.items():
            if i in col:
                equations[col[i]][r] = c
    constraints = [({r: -Fraction(1)}, Fraction(0)) for r in range(len(rows))]
    equalities = []
    for i, form in enumerate(equations):
        value = Fraction(int(free[i] == target))
        equalities.append((form, value))
    poly = Polyhedron(constraints, len(rows))
    first = poly.maximize({r: -float(value) for r, value in enumerate(cost)}, equalities=equalities)
    if not first.optimal:
        return None
    second = poly.maximize({r: -value for r, value in enumerate(penalty)},
                           extra=[({r: value for r, value in enumerate(cost)},
                                   cert.point[target])], equalities=equalities)
    if not second.optimal:
        return None
    support = [r for r, y in enumerate(second.x) if y > 1e-9]

    def repair(indices):
        equations = [({r: rows[r][0][i] for r in indices if i in rows[r][0]}, Fraction(int(i == target)))
                     for i in free]
        equations.append(({r: cost[r] for r in indices}, cert.point[target]))
        return solve_exact(equations, indices)

    exact = repair(support)
    if exact is None or any(y < 0 for y in exact.values()):
        support = sorted(set(support) | {r for r, y in enumerate(first.x) if y > 1e-9})
        exact = repair(support)
    if exact is None or any(y < 0 for y in exact.values()):
        return None
    return {r: y for r, y in exact.items() if y != 0}


def _zero(derivation: solve.Derivation) -> list[str]:
    """A derivation's parameters with no init scale."""
    return [name for name, r in derivation.params.items() if r.sigma is None]


def witnesses(run, penalty: dict[str, float] | None = None):
    """(derivation, [WitnessSet per lexicographic solve]) for ``run()``, a call of `derive` / `derive_for`.

    Every witness is an exact dual certificate on its selected piece; union optimality needs
    `solver_certificates.verify` with matching uniqueness data."""
    penalty = {**PENALTY, **(penalty or {})}
    result = {}
    calls, builds = _capture(lambda: result.setdefault("d", run()))
    init = attainment.InitStructure(result["d"].graph, *zero_at_init(result["d"].graph, _zero(result["d"])))
    sets = []
    for k, call in enumerate(calls):
        cert = sc.certify(call, f"lp{k}")
        infos = _row_infos(call, builds[id(call.rows)], init)
        # the rows after the engine's own: the solver's single-alternative desiderata (`Assumptions.desiderata`)
        infos += [RowInfo(r, cert.whys[r], "desideratum", None, None, None, None, False)
                  for r in range(len(infos), len(cert.rows))]
        weights = [penalty[info.cls] for info in infos]
        fixed = {i: cert.point[i] for i in cert.pins}
        steps, found = [], {}
        for t, highs in cert.steps:
            dual = _preferred_dual(cert, fixed, t, weights)
            preferred = dual is not None
            if dual is None:
                dual = highs
            steps.append((t, dual))
            found[cert.names[t]] = Witness(cert.names[t], cert.point[t], dual, preferred, highs)
            fixed[t] = cert.point[t]
        chosen = dataclasses.replace(cert, steps=steps)
        problems = sc.verify_certificate(chosen, piece=True)
        if problems:
            raise RuntimeError(f"{chosen.label}: preferred duals do not verify: {problems}")
        sets.append(WitnessSet(cert.label, call.axis, chosen, infos, found))
    return result["d"], sets


# =============================================================================================================
# Attainment table (from the lower-bound claims) and the report
# =============================================================================================================

def row_status(row: RowInfo, table: dict | None = None) -> tuple[str, list[str]]:
    """(status, basis) of a witness row, from the attainment table (`attains_table`; the row's direction is
    "forward" for init rows, "delta" for training rows). Status:
    "target":      a stability row (``scale <= 1`` itself; its terms are separate rows);
    "desideratum": a stated requirement of the solver (nondegenerate reads, non-lazy tensors), not a bound of the scales;
    "requirement": a rule's own bound (e.g. the residual depth sum at init); attained iff the bounded quantity is;
    "definition":  a term of a variable the solver defines as the max of its terms (T: a tensor's trained scale);
    "assumption":  attained only under a named structural assumption (stream rows: grown-map attainment);
    "attained":    a cited claim term is exact or has a lower-bound claim (cited terms are alternatives);
    "upper_only":  every cited claim term is an upper bound only (basis: the reasons);
    "uncited":     no table entry for the row's claim terms.
    basis: the lower-bound claims (attained), the assumption and reasons (assumption / upper_only)."""
    table = attains_table() if table is None else table
    if row.cls == "stability":
        return "target", []
    direction = "forward" if row.init else "delta"
    found = [(ref, value) for ref in row.cited for value in attainment.entries(table, row, direction, ref)]
    reasons = [f"{ref.claim}#{ref.term}: {detail}" for ref, (how, detail) in found if how == "upper_only"]
    if row.cls in ("desideratum", "definition"):
        return row.cls, [row.why]
    if row.cls == "requirement":
        return "requirement", [f"{ref.claim}#{ref.term}" for ref in row.cited]
    if row.assumption:
        return "assumption", [row.assumption] + reasons
    attained = [detail or ref.claim for ref, (how, detail) in found if how in ("exact", "lower")]
    if attained:
        return "attained", attained
    if reasons:
        return "upper_only", reasons
    return "uncited", []


@dataclass
class WitnessRow:
    row: RowInfo
    multiplier: Fraction
    status: str
    basis: list[str]
    onset: int | None             # step from which the row's tensor is nonzero (F) / changes (D, S)


@dataclass
class ParamReport:
    name: str
    kind: str                     # "param" or "factor" (a derived free multiplier)
    sigma: object
    mu: object
    onset: int | None             # first optimizer step with a nonzero update (params)
    witness: dict[str, list[WitnessRow]]   # target variable @ axis -> rows

    @property
    def flags(self) -> list[str]:
        return sorted({f"{w.row.why}: {w.status}" for rows in self.witness.values() for w in rows
                       if w.status in ("assumption", "upper_only", "uncited")})


def onset_of(derivation: solve.Derivation, strict: bool = True) -> Onset:
    """`onset` for a derivation's graph with its zero-initialised parameters."""
    return onset(derivation.graph, _zero(derivation), strict=strict)


def _row_onset(row: RowInfo, on: Onset) -> int | None:
    if row.owner is None:
        return None
    if row.init:
        return on.nonzero.get(row.owner)
    return on.change.get(row.owner)


def report(derivation: solve.Derivation, sets: list[WitnessSet], on: Onset | None = None) -> list[ParamReport]:
    """Per parameter (and derived multiplier): exponents, onset step, and the witness path of each of its
    maximised variables in each single-axis solve."""
    on = on or onset_of(derivation)
    table = attains_table()
    out = []
    entries = [(name, "param", r.sigma, r.mu, on.update.get(name), [f"sigma[{name}]", f"mu[{name}]"])
               for name, r in derivation.params.items()]
    entries += [(name, "factor", None, m, None, [f"alpha[{name}]"]) for name, m in derivation.factors.items()]
    for name, kind, sigma, mu, step, targets in entries:
        paths = {}
        for ws in sets:
            if not isinstance(ws.axis, str):
                continue
            for target in targets:
                w = ws.witnesses.get(target)
                if w is None:
                    continue
                rows = []
                for r in w.rows:
                    info = ws.rows[r]
                    status, basis = row_status(info, table)
                    rows.append(WitnessRow(info, w.dual[r], status, basis, _row_onset(info, on)))
                paths[f"{target} @ {ws.axis}"] = rows
        out.append(ParamReport(name, kind, sigma, mu, step, paths))
    return out


def format_report(reports: list[ParamReport]) -> str:
    lines = []
    for p in reports:
        sigma = "0 (zero init)" if p.sigma is None else p.sigma
        head = f"{p.name}: alpha = {p.mu}" if p.kind == "factor" else f"{p.name}: sigma = {sigma}, mu = {p.mu}"
        if p.kind == "param" and p.mu is None:
            head += " (frozen)"
        elif p.kind == "param":
            head += f", update from step {p.onset if p.onset is not None else 'never'}"
        lines.append(head + (" (multiplier)" if p.kind == "factor" else ""))
        for key, rows in p.witness.items():
            lines.append(f"  {key}:")
            for w in rows:
                cites = ", ".join(f"{c.claim}#{c.term}" if c.term is not None else c.claim
                                  for c in w.row.cited) or "-"
                when = "" if w.onset is None else f" from step {w.onset}"
                lines.append(f"    [{w.row.index:3}] y={w.multiplier} {w.row.cls:11} {w.row.why}  ({w.row.term})"
                             f"  claims: {cites}; {w.status}{when}")
    return "\n".join(lines)


def nondegeneracy(run) -> tuple[solve.Derivation, Onset, list[WitnessSet], list[ParamReport]]:
    """Everything at once for ``run()``, a call of `derive` / `derive_for`."""
    derivation, sets = witnesses(run)
    on = onset_of(derivation)
    return derivation, on, sets, report(derivation, sets, on)
