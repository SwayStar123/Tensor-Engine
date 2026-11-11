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
  channel and the structure of their term, never by tensor or layer names. Each row cites the ATTAINS keys of the
  rule terms it is: the op's rule calls recorded while the engine built the LP are re-run symbolically
  (`claims.attainment.Symbolic`, the attribution the table's keys are derived with) and their terms matched to the
  row's by value; `claims.positivity.ATTAINS` says whether each is attained, assumed, or an upper bound only.

`report` joins both per parameter: the rule's exponents, its onset step, and its witness path with flags for
rows whose lower bound rests on an assumption (e.g. residual multipliers that bind only through the
grown-map attainment assumption) or is an upper bound only.

Nothing here feeds a derivation: positivity-table classification shared with the solver lives in
``claims.attainment``; this module captures completed derivations and reports on them.
"""
from __future__ import annotations

import dataclasses
import re
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from fractions import Fraction
from typing import NamedTuple
from unittest import mock

from . import primitives, rules, solve
from .assumptions import GROWN_MAP_ATTAINMENT, Assumptions
from .claims import solver_certificates as sc
from .claims import attainment
from .claims.attainment import attains_table, gated
from .errors import DerivationError
from .exponents import Affine, Var
from .graph import Op
from .lp import Polyhedron, solve_exact
from .onset import Onset, onset, zero_at_init

# =============================================================================================================
# Witness paths: preferred LP duals
# =============================================================================================================

# Row classes, easiest to witness first; the penalty of a row in the dual re-solve.
PENALTY = {"stability": 1, "init": 1, "update": 2, "requirement": 3, "local": 10, "prop": 10, "noise": 10,
           "definition": 10, "grown": 20, "stream": 50, "desideratum": 100}

_CHANGE_KINDS = frozenset({"S", *(k + channel for k in "DA" for channel in rules.CHANGE_CHANNELS)})
_TERM = re.compile(r"^term of (\w+)\[(.*)\]$")
_STREAM = re.compile(r"^(init-map|grown-map) change of stream (.*)$")
_STABLE = re.compile(r"^(?:stream (.+?)(?:'s (?:init-map|grown-map) change)? is O\(1\) per step"
                     r"|(.+?)(?: is O\(1\) at init| changes by O\(1\) per step"
                     r"|'s attained change is O\(1\) per step))$")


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
    # the rule terms the row's term is (`attainment.Symbolic`), as ATTAINS keys: one form per piece of an exact
    # minimum it reads (`solve._LPContext.minimum`; one without one), all needed
    cites: tuple[attainment.Form, ...] = ()
    assumption: str | None = None  # structural assumption the row's attainment rests on
    # the term's dependence on its op's inputs, in `claims.positivity`'s role names (x<input>, dx<input>, sigma, mu,
    # factor; "?<var>" for a variable that is none of them), with coefficients; and an activation's function
    symbols: tuple[tuple[str, Fraction], ...] = ()
    fn: str | None = None
    holds: frozenset[str] = frozenset()   # the op's structural side conditions at init (`InitStructure.met`)

    @property
    def cited(self) -> tuple[attainment.Key, ...]:
        return tuple(dict.fromkeys(key for form in self.cites for reading in form for factor in reading.factors
                                   for key in factor))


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

class _Config(NamedTuple):
    """What `attainment.Symbolic.run` re-runs of a rule call."""
    op: Op
    direction: str
    channel: str | None
    assumptions: Assumptions
    params: tuple[bool, bool, bool] | None      # which of sigma, mu, grown the rule read
    present: tuple[bool, ...]                   # which input changes are live
    deviation_axis: str | None
    deviating: tuple                            # (input index, axis, exact copy) of the inputs on a copy flow


@dataclass(frozen=True)
class _Call:
    """One rule call while the LP is built: its configuration and the values (by symbol) and context that put its
    symbolic terms into the LP (the context is read after the build: what it holds for the op's inputs is final)."""
    config: _Config
    values: dict
    ctx: object = field(compare=False)


def _call(op: Op, direction: str, xs: list, dxs: list | None, p, ctx) -> _Call:
    names = attainment.operand_names(op)        # a delta's xs are its operands (`rules.operands`)
    values = {f"x{name}": x for name, x in zip(names[:len(xs)], xs, strict=True)}
    values |= {f"dx{name}": dx for name, dx in zip(names, dxs or ()) if dx is not None}
    kinds = ("sigma", "mu", "grown")
    if p is not None:
        values |= {kind: getattr(p, kind) for kind in kinds if getattr(p, kind) is not None}
    deviating = tuple(sorted((i, axis, value is None) for (t, axis), value in ctx.deviations.items()
                             for i, x in enumerate(op.inputs) if t is x))
    values |= {f"dev{names[i]}": ctx.deviations[(op.inputs[i], axis)] for i, axis, exact in deviating if not exact}
    config = _Config(op, direction, None if direction == "forward" else str(ctx.channel), ctx.assumptions,
                     None if p is None else tuple(getattr(p, kind) is not None for kind in kinds),
                     tuple(dx is not None for dx in dxs) if dxs is not None else (True,) * len(xs),
                     ctx.deviation_axis, deviating)
    return _Call(config, values, ctx)


class _Recorder:
    def __init__(self):
        self.building = False
        self.builds: dict[int, tuple] = {}
        self.reset()

    def reset(self):
        self.op: Op | None = None
        self.phase = ""
        self.nested = False         # inside a recorded rule call
        self.calls: dict[tuple[int, str], list[_Call]] = {}   # (id(op), phase) -> its rule's calls
        self.row_ops: list[tuple[Op | None, str, object]] = []     # (op, phase, the context the row went to)


def _capture(run) -> tuple[list[sc.LexSolve], dict[int, tuple]]:
    """`solver_certificates.capture`, also recording for every LP row which op emitted it and, by phase ("forward" or
    a change / noise channel), the calls of the op's rule."""
    rec = _Recorder()
    forward, delta, build, le = rules.forward, rules.delta, solve._build, solve._LPContext.le

    def phase(op, name, ctx, call, record):
        # an LP context's calls only (`attainment.Symbolic`'s own re-runs, `solve._symbolic_forward`, are not)
        if not rec.building or not isinstance(ctx, solve._LPContext):
            return call()
        if not ctx.requirements_only:
            calls = rec.calls.setdefault((id(op), name), [])
            if (made := record()) not in calls:
                calls.append(made)
        outer = rec.op, rec.phase, rec.nested
        rec.op, rec.phase, rec.nested = op, name, True
        try:
            return call()
        finally:
            rec.nested = outer[2]
            if outer[2]:                   # a nested call; a top-level one stays: the rows of its terms come after it
                rec.op, rec.phase = outer[:2]

    def rec_forward(op, xs, p, ctx):
        return phase(op, "forward", ctx, lambda: forward(op, xs, p, ctx),
                     lambda: _call(op, "forward", xs, None, p, ctx))

    def rec_delta(op, xs, dxs, p, ctx):
        return phase(op, str(ctx.channel), ctx, lambda: delta(op, xs, dxs, p, ctx),
                     lambda: _call(op, "delta", xs, dxs, p, ctx))

    def rec_le(self, expr, bound, why):
        if rec.building:
            rec.row_ops.append((rec.op, rec.phase, self))
        return le(self, expr, bound, why)

    def rec_build(*args, **kwargs):
        rec.reset()
        rec.building = True
        try:
            built = build(*args, **kwargs)
        finally:
            rec.building = False
        rows = built.rows       # the main context's: a scratch context's rows and rule calls are no LP rows' source
        row_ops = [(op, name) for op, name, ctx in rec.row_ops if ctx.rows is rows]
        calls = {key: kept for key, records in rec.calls.items()
                 if (kept := [record for record in records if record.ctx.rows is rows])}
        rec.builds[id(rows)] = (rows, row_ops, calls, dict(built.pieces))
        return built

    patches = [(rules, "forward", rec_forward), (rules, "delta", rec_delta), (solve, "_build", rec_build),
               (solve._LPContext, "le", rec_le)]
    with ExitStack() as stack:
        for owner, attr, replacement in patches:
            stack.enter_context(mock.patch.object(owner, attr, replacement))
        calls = sc.capture(run)
    return calls, rec.builds


def _vars(term: Affine) -> list[Var]:
    return [v for v, _ in term.coeffs]


def _classify(why: str, term: Affine | None, op: Op | None) -> tuple[str, str | None, str | None, str | None]:
    """(class, channel, owner, structural assumption) of a row, from its channel and its term's variables."""
    m = _TERM.match(why)
    if m:
        channel, owner = m.groups()
        if channel.startswith("A"):                  # an attained change (`solve._attained_change`): as its change's
            channel = "D" + channel[1:]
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


def _targets(channel: str | None) -> list[str]:
    """The rule phases whose terms a row of this channel bounds."""
    if channel == "F":
        return ["forward"]
    if channel in ("Dshared", "Dlocal", "Dprop", "Dprop_grown"):
        return [channel[1:]]
    if channel is not None and channel.startswith("N"):
        return [channel[1:]]                     # the noise channel's own delta rule (the op's noise terms)
    if channel == "V":
        return [str(solve.Channel.DEVIATION)]   # the change rule run on the deviations (`copies.deviation_terms`)
    if channel == "Sprop":
        return [str(solve.Channel.PROP)]
    if channel == "S":
        return [str(c) for c in (solve.Channel.PROP_GROWN, solve.Channel.SHARED, solve.Channel.LOCAL)]
    return []


def _pieces(term: Affine, pieces: dict) -> list[Affine]:
    """The forms of a term reading exact minimums (`solve._LPContext.minimum`): one per choice of piece of each."""
    forms = [term]
    for var, coefficient in term.coeffs:
        if var.kind == "M":
            forms = [form - piece * coefficient for form in forms for piece in pieces[var]]
    return forms


def _cites(term: Affine, op: Op, targets: list[str], calls: dict, pieces: dict, symbolic: attainment.Symbolic,
           cache: dict) -> tuple[attainment.Form, ...]:
    """The row's term as rule terms (`RowInfo.cites`): the terms of the op's calls writing the row's channel (own or
    emitted) whose value is the row's (per minimum piece), else a returned max whose whole value is (all pieces)."""
    forms = []
    for form in _pieces(term, pieces):
        readings, wholes = [], {}
        for (owner, phase), records in calls.items():
            if owner != id(op):
                continue
            slots = {f"emit {target}: " for target in targets} | ({""} if phase in targets else set())
            for call in records:
                for found in _symbolic(call, symbolic, cache):
                    if found.slot not in slots:
                        continue
                    reading = attainment.Reading(
                        tuple(tuple(attainment.Key(op.kind, call.config.direction, source, index, found.role)
                                    for source, index in factor) for factor in found.factors), found.instances)
                    if form in _values(found.term, call):
                        readings.append(reading)
                    elif found.returned is not found.term and form in _values(found.returned, call):
                        wholes.setdefault(id(found.returned), []).append(reading)
        readings = readings or [attainment.whole(parts) for parts in wholes.values()]
        forms.append(tuple(dict.fromkeys(readings)))
    return tuple(forms)


def _symbolic(call: _Call, symbolic: attainment.Symbolic, cache: dict) -> list[attainment.Attributed]:
    """The call re-run symbolically; one whose branch may differ from the call's raises: a term only the re-run with
    1/dx returns (the sign of dx resolves comparisons with x, e.g. a saturation to one piece)."""
    c = call.config
    if c not in cache:
        params = None if c.params is None else rules.ParamScales(
            *(attainment.sym(kind) if on else None for kind, on in zip(("sigma", "mu", "grown"), c.params)))
        deviating = {(i, axis): exact for i, axis, exact in c.deviating}
        runs = [symbolic.run(c.op, c.direction, c.channel, c.assumptions, params, c.present, sign, c.deviation_axis,
                             deviating) or [] for sign in (1, -1)]
        signed = [Counter((f.slot, f.role, f.factors) for f in found) for found in runs]
        # one-sided: the dx run keeps both sides of a comparison the 1/dx run resolves, so it covers either branch
        cache[c] = runs[0], bool(signed[1] - signed[0])
    found, ambiguous = cache[c]
    if ambiguous:
        raise DerivationError(f"{c.op.output.name}: the symbolic re-run of its {c.channel or c.direction} rule "
                              "depends on the changes' sign")
    return found


def _values(term, call: _Call) -> list[Affine]:
    """A symbolic term at the call's values, its negative reads as the rule's context reads them: held (an exact
    form, else the variable) or, inside a saturation, the previous solve's scale."""
    values = call.values
    if attainment.SYM + "factor" in term.axes:
        values = values | {"factor": call.ctx.factor(call.config.op)}
    value = attainment.concrete(term, values)
    if value is None:
        return []
    out = []
    for hold in (True, False):
        exact, _, known = call.ctx.read_values(value, hold)
        out.append(solve._substitute(value, {**exact, **known}))
    return out


def _row_infos(call: sc.LexSolve, build: tuple, init: attainment.InitStructure, symbolic: attainment.Symbolic,
               cache: dict) -> list[RowInfo]:
    rows, row_ops, calls, pieces = build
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
        cites = (_cites(term, op, _targets(channel), calls, pieces, symbolic, cache)
                 if term is not None and op is not None and cls != "definition" else ())
        symbols = attainment.symbols(term, op) if term is not None and op is not None else ()
        infos.append(RowInfo(r, why, cls, channel, owner, op.output.name if op else None, op.kind if op else None,
                             channel == "F" or (channel is None and phase == "forward"),
                             str(term) if term is not None else "", cites, assumption, symbols,
                             primitives.of(op).variant(op) if op is not None else None,
                             init.met(op) if op is not None else frozenset()))
    return infos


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
    sets, cache, symbolic = [], {}, attainment.Symbolic()
    infos_of = [_row_infos(call, builds[id(call.rows)], init, symbolic, cache) for call in calls]
    for k, (call, infos) in enumerate(zip(calls, infos_of)):
        cert = sc.certify(call, f"lp{k}")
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
    """(status, basis) of a witness row, from the attainment table (`attains_table`). Status:
    "target":      a stability row (``scale <= 1`` itself; its terms are separate rows);
    "desideratum": a stated requirement of the solver (nondegenerate reads, non-lazy tensors), not a bound of the scales;
    "requirement": a rule's own bound (e.g. the residual depth sum at init), not a term of a scale (none cited);
    "definition":  a term of a variable the solver defines as the max of its terms (T: a tensor's trained scale);
    "assumption":  attained only under a named structural assumption (stream rows: grown-map attainment);
    "attained":    in every form of the row's term (each piece of a minimum) every reading is covered by an attained
                   one sharing a claim reading (`attainment.attained`);
    "conditional": attained only if the conditional entries' stated premises hold (unchecked; basis: those entries);
    "upper_only":  the above fails whatever the keys the table lacks (`attainment.missing`) say (basis: the upper-only
                   keys' reasons);
    "uncited":     the row's term is no rule term, or its classification needs a key the table lacks (basis: those
                   keys).
    basis: the lower-bound claims (attained), the assumption and reasons (assumption / upper_only)."""
    table = attains_table() if table is None else table
    if row.cls == "stability":
        return "target", []
    if row.cls in ("desideratum", "definition"):
        return row.cls, [row.why]
    if row.cls == "requirement":
        return "requirement", []
    found = {key: gated(key, table[key], lambda: row.holds) for key in row.cited if key in table}
    reasons = [f"{key.source}#{key.index}: {detail}" for key, (how, detail) in found.items() if how == "upper_only"]
    if row.assumption:
        return "assumption", [row.assumption] + reasons
    missing = attainment.missing((reading for form in row.cites for reading in form), table)
    if missing or not row.cites or not all(row.cites):
        return "uncited", [str(tuple(key)) for key in missing]
    if attainment.attained(row.cites, found):
        return "attained", list(dict.fromkeys(detail or key.source for key, (how, detail) in found.items()
                                              if how in ("exact", "lower")))
    granted = {key: ("lower", detail) if how == "conditional" else (how, detail) for key, (how, detail) in found.items()}
    if attainment.attained(row.cites, granted):
        return "conditional", [detail for how, detail in found.values() if how == "conditional"]
    return "upper_only", reasons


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
                       if w.status in ("assumption", "conditional", "upper_only", "uncited")})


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
                cites = ", ".join(f"{key.source}#{key.index}" for key in w.row.cited) or "-"
                when = "" if w.onset is None else f" from step {w.onset}"
                lines.append(f"    [{w.row.index:3}] y={w.multiplier} {w.row.cls:11} {w.row.why}  ({w.row.term})"
                             f"  claims: {cites}; {w.status}{when}")
    return "\n".join(lines)


def nondegeneracy(run) -> tuple[solve.Derivation, Onset, list[WitnessSet], list[ParamReport]]:
    """Everything at once for ``run()``, a call of `derive` / `derive_for`."""
    derivation, sets = witnesses(run)
    on = onset_of(derivation)
    return derivation, on, sets, report(derivation, sets, on)
