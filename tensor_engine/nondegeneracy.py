"""Nondegeneracy of a derivation: when each rate switches on, and which LP rows witness it.

The solver's exponents are maxima under "scale <= 1" rows. They are the true (attained) rates only if a
binding row is attained: the tensor that stops mu from growing really reaches c N^0 with c > 0. This module
supplies the two engine-side pieces of that argument (docs: the nondegeneracy plan, D1 and D5):

* **Onset** ("Theta(1) from step k"): the structural-zero analysis of `tensor_engine.onset` (re-exported here),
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
depth-coherence assumption) or is an upper bound only.

The solver reuses only the positivity-table classification for negative forward-scale reads; witness selection and
reporting otherwise only read completed derivations.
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
from .activations import at_zero as activation_at_zero  # noqa: F401  (tests read it here)
from .assumptions import DEPTH_COHERENCE
from .claims import CLAIMS
from .claims import core as claims_core
from .claims import solver_certificates as sc
from .exponents import ONE, Affine, Var
from .graph import Graph, Op
from .lp import Polyhedron
from .onset import DegenerateInit, Onset, onset  # noqa: F401  (re-exported)

# =============================================================================================================
# Witness paths: preferred LP duals
# =============================================================================================================

# Row classes, easiest to witness first; the penalty of a row in the dual re-solve.
PENALTY = {"stability": 1, "init": 1, "update": 2, "requirement": 3, "local": 10, "prop": 10, "noise": 10,
           "grown": 20, "stream": 50, "desideratum": 100}

_TERM = re.compile(r"^term of (\w+)\[(.*)\]$")
_STREAM = re.compile(r"^change of stream (.*)$")
_STABLE = re.compile(r"^(?:stream (.+) changes by O\(1\) per step"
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
MATCHES = ("term", "shifted", "coef", "constant")
UPDATE_SCOPE = "update_gains"


@dataclass(frozen=True)
class ClaimRef:
    claim: str
    term: int | None
    how: str


@dataclass
class RowInfo:
    index: int
    why: str
    cls: str                      # a key of PENALTY
    channel: str | None           # "F", "Dshared", "Dlocal", "Dprop", "S"; None for stability / requirement rows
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
    emitted: bool = False         # a shared change a random weight rotated into the local channel ("emit local")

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
        return phase(op, "forward", lambda: forward(op, xs, p, ctx))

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
        rows = built[0]
        rec.builds[id(rows)] = (rows, list(rec.row_ops), dict(rec.calls), dict(rec.emitted))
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


def _vars(term: Affine) -> list[Var]:
    return [v for v, _ in term.coeffs]


def _classify(why: str, term: Affine | None, op: Op | None) -> tuple[str, str | None, str | None, str | None]:
    """(class, channel, owner, structural assumption) of a row, from its channel and its term's variables."""
    m = _TERM.match(why)
    if m:
        channel, owner = m.groups()
        kinds = {v.kind for v in _vars(term)}
        changes = kinds & {"Dshared", "Dlocal", "Dprop", "S"}
        if channel == "F":
            return ("grown" if "mu" in kinds else "init"), channel, owner, None
        if channel == "Dshared":
            return ("grown" if "mu" in kinds and changes else "update"), channel, owner, None
        if channel.startswith("N"):                  # a fresh-per-step noise channel (`rules.NOISE_CHANNELS`)
            return "noise", channel, owner, None
        return ("local" if channel == "Dlocal" else "prop"), channel, owner, None
    m = _STREAM.match(why)
    if m:
        kinds = {v.kind for v in _vars(term)}
        if not kinds & {"mu", "Dshared", "Dlocal"}:
            return "prop", "S", m.group(1), None     # propagated stream change: a random (CLT) sum
        return "stream", "S", m.group(1), DEPTH_COHERENCE.name   # blocks' own updates add coherently over depth
    m = _STABLE.match(why)
    if m:
        return "stability", None, m.group(1) or m.group(2), None
    return "requirement", None, (op.output.name if op else None), None


def _match(term: Affine | None, out, same_side: bool) -> str:
    if term is None:
        return "used"
    if isinstance(out, Affine) and out.coeffs:
        diff = term - out
        if diff.coeffs:
            return "used"
        return "term" if diff.const == ONE else "shifted"
    const = out.const if isinstance(out, Affine) else out
    if not term.coeffs:
        return "term" if const == term.const else "used"
    # a unit gain ties only on the update side (an update's action on a fixed-size input), not to any O(1) claim
    unit_ok = const != ONE or any(v.kind == "mu" for v in _vars(term))
    return "constant" if same_side and unit_ok and const == term.const else "used"


def _claim_refs(term: Affine | None, records: list) -> tuple[ClaimRef, ...]:
    """Claims recorded for a row's rule, each with how it relates to the row's term (most specific first)."""
    carries_update = term is not None and any(v.kind == "mu" for v in _vars(term))
    refs = []
    for claim, term_index, outputs, update in records:
        same_side = update == carries_update
        if outputs is None:
            how = "coef" if term_index is not None and same_side and term is not None else "used"
            refs.append(ClaimRef(claim, term_index, how))
        else:
            refs += [ClaimRef(claim, j, _match(term, out, same_side)) for j, out in outputs]
    order = {how: i for i, how in enumerate(MATCHES + ("used",))}
    best: dict[tuple, ClaimRef] = {}
    for ref in refs:
        key = (ref.claim, ref.term)
        if key not in best or order[ref.how] < order[best[key].how]:
            best[key] = ref
    return tuple(sorted(best.values(), key=lambda r: order[r.how]))


def _row_infos(call: sc.LexSolve, build: tuple) -> list[RowInfo]:
    rows, row_ops, calls, emitted = build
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
            term = expr + Affine.var(Var("S", s.group(1)))
        cls, channel, owner, assumption = _classify(why, term, op)
        phases: list[str] = []
        if channel == "F":
            phases = ["forward"]
        elif channel in ("Dshared", "Dlocal", "Dprop"):
            c = channel[1:]
            phases = [c] + [p for p in emitted.get((id(op), c), []) if p != c]
        elif channel is not None and channel.startswith("N"):
            phases = [channel[1:]]                   # the noise channel's own delta rule (the op's noise terms)
        elif channel == "S":
            phases = list(solve.CHANNELS)
        elif cls == "requirement":       # a rule's own `require_le(x, 1)`: x is the bounded quantity
            term, phases = expr, [phase]
        records = [rec for p in phases for rec in calls.get((id(op), p), [])] if op is not None else []
        refs = _claim_refs(term, records)
        if term is not None and not any(ref.how in MATCHES for ref in refs):
            refs += _pseudo_source(term)
        infos.append(RowInfo(r, why, cls, channel, owner, op.output.name if op else None, op.kind if op else None,
                             channel == "F" or (channel is None and phase == "forward"),
                             str(term) if term is not None else "", refs, assumption,
                             _symbols(term, op) if term is not None and op is not None else (),
                             primitives.of(op).variant(op) if op is not None else None,
                             channel == "Dlocal" and any(v.kind == "Dshared" for v in _vars(term))))
    return infos


def _pseudo_source(term: Affine) -> tuple[ClaimRef, ...]:
    """A term no claim produced: a rule passing one input's exponent (or a parameter's own update) through unchanged:
    `claims.positivity.ATTAINS`'s "passthrough"."""
    if term.const != ONE or len(term.coeffs) != 1 or term.coeffs[0][1] != 1:
        return ()
    return (ClaimRef("passthrough", 0, "term"),)


def _input_of(op: Op, var: Var) -> int | None:
    """Which input of ``op`` an F / D / S variable is the scale or change of."""
    for i, t in enumerate(op.inputs):
        if var.kind != "S" and t.name == var.owner:
            return i
        if var.kind == "S":
            try:
                if Graph.stream_of(t).name == var.owner:
                    return i
            except ValueError:
                pass
    return None


def _symbols(term: Affine, op: Op) -> tuple[tuple[str, Fraction], ...]:
    """The term's variables named as `claims.positivity` roles name the rule's inputs."""
    out: dict[str, Fraction] = {}
    for v, c in term.coeffs:
        i = _input_of(op, v) if v.kind in ("F", "Dshared", "Dlocal", "Dprop", "S") else None
        if i is not None:
            name = f"x{i}" if v.kind == "F" else f"dx{i}"
        elif v.kind in ("sigma", "mu") and op.param is not None and v.owner == op.param.name:
            name = v.kind
        elif v.kind == "alpha" and v.owner == op.output.name:
            name = "factor"
        else:
            name = f"?{v}"
        out[name] = out.get(name, Fraction(0)) + c
    return tuple(sorted(out.items()))


_ROLE_TOKEN = re.compile(r"([+-]?)(?:([0-9/]+)\*)?([A-Za-z_][A-Za-z0-9_]*|1)")
# constants in the LP (helper gains, fixed multipliers, an input of fixed or exactly known scale) carry no variable
_FOLDED = {"gain", "factor", "1"}


def _role_symbols(role: str) -> tuple[str, str, dict[str, Fraction]]:
    """(function prefix, slot prefix, symbols) of an ATTAINS role such as "relu: dx0" or "emit local: dx0+sigma"."""
    fn = slot = ""
    parts = [p.strip() for p in role.split(":")]
    body = parts[-1]
    for prefix in parts[:-1]:
        if prefix.startswith("in") or prefix.startswith("emit"):
            slot = prefix
        else:
            fn = prefix
    symbols: dict[str, Fraction] = {}
    for sign, coef, name in _ROLE_TOKEN.findall(body):
        value = Fraction(coef) if coef else Fraction(1)
        symbols[name] = symbols.get(name, Fraction(0)) + (-value if sign == "-" else value)
    return fn, slot, symbols


def role_matches(row: RowInfo, role: str) -> bool:
    """Whether an ATTAINS role describes the row's term. The LP folds constants into the term's constant part, so
    roles are compared on the variables only: helper gains, multipliers and "1" are ignored, and an input scale x<i>
    the row does not carry (a graph input, or a norm's exactly known input scale) is ignored too. The LP uses one
    variable mu for a parameter's step and its accumulated updates, so a role's "grown" reads as mu."""
    fn, slot, wanted = _role_symbols(role)
    if slot.startswith("in") or (fn and fn != row.fn) or slot.startswith("emit") != row.emitted:
        return False
    have = dict(row.symbols)
    have.pop("factor", None)
    canon: dict[str, Fraction] = {}
    for name, c in wanted.items():
        if name in _FOLDED or (name.startswith("x") and name not in have):
            continue
        name = "mu" if name == "grown" else name
        canon[name] = canon.get(name, Fraction(0)) + c
    return canon == have


def forward_upper_only(op: Op, term: Affine, records: list[tuple[str, tuple]], table: dict) -> bool:
    """Whether a forward term is classified only as an upper bound by the positivity table."""
    term = term if isinstance(term, Affine) else Affine(term)
    refs = []
    for claim, outputs in records:
        refs.extend(ClaimRef(claim, index, how) for index, output in enumerate(outputs)
                    if (how := _match(term, output, False)) in MATCHES)
    if not refs:
        return False
    row = RowInfo(-1, "", "init", "F", op.output.name, op.output.name, op.kind, True, str(term), tuple(refs),
                  symbols=_symbols(term, op), fn=primitives.of(op).variant(op))
    found = [value for ref in row.cited for value in _entries(table, row, "forward", ref)]
    return bool(found) and all(how == "upper_only" for how, _ in found)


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
        return sc._solve_exact(equations, indices)

    exact = repair(support)
    if exact is None or any(y < 0 for y in exact.values()):
        support = sorted(set(support) | {r for r, y in enumerate(first.x) if y > 1e-9})
        exact = repair(support)
    if exact is None or any(y < 0 for y in exact.values()):
        return None
    return {r: y for r, y in exact.items() if y != 0}


def witnesses(run, penalty: dict[str, float] | None = None):
    """(derivation, [WitnessSet per lexicographic solve]) for ``run()``, a call of `derive` / `derive_for`.

    Every witness is an exact dual certificate on its selected piece; union optimality needs
    `solver_certificates.verify` with matching uniqueness data."""
    penalty = {**PENALTY, **(penalty or {})}
    result = {}
    calls, builds = _capture(lambda: result.setdefault("d", run()))
    sets = []
    for k, call in enumerate(calls):
        cert = sc.certify(call, f"lp{k}")
        infos = _row_infos(call, builds[id(call.rows)])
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

def attains_table() -> dict[tuple, tuple[str, str]]:
    """`claims.positivity.ATTAINS`, read as (op kind, direction, claim or "passthrough", term, role) -> (how, detail):
    how is "exact", "lower" (detail: the lower-bound claim) or "upper_only" (detail: the reason)."""
    from .claims import positivity
    out = {}
    for key, value in positivity.ATTAINS.items():
        how, _, detail = str(value).partition(":")
        out[key] = (how.strip(), detail.strip())
    return out


def _entries(table: dict, row: RowInfo, direction: str, ref: ClaimRef) -> list[tuple[str, str]]:
    """The table entries of one cited claim term: those whose role matches the row's term (`role_matches`); if no
    role matches, all of the claim term's entries (the role could not be resolved: e.g. a variable of another op)."""
    prefix = (row.op_kind, direction, ref.claim, ref.term)
    keys = [k for k in table if k[:4] == prefix]
    matching = [k for k in keys if len(k) < 5 or role_matches(row, k[4])]
    return [table[k] for k in (matching or keys)]


def row_status(row: RowInfo, table: dict | None = None) -> tuple[str, list[str]]:
    """(status, basis) of a witness row, from the attainment table (`attains_table`; the row's direction is
    "forward" for init rows, "delta" for training rows). Status:
    "target":      a stability row (``scale <= 1`` itself; its terms are separate rows);
    "desideratum": a stated requirement of the solver (nondegenerate reads, non-lazy tensors), not a bound of the scales;
    "requirement": a rule's own bound (e.g. the residual depth sum at init); attained iff the bounded quantity is;
    "assumption":  attained only under a named structural assumption (stream rows: depth coherence);
    "attained":    a cited claim term is exact or has a lower-bound claim (cited terms are alternatives);
    "upper_only":  every cited claim term is an upper bound only (basis: the reasons);
    "uncited":     no table entry for the row's claim terms.
    basis: the lower-bound claims (attained), the assumption and reasons (assumption / upper_only)."""
    table = attains_table() if table is None else table
    if row.cls == "stability":
        return "target", []
    direction = "forward" if row.init else "delta"
    found = [(ref, value) for ref in row.cited for value in _entries(table, row, direction, ref)]
    reasons = [f"{ref.claim}#{ref.term}: {detail}" for ref, (how, detail) in found if how == "upper_only"]
    if row.cls == "desideratum":
        return "desideratum", [row.why]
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
                       if w.status in ("assumption", "upper_only")})


def onset_of(derivation: solve.Derivation, strict: bool = True) -> Onset:
    """`onset` for a derivation's graph with its zero-initialised parameters."""
    zero = [name for name, r in derivation.params.items() if r.sigma is None and not r.param.pretrained]
    return onset(derivation.graph, zero, strict=strict)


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
