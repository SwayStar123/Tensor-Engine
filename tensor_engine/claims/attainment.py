"""Read and match the per-primitive positivity classifications."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property
from fractions import Fraction
from typing import NamedTuple

from .. import measurable, primitives, provenance, roles, rules
from ..assumptions import (NONCANCELLING_CHANGE_TERMS, NONCANCELLING_SUM_TERMS, OFFSET_MEAN_KEPT,
                           SYMMETRIC_ACT_INPUT, UNIFORM_GROWTH, Assumptions)
from ..exponents import Affine, Envelope, Mono, Var, is_envelope, is_mono, maxes_reported
from ..errors import DerivationError
from ..graph import Graph, Op
from ..param_geometry import LOOKUP_ENCODINGS
from ..defn.term import Start
from ..primitives.base import backward_cuts, default_start, floor_bound, sign_symmetric_draw
from ..rules import CHANGE_CHANNELS, NOISE_CHANNELS
from .core import Bounds, attributing, requirement_read, unlogged
from .linear import LINEAR_LOOKUP_ROWS
from .positivity import OFFSET_FORWARD_READINGS, READINGS, ROW_RESTS, STRUCTURAL, SYMMETRIC_READS, render_role

# the variables naming an op input's scale (x) or change (dx); a noise channel's (`solve`: ``"N" + channel``, per tensor
# or per stream) is its change, the trained scale T its scale
_INPUT_KINDS = frozenset({"F", "T", "S", "Sprop", *("D" + channel for channel in CHANGE_CHANNELS)})
_NOISE_KINDS = frozenset("N" + channel for channel in NOISE_CHANNELS)


class Key(NamedTuple):
    """A `positivity.ATTAINS` key."""
    op_kind: str
    direction: str
    source: str
    index: int
    role: str


class Table(dict):
    """``positivity.ATTAINS`` as (how, detail) pairs (`attains_table`). A key it lacks whose source claim is unattained
    (`Claim.unattained`) reads upper_only with the claim's reason where every listed key of its (source, term index) is
    upper_only (or none is): those readings are upper bounds whatever their role (e.g. a route's flip term at any margin
    exponent, whose roles scale with it). Any other missing key stays missing."""

    def __init__(self, entries: dict):
        super().__init__(entries)
        self.decided = frozenset(key[2:4] for key, (how, _) in entries.items() if how != "upper_only")

    def __missing__(self, key):
        from . import CLAIMS
        claim = CLAIMS.get(key[2])
        if claim is None or not claim.unattained or tuple(key[2:4]) in self.decided:
            raise KeyError(key)
        return "upper_only", claim.unattained

    def __contains__(self, key):
        try:
            self[key]
        except KeyError:
            return False
        return True

    def defaulted(self, key) -> bool:
        """Whether ``key`` reads its unattained claim's default, unlisted."""
        return not dict.__contains__(self, key) and key in self


def attains_table() -> Table:
    """Read ``positivity.ATTAINS`` into structured status/detail pairs."""
    from . import positivity
    entries = {}
    for key, value in positivity.ATTAINS.items():
        how, _, detail = str(value).partition(":")
        entries[key] = (how.strip(), detail.strip())
    return Table(entries)


def settled(factor: tuple, table: Table) -> bool:
    """Whether the table classifies every alternative of a factor upper_only: a reading with such a factor is not
    attained, even conditionally, whatever its other factors' keys."""
    return all(key in table and table[key][0] == "upper_only" for key in factor)


def missing(readings, table: Table) -> list:
    """The keys of ``readings`` the table lacks that their classification depends on: those of readings with no
    `settled` factor."""
    return sorted({key for reading in readings if not any(settled(f, table) for f in reading.factors)
                   for factor in reading.factors for key in factor if key not in table})


def input_names(op: Op) -> tuple[str, ...]:
    """How roles name op's inputs (x<name>, dx<name>, in<name>, dev<name>): by slot (`attrs["slots"]`, so an absent
    optional slot renames no other), else by position. Each slot has its own symbol, so an input that is an earlier
    one's tensor (q is k) gives the roles of distinct inputs, its values that tensor's."""
    return tuple(f"_{slot}" for slot in op.attrs.get("slots", ())) or tuple(map(str, range(len(op.inputs))))


def operand_names(op: Op) -> tuple[str, ...]:
    """`input_names`, then the further operands a forward or delta reads (`rules.operands`) by position."""
    names = input_names(op)
    return names + tuple(map(str, range(len(names), len(rules.operands(op)))))


def role_prefix(op: Op) -> str:
    """What every role of op's terms starts with: the op's variant, where its claims differ by one."""
    variant = primitives.of(op).variant(op)
    return "" if variant is None else f"{variant}: "


def symbols(term: Affine, op: Op) -> tuple[tuple[str, Fraction], ...]:
    """Name a term's variables as positivity-table roles name the rule's inputs."""
    out: dict[str, Fraction] = {}
    names = operand_names(op)
    for var, coefficient in term.coeffs:
        index = _input_of(op, var) if var.kind in _INPUT_KINDS or var.kind in _NOISE_KINDS else None
        if index is not None:       # a noise row reads its inputs' trained scales T as x, their noise as dx
            name = f"x{names[index]}" if var.kind in ("F", "T") else f"dx{names[index]}"
        elif var.kind in ("sigma", "mu", "grown") and op.param is not None and var.owner == op.param.name:
            name = var.kind
        elif var.kind == "alpha" and var.owner == op.output.name:
            name = "factor"
        else:
            name = f"?{var}"
        out[name] = out.get(name, Fraction(0)) + coefficient
    return tuple(sorted(out.items()))


Factor = tuple[Key, ...]       # alternative keys of one needed factor (one claim, one value)


def _symmetric(facts, op) -> bool | None:
    return True if measurable.symmetric_input(facts, op) else None


# READINGS premises a use decides from the graph: key -> (premise, decision (facts, op): True: it holds there, not
# charged; False: it fails there, the entry reads upper_only (`gated`) and is recorded failed (`InitStructure.refuted`);
# None: charged)
DECIDED_READS = {**{key: (SYMMETRIC_ACT_INPUT, _symmetric) for key in SYMMETRIC_READS},
                 **{key: (OFFSET_MEAN_KEPT, measurable.offset_mean) for key in OFFSET_FORWARD_READINGS},
                 **{key: (NONCANCELLING_SUM_TERMS, measurable.summed_terms)
                    for key, premises in READINGS.items()      # forward rows only: dv, dw and g are not init-uncorrelated
                    if key[1] == "forward" and NONCANCELLING_SUM_TERMS in premises}}


class Reading(NamedTuple):
    """A rule term of a scale's value: its factors (all needed) and the claim readings and helper calls it rests on
    (`Symbolic` instances; a passthrough term's own, per slot and role)."""
    factors: tuple[Factor, ...]
    instances: frozenset[str]


Form = tuple[Reading, ...]     # a scale term (or one piece of a minimum): every rule term of its value


def attained(forms: tuple[Form, ...], found: dict) -> bool:
    """Whether every form (all needed) has each reading covered: by an attained reading (every factor has an exact or
    lower-bound key) that shares one of its instances. An exact or lower key says the instance's output (one claim
    reading, or one helper call's gain) is at least its term, whatever the claim's `terms_kind`; the readings of one
    form have one value, so an attained one shows a shared output reaches it. A reading of other instances stands in
    for none. ``found``: the keys' (how, detail) table entries."""
    def lower(key):
        return key in found and found[key][0] in ("exact", "lower")

    def covered(form):
        ok = [r for r in form if all(any(lower(key) for key in factor) for factor in r.factors)]
        return all(any(r is q or r.instances & q.instances for q in ok) for r in form)
    return all(covered(form) for form in forms)


def gated(key: tuple, value: tuple[str, str], holds: Callable[[], frozenset[str]]) -> tuple[str, str]:
    """A table entry for one op: a lower or conditional entry reads as upper_only where the op misses a structural side
    condition (`positivity.STRUCTURAL`) or its decided premise fails there (`DECIDED_READS`); ``holds`` returns the
    op's met conditions and decided premises not failing (`InitStructure.met`), called only for such an entry."""
    decided = DECIDED_READS.get(key)
    required = [*STRUCTURAL.get(key, {}), *([decided[0].name] if decided else [])]
    if value[0] not in ("lower", "conditional") or not required:
        return value
    met = holds()
    missing = [condition for condition in required if condition not in met]
    if decided and decided[0].name in missing:
        return "upper_only", f"{value[1]} needs {decided[0].name}, which fails at this op"
    if missing:
        return "upper_only", f"{value[1]} needs {', '.join(missing)}, not derived from the graph for this op"
    return value


_NAME = r"\d+|_\w+"         # an input's name in a role (`input_names`: a position or a slot)
_SYMBOL = re.compile(rf"(?:\d+(?:/\d+)?\*)?(?:dx|dev|x)({_NAME})")       # an input's symbol, coefficient first
_IN_SLOT = re.compile(rf"in({_NAME})")       # a backward role's result slot, `in<name>: `


def _in_slot(role: str) -> str | None:
    """The input a role's ``in<name>: `` slot names, None for a role without one."""
    slot, sep, _ = role.partition(": ")
    match = _IN_SLOT.fullmatch(slot) if sep else None
    return None if match is None else match[1]


def _names_operands(op: Op, role: str) -> bool:
    """Whether a role (its prefix stripped) names only op's inputs (its slot) and operands (its symbols): a row of
    another configuration (an absent slot) names one op lacks."""
    slot = _in_slot(role)
    if slot is not None and slot not in input_names(op):
        return False
    names = operand_names(op)
    return all(m is None or m[1] in names for m in map(_SYMBOL.fullmatch, re.split(r"[+-]", role.rpartition(": ")[2])))


def _by_reading() -> dict[tuple, list[tuple[Key, tuple[str, str]]]]:
    """`attains_table`'s entries by (op kind, direction, source, index)."""
    rows: dict[tuple, list[tuple[Key, tuple[str, str]]]] = {}
    for key, value in attains_table().items():
        rows.setdefault(key[:4], []).append((Key(*key), value))
    return rows


def _entries(table: dict, name: str, indices: tuple[int, ...], op: Op, direction: str) -> dict[int, list]:
    """By term index of a reading of ``name`` at op, ``table``'s entries naming it."""
    prefix = role_prefix(op)
    return {i: [(key, value) for key, value in table.get((op.kind, direction, name, i), ())
                if key.role.startswith(prefix) and _names_operands(op, key.role[len(prefix):])]
            for i in indices}


class Unattained:
    """Where a graph's claim readings are not attained. A claim with `Claim.unattained`: where the op says so
    (`Primitive.unattained_inputs`). An UPPER claim (`Claim.bounds`): at each term whose ATTAINS entries at the op (its
    role prefix, the reading's direction), `gated` on ``structure()``, include an upper_only one; a conditional entry is
    attained, its premises stated (`positivity.READINGS`). A term with no entry while another term has one reads
    unattained (conservative: an equal-valued alternative of a listed term, or one with no lower bound)."""

    def __init__(self, graph: Graph, structure: Callable[[], InitStructure]):
        self.graph, self.structure = graph, structure
        self.rows = provenance.once_in_scope("attains_table", None, None, _by_reading, False)
        self._gaps: dict[tuple, frozenset[str]] = {}       # `gaps`, per (op, direction, claims, absent changes)

    def upper(self, claim, op: Op, direction: str) -> frozenset[Key]:
        """The unattained keys of an UPPER claim's reading at op, an unlisted term's with role None (none for a claim
        with `Claim.unattained`); a reading no term of which has an entry raises."""
        if claim.bounds is not Bounds.UPPER or claim.unattained or not claim.terms or requirement_read():
            return frozenset()          # no term read, or a requirement's: it reaches no result
        indices = claim.term_indices or tuple(range(len(claim.terms)))
        rows = provenance.once_in_scope("attains", (id(op), direction, claim.name, indices), op,
                                         lambda: _entries(self.rows, claim.name, indices, op, direction))
        if not any(rows.values()):
            raise DerivationError(f"{op.output.name}: {op.kind}'s {direction} rule reads {claim.name}, an upper bound "
                                  "with no positivity.ATTAINS entry there")
        out = set()
        for i, listed in rows.items():
            if not listed:
                out.add(Key(op.kind, direction, claim.name, i, None))
            out |= {key for key, value in listed
                    if gated(key, value, lambda: self.structure().met(op))[0] == "upper_only"}
        return frozenset(out)

    def inputs(self, op: Op, used, direction: str) -> frozenset[int]:
        """The inputs of op whose results rest on an unattained reading among ``used``: those its claims' backward
        keys flow to (``in<name>: ``; every one for an unlisted term), every one for another direction."""
        found: set[int] = set()
        every = frozenset(range(max(1, len(op.inputs))))
        names = input_names(op)
        for claim in dict.fromkeys(used):        # (a claim's hash reads all its terms)
            if claim.unattained:
                found |= primitives.of(op).unattained_inputs(op, claim, self.graph)
            for key in self.upper(claim, op, direction):
                if direction != "backward" or key.role is None:
                    found |= every
                else:
                    found.add(names.index(_in_slot(key.role[len(role_prefix(op)):])))
        return frozenset(found)

    def terms(self, claim, op: Op, direction: str) -> frozenset[int]:
        """The unattained term indices of a reading of ``claim`` at op."""
        if claim.unattained and primitives.of(op).unattained_inputs(op, claim, self.graph):
            return frozenset(claim.term_indices or range(len(claim.terms)))
        return frozenset(key.index for key in self.upper(claim, op, direction))

    def gaps(self, op: Op, direction: str, claims: frozenset[str], absent: frozenset[str]) -> frozenset[str]:
        """The roles (slot included, variant left out) of ``claims``' readings at op that no attained entry covers in
        some variant of op's function, as the core's `unattainedRoles`; a role reading an ``absent`` operand's change
        names no term."""
        key = (id(op), direction, claims, absent)
        if key not in self._gaps:
            head = role_prefix(op).partition(" (")[0].removesuffix(": ")
            gone = {f"dx{n}" for n in absent}
            listed, reached = set(), set()
            for (kind, d, claim, _), rows in self.rows.items():
                if (kind, d) != (op.kind, direction) or claim not in claims:
                    continue
                for entry, value in rows:
                    variant, role = entry.role.split(": ", 1) if head else ("", entry.role)
                    symbols = {m[0].rpartition("*")[2]
                               for m in map(_SYMBOL.fullmatch, re.split(r"[+-]", role.rpartition(": ")[2])) if m}
                    if variant.partition(" (")[0] != head or not _names_operands(op, role) or symbols & gone:
                        continue
                    listed.add((claim, variant, role))
                    if gated(entry, value, lambda: self.structure().met(op))[0] != "upper_only":
                        reached.add((claim, variant, role))
            self._gaps[key] = frozenset(role for _, _, role in listed - reached)
        return self._gaps[key]


class InitStructure:
    """What `positivity.STRUCTURAL`'s predicates read of a graph at init. ``zero``, ``zeros``: the parameters zero at
    init and each tensor's exact-zero flag there (`onset.zero_at_init`); ``assumptions``: the derivation's (a
    predicate reading an unresolved one fails closed)."""

    def __init__(self, graph: Graph, zero: frozenset[str], zeros: dict[str, bool], assumptions: Assumptions):
        self.graph = graph
        self.zero, self.zeros = zero, zeros
        self.assumptions = assumptions
        self.parity = provenance.init_provenance(graph).parity
        users: dict[str, list[Op]] = {}
        for o in graph.ops:
            if o.param is not None:
                users.setdefault(o.param.name, []).append(o)
        # the parameters whose sign flip is a symmetry of the init law: fresh, sign-symmetric draws at every use whose
        # term declares a drawn start (a traced draw of a ones-start gain is not one)
        self.symmetric = frozenset(
            name for name, uses in users.items() if self.fresh(uses[0].param)
            and all(sign_symmetric_draw(o) and default_start(o) is Start.DRAW for o in uses))
        blocks = roles.blocks(graph).values()
        repeated = {o for block in blocks for o in block.ops}
        # an op outside every repeated block runs once: any symmetric source no repeated op uses flips exactly there
        once = frozenset(name for name in self.symmetric if not any(o in repeated for o in users[name]))
        self._sources: dict[Op, frozenset[str]] = dict.fromkeys(graph.ops, once)
        for block in blocks:
            inside = set(block.ops)
            sources = frozenset(name for name in self.symmetric if all(o in inside for o in users[name])
                                and not graph.params[name].depth_tied)
            self._sources.update(dict.fromkeys(block.ops, sources))
        self._met: dict[Op, frozenset[str]] = {}
        self._delta_claims: dict[Op, frozenset[str] | None] = {}
        # the ops that renormalise a nonzero quantity (not eps-dominated, `Primitive.eps_dominated`, nor on a floored
        # divisor's floor-bound branch, `floor_bound`: its output ms is m / eps, no lower bound by construction) and
        # meet their structural conditions: a greatest fixed point, from the candidates down (`renormalised` reads it)
        self._renormalising = {o for o in graph.ops if primitives.of(o).renormalises_output(o) and not floor_bound(o)
                               and not primitives.of(o).eps_dominated(o, [self.zeros[t.name] for t in o.inputs])}
        failing = True
        while failing:
            failing = {o for o in graph.ops if o in self._renormalising
                       and not all(holds(o, self) for holds in self._conditions(o).values())}
            self._renormalising -= failing

    def fresh(self, param) -> bool:
        """Randomly or constantly initialised: neither zero at init nor pretrained."""
        return param.name not in self.zero and not param.pretrained

    def nonzero(self, t) -> bool:
        """Not identically zero at init: a zero tensor has every parity and no positive ms."""
        # a stream reads at a typical layer: with x_0 = norm(0) = 0 a nonzero-bias branch makes it nonzero, but x_0
        # itself is not renormalised, so its renormalised-inputs condition still fails
        return not self.zeros[t.name]

    def flip_sources(self, op: Op) -> frozenset[str]:
        """The random weights whose sign flip is an exact symmetry of the init law at every run of op: in a repeated
        block its per-layer weights (used only in the block, not shared across depth), outside one the weights no
        repeated op uses. Randomly initialised (not zero, constant or pretrained); constant-param primitives are
        excluded even under a random init law: their parity rules need not include the parameter's flip."""
        return self._sources.get(op, frozenset())

    def renormalised(self, t) -> bool:
        """Whether ms(t) is bounded below per draw by construction: t is nonzero at init and its producer renormalises
        its output (`Primitive.renormalises_output`) and meets its own structural conditions; a stream tensor if its
        start is and so is every update (the induction over depth)."""
        if not self.nonzero(t) or t.producer is None:
            return False
        op = t.producer
        if op.stream_role == "start":
            updates = [o for o in self.graph.ops
                       if o.stream_role == "update" and self.graph.stream_of(o.output) is t]
            return self.renormalised(op.inputs[0]) and all(o in self._renormalising for o in updates)
        return op in self._renormalising

    def _conditions(self, op: Op) -> dict:
        return {name: holds for key, conditions in STRUCTURAL.items() if key[0] == op.kind
                for name, holds in conditions.items()}

    def met(self, op: Op) -> frozenset[str]:
        """The structural side conditions of op's kind that op meets, and the decided premises of its kind's entries
        (`DECIDED_READS`) not failing at op."""
        if op not in self._met:
            premises = {premise.name for key, (premise, _) in DECIDED_READS.items()
                        if key[0] == op.kind and self.decided(key, op) is not False}
            structural = {name for name, holds in self._conditions(op).items() if holds(op, self)}
            self._met[op] = frozenset(structural | premises)
        return self._met[op]

    def delta_claims(self, op: Op) -> frozenset[str] | None:
        """The claims op's change rule reads under the assumptions (its update's structure), every operand change and
        parameter part live (a frozen parameter's update absent); None where the rule refuses that configuration."""
        if op not in self._delta_claims:
            param = op.param
            parts = None if param is None else rules.ParamScales(
                sym("sigma"), sym("mu") if param.trainable else None, sym("grown"))
            present = (True,) * len(operand_names(op))
            runs = [Symbolic().run(op, "delta", c, self.assumptions, parts, present) for c in CHANGE_CHANNELS]
            self._delta_claims[op] = None if None in runs else frozenset(
                claim for found in runs for f in found for factor in f.factors for claim, _ in factor)
        return self._delta_claims[op]

    @cached_property
    def facts(self) -> measurable.Facts:
        return measurable.analyse(self.graph, dict.fromkeys(self.zero, "zero"))

    def decided(self, key, op: Op) -> bool | None:
        """Whether entry ``key``'s decided premise holds at op (`DECIDED_READS`; None: undecided or none)."""
        return DECIDED_READS[key][1](self.facts, op) if key in DECIDED_READS else None

    def _charging(self, key, o: Op) -> bool:
        """Whether op ``o`` is of entry ``key``'s kind and role prefix, has the operands its role names
        (`_names_operands`: a read without its optional partial has no row on it), meets its structural conditions,
        and for a change entry its change rule reads the entry's claim (`delta_claims`)."""
        return (o.kind == key[0] and key[4].startswith(role_prefix(o))
                and _names_operands(o, key[4][len(role_prefix(o)):]) and set(STRUCTURAL.get(key, {})) <= self.met(o)
                and (key[1] != "delta" or key[2] in (self.delta_claims(o) or {key[2]})))

    def charged(self) -> dict:
        """Each reading attained entries rest on (`positivity.READINGS`), with the (entry key, op) pairs charging
        it: the ops `_charging` the entry where the premise is not decided (`DECIDED_READS`), whether or not a result
        reads the row (conservative)."""
        found: dict = {}
        for key, readings in READINGS.items():
            for o in self.graph.ops:
                if self._charging(key, o):
                    decided = self.decided(key, o) is not None
                    for premise in readings:
                        if not (decided and premise is DECIDED_READS[key][0]):
                            found.setdefault(premise, []).append((key, o))
        return found

    def refuted(self) -> dict:
        """Each decided premise failing at some op (`DECIDED_READS`), with the ops it leaves upper_only."""
        found: dict = {}
        for key, (premise, _) in DECIDED_READS.items():
            for o in self.graph.ops:
                if self._charging(key, o) and self.decided(key, o) is False and o not in found.get(premise, ()):
                    found.setdefault(premise, []).append(o)
        return found


def forward_attained(op: Op, role: Affine, values: dict, found: list | None, table: dict, init: InitStructure) -> bool:
    """Whether a forward term is attained (`attained`): its readings are the terms of ``found`` (`Symbolic.run` of the
    op's forward rule) equal to ``role`` (the term over symbolic inputs) at ``values``; none, or a key the table lacks,
    raises, as does a rule refusing the symbolic configuration (``found`` None)."""
    if found is None:
        raise DerivationError(f"{op.output.name}: {op.kind}'s forward rule refuses its symbolic re-run")
    readings, wholes = [], {}
    for f in found:
        reading = Reading(tuple(tuple(Key(op.kind, "forward", c, i, f.role) for c, i in factor)
                                for factor in f.factors), f.instances)
        if concrete(f.term, values) == role:
            readings.append(reading)
        elif f.returned is not f.term and concrete(f.returned, values) == role:
            wholes.setdefault(id(f.returned), []).append(reading)
    readings = readings or [whole(parts) for parts in wholes.values()]
    keys = {key for reading in readings for factor in reading.factors for key in factor if key in table}
    lacking = missing(readings, table)
    if not readings or lacking:
        raise DerivationError(f"{op.output.name}: {op.kind} forward term {role} has no positivity classification "
                              f"({lacking or 'no rule term of that value'})")
    return attained((tuple(readings),), {key: gated(key, table[key], lambda: init.met(op)) for key in keys})


def whole(parts: list[Reading]) -> Reading:
    """A returned max or envelope read whole: every piece's factors needed."""
    return Reading(tuple(dict.fromkeys(f for part in parts for f in part.factors)),
                   frozenset().union(*(part.instances for part in parts)))


def _input_of(op: Op, var: Var) -> int | None:
    per_stream = var.kind in ("S", "Sprop") or var.kind in _NOISE_KINDS
    for index, tensor in enumerate(rules.operands(op)):
        if var.kind not in ("S", "Sprop") and tensor.name == var.owner:
            return index
        if per_stream:
            try:
                if Graph.stream_of(tensor).name == var.owner:
                    return index
            except ValueError:
                pass
    return None


# ----- symbolic attribution: the claim terms and role of every term a rule returns --------------------------------
# Rules run on one symbol per input, every claim output, constant read and helper gain tagged by a fresh axis: a
# returned term's tags are the claim terms it was built from, each a needed factor. The role is its dependence on the
# inputs (`positivity.ATTAINS`).

SYM = "zz_"
_INPUT_SYMBOL = re.compile(r"(d?x)(\d+)")      # an input's scale or change, by its position (`input_names`)


def _renumbered(name: str, order: dict) -> str:
    """``name`` with its input renumbered by ``order`` (a new input: the next number)."""
    match = _INPUT_SYMBOL.fullmatch(name)
    return name if match is None else match[1] + order.setdefault(match[2], str(len(order)))


PASSTHROUGH = (("passthrough", 0),)     # the factor of a term built from the rule's inputs alone


def sym(name: str, sign: int = 1) -> Mono:
    return Mono.of(**{SYM + name: sign})


@dataclass(frozen=True)
class Attributed:
    """One returned term (a piece of one, if the rule returned a max or an envelope: ``returned``): ``slot`` names
    where it goes ("" / "in<i>: " / "emit <channel>: "), ``term`` is symbolic (helper gains tagged), ``factors`` its
    sources ((claim, term index) alternatives per factor), ``instances`` the claim readings and helper calls they
    come from (a passthrough term: its own, per slot and role), ``routed`` whether no claim reading sits at its root
    (one inside a gain helper is the gain's): an approximation of the core's routes (`Rules.directRoutes`)."""
    slot: str
    role: str
    term: Mono
    returned: Mono | Envelope
    factors: tuple[tuple[tuple[str, int], ...], ...]
    instances: frozenset[str]
    routed: bool


class _Log:
    def __init__(self):
        self.claims = {}           # tag axis -> (factors, reading): the claim outputs and constants the rule read
        self.helper_outputs = []   # (claim, idx, value) of the exponents read inside the current helper
        self.helper_coefs = []     # claim terms whose coefficients the current helper read
        self.gains = {}            # tag axis -> (the gain's factors, its helper call)
        self.maxes = []            # (a, b, result) of the rule's own componentwise maxes over symbolic terms
        self.consumed = set()      # maxes the rule passed into a claim (inputs, not returned terms)
        self.deviations = []       # (input index, axis) of the deviations the rule asked for (`_SymbolicContext`)
        self.formals = {}          # tag -> (actual reading, expression in formal arguments)
        self.readings = set()      # tag axes of the claim outputs read outside a helper
        self.in_gains = set()      # those of them a gain helper's value carries
        self.depth = 0


class _SymbolicContext:
    def __init__(self, op, a, channel, deviation_axis, deviating, log, tied=False):
        self.assumptions, self.channel, self.deviation_axis, self.emitted = a, channel, deviation_axis, []
        self.tied = tied
        self.op, self.deviating, self.log = op, deviating, log

    def deviation(self, t, axis):
        """An input's deviation along a copy axis: a symbol ``dev<input>`` (`input_names`) where ``deviating`` says it
        deviates, [] where it is an exact copy, None off the flow."""
        i = self.op.inputs.index(t)
        self.log.deviations.append((i, axis))
        if (i, axis) not in self.deviating:
            return None
        return [] if self.deviating[(i, axis)] else [sym(f"dev{input_names(self.op)[i]}")]

    def factor(self, op):
        return sym("factor")

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, channel, term):
        self.emitted.append((channel, term))


class Symbolic:
    """Runs rules on symbolic inputs and attributes their terms (`run`): the claim readings and helper gains report
    to it through `claims.core.attributing`, the rule's maxes through `exponents.maxes_reported`."""

    def __init__(self):
        self.log, self.counter, self.running = _Log(), 0, False

    def exponent(self, claim, inputs: dict, read: tuple) -> list:
        """A claim reading's outputs, each tagged with a fresh axis naming its claim term (none inside a helper)."""
        rec = self.log
        if rec.depth:
            rec.helper_outputs += [(claim.name, i, v) for i, v in read]
            return [v for _, v in read]
        for n, (_, _, r) in enumerate(rec.maxes):
            if any(v is r for v in inputs.values()):
                rec.consumed.add(n)
        out, reading = [], self._axis("reading")
        for i, v in read:
            axis = self._axis("claim")
            rec.claims[axis] = ((((claim.name, i),),), reading)
            if claim.parameterized:
                formal = sum((sym(k) * p for k, p in claim.terms[i]), Mono())
                rec.formals[axis] = v, formal
            rec.readings.add(axis)
            out.append(v + Mono.of(**{axis: 1}))
        return out

    def _axis(self, kind: str) -> str:
        self.counter += 1
        return f"{SYM}{kind}{self.counter}"

    def coef(self, claim: str, index: int) -> None:
        self._read(((claim, index),))

    def value(self, claim, name: str) -> None:
        """A constant reads the terms it belongs to (`Claim.constant_terms`; else every term, each needed), a claim
        without terms itself."""
        owned = dict(claim.constant_terms).get(name, claim.term_indices or tuple(range(len(claim.terms))))
        for i in owned or (0,):
            self._read(((claim.name, i),))

    def _read(self, factor: tuple) -> None:
        if not self.log.depth:
            raise DerivationError(f"a read of {factor[0][0]}'s constants outside a helper is not attributed to the "
                                  "terms built from it (`rules.gain_helper` / `constant_read`)")
        self.log.helper_coefs.append(factor)

    def max(self, a, b, out):
        if self.log.depth or not any(axis.startswith(SYM) for axis in a.axes | b.axes):
            return out
        # a fresh object (`max` caches: an equal result of another call, or an operand, would be its identity)
        out = Mono(out.powers) if is_mono(out) else Envelope(out.groups)
        self.log.maxes.append((a, b, out))
        return out

    def helper(self, fn, args, kwargs, gain: bool):
        rec = self.log
        if rec.depth:
            return fn(*args, **kwargs)
        rec.depth += 1
        rec.helper_outputs, rec.helper_coefs = [], []
        try:
            out = fn(*args, **kwargs)
        finally:
            rec.depth -= 1
        call = self._axis("helper")
        return [self._tag(v, gain, call) for v in out] if isinstance(out, list) else self._tag(out, gain, call)

    def _tag(self, v, gain: bool, call: str):
        """The helper's value tagged with a fresh axis (a gain's shows in the role), recorded with its factors: the
        helper output it equals (alternatives of that value), else each one an envelope of them has as a member, else
        each claim coefficient or constant it read."""
        rec = self.log
        members = [m for g in v.groups for m in g] if is_envelope(v) else [v]
        found = ([(c, i, w) for c, i, w in rec.helper_outputs if w == v]
                 or [(c, i, w) for c, i, w in rec.helper_outputs if any(w == m for m in members)])
        factors = _by_value(found) or tuple(dict.fromkeys(rec.helper_coefs))
        if not factors:                         # a constant read that read none (an assumption's value) is plain
            if gain:
                raise DerivationError(f"helper gain {v} is built from no claim term")
            return v
        if gain:
            rec.in_gains.update(a for m in members for a in m.axes if a in rec.readings)
        axis = self._axis("gain" if gain else "claim")
        (rec.gains if gain else rec.claims)[axis] = (factors, call)
        return v + Mono.of(**{axis: 1})

    def _orders(self, program):
        """A declared order applies to every branch of an arithmetic root.
        Union roles across choices and caps; identical roles need the same premises only once."""
        from .. import rulelang as r

        @cache
        def terms(node):
            match node:
                case r.Do(then=y):
                    return terms(y)
                case r.If(then=a, orelse=b) | r.Saturate(a=a, b=b):
                    return terms(a) | terms(b)
                case r.Cat(parts=parts):
                    return set().union(*map(terms, parts))
                case r.Sub(a=a, b=b):
                    return {x - y for x in terms(a) for y in terms(b)}
                case r.Unit():
                    return {Mono()}
                case r.Input(index=i):
                    return {sym(f"x{i}")}
                case r.Change(index=i):
                    return {sym(f"dx{i}")}
                case r.Var(name="grad"):
                    return {sym("g")}
            raise TypeError("expected an arithmetic expression for a stated order")

        entries = {}
        for direction, roots in program.roots():
            for i, root in enumerate(roots):
                while isinstance(root, r.Do):
                    root = root.then
                if not isinstance(root, r.Under) or root.attained is None:
                    continue
                status = ("exact: given " + "; ".join(p.name for p in root.stated) if root.attained else
                          "upper_only: no matching lower bound for each branch of this change")
                slot = f"in{i}: " if direction == "backward" else ""
                for term in terms(root.e):
                    for source, index in PASSTHROUGH:
                        entries[direction, source, index, slot + self._role(term, {})] = status, None
        return entries

    def arithmetic_entries(self, program):
        """Attribute the composed paths with every scale live. Absent updates only remove terms.

        Only the two-port sum has a change lower theorem, conditional on separation. A composed
        signed path has no lower theorem, even if a factor in it separately has one.
        """
        from ..defn.rules import SignedPaths, SumRules
        from ..rulelang import semantics
        from .positivity import SIGNED_CHANGE, SUM_SEPARATION
        if not isinstance(program, (SignedPaths, SumRules)):
            return self._orders(program)
        ports = range(len(program.backward))
        xs = [sym(f"x{i}") for i in ports]
        dxs = [sym(f"dx{i}") for i in ports]
        p = rules.ParamScales(sym("sigma"), sym("mu"), sym("grown"))
        entries = {}
        reading = ((SIGNED_CHANGE, SUM_SEPARATION) if isinstance(program, SumRules) else
                   ("upper_only: signed paths can cancel without a lower bound for their sum", None))

        def collect(direction, slot, value):
            for factors, _, term in self._attribute(value):
                role = slot + self._role(term, {})
                for factor in factors:
                    for source, index in factor:
                        entries[direction, source, index, role] = reading

        self.log = _Log()
        assumptions = Assumptions()
        with attributing(self), maxes_reported(self.max), unlogged():
            for channel in CHANGE_CHANNELS:
                ctx = _SymbolicContext(None, assumptions, channel, None, {}, self.log)
                for value in semantics.delta(program, None, xs, dxs, p, ctx):
                    collect("delta", "", value)
                for target, value in ctx.emitted:
                    collect("delta", f"emit {target}: ", value)
            if isinstance(program, SignedPaths):
                for value in semantics.forward(program, None, xs, p, ctx):
                    collect("forward", "", value)
                gradients = semantics.backward(program, None, xs, sym("g"), p, sym("factor"), assumptions)
                for i, value in enumerate(gradients):
                    if value is not None:
                        collect("backward", f"in{i}: ", value)
        return entries

    def run(self, op: Op, direction: str, channel: str | None, a, params, present: tuple, sign: int = 1,
            deviation_axis: str | None = None, deviating: dict | None = None,
            copy: bool = False, tied: bool = False) -> list[Attributed] | None:
        """The attributed terms of one rule call (None: a configuration the rule refuses). ``params``: symbolic
        `rules.ParamScales` (`sym`) or None; ``present``: which input changes are live; ``sign``: the changes' power;
        ``deviation_axis``: the copy axis of a deviation call (`copies`); ``deviating``: (input index, axis) -> whether
        that input is an exact copy along the axis, for the inputs on a copy flow; ``copy``: a backward call runs the
        copy rule (`_copy`); ``tied``: a tied parameter's update read as its own copy deviation (`copies`)."""
        if self.running:
            raise DerivationError("Symbolic.run is not reentrant")
        self.log, self.running = _Log(), True
        names, operands = input_names(op), operand_names(op)     # forward and delta read the operands (`rules.operands`)
        operand_xs, g = [sym(f"x{name}") for name in operands], sym("g")
        xs = operand_xs[:len(names)]
        dxs = [sym(f"dx{name}", sign) if on else None for name, on in zip(operands, present)]
        ctx = _SymbolicContext(op, a, channel, deviation_axis, deviating or {}, self.log, tied)
        try:
            with attributing(self), maxes_reported(self.max), unlogged():
                if direction == "forward":
                    out = [("", t) for t in rules.forward(op, operand_xs, params, ctx)]
                elif direction == "delta":
                    out = [("", t) for t in rules.delta(op, operand_xs, dxs, params, ctx)]
                    out += [(f"emit {c}: ", t) for c, t in ctx.emitted]
                elif direction == "backward":
                    grads = (self._copy(op, xs, g, params, a) if copy else
                             rules.backward(op, xs, g, params, sym("factor"), a))
                    # a rule lists the leading inputs' gradients; the inputs past them must get none
                    if len(grads) > len(names) or not all(backward_cuts(op)[0][len(grads):]):
                        raise ValueError(f"{op.kind}: backward rule lists {len(grads)} of {len(names)} gradients")
                    out = [(f"in{name}: ", t) for name, ts in zip(names, grads) for t in (ts if copy else [ts])]
                else:
                    out = [("", rules.param_activation(op, xs, a, sym("factor")))]
        except DerivationError:
            return None
        finally:
            self.running = False
        signs = {f"dx{name}": sign for name in operands}
        prefix = role_prefix(op)
        exchangeable = primitives.of(op).rule_set.exchangeable
        found = []
        for slot, t in out:
            if t is None:               # an input the op passes no gradient
                continue
            # exchangeable inputs are numbered in order of appearance, the gradient's first: input i's term is input 0's
            # (canonical as each rule is an `Each` body: a term reads one input, beside the gradient's slot)
            order = ({slot[len("in"):-len(": ")]: "0"} if slot.startswith("in") else {}) if exchangeable else None
            for factors, instances, term in self._attribute(t):
                role = prefix + slot + self._role(term, signs)
                # a passthrough term is its own reading: one instance per slot and role, shared with no other term
                instances = instances or frozenset({f"passthrough {role}"})
                if order is not None:
                    role = prefix + ("in0: " if order else slot) + self._role(term, signs, dict(order))
                routed = not any(a in self.log.readings - self.log.in_gains for a in term.axes)
                found.append(Attributed(slot, role, term, t, factors, instances, routed))
        return found

    @staticmethod
    def _copy(op: Op, xs: list, g: Mono, params, a) -> list[list]:
        """Each input's gradient and centered parts under op's copy rule (`rules.copy_backward`), every dim of op's
        tensors a copy axis, the inputs' deviations their symbols, the output's centered part g, unit numeric scales."""
        from ..copies import OpSymmetry
        axes = tuple(frozenset(d.name for d in t.dims) for t in op.inputs)
        out_axes = frozenset(d.name for d in op.output.dims)
        devs = tuple(dict.fromkeys(a, sym(f"dev{name}")) for a, name in zip(axes, input_names(op)))
        state = OpSymmetry(axes, devs, devs, out_axes, {}, sym("y"), dict.fromkeys(out_axes, g), {}, frozenset())
        grads, centered = rules.copy_backward(op, xs, g, params, sym("factor"), a, {}, state)
        return [[t for t in (grad, *parts.values()) if t is not None] for grad, parts in zip(grads, centered)]

    def _role(self, t: Mono, signs: dict, order: dict | None = None) -> str:
        """``order``: an exchangeable op's input numbering (`RuleSet.exchangeable`), filled in order of appearance."""
        # Abstract only the tagged occurrence, with its multiplicity. Additional factors
        # and returned symbolic terms keep their ordinary roles and concretizations.
        for axis, power in t.powers:
            if axis in self.log.formals:
                actual, formal = self.log.formals[axis]
                t = t + (formal - actual) * power
        parts = []
        for axis, p in t.powers:
            if not axis.startswith(SYM):
                continue
            if axis in self.log.claims:
                continue
            if axis in self.log.gains:
                name = "gain"
            else:
                name = axis[len(SYM):]
                p = Fraction(p) / signs.get(name, 1)
            parts.append((name, p))
        if order is not None:
            parts = sorted((_renumbered(name, order), p) for name, p in parts)
        return render_role(parts)

    def _attribute(self, t, used: frozenset = frozenset()) -> list[tuple[tuple, frozenset, Mono]]:
        rec = self.log
        for n, (a, b, r) in enumerate(rec.maxes):
            if n not in used and n not in rec.consumed and r is t and a != b:
                return self._attribute(a, used | {n}) + self._attribute(b, used | {n})
        if is_envelope(t):                  # a max (of mins) of terms over different symbols: each term is returned
            return [x for g in t.groups for m in g for x in self._attribute(m, used)]
        # every claim output the term is built from, and every gain it carries, is a needed factor
        factors, instances = [], set()
        for axis, _ in t.powers:
            for tags in (rec.claims, rec.gains):
                if axis in tags:
                    factors += tags[axis][0]
                    instances.add(tags[axis][1])
        if not factors:
            return [((PASSTHROUGH,), frozenset(), t)]       # its instance is keyed on slot and role (`run`)
        return [(tuple(sorted(set(factors))), frozenset(instances), t)]


def _by_value(found) -> tuple:
    """(claim, index, value) triples as factors: one per distinct value, its claim terms the alternatives."""
    groups: dict = {}
    for c, i, v in found:
        groups.setdefault(v, []).append((c, i))
    return tuple(tuple(dict.fromkeys(refs)) for refs in groups.values())


def _graph_part(t: Mono) -> Mono:
    return Mono(tuple((a, p) for a, p in t.powers if not a.startswith(SYM)))


def concrete(term, values: dict[str, object]) -> Affine | None:
    """A symbolic term (`Symbolic.run`) at the inputs' values (by symbol name; a tagged gain's value is already in the
    term's graph part). An envelope whose members differ only in their graph part is that envelope plus their common
    symbolic part; None for one whose members' symbolic parts differ (no single value)."""
    if is_envelope(term):
        parts = {m - _graph_part(m) for g in term.groups for m in g}
        if len(parts) != 1:
            return None
        (part,) = parts
        return Affine(term - part) + concrete(part, values)
    out = Affine(_graph_part(term))
    for axis, p in term.powers:
        name = axis[len(SYM):] if axis.startswith(SYM) else None
        if name is not None and not name.startswith(("gain", "claim")):
            if name not in values:
                raise DerivationError(f"symbolic term {term}: no value for its input symbol {name!r}")
            value = values[name]
            out = out + (value if isinstance(value, Affine) else Affine(value)) * p
    return out


def _rests(key, detail: str) -> list[str]:
    """The premises row ``key`` is attained on: its READINGS entry's, those its ``given`` names (`'; '`-joined) and its
    `ROW_RESTS`."""
    given = re.search(r"(?:^| )given (.+)$", detail)
    return list(dict.fromkeys([r.name for r in READINGS.get(key, ())]
                              + (given[1].split("; ") if given else []) + list(ROW_RESTS.get(key, ()))))


def readings_lean() -> str:
    """`positivity.ATTAINS`' rows for the verified core (`Core/Attained.lean`'s `attainedAt`), each with its role (the
    term's value), its result slot (`_in_slot`), the operand names its role reads (`_names_operands`), whether it is
    attained (exact, lower or conditional), the `positivity.STRUCTURAL` conditions it needs (the core decides the ones
    `Core/NormGroup.lean`'s `structural` names and refuses the rest) and the premises it is attained on
    (`positivity.READINGS` and its `given`); the UPPER claims a missing row makes unattained, with their
    term counts; and the claims whose unattainment the op decides (`Claim.unattained`)."""
    from . import CLAIMS
    # Forward roles have no result slots or emitted channels: only a variant carries a prefix.
    variants = sorted({kind for kind, direction, _, _, role in attains_table()
                       if direction == "forward" and ": " in role})
    rows = []
    for key, (how, detail) in sorted(attains_table().items()):
        kind, direction, claim, index, role = key
        variant, _, rest = role.partition(": ") if kind in variants else ("", "", role)
        slot = _in_slot(rest)
        names = [slot] * (slot is not None) + [m[1] for m in map(_SYMBOL.fullmatch, re.split(r"[+-]",
                                                                 rest.rpartition(": ")[2])) if m is not None]
        attained = how in ("exact", "lower", "conditional")
        gates = list(STRUCTURAL.get(key, {}))
        rests = _rests(key, detail)
        rows.append(f'  ⟨{_string(kind)}, {_string(direction)}, {_string(claim)}, {_string(variant)}, {index}, '
                    f'{_string(rest)}, {_string(slot or "")}, [{", ".join(map(_string, dict.fromkeys(names)))}], '
                    f'{str(attained).lower()}, {_strings(gates)}, [{", ".join(map(_string, rests))}]⟩')
    upper = sorted((name, len(c.terms)) for name, c in CLAIMS.items() if c.bounds is Bounds.UPPER and not c.unattained)
    decided = sorted((name, _decision(name)) for name, c in CLAIMS.items() if c.unattained)
    return ("/- GENERATED by `python -m tensor_engine.claims --write` from `claims.positivity.ATTAINS`\n"
            "   (`tensor_engine/claims/attainment.py`, `readings_lean`). Compiled into the verified core\n"
            "   (`Core/Attained.lean`). Lean core only. -/\n\n"
            "namespace TensorEngine.Generated\n\n"
            "/-- One row of `positivity.ATTAINS`: its op kind, direction, claim, variant (`\"\"` for a kind without\n"
            "    variants), term index, role (the term's value), result slot (`\"\"`: none), the operands its role names,\n"
            "    whether it is attained, the structural conditions it needs, and the premises it is attained on. -/\n"
            "structure Reading where\n  kind : String\n  direction : String\n  claim : String\n  variant : String\n"
            "  term : Nat\n  role : String\n  slot : String\n  operands : List String\n  attained : Bool\n"
            "  structural : List String\n  premises : List String\n\n"
            "def readings : List Reading := [\n" + ",\n".join(rows) + "\n]\n\n"
            f"def variantKinds : List String := [{', '.join(map(_string, variants))}]\n\n"
            "/-- The UPPER claims (`Claim.bounds`) and their term counts. -/\n"
            "def upperClaims : List (String × Nat) := [\n" + ",\n".join(f"  ({_string(n)}, {k})" for n, k in upper)
            + "\n]\n\n"
            "/-- The claims an op decides the unattainment of (`Claim.unattained`) and the structural conditions its decision comes\n"
            "    to, where the core makes it (none: it does not). -/\n"
            "def unattainedClaims : List (String × List String) := [\n" +
            ",\n".join(f"  ({_string(n)}, {_strings(gates)})" for n, gates in decided) + "\n]\n\n"
            "/-- The premise under which a lower replay of a change may keep its attained terms only. -/\n"
            f"def noncancellingChange : String := {_string(NONCANCELLING_CHANGE_TERMS.name)}\n\n"
            "/-- `param_geometry.LOOKUP_ENCODINGS`: each column-lookup encoding and whether its falling share\n"
            "    relies on distinct uses (`Lookup.readShare`). -/\n"
            "def lookupLaws : List (String × Bool) := [" + ", ".join(
                f"({_string(e)}, {str(law.distinct_share).lower()})" for e, law in LOOKUP_ENCODINGS.items()) + "]\n\n"
            "/-- The claim a lookup's `read_share` reads (`rulelang.vocabulary.read_share`), and the premise its falling share\n"
            "    of shared ids rests on (`Lookup.needsLaw`). -/\n"
            f"def lookupRows : String := {_string(LINEAR_LOOKUP_ROWS.name)}\n\n"
            f"def uniformIdGrowth : String := {_string(UNIFORM_GROWTH.name)}\n\n"
            "end TensorEngine.Generated\n")


def _string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _decision(claim: str) -> list[str]:
    """The structural conditions every STRUCTURAL row of ``claim`` needs: where they hold, the op's unattainment decision
    (`Primitive.unattained_inputs`) leaves it attained (`normalise.backward_entries` here, `Core/NormGroup.lean`'s `normRoom` in the core)."""
    gates = [set(conditions) for key, conditions in STRUCTURAL.items() if key[2] == claim]
    return sorted(set.intersection(*gates)) if gates else []


def _strings(items) -> str:
    return "[" + ", ".join(map(_string, items)) + "]"
