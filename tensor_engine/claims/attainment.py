"""Read and match the per-primitive positivity classifications."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

from .. import primitives, provenance, roles, rules
from ..exponents import Affine, Envelope, Mono, Var, maxes_reported
from ..errors import DerivationError
from ..graph import Graph, Op
from ..primitives.base import linked_slots, sign_symmetric_draw
from ..rules import CHANGE_CHANNELS, NOISE_CHANNELS
from .core import attributing, unlogged
from .positivity import READINGS, STRUCTURAL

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
    """Whether the table classifies every alternative of a factor, none exact or lower: a reading with such a factor is
    not attained whatever its other factors' keys."""
    return all(key in table and table[key][0] not in ("exact", "lower") for key in factor)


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
    """`input_names`, then the further operands a delta reads (`rules.operands`) by position."""
    names = input_names(op)
    return names + tuple(map(str, range(len(names), len(rules.operands(op)))))


def role_prefix(op: Op) -> str:
    """What every role of op's terms starts with: the op's variant, where its claims differ by one."""
    variant = primitives.of(op).variant(op)
    return "" if variant is None else f"{variant}: "


def symbols(term: Affine, op: Op) -> tuple[tuple[str, Fraction], ...]:
    """Name a term's variables as positivity-table roles name the rule's inputs."""
    out: dict[str, Fraction] = {}
    names = input_names(op)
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
    """A table entry for one op: a lower entry reads as upper_only where the op misses a structural side condition
    (`positivity.STRUCTURAL`; ``holds`` returns the op's met conditions, called only for such an entry)."""
    required = STRUCTURAL.get(key, {})
    if value[0] != "lower" or not required:
        return value
    met = holds()
    missing = [condition for condition in required if condition not in met]
    if missing:
        return "upper_only", f"{value[1]} needs {', '.join(missing)}, not derived from the graph for this op"
    return value


_MIXED = "mixed"        # a draw's slice reaching a tensor at more than one coordinate (`InitStructure._reach`)


def _merge(*reaches):
    """The reach of a sum of terms with these reaches (None: no term reaches)."""
    found = set(reaches) - {None}
    return found.pop() if len(found) == 1 else _MIXED if found else None


def _local(op: Op, slot: tuple) -> bool:
    """Whether the op acts along an operand slot coordinate by coordinate (`local_along`, `local_param`)."""
    primitive = primitives.of(op)
    if slot[0] == "param":
        return primitive.local_param(op)
    return primitive.local_along(op, op.inputs[slot[1]].dims[slot[2]], slot[1]) is True


def _carried(op: Op, slot: tuple, links: dict):
    """Forward: the output axis a reach of operand ``slot`` passes to, or `_MIXED`."""
    outs = [s[1] for s in links.get(slot, ()) if s[0] == "out"]
    return outs[0] if slot[-1] is not _MIXED and len(outs) == 1 and _local(op, slot) else _MIXED


def _with_param(op: Op, axis, links: dict):
    """Forward through an op whose parameter flips with its input (`Primitive.flips_with_input`): the output axis
    ``axis`` where the parameter varies along it coordinate by coordinate (a slice's flip carries its entries there),
    else `_MIXED` (one entry shared by every coordinate of the slice's axis: no slice flip carries it)."""
    group = links.get(("out", axis), ()) if axis is not _MIXED else ()
    varies = any(s[0] in ("param", "attr") for s in group) and primitives.of(op).local_param(op)
    return axis if varies else _MIXED


def _moved(op: Op, slot: tuple, i: int, links: dict, read: bool):
    """Backward: input i's axis a reach of ``slot`` (the output gradient's axis, or an operand's the Jacobian reads)
    passes to, or `_MIXED`: along a group the op acts on coordinate by coordinate, or a read through a matrix
    product's summed group (`Primitive.summed_products`)."""
    group = links.get(slot, ()) if slot[-1] is not _MIXED else ()
    targets = [s for s in group if s[0] == "in" and s[1] == i]
    if len(targets) != 1:
        return _MIXED
    if any(s[0] == "out" for s in group):
        ok = _local(op, targets[0]) and (slot[0] == "out" or _local(op, slot))
    else:
        ok = read and primitives.of(op).summed_products(op)
    return targets[0][2] if ok else _MIXED


def _jacobian_reads(op: Op) -> list[tuple[int, ...]]:
    """Per input, the operands (inputs, then the parameter at index len(inputs)) its Jacobian reads, as its
    `Primitive.backward_parity` says (probed with a mixed source per operand)."""
    probes = [provenance.Parity(0, provenance.source_mask((f"\0operand {j}",))) for j in range(len(op.inputs) + 1)]
    parts = primitives.of(op).backward_parity(op, provenance.Parity(), list(probes[:-1]),
                                              probes[-1] if op.param is not None else provenance.Parity())
    return [tuple(j for j, probe in enumerate(probes) if (part.odd | part.mixed) & probe.mixed) for part in parts]


class InitStructure:
    """What `positivity.STRUCTURAL`'s predicates read of a graph at init. ``zero``, ``zeros``: the parameters zero at
    init and each tensor's exact-zero flag there (`onset.zero_at_init`); ``forward``: the derivation's init scales
    (`Derivation.forward`), None before one exists."""

    def __init__(self, graph: Graph, zero: frozenset[str], zeros: dict[str, bool], forward: dict | None = None):
        self.graph = graph
        self.zero, self.zeros, self.forward = zero, zeros, forward
        self.provenance = provenance.init_provenance(graph)
        self.parity = self.provenance.parity
        self._gradients: dict[str, provenance.Parity] | None = None
        self._reaches: dict[tuple, tuple[dict, dict]] = {}
        users: dict[str, list[Op]] = {}
        for o in graph.ops:
            if o.param is not None:
                users.setdefault(o.param.name, []).append(o)
        # the parameters whose sign flip is a symmetry of the init law: every use a fresh sign-symmetric draw
        self._symmetric = frozenset(name for name, uses in users.items()
                                    if self.fresh(uses[0].param) and all(map(sign_symmetric_draw, uses)))
        self._sources: dict[Op, frozenset[str]] = {}
        for block in roles.blocks(graph).values():
            inside = set(block.ops)
            sources = frozenset(name for name, uses in users.items()
                                if all(o in inside for o in uses) and name not in graph.depth_tied
                                and name in self._symmetric)
            self._sources.update(dict.fromkeys(block.ops, sources))
        self._met: dict[Op, frozenset[str]] = {}
        # the ops that renormalise a nonzero quantity (not eps-dominated, `Primitive.eps_dominated`) and meet their
        # structural conditions: a greatest fixed point, from the candidates down (`renormalised` reads the set)
        self._renormalising = {o for o in graph.ops if primitives.of(o).renormalises_output(o)
                               and not primitives.of(o).eps_dominated(o, [self.zeros[t.name] for t in o.inputs])}
        failing = True
        while failing:
            failing = {o for o in graph.ops if o in self._renormalising
                       and not all(holds(o, self) for holds in self._conditions(o, "forward").values())}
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
        """The per-layer random weights of op's repeated block (none outside one): randomly initialised (not zero,
        constant or pretrained), used only in the block and not shared across depth, so flipping one's sign is an exact
        symmetry of every layer's init law and the block's parities are every layer's."""
        return self._sources.get(op, frozenset())

    def renormalised(self, t) -> bool:
        """Whether ms(t) is bounded below per draw by construction: t is nonzero at init and its producer renormalises
        its output (`Primitive.renormalises_output`) and meets its own structural conditions; a stream tensor if its
        start is and so is every update (the induction over depth)."""
        if not self.nonzero(t) or t.producer is None:
            return False
        op = t.producer
        if primitives.of(op).stream_role == "start":
            updates = [o for o in self.graph.ops
                       if primitives.of(o).stream_role == "update" and self.graph.stream_of(o.output) is t]
            return self.renormalised(op.inputs[0]) and all(o in self._renormalising for o in updates)
        return op in self._renormalising

    def gradient_times_input_odd(self, op: Op, over: tuple) -> bool:
        """Whether some coordinate flip makes u x / n -> 0, u what the op's statistic backward reads (the loss gradient
        at its output, times its parameter where that multiplies the output: `Primitive.multiplies_output`; another
        parameter decides nothing) and x its nonzero input: a sign-symmetric draw (`sign_symmetric_draw`, not
        depth-tied) whose slice c along one of its axes reaches x and u only at coordinate c of one growing axis of
        ``over`` (`_reach`), with u x odd under its exact flip (`provenance.odd_product`). Flipping slices
        independently is then a symmetry that negates u_c x_c alone, so u x / n is a Rademacher average of fixed
        magnitudes: a law of large numbers, not only a zero mean."""
        g = self._gradient_sweep().get(op.output.name)
        x, p = op.inputs[0], op.param
        if g is None or not self.nonzero(x) or p is not None and not primitives.of(op).multiplies_output(op):
            return False
        if p is not None and p.name in self._symmetric:
            g = provenance.par_mul(g, provenance.without_own(provenance.source(p.name)))
        exact = provenance.without_own(self.parity[x.name])
        links = linked_slots(op, primitives.of(op).axis_links(op))
        for draw in self._draws():
            mask = provenance.source_mask((draw[0],))
            if not provenance.odd_product(*(provenance.Parity(q.odd & mask, q.mixed & mask) for q in (g, exact))):
                continue
            forward, backward = self._reach(draw)
            u = backward.get(op.output.name)
            if p is not None and p.name == draw[0]:
                u = _merge(u, _carried(op, ("param", *draw[1:]), links))
            axes = {forward.get(x.name), u} - {None}
            dim = x.dims[next(iter(axes))] if len(axes) == 1 and _MIXED not in axes else None
            if dim in over and provenance.grows((dim,)):
                return True
        return False

    def _draws(self) -> list[tuple]:
        """Each (parameter, side, axis) of a sign-symmetric draw not tied across depth."""
        params = self.graph.params
        return [(name, side, k) for name in sorted(self._symmetric - self.graph.depth_tied)
                for side in ("group_dims", "out_dims", "in_dims") for k in range(len(getattr(params[name], side)))]

    def _reach(self, draw: tuple) -> tuple[dict, dict]:
        """Where slice c of ``draw`` reaches each tensor (forward) and each loss gradient (backward): absent where it
        does not, the axis whose coordinate c alone it reaches, or `_MIXED`. A path stays on one coordinate only through
        a linked group (`Primitive.axis_links`) that the op acts along coordinate by coordinate (`local_along`,
        `local_param`; backward, the Jacobian's reads (`_jacobian_reads`) also through a matrix product's summed
        group, `summed_products`); any other path, e.g. a reduction or contraction over the coordinate, mixes it. A
        stream start also reads its updates (its other layers); a loss input's gradient vanishing in width reads no
        draw (its deterministic limit), any other every draw upstream of it."""
        if draw not in self._reaches:
            self._reaches[draw] = (forward := self._forward_reach(draw)), self._backward_reach(draw, forward)
        return self._reaches[draw]

    def _forward_reach(self, draw: tuple) -> dict:
        name, side, k = draw
        updates: dict[str, list[str]] = {}
        for o in self.graph.ops:
            if primitives.of(o).stream_role == "update":
                updates.setdefault(self.graph.stream_of(o.output).name, []).append(o.output.name)
        reach: dict = {}
        changed = True
        while changed:
            changed = False
            for op in self.graph.ops:
                links = linked_slots(op, primitives.of(op).axis_links(op))
                parts = [_carried(op, ("in", i, reach[t.name]), links) for i, t in enumerate(op.inputs)
                         if t.name in reach]
                if op.param is not None and primitives.of(op).flips_with_input(op, self.provenance):
                    parts = [_with_param(op, a, links) for a in parts]
                parts += [reach[u] for u in updates.get(op.output.name, ()) if u in reach]
                if op.param is not None and op.param.name == name:
                    parts.append(_carried(op, ("param", side, k), links))
                merged = _merge(reach.get(op.output.name), *parts)
                if merged != reach.get(op.output.name):
                    reach[op.output.name], changed = merged, True
        return reach

    def _backward_reach(self, draw: tuple, forward: dict) -> dict:
        name, side, k = draw
        grads = self._gradient_sweep()
        reach = {t.name: _MIXED for t in self.graph.loss_inputs
                 if not self._vanishing(t) and name in self._upstream(t)}
        for op in reversed(self.graph.ops):
            if op.output.name not in grads:
                continue
            links, g = linked_slots(op, primitives.of(op).axis_links(op)), reach.get(op.output.name)
            p = op.param
            operands = [forward.get(t.name) for t in op.inputs] + [k if p is not None and p.name == name else None]
            cut, _ = primitives.of(op).backward_zero(op, [self.zeros[t.name] for t in op.inputs],
                                                     None if p is None else p.name in self.zero)
            for i, (t, reads) in enumerate(zip(op.inputs, _jacobian_reads(op))):
                if cut[i]:
                    continue
                parts = [] if g is None else [_moved(op, ("out", g), i, links, False)]
                parts += [_moved(op, ("param", side, operands[j]) if j == len(op.inputs) else ("in", j, operands[j]),
                                 i, links, True)
                          for j in reads if operands[j] is not None]
                reach[t.name] = _merge(reach.get(t.name), *parts)
        return {n: s for n, s in reach.items() if s is not None}

    def _gradient_sweep(self) -> dict[str, provenance.Parity]:
        """Each tensor's loss gradient at init: its parity under the exact flips (absent: identically zero), swept
        back from the loss (`Primitive.backward_parity`). A loss input's gradient is even where the input has no
        growing dim and vanishes in width (its derived init scale: a deterministic limit of the loss's derivative),
        else generic in every draw upstream. A stream's other layers enter through its update ops' generic Jacobians
        (the stream's parity holds their writes). Only a sign-symmetric draw (`sign_symmetric_draw`) flips."""
        if self._gradients is not None:
            return self._gradients
        exact = {name: provenance.without_own(p) for name, p in self.parity.items()}
        grads = {t.name: provenance.Parity() if self._vanishing(t) else self._upstream(t)
                 for t in self.graph.loss_inputs}
        for op in reversed(self.graph.ops):
            g, primitive, p = grads.get(op.output.name), primitives.of(op), op.param
            if g is None:
                continue
            cut, _ = primitive.backward_zero(op, [self.zeros[t.name] for t in op.inputs],
                                             None if p is None else p.name in self.zero)
            flips = p is not None and p.name in self._symmetric
            param = provenance.without_own(provenance.source(p.name)) if flips else provenance.Parity()
            parts = primitive.backward_parity(op, g, [exact[t.name] for t in op.inputs], param)
            for t, zero, part in zip(op.inputs, cut, parts):
                if not zero:
                    grads[t.name] = provenance.par_merge(grads[t.name], part) if t.name in grads else part
        self._gradients = grads
        return grads

    def at_scales(self, forward: dict) -> "InitStructure":
        """This structure read at a derivation's init scales (the conditions met are re-read)."""
        self.forward, self._gradients, self._reaches, self._met = forward, None, {}, {}
        return self

    def _upstream(self, t) -> provenance.Parity:
        """Mixed in every draw ``t`` is computed from: a generic function of them (a fixed-size tensor's parity is its
        deterministic limit's, so it would miss them)."""
        names, todo, seen = set(), [t], set()
        while todo:
            op = todo.pop().producer
            if op is None or id(op) in seen:
                continue
            seen.add(id(op))
            names |= {op.param.name} if op.param is not None else set()
            todo.extend(op.inputs)
        return provenance.par_generic(provenance.Parity(), *map(provenance.source, names))

    def _vanishing(self, t) -> bool:
        """A loss input of no growing dim whose derived init scale vanishes in width (none known: not)."""
        scale = None if self.forward is None else self.forward.get(t.name)
        return not provenance.grows(t.dims) and scale is not None and scale.get("width") < 0

    def _conditions(self, op: Op, direction: str | None = None) -> dict:
        return {name: holds for key, conditions in STRUCTURAL.items()
                if key[0] == op.kind and direction in (None, key[1]) for name, holds in conditions.items()}

    def met(self, op: Op) -> frozenset[str]:
        """The structural side conditions of op's kind that op meets."""
        if op not in self._met:
            self._met[op] = frozenset(name for name, holds in self._conditions(op).items() if holds(op, self))
        return self._met[op]

    def readings(self) -> tuple:
        """What attained entries rest on (`positivity.READINGS`): stated where some op of the entry's kind and role
        prefix (an activation's function) meets all of its structural conditions."""
        return tuple(dict.fromkeys(
            reading for key, reading in READINGS.items()
            if any(o.kind == key[0] and key[4].startswith(role_prefix(o))
                   and set(STRUCTURAL.get(key, {})) <= self.met(o) for o in self.graph.ops)))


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
    for index, tensor in enumerate(op.inputs):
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
PASSTHROUGH = (("passthrough", 0),)     # the factor of a term built from the rule's inputs alone


def sym(name: str, sign: int = 1) -> Mono:
    return Mono.of(**{SYM + name: sign})


@dataclass(frozen=True)
class Attributed:
    """One returned term (a piece of one, if the rule returned a max or an envelope: ``returned``): ``slot`` names
    where it goes ("" / "in<i>: " / "emit <channel>: "), ``term`` is symbolic (helper gains tagged), ``factors`` its
    sources ((claim, term index) alternatives per factor), ``instances`` the claim readings and helper calls they
    come from (a passthrough term: its own, per slot and role)."""
    slot: str
    role: str
    term: Mono
    returned: Mono | Envelope
    factors: tuple[tuple[tuple[str, int], ...], ...]
    instances: frozenset[str]


class _Log:
    def __init__(self):
        self.claims = {}           # tag axis -> (factors, reading): the claim outputs and constants the rule read
        self.helper_outputs = []   # (claim, idx, value) of the exponents read inside the current helper
        self.helper_coefs = []     # claim terms whose coefficients the current helper read
        self.gains = {}            # tag axis -> (the gain's factors, its helper call)
        self.maxes = []            # (a, b, result) of the rule's own componentwise maxes over symbolic terms
        self.consumed = set()      # maxes the rule passed into a claim (inputs, not returned terms)
        self.deviations = []       # (input index, axis) of the deviations the rule asked for (`_SymbolicContext`)
        self.depth = 0


class _SymbolicContext:
    def __init__(self, op, a, channel, deviation_axis, deviating, log):
        self.assumptions, self.channel, self.deviation_axis, self.emitted = a, channel, deviation_axis, []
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
        out = Mono(out.powers) if isinstance(out, Mono) else Envelope(out.groups)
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
        members = [m for g in v.groups for m in g] if isinstance(v, Envelope) else [v]
        found = ([(c, i, w) for c, i, w in rec.helper_outputs if w == v]
                 or [(c, i, w) for c, i, w in rec.helper_outputs if any(w == m for m in members)])
        factors = _by_value(found) or tuple(dict.fromkeys(rec.helper_coefs))
        if not factors:                         # a constant read that read none (an assumption's value) is plain
            if gain:
                raise DerivationError(f"helper gain {v} is built from no claim term")
            return v
        axis = self._axis("gain" if gain else "claim")
        (rec.gains if gain else rec.claims)[axis] = (factors, call)
        return v + Mono.of(**{axis: 1})

    def run(self, op: Op, direction: str, channel: str | None, a, params, present: tuple, sign: int = 1,
            deviation_axis: str | None = None, deviating: dict | None = None) -> list[Attributed] | None:
        """The attributed terms of one rule call (None: a configuration the rule refuses). ``params``: symbolic
        `rules.ParamScales` (`sym`) or None; ``present``: which input changes are live; ``sign``: the changes' power;
        ``deviation_axis``: the copy axis of a deviation call (`copies`); ``deviating``: (input index, axis) -> whether
        that input is an exact copy along the axis, for the inputs on a copy flow."""
        if self.running:
            raise DerivationError("Symbolic.run is not reentrant")
        self.log, self.running = _Log(), True
        names, operands = input_names(op), operand_names(op)     # a delta reads its operands (`rules.operands`)
        operand_xs, g = [sym(f"x{name}") for name in operands], sym("g")
        xs = operand_xs[:len(names)]
        dxs = [sym(f"dx{name}", sign) if on else None for name, on in zip(operands, present)]
        ctx = _SymbolicContext(op, a, channel, deviation_axis, deviating or {}, self.log)
        try:
            with attributing(self), maxes_reported(self.max), unlogged():
                if direction == "forward":
                    out = [("", t) for t in rules.forward(op, xs, params, ctx)]
                elif direction == "delta":
                    out = [("", t) for t in rules.delta(op, operand_xs, dxs, params, ctx)]
                    out += [(f"emit {c}: ", t) for c, t in ctx.emitted]
                elif direction == "backward":
                    out = [(f"in{name}: ", t) for name, t in
                           zip(names, rules.backward(op, xs, g, params, sym("factor"), a), strict=True)]
                else:
                    out = [("", rules.param_activation(op, xs, a, sym("factor")))]
        except (NotImplementedError, ValueError):
            return None
        finally:
            self.running = False
        signs = {f"dx{name}": sign for name in operands}
        prefix = role_prefix(op)
        found = []
        for slot, t in out:
            for factors, instances, term in self._attribute(t):
                role = prefix + slot + self._role(term, signs)
                # a passthrough term is its own reading: one instance per slot and role, shared with no other term
                found.append(Attributed(slot, role, term, t, factors, instances or frozenset({f"passthrough {role}"})))
        return found

    def _role(self, t: Mono, signs: dict) -> str:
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
            signed = f"+{p}" if p >= 0 else str(p)
            parts.append(f"+{name}" if p == 1 else f"-{name}" if p == -1 else f"{signed}*{name}")
        return "".join(parts).lstrip("+") or "1"

    def _attribute(self, t, used: frozenset = frozenset()) -> list[tuple[tuple, frozenset, Mono]]:
        rec = self.log
        for n, (a, b, r) in enumerate(rec.maxes):
            if n not in used and n not in rec.consumed and r is t and a != b:
                return self._attribute(a, used | {n}) + self._attribute(b, used | {n})
        if isinstance(t, Envelope):         # a max (of mins) of terms over different symbols: each term is returned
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
    if isinstance(term, Envelope):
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
