"""Measurable dependence and sign-flip symmetry at init, decided from the graph.

Every tensor at init is a function of independent random *atoms*: each parameter drawn at random (one atom, shared by
every use: tied uses and a depth-tied block's layers alike), the data (one atom for every graph input: inputs need not
be independent of each other), and each op's fresh noise (a dropout mask). A layer-local parameter of a repeated block
is a separate draw per layer: what the other layers wrote into the stream depends on their copies (``name@``), never on
this layer's. Per tensor the analysis keeps

* ``atoms``: the atoms it may depend on (a union over inputs: may-dependence); None means it may depend on all;
* ``parity``: under each *certified flip* (negating a parameter drawn from a sign-symmetric law with a growing
  dimension: its law is unchanged and it is independent of every other atom) whether the tensor is exactly odd (-1),
  unknown (0) or invariant (absent), at every width (`Primitive.flip_parity`; `provenance.Parity` is the algebra);
* ``sliced``: per certified flip, the pairs (axis, parameter axis) along which flipping the parameter's slice e negates
  the tensor's entries at index e and leaves the rest unchanged (a positional coordinate map: `Primitive.axis_links`
  and `Primitive.local_along`).

Independence and zero covariance are separate predicates: atoms decide the first, an odd product the second (X^2 is
even in X yet depends on it). The certifying flip must grow: a fixed-size draw is shared by every term of a width sum,
so a moment the width reads conditionally on it is not zero by its flip. Init facts only: a trained value's dependence
is not derived (`Phase`), so every query of it answers "may depend". The rules read the queries; nothing here sets a
coefficient.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from . import provenance
from .graph import Graph, Op, Tensor
from .provenance import Parity, par_merge, par_mul, par_generic

DATA = "data"                   # the atom of every graph input
JOINT = "joint flip"            # the parity key `_joint` reads a candidate set's flip under
OTHER = "@"                     # suffix: the other layers' copies of a layer-local parameter
SWEEP_BUDGET = provenance.SWEEP_BUDGET      # a stream's facts that still change after it are unknown


class Phase(Enum):
    INIT = "init value"
    COTANGENT = "cotangent"
    CHANGE = "change"


@dataclass
class Facts:
    atoms: dict[str, frozenset[str] | None] = field(default_factory=dict)
    parity: dict[str, Parity] = field(default_factory=dict)
    sliced: dict[str, dict[str, frozenset[tuple]]] = field(default_factory=dict)
    joint: dict[str, frozenset[str] | None] = field(default_factory=dict)  # a set of flips it is odd under jointly
    draws: frozenset[str] = frozenset()     # the random sign-symmetric draws (parameter names)
    flips: frozenset[str] = frozenset()     # the certified flips: the draws that grow
    unsettled: frozenset[str] = frozenset()  # streams whose facts did not settle within SWEEP_BUDGET

    def atoms_of(self, t: Tensor, phase: Phase = Phase.INIT) -> frozenset[str] | None:
        """The atoms ``t`` may depend on in ``phase``; None: possibly all (every phase but init)."""
        return self.atoms[t.name] if phase is Phase.INIT else None

    def independent(self, t: Tensor, atom: str, phase: Phase = Phase.INIT) -> bool:
        """Whether ``t`` is a function of atoms other than ``atom`` (so independent of it)."""
        atoms = self.atoms_of(t, phase)
        return atoms is not None and atom not in atoms

    def symmetric(self, t: Tensor, phase: Phase = Phase.INIT) -> bool:
        """Whether ``t`` is odd under one certified flip or the joint flip of several: its law is symmetric."""
        return phase is Phase.INIT and (bool(self.odd_flips(t)) or self.joint[t.name] is not None)

    def odd_flips(self, t: Tensor, phase: Phase = Phase.INIT) -> frozenset[str]:
        """The certified flips ``t`` is exactly odd under: its law is symmetric, also given every other atom."""
        if phase is not Phase.INIT:
            return frozenset()
        p = self.parity[t.name]
        return frozenset(k for k in self.flips if p.get(k) == -1)

    def uncorrelated(self, a: Tensor, b: Tensor, phase: Phase = Phase.INIT) -> frozenset[str]:
        """The certified flips the product a b is odd under: each makes E[a b] = 0 (not independence)."""
        if phase is not Phase.INIT:
            return frozenset()
        p = par_mul(self.parity[a.name], self.parity[b.name])
        return frozenset(k for k in self.flips if p.get(k) == -1)

    def sliced_along(self, t: Tensor, axis: int, phase: Phase = Phase.INIT) -> frozenset[str]:
        """The certified flips whose slices negate ``t``'s entries one index of ``axis`` at a time."""
        if phase is not Phase.INIT:
            return frozenset()
        return frozenset(k for k, pairs in self.sliced[t.name].items() if any(a == axis for a, _ in pairs))


def analyse(graph: Graph, init: dict | None = None) -> Facts:
    """The facts of every tensor at init (``init``: `derive`'s, default the enclosing `provenance.memoized`'s)."""
    return provenance.cached("measurable", graph, init, lambda given: _analyse(graph, given))


def of_derivation(d) -> Facts:
    """The facts of a derivation's graph at its zero set."""
    return analyse(d.graph, d.derived_with[1] if d.derived_with else {})


def param_atom(op: Op, zero: frozenset) -> str | None:
    """The atom of ``op``'s parameter: its name, or None where its value is known (zero, constant)."""
    from .primitives.base import unknown_value
    p = op.param
    return None if p is None or p.name in zero or unknown_value(op) is None else p.name


def random_draws(graph: Graph, zero: frozenset) -> frozenset[str]:
    """The parameters every use of which reads a random sign-symmetric draw (`unknown_value`: Gaussian, uniform or
    orthogonal, each invariant under negation and under negating any slice)."""
    from .primitives.base import unknown_value
    uses: dict[str, list[Op]] = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, []).append(op)
    return frozenset(name for name, ops in uses.items()
                     if name not in zero and all(unknown_value(o) == "random draw" for o in ops))


def certified_flips(graph: Graph, draws: frozenset[str]) -> frozenset[str]:
    """The draws with a dimension growing along some axis (a fixed-size one is shared by every term of a width sum)."""
    return frozenset(name for name in draws if any(provenance.count_grows(d.size) for d in graph.params[name].shape))


def _analyse(graph: Graph, init: dict) -> Facts:
    from . import onset
    from .roles import blocks
    zero = provenance.zero_params(graph, init)
    zeros = onset.zero_at_init(graph, zero)[1]
    draws = random_draws(graph, zero)
    flips = certified_flips(graph, draws)
    streams = blocks(graph)
    local = {name: provenance.local_sources(graph, block) for name, block in streams.items()}
    written: dict[str, tuple] = {}
    for sweeps in range(SWEEP_BUDGET + 1):
        facts = _sweep(graph, written, zero, zeros, draws, flips)
        settled = {name: _layers(facts, block, local[name]) for name, block in streams.items()}
        if settled == written:
            return facts
        if sweeps < SWEEP_BUDGET:
            written = settled
    facts.unsettled = frozenset(name for name in streams if settled[name] != written.get(name))
    for name in facts.unsettled:                        # what still changes may reach everything after its start
        for t in _after(graph, streams[name].stream):
            facts.atoms[t.name], facts.parity[t.name], facts.sliced[t.name] = None, _unknown(flips), {}
            facts.joint[t.name] = None
    return facts


def _after(graph: Graph, start: Tensor) -> list[Tensor]:
    reached, out = {start.name}, [start]
    for op in graph.ops:
        if any(t.name in reached for t in op.inputs):
            reached.add(op.output.name)
            out.append(op.output)
    return out


def _unknown(flips: frozenset[str]) -> Parity:
    return Parity.of(dict.fromkeys(flips, 0))


def _layers(facts: Facts, block, local: set[str]) -> tuple:
    """What the stream carries from its other layers: the block output's atoms with this layer's parameters renamed to
    the other copies', its parity under the flips of the parameters every layer shares."""
    name = block.output.name
    atoms = facts.atoms[name]
    atoms = None if atoms is None else frozenset(a + OTHER if a in local else a for a in atoms)
    return atoms, Parity.of(facts.parity[name]).without(provenance.source_mask(local))


def _sweep(graph: Graph, written: dict, zero: frozenset, zeros: dict, draws: frozenset, flips: frozenset) -> Facts:
    from .primitives import of
    facts = Facts(draws=draws, flips=flips)
    atoms, parity, sliced, joint = facts.atoms, facts.parity, facts.sliced, facts.joint
    for t in graph.tensors.values():
        if t.producer is None:
            atoms[t.name], parity[t.name], sliced[t.name], joint[t.name] = frozenset({DATA}), Parity(), {}, None
    for op in graph.ops:
        name = op.output.name
        prim = of(op)
        own = param_atom(op, zero)
        ins = [atoms[t.name] for t in op.inputs]
        if zeros.get(name):                             # exactly zero: a function of nothing
            atoms[name], parity[name], sliced[name], joint[name] = frozenset(), Parity(), {}, None
        else:
            noise = frozenset({f"noise:{name}"}) if prim.noise_channel(op) is not None else frozenset()
            atoms[name] = None if None in ins else frozenset().union(*ins, {own} - {None}, noise)
            xs = [None if zeros.get(t.name) else parity[t.name] for t in op.inputs]
            w = None if op.param is None or op.param.name in zero else Parity.of({own: -1} if own in flips else {})
            parity[name] = Parity.of(prim.flip_parity(op, xs, w))
            sliced[name] = _sliced(op, prim, [None if zeros.get(t.name) else sliced[t.name] for t in op.inputs],
                                   ins, w, flips)
            joint[name] = _joint(op, prim, [None if zeros.get(t.name) else (joint[t.name], ins[i])
                                            for i, t in enumerate(op.inputs)],
                                 None if w is None else (frozenset({own}) if own in flips else None, frozenset({own}) - {None}))
        if name in written:
            joint[name] = None                          # the other layers' writes are not odd under it
            layers_atoms, layers_parity = written[name]
            atoms[name] = None if atoms[name] is None or layers_atoms is None else atoms[name] | layers_atoms
            parity[name] = par_merge(parity[name], layers_parity)
            sliced[name] = {k: v for k, v in sliced[name].items()
                            if layers_atoms is not None and k not in layers_atoms}
    return facts


def _joint(op: Op, prim, ins: list, w) -> frozenset[str] | None:
    """A set of certified flips the output is odd under jointly (`Facts.joint`), from each slot's (set, atoms) (None:
    an exactly zero slot): each slot's own set, then their union, read through the op's own rule (`flip_parity`) with
    a slot odd under the candidate where its set lies in it and it is independent of the rest, invariant where it is
    independent of all of it."""
    slots = [*ins, w]
    candidates = [s for s, _ in filter(None, slots) if s is not None]
    for flips in dict.fromkeys([*candidates, frozenset().union(*candidates)] if candidates else []):
        def under(slot):
            if slot is None:
                return None
            own, atoms = slot
            if atoms is None:
                return Parity.of({JOINT: 0})
            if own is not None and own <= flips and not atoms & (flips - own):
                return Parity.of({JOINT: -1})
            return Parity() if not atoms & flips else Parity.of({JOINT: 0})
        if Parity.of(prim.flip_parity(op, [under(x) for x in ins], under(w))).get(JOINT) == -1:
            return flips
    return None


def _sliced(op: Op, prim, ins: list, atoms: list, w: Parity | None, flips: frozenset) -> dict:
    """The output's slicing facts (module docstring) from its inputs' (None: an exactly zero input) and its parameter's
    parity ``w`` (None: none, or zero). Through a sum (`Primitive.flip_sum`) every nonzero term must carry the slice to
    the output axis; otherwise exactly one odd slot (`Primitive.odd_slots`) reads the flip and carries its slice:
    an input locally (`Primitive.local_along`), the parameter where the output axis is linked to one of its axes (each
    output entry then reads its own slice only)."""
    from .primitives.base import PARAM, linked_slots
    if not any(ins_ for ins_ in ins if ins_) and (w is None or not any(v == -1 for v in w.values())):
        return {}                                       # nothing sliced reaches it and its parameter is no flip
    try:
        links = linked_slots(op, prim.axis_links(op))
    except NotImplementedError:                         # positions not derived (an unrecorded layout): no slice facts
        return {}
    odd = set(prim.odd_slots(op))
    nonzero = [i for i, s in enumerate(ins) if s is not None] + ([PARAM] if w is not None else [])
    out: dict[str, set] = {}
    for k in range(len(op.output.dims)):
        linked = links.get(("out", k), ())
        params = {(s[1], s[2]) for s in linked if s[0] == "param"}
        for flip in flips:
            readers = [i for i in nonzero if (w.get(flip) is not None if i == PARAM else
                                              atoms[i] is None or flip in atoms[i])]
            if not readers or (readers != nonzero if prim.flip_sum else len(readers) != 1 or readers[0] not in odd):
                continue
            carried = None
            for slot in readers:
                pairs = params if slot == PARAM else {
                    pair for axis, pair in ins[slot].get(flip, ()) if ("in", slot, axis) in linked
                    and prim.local_along(op, op.inputs[slot].dims[axis], slot) is True}
                carried = pairs if carried is None else carried & pairs
            if carried:
                out.setdefault(flip, set()).update((k, pair) for pair in carried)
    return {flip: frozenset(pairs) for flip, pairs in out.items()}


def odd_in(xs: list[Mapping | None], w: Mapping | None, odd) -> Parity:
    """The parity of a function odd in each slot of ``odd`` alone (input indices, `PARAM`), the rest fixed, and generic
    in the others; None: an exactly zero slot (skipped)."""
    from .primitives.base import PARAM
    out = Parity()
    for slot, p in [*enumerate(xs), (PARAM, w)]:
        if p is not None:
            out = par_mul(out, p if slot in odd else par_generic(p))
    return out


def summed(xs: list[Mapping | None], w: Mapping | None) -> Parity:
    """The parity of a sum of one term per slot, each odd in its own slot (an arrangement of entries counts): the
    common parity of the nonzero slots."""
    ps = [Parity.of(p) for p in [*xs, w] if p is not None]
    out = ps[0] if ps else Parity()
    for p in ps[1:]:
        out = par_merge(out, p)
    return out


# ----- per-use readings (`Primitive.certificates`) -------------------------------------------------------------------
def stated(op: Op, facts: Facts, assumptions=None) -> tuple:
    """``op``'s stated readings (`Primitive.stated`) without those its certificates discharge at this use."""
    found = discharged(op, facts)
    return tuple(s for s in _of(op).stated(op, assumptions) if s not in found)


def discharged(op: Op, facts: Facts) -> frozenset:
    """The readings ``op``'s certificates (`Primitive.certificates`) discharge at this use."""
    return frozenset(s for s, holds in _of(op).certificates(op).items() if holds(facts, op))


def _of(op: Op):
    from .primitives import of
    return of(op)


def independent_of_weight(facts: Facts, op: Op) -> bool:
    """A use's weight is a random draw its input is independent of: W x is exactly the CLT product."""
    return op.param.name in facts.draws and facts.independent(op.inputs[0], op.param.name)


def symmetric_input(facts: Facts, op: Op) -> bool:
    """The op's input is odd under a certified flip, or the joint flip of several: its law is symmetric given every
    other atom."""
    return facts.symmetric(op.inputs[0])


def centred_members(facts: Facts, op: Op) -> bool:
    """A route's values (input 1, members along axis 0) are odd member by member under a flip its scores (input 0)
    are independent of: every cross-member product of selected outputs, weights included, has mean zero."""
    return any(facts.independent(op.inputs[0], flip) for flip in facts.sliced_along(op.inputs[1], 0))
