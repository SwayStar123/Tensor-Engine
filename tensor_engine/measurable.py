"""Measurable dependence and sign-flip symmetry at init, decided from the graph.

Every tensor at init is a function of independent random *atoms*: each parameter drawn at random (one atom, shared by
every use: tied uses and a depth-tied block's layers alike), the data (one atom for every graph input: inputs need not
be independent of each other), and each op's fresh noise (a dropout mask). A layer-local parameter of a repeated block
is a separate draw per layer: what the other layers wrote into the stream depends on their copies (``name@``), never on
this layer's. Per tensor the analysis keeps

* ``atoms``: the atoms it may depend on (a union over inputs: may-dependence); None means it may depend on all;
* ``grown``: the tensors the rules read at a size training grows (zero at init, carrying a zero-init parameter's part,
  or downstream of one: `claims.LINEAR_ZERO_INIT_GROWN`): built from gradients through any weight downstream, so
  their atoms at init say nothing of their dependence where they are read;
* ``parity``: under each *certified flip* (negating a parameter drawn from a sign-symmetric law with a growing
  dimension: its law is unchanged and it is independent of every other atom) whether the tensor is exactly odd (-1),
  unknown (0) or invariant (absent), at every width (`Primitive.flip_parity`; `provenance.Parity` is the algebra);
* ``sliced``: per certified flip, the (axis, parameter axis, alike) along which negating the parameter's slice e negates
  the tensor's entries at index e and leaves the rest unchanged (a positional coordinate map: `Primitive.axis_links`
  and `Primitive.local_along`); a slice fact implies odd parity. ``alike``: the entries along the axis are also
  identically distributed given the rest (a parameter axis indexing the output alone, as a linear map's rows, carried
  by one scalar function per place of that one varying slot), so no few entries hold the energy.

Independence and zero covariance are separate predicates: atoms decide the first, an odd product (`par_mul`) the second
(X^2 is even in X yet depends on it). A symmetric law is certified entry by entry, by slices growing along every axis
the tensor grows along: a flip reaching it through a fixed-size quantity (a fixed-size draw, a scalar contraction of a
growing one, a per-head gain under width scaling) is shared by every term of a width average, which it does not make
symmetric. Init only: a reading discharged here must be one
the rules read at init alone (`Primitive.certificates`); nothing here sets a coefficient.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from . import provenance
from .graph import Graph, Op, Tensor
from .provenance import Parity, par_merge, par_mul, par_generic

DATA = "data"                   # the atom of every graph input
OTHER = "@"                     # suffix: the other layers' copies of a layer-local parameter
SWEEP_BUDGET = provenance.SWEEP_BUDGET      # a stream's facts that still change after it are unknown


@dataclass
class Facts:
    atoms: dict[str, frozenset[str] | None] = field(default_factory=dict)
    parity: dict[str, Parity] = field(default_factory=dict)
    sliced: dict[str, dict[str, frozenset[tuple]]] = field(default_factory=dict)
    draws: frozenset[str] = frozenset()     # the random sign-symmetric draws (parameter names)
    flips: frozenset[str] = frozenset()     # the certified flips: the draws that grow
    grown: set[str] = field(default_factory=set)
    unproved: frozenset[str] = frozenset()  # the stream updates `roles.unproved_writes` names (stated over depth)
    stream_updates: dict[str, tuple[Op, ...]] = field(default_factory=dict)  # update -> every update of its stream

    def independent(self, t: Tensor, atom: str) -> bool:
        """Whether ``t`` is a function of atoms other than ``atom`` (so independent of it)."""
        atoms = self.atoms[t.name]
        return atoms is not None and atom not in atoms

    def sliced_along(self, t: Tensor, axis: int, spread: bool = False) -> frozenset[str]:
        """The certified flips whose slices negate ``t``'s entries one index of ``axis`` at a time (``spread``: only
        where those entries are also alike in law given the rest)."""
        return frozenset(k for k, facts in self.sliced[t.name].items()
                         if any(a == axis and (alike or not spread) for a, _, alike in facts))

    def symmetric(self, t: Tensor) -> bool:
        """Whether each entry's sign flips alone under a law-preserving slice flip and the entries are alike in law
        given the rest, along a dim growing along every scaling axis ``t`` grows along: a width average of it then
        reads the symmetric law, not one shared sign nor a few entries holding the energy."""
        sizes = [d.size for k, d in enumerate(t.dims) if self.sliced_along(t, k, spread=True)]
        grows = {a for d in t.dims for a in d.size.axes if d.size.get(a) > 0}
        return bool(grows) and all(any(size.get(a) > 0 for size in sizes) for a in grows)


def analyse(graph: Graph, init: dict | None = None) -> Facts:
    """The facts of every tensor at init (``init``: `derive`'s, default the enclosing `provenance.memoized`'s)."""
    return provenance._cached("measurable", graph, init, lambda given: _analyse(graph, given))


def _values(graph: Graph, zero: frozenset, blocks) -> dict[str, str | None]:
    """Each parameter's value at init over every storage copy execution may draw (`GraphModel.initial_params` draws
    each unseen (parameter, layer) key at the first use reaching it): copy 0 at its first use, and, the depths unknown
    here, further copies at any use inside a repeated block (a deeper stream reaches new layers; a depth-tied parameter
    has copy 0 only). `unknown_value`'s kind where all these agree, None where every one is known (zero, or a
    constant), "mixed init" where they differ: an atom, but no draw of one law."""
    from .primitives.base import unknown_value
    inside = {id(op) for block in blocks.values() for op in block.ops}
    drawing: dict[str, list[Op]] = {}
    for op in graph.ops:
        if op.param is not None:
            uses = drawing.setdefault(op.param.name, [])
            if not uses or id(op) in inside and op.param.name not in graph.depth_tied:
                uses.append(op)
    values = {}
    for name, ops in drawing.items():
        kinds = {unknown_value(o) for o in ops}
        values[name] = None if name in zero else kinds.pop() if len(kinds) == 1 else "mixed init"
    return values


def _random_draws(values: dict[str, str | None]) -> frozenset[str]:
    """The parameters drawn from a sign-symmetric law (`unknown_value`'s "random draw": Gaussian, uniform or
    orthogonal, each invariant under negation and under negating any slice)."""
    return frozenset(name for name, value in values.items() if value == "random draw")


def _certified_flips(graph: Graph, draws: frozenset[str]) -> frozenset[str]:
    """The draws with a dimension growing along some axis (a fixed-size one is shared by every term of a width sum)."""
    return frozenset(name for name in draws if any(provenance.count_grows(d.size) for d in graph.params[name].shape))


def _analyse(graph: Graph, init: dict) -> Facts:
    from . import onset
    from .roles import blocks, unproved_writes
    graph = graph.executed()                # a stream start read after its block is its final stream
    zero = provenance.zero_params(graph, init)
    zeros = onset.zero_at_init(graph, zero)[1]
    streams = blocks(graph)
    values = _values(graph, zero, streams)
    draws = _random_draws(values)
    flips = _certified_flips(graph, draws)
    local = {name: provenance.local_sources(graph, block) for name, block in streams.items()}
    written: dict[str, tuple] = {}
    views = {"unproved": frozenset(unproved_writes(graph)),
             "stream_updates": {u.output.name: tuple(block.updates) for block in streams.values() for u in block.updates}}
    for sweeps in range(SWEEP_BUDGET + 1):
        facts = _sweep(graph, written, zero, zeros, values, flips, views)
        settled = {name: _layers(facts, block, local[name]) for name, block in streams.items()}
        if settled == written:
            return facts
        if sweeps < SWEEP_BUDGET:
            written = settled
    for name in streams:                                # what still changes may reach everything after its start
        if settled[name] != written.get(name):
            for t in _after(graph, streams[name].stream):
                facts.atoms[t.name], facts.parity[t.name], facts.sliced[t.name] = None, _unknown(flips), {}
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
    the other copies', its parity under the flips of the parameters every layer shares, and whether it is grown."""
    name = block.output.name
    atoms = facts.atoms[name]
    atoms = None if atoms is None else frozenset(a + OTHER if a in local else a for a in atoms)
    return atoms, Parity.of(facts.parity[name]).without(provenance.source_mask(local)), name in facts.grown


def _sweep(graph: Graph, written: dict, zero: frozenset, zeros: dict, values: dict, flips: frozenset,
           views: dict) -> Facts:
    from .primitives import of
    facts = Facts(draws=_random_draws(values), flips=flips, **views)
    atoms, parity, sliced = facts.atoms, facts.parity, facts.sliced
    for t in graph.tensors.values():
        if t.producer is None:
            atoms[t.name], parity[t.name], sliced[t.name] = frozenset({DATA}), Parity(), {}
    for op in graph.ops:
        name = op.output.name
        prim = of(op)
        own = None if op.param is None or values[op.param.name] is None else op.param.name   # its atom, if not known
        ins = [atoms[t.name] for t in op.inputs]
        if zeros.get(name) or op.param is not None and op.param.name in zero or any(
                t.name in facts.grown for t in op.inputs):
            facts.grown.add(name)
        if zeros.get(name):                             # exactly zero: a function of nothing
            atoms[name], parity[name], sliced[name] = frozenset(), Parity(), {}
        else:
            noise = frozenset({f"noise:{name}"}) if prim.noise_channel(op) is not None else frozenset()
            atoms[name] = None if None in ins else frozenset().union(*ins, {own} - {None}, noise)
            xs = [None if zeros.get(t.name) else parity[t.name] for t in op.inputs]
            w = None if op.param is None or op.param.name in zero else Parity.of({own: -1} if own in flips else {})
            parity[name] = Parity.of(prim.flip_parity(op, xs, w))
            odd = frozenset(k for k in flips if parity[name].get(k) == -1)
            sliced[name] = _sliced(op, prim, [None if zeros.get(t.name) else sliced[t.name] for t in op.inputs],
                                   ins, w, own is not None, odd)
        if name in written:                             # plus the other layers' writes: no entry flips alone
            layers_atoms, layers_parity, layers_grown = written[name]
            if layers_grown:
                facts.grown.add(name)
            atoms[name] = None if atoms[name] is None or layers_atoms is None else atoms[name] | layers_atoms
            parity[name], sliced[name] = par_merge(parity[name], layers_parity), {}
    return facts


def _sliced(op: Op, prim, ins: list, atoms: list, w: Parity | None, varies: bool, flips: frozenset) -> dict:
    """The output's slicing facts (module docstring) under ``flips`` (those it is odd under) from its inputs' (None: an
    exactly zero input) and its parameter's parity ``w`` (None: none, or zero; ``varies``: it is not one known value).
    An input's entries stay alike where it is the op's only varying slot and the op is one scalar function per place
    or a sum (`Primitive.scalar_function`, `Primitive.flip_sum`). Through a sum (`Primitive.flip_sum`)
    every nonzero term must carry the slice to the output axis; otherwise exactly one odd slot (`Primitive.odd_slots`)
    reads the flip and carries its slice: an input locally (`Primitive.local_along`), the parameter where the output
    axis is linked to one of its axes (each output entry then reads its own slice only)."""
    from .primitives.base import PARAM, linked_slots
    if not any(ins_ for ins_ in ins if ins_) and (w is None or not any(v == -1 for v in w.values())):
        return {}                                       # nothing sliced reaches it and its parameter is no flip
    try:
        links = linked_slots(op, prim.axis_links(op))
    except NotImplementedError:                         # positions not derived (an unrecorded layout): no slice facts
        return {}
    odd = set(prim.odd_slots(op))
    nonzero = [i for i, s in enumerate(ins) if s is not None] + ([PARAM] if w is not None else [])
    keeps = (len(nonzero) - (w is not None and not varies) == 1
             and (prim.flip_sum or prim.scalar_function(op) is not None))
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
                pairs = {(pair, not any(s[0] == "in" for s in linked)) for pair in params} if slot == PARAM else {
                    (pair, alike and keeps) for axis, pair, alike in ins[slot].get(flip, ())
                    if ("in", slot, axis) in linked and prim.local_along(op, op.inputs[slot].dims[axis], slot) is True}
                carried = pairs if carried is None else carried & pairs
            if carried:
                out.setdefault(flip, set()).update((k, pair, alike) for pair, alike in carried)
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
    from .primitives import of
    found = {s for s, holds in of(op).certificates(op).items() if holds(facts, op)}
    return tuple(s for s in of(op).stated(op, assumptions) if s not in found)


def decided(op: Op, facts: Facts, assumptions=None) -> tuple:
    """The readings of ``op``'s `stated` its certificates discharge at this use, recorded derived (`Derivation.decided`)."""
    from .assumptions import Decided, Decision
    from .primitives import of
    stated = of(op).stated(op, assumptions)
    use = op.output.name if op.param is None else f"{op.output.name} (weight {op.param.name})"
    return tuple(Decided(s.name, Decision.DERIVED, f"{use}: `measurable.{holds.__name__}`")
                 for s, holds in of(op).certificates(op).items() if s in stated and holds(facts, op))


def independent_of_weight(facts: Facts, op: Op) -> bool:
    """A use's weight is a random draw its input is independent of, the input read at init (not grown): W x is exactly
    the CLT product."""
    return (op.param.name in facts.draws and op.inputs[0].name not in facts.grown
            and facts.independent(op.inputs[0], op.param.name))


def independent_draws(graph: Graph) -> tuple[str, ...]:
    """The output names of the parameter uses `independent_of_weight` decides (`Assumptions.independent_draws`)."""
    facts = analyse(graph)
    return tuple(op.output.name for op in graph.executed().ops
                 if op.param is not None and independent_of_weight(facts, op))


def decided_uses(graph: Graph, query) -> tuple[str, ...]:
    """The output names of the uses whose certificates hold ``query`` and where it holds (an `Assumptions` field)."""
    from .primitives import of
    facts = analyse(graph)
    return tuple(op.output.name for op in graph.executed().ops
                 if query in of(op).certificates(op).values() and query(facts, op))


def _masked(t: Tensor) -> bool:
    from .primitives.base import MASKED, visible_keys
    return (r := visible_keys(t)) is not None and r.hidden == MASKED


def orthogonal_sum(facts: Facts, op: Op) -> bool:
    """A sum read at init (not grown) of two parts with E[x y] = 0 exactly (claims.ADD_FORWARD): the operands, the
    input and the parameter, or the input and a constant (then E[x] = 0), whose product is odd under a certified flip
    (`provenance.odd_product`). No operand holds masked logits (not in L^2)."""
    if not _at_init(facts, op):
        return False
    parts = [facts.parity[t.name] for t in op.inputs]
    if op.param is not None:
        parts.append({op.param.name: -1} if op.param.name in facts.flips else {})
    if len(parts) == 1:
        parts.append({})                                # x + c: a constant, invariant under every flip
    return len(parts) == 2 and provenance.odd_product(*parts)


def orthogonal_operands(facts: Facts, op: Op) -> bool:
    """Operands 0 and 1 read at init with E[x y] = 0 exactly: their product is odd under a certified flip
    (claims.LERP_LOWER's ends)."""
    return _at_init(facts, op) and provenance.odd_product(*(facts.parity[t.name] for t in op.inputs[:2]))


def _at_init(facts: Facts, op: Op) -> bool:
    """Read at init (not grown), no operand holding masked logits (not in L^2)."""
    return op.output.name not in facts.grown and not any(_masked(t) for t in op.inputs)


def uncorrelated_write(facts: Facts, op: Op) -> bool:
    """A stream update whose stream's every update is `_odd_write`: each write is then mean zero given the stream and
    every earlier write, so uncorrelated with them (claims.RESIDUAL_FORWARD). One undecided write (not odd in a draw of
    its own) can correlate with a decided one, so the stream is decided whole."""
    return all(_odd_write(facts, u) for u in facts.stream_updates.get(op.output.name, (op,)))


def _odd_write(facts: Facts, op: Op) -> bool:
    """A stream update read at init (not grown) whose write (input 1) is odd under a certified flip its stream (input
    0) is invariant under, a per-block draw. Not one `roles.unproved_writes` names (a per-layer buffer feeding it)."""
    if op.output.name in facts.grown or op.output.name in facts.unproved:
        return False
    stream, write = (facts.parity[t.name] for t in op.inputs[:2])
    return any(write.get(k) == -1 and k not in stream for k in facts.flips)


def symmetric_input(facts: Facts, op: Op) -> bool:
    """The op's input is symmetric entry by entry (`Facts.symmetric`), read at init (not grown: a grown part, a bias
    say, may shift it)."""
    return op.inputs[0].name not in facts.grown and facts.symmetric(op.inputs[0])
