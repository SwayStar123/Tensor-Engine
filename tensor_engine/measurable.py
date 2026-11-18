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
* ``grids``: per flip, the (axes, parameter axis, alike, regrouped) along which negating the parameter's slice negates
  exactly the entries at one coordinate of each of ``axes`` and leaves the rest unchanged (a positional coordinate map:
  `Primitive.axis_links`, `Primitive.flip_local`). A row-major regroup of whole blocks of axes (`Primitive.regroups`)
  turns a grid over a block into one over its output axes. ``axes`` are in the order the slice index unravels over
  them (row-major), so equal grids have one coordinate map (a sum's terms may share it). ``alike``: the entries are
  also marginally identically distributed, given the data, so no few entries hold the energy: `IID` from a parameter
  axis indexing the output alone, or `EXCHANGEABLE` within a normalisation's groups (the groups i.i.d. copies, so one
  marginal law), through the one varying slot (`Primitive.alike_map`); a regroup keeps both, and `Norm.alike_map`
  refuses a non-IID input;
* ``sliced``: the single-axis grids no regroup made, as (axis, parameter axis, alike); a slice fact implies odd parity;
* ``uncorrelated``: the axes along which entries differing along them alone are pairwise uncorrelated given the data:
  an axis of a grid (negating entry e alone gives E[t_a t_b] = 0), one an entry copy keeps in place, or one a rotation
  of fixed pairs of alike grid entries keeps diagonal (equal second moments within a pair), both from
  `Primitive.entry_maps`.

Independence and zero covariance are separate predicates: atoms decide the first, an odd product (`par_mul`) the second
(X^2 is even in X yet depends on it). A symmetric law is certified entry by entry, by slices growing along every axis
the tensor grows along: a flip reaching it through a fixed-size quantity (a fixed-size draw, a scalar contraction of a
growing one, a per-head gain under width scaling) is shared by every term of a width average, which it does not make
symmetric. Init only: a reading discharged here must be one the rules read at init alone (`Primitive.certificates`);
nothing here sets a coefficient.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from . import provenance
from .claims import SLICE_FLIP_ZERO_CROSS_MOMENT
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
    grids: dict[str, dict[str, frozenset[tuple]]] = field(default_factory=dict)
    uncorrelated: dict[str, frozenset[int]] = field(default_factory=dict)
    draws: frozenset[str] = frozenset()     # the random sign-symmetric draws (parameter names)
    flips: frozenset[str] = frozenset()     # the certified flips: the draws that grow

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
    from .roles import blocks
    zero = provenance.zero_params(graph, init)
    zeros = onset.zero_at_init(graph, zero)[1]
    streams = blocks(graph)
    values = _values(graph, zero, streams)
    draws = _random_draws(values)
    flips = _certified_flips(graph, draws)
    local = {name: provenance.local_sources(graph, block) for name, block in streams.items()}
    written: dict[str, tuple] = {}
    for sweeps in range(SWEEP_BUDGET + 1):
        facts = _sweep(graph, written, zero, zeros, values, flips)
        settled = {name: _layers(facts, block, local[name]) for name, block in streams.items()}
        if settled == written:
            return facts
        if sweeps < SWEEP_BUDGET:
            written = settled
    for name in streams:                                # what still changes may reach everything after its start
        if settled[name] != written.get(name):
            for t in _after(graph, streams[name].stream):
                facts.atoms[t.name], facts.parity[t.name] = None, _unknown(flips)
                _record(facts, t.name)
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


def _sweep(graph: Graph, written: dict, zero: frozenset, zeros: dict, values: dict, flips: frozenset) -> Facts:
    from .primitives import of
    facts = Facts(draws=_random_draws(values), flips=flips)
    atoms, parity, grids = facts.atoms, facts.parity, facts.grids
    for t in graph.tensors.values():
        if t.producer is None:
            atoms[t.name], parity[t.name] = frozenset({DATA}), Parity()
            _record(facts, t.name)
    for op in graph.ops:
        name = op.output.name
        prim = of(op)
        own = None if op.param is None or values[op.param.name] is None else op.param.name   # its atom, if not known
        ins = [atoms[t.name] for t in op.inputs]
        if zeros.get(name):                             # exactly zero: a function of nothing
            atoms[name], parity[name] = frozenset(), Parity()
            _record(facts, name)
        else:
            noise = frozenset({f"noise:{name}"}) if prim.noise_channel(op) is not None else frozenset()
            atoms[name] = None if None in ins else frozenset().union(*ins, {own} - {None}, noise)
            xs = [None if zeros.get(t.name) else parity[t.name] for t in op.inputs]
            w = None if op.param is None or op.param.name in zero else Parity.of({own: -1} if own in flips else {})
            parity[name] = Parity.of(prim.flip_parity(op, xs, w))
            odd = frozenset(k for k in flips if parity[name].get(k) == -1)
            found = _grids(op, prim, [None if zeros.get(t.name) else grids[t.name] for t in op.inputs],
                           ins, w, own is not None, odd)
            _record(facts, name, found, _uncorrelated(facts, op, prim, found))
        if name in written:                             # plus the other layers' writes: no entry flips alone
            layers_atoms, layers_parity = written[name]
            atoms[name] = None if atoms[name] is None or layers_atoms is None else atoms[name] | layers_atoms
            parity[name] = par_merge(parity[name], layers_parity)
            _record(facts, name)
    return facts


def _record(facts: Facts, name: str, found: dict | None = None, uncorrelated: frozenset[int] = frozenset()):
    """Store ``name``'s facts (``found``: its grids)."""
    found = found or {}
    facts.grids[name], facts.uncorrelated[name] = found, uncorrelated
    facts.sliced[name] = {flip: single for flip, els in found.items()
                          if (single := frozenset((a[0], pair, alike) for a, pair, alike, regrouped in els
                                                  if len(a) == 1 and not regrouped))}


def _grid_axes(grids: dict, alike_only: bool) -> frozenset[int]:
    return frozenset(k for els in grids.values() for axes, _, alike, _ in els if alike or not alike_only
                     for k in axes)


def _uncorrelated(facts: Facts, op: Op, prim, found: dict) -> frozenset[int]:
    """The axes of ``found`` (the output's grids), those an entry copy keeps, those a rotation keeps of alike grid ones."""
    copy, rotated = prim.entry_maps(op)
    flipped = "flip_zero_cross_moment" in SLICE_FLIP_ZERO_CROSS_MOMENT.facts     # a flipped slice: zero cross moments
    carried = _grid_axes(found, False) if flipped else frozenset()
    if copy:
        links = prim.links(op) or {}
        carried |= {s[1] for axis in facts.uncorrelated[op.inputs[0].name] for s in links.get(("in", 0, axis), ())
                    if s[0] == "out"}
    if rotated and flipped:
        carried |= rotated & _grid_axes(facts.grids[op.inputs[0].name], True)
    return frozenset(carried)


def _carry(op: Op, prim, links: dict, slot: int, axes: tuple) -> list[tuple[tuple, bool]]:
    """The output axes, in unravel order, (and whether a regroup moved them) of an input grid's axes: each kept in place
    (linked and local) keeps its place, a regrouped block whose input axes run in ``axes`` in their order becomes its
    output axes there (row-major composes); none where an axis is neither, links to several output axes (its slice
    then reaches entries along each) or a block is not such a run."""
    parts, k = [], 0
    blocks = {b[0][0]: b for b in prim.regroups(op) if set(b[0]) & set(axes)}
    if any(first not in axes or axes[axes.index(first):axes.index(first) + len(into)] != into
           for first, (into, _) in blocks.items()):
        return []
    while k < len(axes):
        if axes[k] in blocks:
            into, outs = blocks[axes[k]]
            parts.append(outs)
            k += len(into)
        else:
            outs = [s[1] for s in links.get(("in", slot, axes[k]), ()) if s[0] == "out"]
            if len(outs) != 1 or prim.flip_local(op, op.inputs[slot].dims[axes[k]], slot) is not True:
                return []
            parts.append((outs[0],))
            k += 1
    to = sum(parts, ())
    return [(to, bool(blocks))] if len(set(to)) == len(to) else []


def _grids(op: Op, prim, ins: list, atoms: list, w: Parity | None, varies: bool, flips: frozenset) -> dict:
    """The output's grid facts under ``flips`` (those it is odd under) from its inputs' (None: an exactly zero input)
    and its parameter's parity ``w`` (None: none, or zero; ``varies``: it is not one known value). Through a sum
    (`Primitive.flip_sum`) every nonzero term must carry the grid; otherwise exactly one odd slot
    (`Primitive.odd_slots`) reads the flip and carries it, an input along its grid (`_carry`), the parameter where an
    output axis is linked to one of its axes. An input's entries stay alike only through the one varying slot."""
    from .primitives.base import IID, PARAM
    if not any(ins_ for ins_ in ins if ins_) and (w is None or not any(v == -1 for v in w.values())):
        return {}                                       # nothing sliced reaches it and its parameter is no flip
    links = prim.links(op)
    if links is None:
        return {}                                       # positions not derived
    odd = set(prim.odd_slots(op))
    nonzero = [i for i, s in enumerate(ins) if s is not None] + ([PARAM] if w is not None else [])
    single = len(nonzero) - (w is not None and not varies) == 1

    out: dict[str, set] = {}
    for flip in flips:
        readers = [i for i in nonzero if (w.get(flip) is not None if i == PARAM else
                                          atoms[i] is None or flip in atoms[i])]
        if not readers or (readers != nonzero if prim.flip_sum else len(readers) != 1 or readers[0] not in odd):
            continue
        carried = None
        for slot in readers:
            if slot == PARAM:
                found = set()
                for k in range(len(op.output.dims)):
                    linked = links.get(("out", k), ())
                    found |= {((k,), (s[1], s[2]), None if any(t[0] == "in" for t in linked) else IID, False)
                              for s in linked if s[0] == "param"}
            else:
                found = {(to, pair, _level(op, prim, alike if single else None, axes), regrouped or moved)
                         for axes, pair, alike, regrouped in ins[slot].get(flip, ())
                         for to, moved in _carry(op, prim, links, slot, axes)}
            carried = found if carried is None else carried & found
        if carried:
            out[flip] = carried
    return {flip: frozenset(els) for flip, els in out.items()}


def _level(op: Op, prim, level: str | None, axes: tuple) -> str | None:
    """The alike level of an input grid over ``axes`` at the output: a sum's terms keep it, else
    `Primitive.alike_map`."""
    if not level:
        return None
    return level if prim.flip_sum else prim.alike_map(op, level, axes)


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
    """``op``'s stated readings (`Primitive.stated`, and given ``assumptions`` its trained parameter's own gradient
    reading's, `provenance.own_reading`) without those its certificates discharge at this use."""
    from .primitives import of
    found = {s for s, holds in of(op).certificates(op).items() if holds(facts, op)}
    trained = assumptions is not None and op.param is not None and op.param.trainable
    own = provenance.own_reading(op, assumptions)[1] if trained else ()
    return tuple(s for s in dict.fromkeys(of(op).stated(op, assumptions) + own) if s not in found)


def decided(op: Op, facts: Facts, assumptions=None) -> tuple:
    """The readings of ``op``'s `stated` its certificates discharge at this use, recorded derived (`Derivation.decided`)."""
    from .assumptions import Decided, Decision
    from .primitives import of
    stated = of(op).stated(op, assumptions)
    use = op.output.name if op.param is None else f"{op.output.name} (weight {op.param.name})"
    return tuple(Decided(s.name, Decision.DERIVED, f"{use}: `measurable.{holds.__name__}`")
                 for s, holds in of(op).certificates(op).items() if s in stated and holds(facts, op))


def independent_of_weight(facts: Facts, op: Op) -> bool:
    """A use's weight is a random draw its input is independent of: W x is exactly the CLT product."""
    return op.param.name in facts.draws and facts.independent(op.inputs[0], op.param.name)


def uncorrelated_along(facts: Facts, t: Tensor, axis: int) -> bool:
    """``t``'s entries along ``axis`` are pairwise uncorrelated given the data (`Facts.uncorrelated`)."""
    return axis in facts.uncorrelated[t.name]


def symmetric_input(facts: Facts, op: Op) -> bool:
    """The op's input is symmetric entry by entry (`Facts.symmetric`)."""
    return facts.symmetric(op.inputs[0])
