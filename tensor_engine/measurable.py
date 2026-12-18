"""Measurable dependence and sign-flip symmetry at init, decided from the graph.

Every tensor at init is a function of independent random *atoms*: each parameter drawn at random (one atom, shared by
every use: tied uses and a depth-tied block's layers alike), the data (one atom for every graph input: inputs need not
be independent of each other), and each op's fresh noise (a dropout mask). A layer-local parameter of a repeated block
is a separate draw per layer: what the other layers wrote into the stream depends on their copies (``name@``), never on
this layer's. Per tensor the analysis keeps

* ``atoms``: the atoms it may depend on (a union over inputs: may-dependence); None means it may depend on all;
* ``grown``: whether the rules read it at a size training grows from zero (exactly zero at init, carrying a zero-init
  parameter's part, or downstream of one: claims.LINEAR_ZERO_INIT_GROWN): built from gradients through any weight
  downstream, so its atoms at init say nothing of its dependence where it is read. A drawn weight's forward reads its
  draw (its grown part is a change), so no drawn weight seeds it;
* ``parity``: under each *certified flip* (negating a parameter drawn from a sign-symmetric law with a growing
  dimension: its law is unchanged and it is independent of every other atom) whether the tensor is exactly odd (-1),
  unknown (0) or invariant (absent), at every width (`Primitive.flip_parity`; `provenance.Parity` is the algebra);
* ``sliced``: per certified flip, the (axis, parameter axis, alike) along which negating the parameter's slice e negates
  the tensor's entries at index e and leaves the rest unchanged (a positional coordinate map: `Primitive.axis_links`
  with `Primitive.local_along` or `Primitive.sign_equivariant`); a slice fact implies odd parity. ``alike``: the entries
  along the axis are also identically distributed given the rest, so no few entries hold the energy: `IID` from a
  parameter axis indexing the output alone (a linear map's rows), carried by one scalar function per place of that one
  varying slot; `EXCHANGEABLE` where a normalisation over the axis (`sign_equivariant`) maps i.i.d. groups; else None;
* ``uncorrelated``: the axes along which the tensor's entries differing along that axis alone have zero raw cross
  moments given the data: a sliced axis (the flip negates one of the two), or one a rotation of fixed pairs (an
  `index_maps` "rotate") keeps so, its input sliced and alike along it (`ROPE_PAIR_ZERO_CROSS_MOMENT`).

Independence and zero covariance are separate predicates: atoms decide the first, an odd product (`par_mul`) the second
(X^2 is even in X yet depends on it). A symmetric law is certified entry by entry, by slices growing along every axis
the tensor grows along: a flip reaching it through a fixed-size quantity (a fixed-size draw, a scalar contraction of a
growing one, a per-head gain under width scaling) is shared by every term of a width average, which it does not make
symmetric. Init only: a reading discharged here must be one
the rules read at init alone (`Primitive.certificates`); nothing here sets a coefficient.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property

from . import core, provenance
from .checks import Passed
from .claims import ROPE_PAIR_ZERO_CROSS_MOMENT, SLICE_FLIP_ZERO_CROSS_MOMENT
from .errors import UnlinkedAxes
from .graph import Graph, Op, Tensor
from .provenance import Parity, par_merge, par_mul, par_generic

DATA = "data"                   # the atom of every graph input
OTHER = "@"                     # suffix: the other layers' copies of a layer-local parameter
SWEEP_BUDGET = provenance.SWEEP_BUDGET      # a stream's facts that still change after it are unknown
IID, EXCHANGEABLE = "iid", "exchangeable"   # a slice's ``alike`` levels (module docstring)


@dataclass
class Facts:
    graph: Graph                            # the executed graph and its parameters zero at init (`product_laws`)
    zero: frozenset[str]
    atoms: dict[str, frozenset[str] | None] = field(default_factory=dict)
    parity: dict[str, Parity] = field(default_factory=dict)
    sliced: dict[str, dict[str, frozenset[tuple]]] = field(default_factory=dict)
    uncorrelated: dict[str, frozenset[int]] = field(default_factory=dict)
    draws: frozenset[str] = frozenset()     # the random sign-symmetric draws (parameter names)
    flips: frozenset[str] = frozenset()     # the certified flips: the draws that grow
    grown: set[str] = field(default_factory=set)

    @cached_property
    def product_laws(self) -> frozenset[str]:
        """The contractions' outputs whose forward product law the core decides (`Core/Product.lean`)."""
        from . import certificate               # cycle: the certificate reads measurable
        return core.product_laws("\n".join(certificate.overlap_lines(self.graph, self.zero)))

    def independent(self, t: Tensor, atom: str) -> bool:
        """Whether ``t`` is a function of atoms other than ``atom`` (so independent of it)."""
        atoms = self.atoms[t.name]
        return atoms is not None and atom not in atoms

    def sliced_along(self, t: Tensor, axis: int, spread: bool = False) -> frozenset[str]:
        """The certified flips whose slices negate ``t``'s entries one index of ``axis`` at a time (``spread``: only
        where those entries are also i.i.d. given the rest)."""
        return frozenset(k for k, facts in self.sliced[t.name].items()
                         if any(a == axis and (alike == IID or not spread) for a, _, alike in facts))

    def symmetric(self, t: Tensor, flip: str | None = None) -> bool:
        """Whether each entry's sign flips alone under a law-preserving slice flip (``flip``: that one) and the entries
        are alike in law given the rest, along a dim growing along every scaling axis ``t`` grows along: a width
        average of it then reads the symmetric law, not one shared sign nor a few entries holding the energy."""
        sizes = [d.size for k, d in enumerate(t.dims)
                 if (flip in self.sliced_along(t, k, spread=True) if flip else self.sliced_along(t, k, spread=True))]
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
            if not uses or id(op) in inside and not op.param.depth_tied:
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
    graph = graph.executed()                # a stream start read after its block is its final stream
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
                facts.atoms[t.name], facts.parity[t.name], facts.sliced[t.name] = None, _unknown(flips), {}
                facts.uncorrelated[t.name] = frozenset()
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


def _sweep(graph: Graph, written: dict, zero: frozenset, zeros: dict, values: dict, flips: frozenset) -> Facts:
    from .primitives import of
    facts = Facts(graph, zero, draws=_random_draws(values), flips=flips)
    atoms, parity, sliced, uncorrelated = facts.atoms, facts.parity, facts.sliced, facts.uncorrelated
    for t in graph.tensors.values():
        if t.producer is None:
            atoms[t.name], parity[t.name], sliced[t.name] = frozenset({DATA}), Parity(), {}
            uncorrelated[t.name] = frozenset()
    for op in graph.ops:
        name = op.output.name
        prim = of(op)
        own = None if op.param is None or values[op.param.name] is None else op.param.name   # its atom, if not known
        ins = [atoms[t.name] for t in op.inputs]
        if zeros.get(name) or op.param is not None and op.param.name in zero or any(
                t.name in facts.grown for t in op.inputs):
            facts.grown.add(name)
        if zeros.get(name):                             # exactly zero: a function of nothing
            atoms[name], parity[name], sliced[name], uncorrelated[name] = frozenset(), Parity(), {}, frozenset()
        else:
            noise = frozenset({f"noise:{name}"}) if prim.noise_channel(op) is not None else frozenset()
            atoms[name] = None if None in ins else frozenset().union(*ins, {own} - {None}, noise)
            xs = [None if zeros.get(t.name) else parity[t.name] for t in op.inputs]
            w = None if op.param is None or op.param.name in zero else Parity.of({own: -1} if own in flips else {})
            parity[name] = Parity.of(prim.flip_parity(op, xs, w))
            odd = frozenset(k for k in flips if parity[name].get(k) == -1)
            sliced[name] = _sliced(op, prim, [None if zeros.get(t.name) else sliced[t.name] for t in op.inputs],
                                   ins, w, own is not None, odd)
            uncorrelated[name] = _uncorrelated(op, prim, sliced[name], sliced[op.inputs[0].name] if op.inputs else {})
        if name in written:                             # plus the other layers' writes: no entry flips alone
            layers_atoms, layers_parity, layers_grown = written[name]
            if layers_grown:
                facts.grown.add(name)
            atoms[name] = None if atoms[name] is None or layers_atoms is None else atoms[name] | layers_atoms
            parity[name], sliced[name], uncorrelated[name] = par_merge(parity[name], layers_parity), {}, frozenset()
    return facts


def _sliced(op: Op, prim, ins: list, atoms: list, w: Parity | None, varies: bool, flips: frozenset) -> dict:
    """The output's slicing facts (module docstring) under ``flips`` (those it is odd under) from its inputs' (None: an
    exactly zero input) and its parameter's parity ``w`` (None: none, or zero; ``varies``: it is not one known value).
    An input's entries stay alike where it is the op's only varying slot and the op is one scalar function per place
    or a sum (`Primitive.scalar_function`, `Primitive.flip_sum`); through a normalisation over the axis
    (`Primitive.sign_equivariant`) i.i.d. ones become exchangeable. Through a sum every nonzero term must carry the
    slice to the output axis; otherwise exactly one odd slot (`Primitive.odd_slots`) reads the flip and carries its
    slice: an input locally (`Primitive.local_along`) or through a sign-equivariant dim, the parameter where the output
    axis is linked to one of its axes (each output entry then reads its own slice only)."""
    from .primitives.base import PARAM, linked_slots
    if not any(ins_ for ins_ in ins if ins_) and (w is None or not any(v == -1 for v in w.values())):
        return {}                                       # nothing sliced reaches it and its parameter is no flip
    try:
        links = linked_slots(op, prim.axis_links(op))
    except UnlinkedAxes:                               # positions not derived (an unrecorded layout): no slice facts
        return {}
    odd = set(prim.odd_slots(op))
    nonzero = [i for i, s in enumerate(ins) if s is not None] + ([PARAM] if w is not None else [])
    single = len(nonzero) - (w is not None and not varies) == 1
    keeps = single and (prim.flip_sum or prim.scalar_function(op) is not None)
    equivariant = prim.sign_equivariant(op)

    def level(alike, slot, axis):   # an input slice's alike level at the output
        if not alike or not single:
            return None
        normalised = slot == 0 and op.inputs[0].dims[axis] in equivariant
        return alike if keeps else EXCHANGEABLE if normalised and alike == IID else None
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
                if slot == PARAM:
                    pairs = {(pair, None if any(s[0] == "in" for s in linked) else IID) for pair in params}
                else:
                    pairs = {(pair, level(alike, slot, axis)) for axis, pair, alike in ins[slot].get(flip, ())
                             if ("in", slot, axis) in linked and _carries(op, prim, slot, axis)}
                carried = pairs if carried is None else carried & pairs
            if carried:
                out.setdefault(flip, set()).update((k, pair, alike) for pair, alike in carried)
    return {flip: frozenset(pairs) for flip, pairs in out.items()}


def _carries(op: Op, prim, slot: int, axis: int) -> bool:
    """Whether an input slice along ``axis`` reaches the output's entries there alone."""
    dim = op.inputs[slot].dims[axis]
    return prim.local_along(op, dim, slot) is True or slot == 0 and dim in prim.sign_equivariant(op)


def carry_slots(op: Op) -> tuple:
    """The slots (input indices, `PARAM`) a slice fact may read the output odd in at init, each alone: those declared odd
    (`Primitive.odd_slots`) and input 0 of an op adding its parameter, which the core takes only where it decides that
    parameter zero (`GOp.passes`)."""
    from .primitives import of
    odd = tuple(of(op).odd_slots(op))
    return odd + ((0,) if of(op).adds_param and 0 not in odd else ())


def _pairs(op: Op, prim, slot: int, axis: int) -> bool:
    """Whether the op rotates fixed pairs of input ``slot``'s ``axis`` into the same output dim (`index_maps` "rotate"):
    each pair's entries reach that pair's alone."""
    x = op.inputs[slot].dims
    return any(kind == "rotate" and (lo, hi) == (0, 1) and d_in == x[axis] and x.count(d_in) == 1
               and op.output.dims.count(d_out) == 1
               for kind, d_out, d_in, lo, hi in prim.index_map(op).inputs[slot].features)


def slice_blocks(op: Op) -> tuple[tuple[int, int], ...]:
    """Per output axis whose carried slice moves in coordinate classes of more than one, the class size (the
    certificate's `blocks`, `Core/Slices.lean`): 2 where the op rotates fixed pairs (`_pairs`)."""
    from .primitives import of
    prim = of(op)
    return tuple((k, 2) for k, src in slice_carries(op)
                 if src is not None for slot, axis in [src] if _pairs(op, prim, slot, axis))


def slice_carries(op: Op) -> tuple[tuple[int, tuple[int, int] | None], ...]:
    """Per output axis, the slots whose slice it carries where that slot alone reads the flip (the certificate's
    `carry`, `Core/Slices.lean`): its parameter (None) where the axis is linked to a parameter axis, an input's axis
    (slot, axis) where `_carries`, in pairs (`_pairs`, `slice_blocks`) or regrouped (`slice_regroups`); either odd in
    that slot at init (`carry_slots`)."""
    from .primitives import of
    from .primitives.base import PARAM, linked_slots
    prim = of(op)
    try:
        links = linked_slots(op, prim.axis_links(op))
    except UnlinkedAxes:
        return ()
    odd = set(carry_slots(op))
    out = []
    for k in range(len(op.output.dims)):
        linked = links.get(("out", k), ())
        if op.param is not None and PARAM in odd and any(s[0] == "param" for s in linked):
            out.append((k, None))
        out += [(k, (s[1], s[2])) for s in linked if s[0] == "in" and s[1] in odd
                and (_carries(op, prim, s[1], s[2]) or _pairs(op, prim, s[1], s[2]))]
    return tuple(out) + tuple((k, (slot, axis)) for k, slot, axis in prim.regroups(op) if slot in odd)


def joint_carries(op: Op) -> tuple[tuple[int, tuple[tuple[int, int], ...]], ...]:
    """Per output axis, every input slot's axis it carries, for a parameter-free sum of terms odd each in its own slot
    (`Primitive.flip_sum`): a joint flip of those slots' slices negates the output's entries there and fixes the rest
    (the certificate's `joint`, `Core/Slices.lean`)."""
    from .primitives import of
    from .primitives.base import linked_slots
    prim = of(op)
    if not prim.flip_sum or op.param is not None or len(op.inputs) < 2:
        return ()
    try:
        links = linked_slots(op, prim.axis_links(op))
    except UnlinkedAxes:
        return ()
    out = []
    for k in range(len(op.output.dims)):
        srcs = []
        for slot in range(len(op.inputs)):
            axes = [s[2] for s in links.get(("out", k), ()) if s[0] == "in" and s[1] == slot
                    and _carries(op, prim, slot, s[2])]
            if not axes:
                break
            srcs.append((slot, axes[0]))
        else:
            out.append((k, tuple(srcs)))
    return tuple(out)


def slice_regroups(op: Op) -> tuple[int, ...]:
    """The output axes whose carry regroups coordinates (`Primitive.regroups`): only a one-coordinate slice passes
    (the certificate's `regroup`, `Core/Slices.lean`)."""
    from .primitives import of
    return tuple(k for k, slot, _ in of(op).regroups(op) if slot in carry_slots(op))


def _uncorrelated(op: Op, prim, sliced: dict, sliced_in: dict) -> frozenset[int]:
    """The output's uncorrelated axes (module docstring) from its slice facts and its one input's (``sliced_in``)."""
    if "flip_zero_cross_moment" not in SLICE_FLIP_ZERO_CROSS_MOMENT.facts:
        return frozenset()
    axes = {k for facts in sliced.values() for k, _, _ in facts}
    rotates = "rotation_keeps_zero_cross_moments" in ROPE_PAIR_ZERO_CROSS_MOMENT.facts
    alike = {k for facts in sliced_in.values() for k, _, level in facts if level}
    if rotates and alike and len(op.inputs) == 1 and op.param is None:     # a rotation of its one input's fixed pairs
        x, out = op.inputs[0].dims, op.output.dims
        axes |= {out.index(d) for kind, d, d_in, lo, hi in prim.index_map(op).inputs[0].features
                 if kind == "rotate" and (lo, hi) == (0, 1) and out.count(d) == 1 and x.count(d_in) == 1
                 and x.index(d_in) in alike}
    return frozenset(axes)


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
    found = discharged(op, facts)
    trained = assumptions is not None and op.param is not None and op.param.trainable
    own = provenance.own_reading(op, assumptions)[1] if trained else ()
    return tuple(s for s in dict.fromkeys(of(op).stated(op, assumptions) + own) if s not in found)


def discharged(op: Op, facts: Facts) -> set:
    """The readings ``op``'s certificates discharge at this use."""
    from .primitives import of
    return {s for s, holds in of(op).certificates(op).items() if holds(facts, op)}


def decided(op: Op, facts: Facts, assumptions=None) -> tuple:
    """The readings of ``op``'s `stated` its certificates discharge at this use, recorded derived (`Derivation.decided`)."""
    from .assumptions import Decided, Decision
    from .primitives import of
    stated = of(op).stated(op, assumptions)
    use = op.output.name if op.param is None else f"{op.output.name} (weight {op.param.name})"
    return tuple(Decided(s.name, Decision.DERIVED, f"{use}: `measurable.{holds.__name__}`")
                 for s, holds in of(op).certificates(op).items() if s in stated and holds(facts, op))


def independent_of_weight(facts: Facts, op: Op) -> bool:
    """A use's weight is a random draw its input is independent of at init: W x is exactly the CLT product there."""
    return op.param.name in facts.draws and facts.independent(op.inputs[0], op.param.name)


def independent_where_read(facts: Facts, op: Op) -> Passed:
    """`independent_of_weight`, its input not grown (`Facts.grown`): a grown input is built through the weight's
    transpose where the rules read it."""
    return op.inputs[0].name not in facts.grown and independent_of_weight(facts, op)


def uncorrelated_inputs(facts: Facts, op: Op, live: Sequence[int]) -> Passed:
    """No two of the op's ``live`` inputs have a cross moment in a width average: for each pair, one is symmetric entry
    by entry under a certified flip (`Facts.symmetric`) the other is independent of, so their product's entries are."""
    def apart(s: Tensor, o: Tensor) -> bool:
        return any(facts.independent(o, k) and facts.symmetric(s, k) for k in facts.sliced[s.name])
    return all(apart(op.inputs[i], op.inputs[j]) or apart(op.inputs[j], op.inputs[i])
               for i, j in itertools.combinations(live, 2))


def uncorrelated_along(facts: Facts, t: Tensor, axis: int) -> bool:
    """``t``'s entries differing along ``axis`` alone have zero raw cross moments given the data
    (`Facts.uncorrelated`)."""
    return axis in facts.uncorrelated[t.name]


def summed_terms(facts: Facts, op: Op) -> bool | None:
    """Whether the terms the op sums have off-diagonal products summing to at least 0
    (`assumptions.NONCANCELLING_SUM_TERMS`): True where every summed axis (`Dependence.along`) of its input, not grown,
    is uncorrelated (pairs differing along several: each axis sliced), False where an input's sums over a summed axis
    are fixed (`Primitive.fixed_sums`; a centred norm's are 0), None where undecided."""
    from .primitives import of
    along = of(op).dependence(op).along
    fixed = [axis in (() if (p := op.inputs[i].producer) is None else of(p).fixed_sums(p)) for i, axis in along]
    if any(fixed):
        return False
    inputs = {i: tuple(axis for j, axis in along if j == i) for i, _ in along}
    return True if along and all(uncorrelated_over(facts, op.inputs[i], axes) for i, axes in inputs.items()) else None


def uncorrelated_over(facts: Facts, t: Tensor, axes: tuple[int, ...]) -> Passed:
    """``t`` is not grown and its entries differing along ``axes`` are uncorrelated (several: each axis sliced)."""
    if not axes or t.name in facts.grown:
        return False
    if len(axes) == 1:
        return uncorrelated_along(facts, t, axes[0])
    return all(facts.sliced_along(t, axis) for axis in axes)


def symmetric_input(facts: Facts, op: Op) -> Passed:
    """The op's input is symmetric entry by entry (`Facts.symmetric`) and not grown: a grown part (a bias) may shift
    it."""
    return op.inputs[0].name not in facts.grown and facts.symmetric(op.inputs[0])


ROUNDING = 1e-12     # a float mean this close to 0 may be an exact cancellation: undecided


def offset_mean(facts: Facts, op: Op) -> bool | None:
    """Whether an offset's constant c keeps its input's mean (c E[x] >= 0, `assumptions.OFFSET_MEAN_KEPT`): True where
    E[x] is exactly 0 (`symmetric_input`, `centred_write`) or of c's sign (derived, or an entry floor or ceiling on c's
    side), False where a derived mean or a positive floor opposes c, None where undecided (a table's c, an underived
    mean, a derived mean within rounding of 0, or a grown input: its mean at init says nothing of the size the rules
    read it at)."""
    # cycle: primitives import measurable
    from .primitives.base import POSITIVE, centred_write, conditional_mean, entry_ceiling, entry_floor
    x, c = op.inputs[0], op.attrs.get("value")
    grown = x.name in facts.grown
    if c == 0 or not grown and (facts.symmetric(x) or centred_write(x) is not None):
        return True
    if c is None:
        return None
    mean = None if grown else conditional_mean(x)
    if mean is not None:
        return None if abs(mean) <= ROUNDING else c * mean > 0
    if c < 0 and entry_floor(x) == POSITIVE:
        return False
    return True if (entry_floor(x) if c > 0 else entry_ceiling(x)) else None


def selects_once(facts: Facts, op: Op) -> Passed:
    """A selection term's fixed table names no input position twice (`defn.structure.repeats_positions`): its selection
    is injective."""
    from .defn.structure import op_repeats_positions     # cycle: primitives import measurable
    return not op_repeats_positions(op)


# ----- row floors at init (`primitives.base.floor_certificate`) -------------------------------------------------------
EVERY, SOME = "every row", "a share of rows"


def _events(conditional, levels):
    """Compose the event guarantees by the chain rule or by a union bound on failures."""
    from .defn.init import ask
    from .defn.scalar import _list
    if not core.available():
        return None
    symbols = {None: "_", EVERY: "1", SOME: "+"}
    reply = ask(f"events {int(conditional)} {_list(symbols[level] for level in levels)}")
    return {"_": None, "1": EVERY, "+": SOME}[reply]


def weakest(*levels: str | None) -> str | None:
    """Each event is conditional on the previous ones."""
    return _events(True, levels)


def jointly(*levels: str | None) -> str | None:
    """Only marginal probabilities are available."""
    return _events(False, levels)


class Rows:
    """Row floors at init in ``d``. A row of a tensor is its entries over trailing dims ``over``, M its second moment.
    `of` is EVERY where each row has M >= c E M with probability -> 1 as ``over`` grows, SOME where with a probability
    bounded below at every size, None where neither is derived: from the producer's `init_rows`, none
    for a graph input or an exactly zero tensor. Relative to E M, never to an epsilon."""

    def __init__(self, d):
        from . import onset
        self.init = provenance.zero_set(d)        # every read below and in the lazy row rules is at d's zero set
        with provenance.scoped(self.init):
            self.d, self.facts = d, analyse(d.graph, self.init)
            self.zeros = onset.zero_at_init(d.graph, provenance.zero_params(d.graph, self.init))[1]
        self._found: dict[tuple, str | None] = {}

    def of(self, t: Tensor, over: tuple) -> str | None:
        from .primitives import of
        key = (t.name, tuple(over))
        if key not in self._found:
            rows = bool(over) and t.producer is not None and not self.zeros[t.name] and t.dims[-len(over):] == key[1]
            rule = of(t.producer) if rows else None
            with provenance.scoped(self.init):
                self._found[key] = rule.init_rows(t.producer, key[1], self) if rule is not None else None
        return self._found[key]

    def kept(self, t: Tensor, over: tuple, level: str | None, steps: list[Tensor]) -> str | None:
        """The weakest of ``steps``' levels (each reads ``t``) under ``level`` for ``t`` as an induction hypothesis."""
        known = set(self._found)
        self._found[t.name, tuple(over)] = level
        levels = [self.of(step, over) for step in steps]
        for key in set(self._found) - known:        # read under the hypothesis: not kept
            del self._found[key]
        return weakest(level, *levels)

    def exact(self, t: Tensor) -> bool:
        """Whether ``t``'s forward scale is the order of its entries' RMS at init, not only a bound on it."""
        return t.name not in self.d.refusal_only_attainment and self.d.attained_forward.get(t.name) == self.d.forward[t.name]

    def fresh(self, b: Tensor, others: list[Tensor], over: tuple) -> str | None:
        """Whether ``b`` is a fresh write beside ``others``: a certified flip W the others are independent of negates
        its entries one index at a time along a dim of ``over`` (through producers keeping each row's direction,
        `RowMultiple`). The signs along that dim are then independent and symmetric given the others, so E
        cos^2(x, b) <= 1 / the dim's size and P(x . b >= 0) >= 1/2: EVERY (the dim grows), SOME (a fixed one)."""
        from .primitives import of
        from .primitives.base import RowMultiple
        with provenance.scoped(self.init):
            while b.producer is not None and isinstance(rule := of(b.producer), RowMultiple) and rule.row_multiple(
                    b.producer, over):
                b = b.producer.inputs[0]
            found = {EVERY if provenance.count_grows(b.dims[k].size) else SOME
                     for k in range(len(b.dims) - len(over), len(b.dims))
                     for flip in self.facts.sliced_along(b, k, spread=True)
                     if all(self.facts.independent(t, flip) for t in others)}
        return EVERY if EVERY in found else SOME if found else None

    def summed(self, terms: list[tuple[Tensor, object]], over: tuple) -> str | None:
        """The floor of a sum of ``terms`` (tensor, its scale as summed), the exactly zero ones dropped: one term's
        own; else a carried term x of exact scale with every other term a `fresh` write no larger in scale:
        |x + b|^2 >= (|x|^2 + |b|^2)(1 - |cos(x, b)|) and E |x + b|^2 = E |x|^2 + E |b|^2 is of x's order."""
        live = [(t, scale) for t, scale in terms if not self.zeros[t.name]]
        if len(live) == 1:
            return self.of(live[0][0], over)
        for x, scale in live:
            writes = [(t, s) for t, s in live if t is not x]
            if not self.exact(x) or not all(s.le(scale) for _, s in writes):
                continue
            level = weakest(self.of(x, over), *(self.fresh(b, [t for t, _ in live if t is not b], over)
                                                for b, _ in writes))
            if level is not None:
                return level
        return None


def rows(d) -> Rows:
    """`Rows` of ``d``, built once (`Derivation.row_floors`)."""
    return d.row_floors
