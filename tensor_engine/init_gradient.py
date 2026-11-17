"""A parameter gradient as measured at init: its loss-noise floor, where it leads the engine's coherent reading.

The engine reads a parameter's gradient as the coherent part of its mean over the loss positions
(`rules.param_activation`). At init, uniform random targets give each of the N = B T_loss loss positions an independent
mean-zero gradient xi, so the measured mean carries N^-1/2 times one loss position's gradient: a floor, its variance
adding to the coherent part's square. One loss position sums the K = use / loss positions of a use's terms
(dtheta f)(J^T xi), J the use's Jacobian into the loss: like K^1/2 where each term is odd under the flip of the
sign-symmetric data (`provenance._symmetric`, INDEPENDENT_DATA) and reads it only position-wise (`InitProvenance.mixed`),
so distinct positions' terms are uncorrelated given xi (none read through an op mixing positions); else between K^1/2
and K (`Floor`). A term's parity is read off the
primitives' slot declarations at every width (`_slot`), carried back along the gradient's edges (`jacobians`).
"""
from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple

from .assumptions import Stated
from .errors import DerivationError
from .exponents import ONE, Mono
from .graph import Graph
from .provenance import Parity, _symmetric, par_even, par_generic, par_merge, par_mul

DATA = "data"           # the flip of every sign-symmetric graph input at once
FLOOR_NOT_DERIVED = Stated(
    "init-noise floor not derived",
    "This parameter's init-measured gradient is compared at the engine's coherent reading alone: its loss-noise floor "
    "(`init_gradient`) is not derived (a use count not derived, several uses, a depth-tied weight, or no init state), "
    "so where that floor would lead along the axis the measurement is above the reading.")


class Floor(NamedTuple):
    """A floor's exponent at a loss position's uses read coherent and CLT (equal where derived, `floor`)."""
    upper: Mono
    lower: Mono

    @property
    def exact(self) -> bool:
        return self.upper == self.lower


def data_parity(graph: Graph, zeros: dict[str, bool], zero: frozenset) -> dict[str, Parity | None]:
    """Each tensor's parity under the data flip at every width (`Primitive.flip_parity`; None: exactly zero at init,
    ``zeros`` by tensor, ``zero`` the parameters); a stream's start also carries its other layers' writes, merged to a
    fixed point."""
    from .primitives import of
    from .roles import blocks
    streams = blocks(graph)
    written: dict[str, Parity] = {}
    while True:
        parity: dict[str, Parity | None] = {t.name: Parity.of({DATA: -1}) if _symmetric(t) else Parity()
                                            for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            name = op.output.name
            parity[name] = None if zeros[name] else Parity.of(
                of(op).flip_parity(op, [parity[t.name] for t in op.inputs], _weight(op, zero)))
            if name in written:
                parity[name] = par_merge(parity[name] or Parity(), written[name])
        settled = {name: par_merge(written.get(name, Parity()), parity[b.output.name] or Parity())
                   for name, b in streams.items()}
        if settled == written:
            return parity
        written = settled


COHERENT_USES = Stated(
    "coherent uses at init",
    "A loss position's uses of this parameter are read coherent (their terms are not derived odd and apart, "
    "`init_gradient`): its init-noise floor is at most that reading and at least their CLT reading.")


def _weight(op, zero: frozenset) -> Parity | None:
    """``op``'s parameter as a slot: data-even, None where it has none or it is zero at init."""
    return None if op.param is None or op.param.name in zero else Parity()


def _slot(op, xs: list[Parity | None], w: Parity | None, slot) -> tuple[Parity, frozenset] | None:
    """The data parity of ``op``'s derivative in ``slot`` (an input index or `PARAM`) from its slots' (None: exactly
    zero), with the slots it reads; None where it is exactly zero (another slot it is linear in is zero). Odd in each
    other odd slot (`Primitive.odd_slots`), generic in the rest; in the slot itself constant where linear
    (`Primitive.linear_inputs`), even where odd, else generic. A sum of slots (`Primitive.flip_sum`) is constant."""
    from .primitives import of
    from .primitives.base import PARAM
    prim = of(op)
    if prim.flip_sum:
        return Parity(), frozenset()
    slots = [*enumerate(xs), (PARAM, w)]
    odd, linear = set(prim.odd_slots(op)), set(prim.linear_inputs(op))
    if any(p is None and k in linear for k, p in slots if k != slot):
        return None
    out, reads = Parity(), set()
    for k, p in slots:
        if p is None or k == slot and k in linear:
            continue
        out = par_mul(out, (par_even(p) if k == slot else p) if k in odd else par_generic(p))
        reads.add(k)
    return out, frozenset(reads)


ACROSS = "#across"       # a read's mark: an op mixing positions reads its slots at other positions too


def _read(op, slots) -> frozenset[str]:
    """The tensors (not the parameter) of ``op``'s ``slots``, and `ACROSS` where any is read across positions (the op
    keeps no position map, `Primitive.position_map`)."""
    from .primitives import of
    tensors = frozenset(op.inputs[k].name for k in slots if isinstance(k, int))
    return tensors | ({ACROSS} if tensors and of(op).position_map(op).rows is None else frozenset())


def jacobians(d, parity: dict[str, Parity | None], zero: frozenset) -> dict[str, tuple[Parity, frozenset]]:
    """Each tensor's Jacobian into the loss inputs: its data parity and the tensors it reads, by every edge
    `rules.backward` reaches at init and `_slot` does not zero; a block's output also carries its stream's next
    layers', merged to a fixed point."""
    from . import rules
    from .roles import blocks
    from .rules import ParamScales
    graph, a = d.graph, d.assumptions
    streams = blocks(graph)
    jac: dict[str, tuple[Parity, frozenset]] = {t.name: (Parity(), frozenset()) for t in graph.loss_inputs}

    def add(name, parity, reads):
        old = jac.get(name)
        jac[name] = (parity, reads) if old is None else (par_merge(old[0], parity), old[1] | reads)
    while True:
        before = dict(jac)
        for op in reversed(graph.ops):
            if op.output.name not in jac:
                continue
            w = _weight(op, zero)
            p = None if op.param is None else ParamScales(None if w is None else ONE,
                                                          ONE if op.param.trainable else None, None)
            grads = rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, a)
            xs = [parity[t.name] for t in op.inputs]
            out, reads = jac[op.output.name]
            for i, (t, g) in enumerate(zip(op.inputs, grads)):
                if g is not None and (local := _slot(op, xs, w, i)) is not None:
                    add(t.name, par_mul(out, local[0]), reads | _read(op, local[1]))
        for name, b in streams.items():
            if name in jac:
                add(b.output.name, *jac[name])
        if jac == before:
            return jac


def term_parities(d) -> dict[str, tuple[Parity, frozenset]]:
    """By trained parameter use (its output's name) the gradient reaches, its gradient term's data parity and the
    tensors it reads: the parameter's slot derivative times the use's Jacobian (`jacobians`)."""
    from . import onset
    from .primitives.base import PARAM
    graph = d.graph
    zero = onset.zero_init_params(d)
    parity = data_parity(graph, onset.zero_at_init(graph, zero)[1], zero)
    jac = jacobians(d, parity, zero)
    out = {}
    for op in graph.ops:
        if op.param is None or not op.param.trainable or op.output.name not in jac:
            continue
        local = _slot(op, [parity[t.name] for t in op.inputs], Parity(), PARAM)
        if local is not None:
            p, reads = jac[op.output.name]
            out[op.output.name] = par_mul(p, local[0]), reads | _read(op, local[1])
    return out


def floor(d) -> dict[str, Floor | None]:
    """By trained parameter reached at init, its init-measured gradient's loss-noise floor (module docstring); None where
    not derived (`FLOOR_NOT_DERIVED`). The loss count's source positions are the graph's P_eff (`Graph.positions`),
    the independent positions per example."""
    from . import onset, provenance
    from .solve import use_gradients, use_loss_counts
    graph = d.graph
    trained = [op for op in graph.ops if op.param is not None and op.param.trainable]
    try:
        uses = use_gradients(d, *onset.init_state(d))
    except DerivationError:             # no init state to read (`onset.init_state`)
        return {op.param.name: None for op in trained}
    terms, counts = term_parities(d), use_loss_counts(graph)
    mixed = provenance.init_provenance(graph, provenance.zero_set(d)).mixed
    data = {t.name for t in graph.tensors.values() if t.producer is None and _symmetric(t)}
    out: dict[str, Floor | None] = {}
    for op in trained:
        p = op.param
        row = uses.get(p.name, {}).get(op.output.name)
        pair, term = counts.get(op.output.name), terms.get(op.output.name)
        if None in (row, pair, term) or p.name in graph.depth_tied or len(uses[p.name]) > 1:
            out[p.name] = None
            continue
        use, loss = pair
        share = use.scale - loss.scale
        losses = Mono.of(batch=1) + loss.scale + (ONE if loss.source is None else graph.positions)
        base = row - share - losses * Fraction(1, 2)
        parity, reads = term
        apart = (parity.get(DATA) == -1 and ACROSS not in reads
                 and not any(mixed[t] & data for t in reads if t != ACROSS))
        clt = base + share * Fraction(1, 2)
        out[p.name] = Floor(clt if apart else base + share, clt)
    return out
