"""A parameter gradient as measured at init: its loss-noise floor, where it dominates the engine's coherent reading.

The engine reads a parameter's gradient as the coherent part of its mean over the loss positions
(`rules.param_activation`), the part training builds. At init the loss gradient's data mean is noise alone
(`assumptions.BroadcastMean.training_only`): uniform random targets give each of the N = B T_loss loss positions an
independent mean-zero gradient xi, so the measured mean carries N^-1/2 times one loss position's gradient, an exact
floor (its variance adds to the coherent part's square). One loss position's gradient sums the K = use / loss
positions of a use's terms dtheta f_u^T J_u^T xi: coherently (K), unless each term is odd under the sign flip of the
symmetric data (`provenance._symmetric`, INDEPENDENT_DATA), so of mean zero given xi: then K^1/2 (cross terms between
positions are read as uncorrelated). A term's data parity is its factors' at every width (`Primitive.flip_parity`):
the parameter's slot derivative of the op, times the Jacobian J_u from the use's output to the loss, carried back
along the gradient's edges (`rules.backward`; the loss seed xi is even) by each op's slot derivatives (`_slot`).

Where the floor's exponent exceeds the engine's, the init measurement is the floor: `floor` gives it per parameter.
"""
from __future__ import annotations

from fractions import Fraction

from .exponents import ONE, Mono, mono_max
from .graph import Graph
from .provenance import Parity, _symmetric, par_even, par_generic, par_merge, par_mul

DATA = "data"           # the flip of every sign-symmetric graph input at once


def data_parity(graph: Graph, zeros: dict[str, bool]) -> dict[str, Parity | None]:
    """Each tensor's parity under the data flip at every width (None: exactly zero at init, ``zeros``); a stream's
    start also carries its other layers' writes, swept to a fixed point."""
    from .primitives import of
    from .roles import blocks
    streams = blocks(graph)
    written: dict[str, Parity] = {}
    while True:
        parity: dict[str, Parity | None] = {t.name: Parity.of({DATA: -1}) if _symmetric(t) else Parity()
                                            for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            name = op.output.name
            w = None if op.param is None or zeros.get(op.param.name) else Parity()
            parity[name] = None if zeros.get(name) else Parity.of(
                of(op).flip_parity(op, [parity[t.name] for t in op.inputs], w))
            if name in written:
                parity[name] = par_merge(parity[name] or Parity(), written[name])
        settled = {name: parity[b.output.name] or Parity() for name, b in streams.items()}
        if settled == written:
            return parity
        written = settled


def _slot(op, xs: list[Parity | None], w: Parity | None, slot) -> Parity:
    """The data parity of ``op``'s derivative in ``slot`` (an input index or `PARAM`) from its slots' (None: exactly
    zero): odd in each other odd slot (`Primitive.odd_slots`), generic in the rest; in the slot itself independent where
    linear (`Primitive.linear_inputs`), even where odd, else generic. A sum of one odd term per slot
    (`Primitive.flip_sum`) reads its own slot only."""
    from .primitives import of
    from .primitives.base import PARAM
    prim = of(op)
    slots = [*enumerate(xs), (PARAM, w)]
    own = dict(slots)[slot] or Parity()
    if prim.flip_sum:
        return par_even(own)
    odd, linear = set(prim.odd_slots(op)), set(prim.linear_inputs(op))
    out = Parity()
    for k, p in slots:
        if k != slot and p is not None:
            out = par_mul(out, p if k in odd else par_generic(p))
    return out if slot in linear else par_mul(out, par_even(own) if slot in odd else par_generic(own))


def jacobians(d, parity: dict[str, Parity | None], zeros: dict[str, bool]) -> dict[str, Parity]:
    """The data parity of each tensor's Jacobian into the loss inputs, by every edge `rules.backward` reaches at init
    (none through an exactly zero weight); a block's output also carries what its stream's next layers read."""
    from . import rules
    from .roles import blocks
    from .rules import ParamScales
    graph, a = d.graph, d.assumptions
    streams = blocks(graph)
    jac: dict[str, Parity] = {t.name: Parity() for t in graph.loss_inputs}
    while True:
        before = dict(jac)
        for op in reversed(graph.ops):
            if op.output.name not in jac:
                continue
            p = None if op.param is None else ParamScales(None if zeros.get(op.param.name) else ONE,
                                                          ONE if op.param.trainable else None, None)
            grads = rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, a)
            xs = [parity[t.name] for t in op.inputs]
            w = None if op.param is None or zeros.get(op.param.name) else Parity()
            for i, (t, g) in enumerate(zip(op.inputs, grads)):
                if g is not None:
                    term = par_mul(jac[op.output.name], _slot(op, xs, w, i))
                    jac[t.name] = term if t.name not in jac else par_merge(jac[t.name], term)
        for name, b in streams.items():
            if name in jac:
                out = b.output.name
                jac[out] = jac[name] if out not in jac else par_merge(jac[out], jac[name])
        if jac == before:
            return jac


def term_parities(d) -> dict[str, Parity]:
    """By trained parameter use (its output's name) the gradient reaches, the data parity of its gradient term at one
    position: the parameter's slot derivative times the use's Jacobian into the loss inputs (`jacobians`)."""
    from . import onset, provenance
    from .primitives.base import PARAM
    graph = d.graph
    zero = provenance.zero_params(graph, provenance.zero_set(d))
    zeros = onset.zero_at_init(graph, zero)[1] | {name: name in zero for name in graph.params}
    parity = data_parity(graph, zeros)
    jac = jacobians(d, parity, zeros)
    return {op.output.name: par_mul(jac[op.output.name], _slot(op, [parity[t.name] for t in op.inputs], Parity(), PARAM))
            for op in graph.ops if op.param is not None and op.param.trainable and op.output.name in jac}


def floor(d) -> dict[str, Mono]:
    """By trained parameter, the exponent of its init-measured gradient's loss-noise floor (module docstring), the
    largest over its uses whose share is derived (`solve.use_loss_counts`; the rest are left out)."""
    from . import onset
    from .solve import use_loss_counts, use_gradients
    terms, counts, uses = term_parities(d), use_loss_counts(d.graph), use_gradients(d, *onset.init_state(d))
    out: dict[str, list[Mono]] = {}
    for op in d.graph.ops:
        pair = counts.get(op.output.name) if op.param is not None else None
        row = uses.get(op.param.name, {}).get(op.output.name) if op.param is not None else None
        if pair is None or row is None or not op.param.trainable:
            continue
        if op.output.name not in terms:
            raise RuntimeError(f"{op.output.name}: the engine's gradient reaches it, no backward edge does (an engine bug)")
        use, loss = pair
        share = use.scale - loss.scale
        losses = Mono.of(batch=1) + loss.scale + (ONE if loss.source is None else d.graph.positions)
        # a term of mean zero given xi (odd under the data flip): the K terms add like K^1/2, else K
        within = share * Fraction(1, 2) if terms[op.output.name].get(DATA) == -1 else share
        out.setdefault(op.param.name, []).append(row - share + within - losses * Fraction(1, 2))
    return {name: mono_max(rows) for name, rows in out.items()}
