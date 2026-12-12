"""contract: scaled inner products of two activations over ``over`` for every (query, key) pair of positions (e.g.
attention scores); the ``factor`` is fused, as in attention kernels."""
from __future__ import annotations

import math
from fractions import Fraction


from .. import certified, measurable, provenance, rules
from ..assumptions import CONTRACT_FORWARD_PRODUCT_LAW, TRAINED_GAIN_READING, Coherence
from ..checks import Passed
from ..exponents import ONE, Mono
from ..defn import rules as exponents, term, weighted
from ..graph import Dim, Graph, Tensor, as_dims
from ..overlap import Carry, Role
from ..rulelang import semantics
from .base import (Accumulation, Dependence, Primitive, attr_axes, count_attrs, derived_factor, key_position_count,
                   forward_accumulation, unknown_value)
from . import softmax


def _distinct_sources(facts, op) -> Passed:
    """Whether the operands' rows share no random source beyond their common upstream (else
    `CONTRACT_FORWARD_PRODUCT_LAW` stays stated): every op reached from one operand only whose weight is unknown at
    init (`unknown_value`: drawn, traced or pretrained) uses a random draw its input is independent of
    (`measurable.independent_of_weight`) and the other operand is independent of too (through a stream, say). An
    operand read at a grown size (`measurable.Facts.grown`) refuses: training builds it through the other's weights."""
    if any(t.name in facts.grown for t in op.inputs):
        return False
    sides = [{id(u): u for u in _producers(t)} for t in op.inputs]
    common = sides[0].keys() & sides[1].keys()
    return all(measurable.independent_of_weight(facts, u) and facts.independent(op.inputs[1 - i], u.param.name)
               for i, side in enumerate(sides) for key, u in side.items()
               if key not in common and u.param is not None and unknown_value(u) is not None)


def _producers(tensor: Tensor):
    """The ops ``tensor`` is computed from (its producer chain, without stream writes), each once."""
    pending, seen = [tensor], set()
    while pending:
        t = pending.pop()
        if id(t) in seen or t.producer is None:
            continue
        seen.add(id(t))
        yield t.producer
        pending.extend(t.producer.inputs)


class Contract(Primitive):
    kind = "contract"
    contracts_pairs = True
    output_factor = True
    bilinear_score = True

    def defn(self, op):
        query = term.position(op.attrs["queries"])
        key = term.Label("k", term.KEY, count=op.attrs["keys"], extent=key_position_count(op))
        free = term.leading(op.inputs[0])[2:] + term.features(op.output.dims)
        dims = free + tuple(term.feature(d, f"/over{i}", attr=("over", i)) for i, d in enumerate(op.attrs["over"]))
        q = term.Input((term.B, query, *dims), 0)
        k = term.Input((term.B, key, *dims), 1)
        scores = term.ein((term.B, query, key, *free), q, k, name="contraction")

        def execute(xs, w, ctx):
            from .. import torch_ops
            return torch_ops.contract(xs[0], xs[1], len(op.attrs["over"]), ctx.factor(op))
        return term.Defn(term.co("mul", scores, term.Fac()), execute)

    builders = ("contract",)

    @staticmethod
    def contract(graph: Graph, a: Tensor, b: Tensor, over: Dim | tuple[Dim, ...], name: str,
                 scale: Mono | None = ONE, free_axes: tuple[str, ...] | None = None,
                 keys: Mono | None = None, queries: Mono | None = None, key_count=None) -> Tensor:
        """Scaled inner product of two activations over ``over`` (a suffix of both), e.g. q . k per head, for every
        (query, key) pair of positions; ``keys`` / ``queries``: how the numbers of key and query positions grow
        (default: the graph's ``seq``; its readers narrow them, `base.read_pairs`); ``key_count``: the key
        positions' finite count expression when it is not the queries'.

        The scale is fused (as in attention kernels): the unscaled product is never a
        tensor of its own. ``scale=None`` makes it a free multiplier for the engine to
        derive, varying only along ``free_axes`` (default: all axes).
        """
        graph._same(a, b)
        over = graph._suffix(a, as_dims(over))
        return graph._op(Contract.kind, (a, b), a.dims[:len(a.dims) - len(over)], name, over=over,
                         factor=scale, free_axes=free_axes, keys=graph.seq if keys is None else keys,
                         queries=graph.seq if queries is None else queries, **count_attrs(key_count))

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set, assumes = exponents.declare(kind, exponents.summary(weighted.scores, 2))
    claims = rule_set.claims() + ("KEY_POSITION_NULL",)      # its invariance reads the key shift's null

    def certificates(self, op):
        return {CONTRACT_FORWARD_PRODUCT_LAW: _distinct_sources}

    def sum_rule(self, op, d):
        """Trained readings: the inner product over ``over``; backward, a query's gradient over the keys it sees and a
        key's over the queries that see it, as the backward rule reads them."""
        (a, b), out, factor = op.inputs, op.output.name, derived_factor(op, d)
        trained = (TRAINED_GAIN_READING,)
        sums = [forward_accumulation(op, "contraction", d.trained(out) - factor - d.trained(a.name) - d.trained(b.name),
                                     trained)]
        g = d.grad.get(out)
        if g is not None and d.grad.get(a.name) is not None and d.grad.get(b.name) is not None:
            da, db = self.backward(op, [d.trained(a.name), d.trained(b.name)], g, None, factor, d.assumptions)
            keys, queries = (semantics.quantity(e, op) for e in (softmax.VISIBLE, softmax.ATTENDING))
            sums += [Accumulation("query gradient", keys, da - g - factor - d.trained(b.name), trained, forward=False),
                     Accumulation("key gradient", queries, db - g - factor - d.trained(a.name), trained, forward=False)]
        return tuple(sums)

    def overlap_carry(self, op, i):
        free = len(op.output.dims)
        return Carry((Role.QUERIES, Role.KEYS)[i], tuple(range(free, len(op.inputs[i].dims))))

    def dependence(self, op):
        # `predict`'s CLT sum of products of independent operands, E[a_i^2 b_i^2] = E[a^2] E[b^2] (a coherent sum over a
        # growing dim is its own record, `init_parity`), given the block's input as claims.CONTRACT_INIT_FORWARD reads
        # it; each operand's coordinates along a fixed ``over`` dim as uncorrelated
        return Dependence(((0, 1),), given_input=True,
                          uncorrelated=tuple((i, axis) for i, t in enumerate(op.inputs)
                                             for axis in attr_axes(self, op, i, "over")
                                             if not provenance.grows((t.dims[axis],))))

    # ----- parities ------------------------------------------------------------------------------------------------
    def change_coherence(self, op, trained, assumptions, zero):
        if not provenance.grows(op.attrs["over"]):
            return None
        q, k = op.inputs
        derived = Coherence.ALIGNED if (trained[q.name] or trained[k.name]) else Coherence.INDEPENDENT
        reason = "dq ~ sum_k dS k, dk ~ sum_q dS q" if derived == Coherence.ALIGNED else "operands not trained"
        return provenance.ChangeCoherence(op.output.name, "activation_alignment", derived,
                                          rules.activation_alignment(op, assumptions), reason)

    # ----- execution -----------------------------------------------------------------------------------------------
    def predict(self, op, xs, ctx):
        # the output's positions are operand 0's rows (the layout, `constants`), two of which read one key:
        # E[z_ts z_t's] = rho_0 E z^2 for independent operands, the premise of the RMS's CLT product too
        return xs[0][0] * xs[1][0] * math.sqrt(ctx.numel(op.attrs["over"])) * ctx.factor(op), xs[0][1]

    def base_factor(self, op, value, ctx):
        """Unit scaling's base value: 1/sqrt(size summed over), so a product of unit entries stays unit (CLT)."""
        size = math.prod(ctx.base_size(d) for d in op.attrs["over"])
        return certified.times(value, [(Fraction(size), Fraction(-1, 2))])
