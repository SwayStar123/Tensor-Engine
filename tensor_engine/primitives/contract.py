"""contract: scaled inner products of two activations over ``over`` for every (query, key) pair of positions (e.g.
attention scores); the ``factor`` is fused, as in attention kernels."""
from __future__ import annotations

import math
from fractions import Fraction


from .. import certified, measurable, provenance, rulelang, rules
from ..assumptions import (CONTRACT_FORWARD_MOMENTS, CONTRACT_FORWARD_PRODUCT_LAW, PRODUCT_CHANGE_MOMENTS,
                           TRAINED_GAIN_READING, Coherence)
from ..checks import Passed
from ..claims import KEY_POSITION_NULL
from ..exponents import ONE, Mono
from ..defn import term
from ..graph import Dim, Graph, Tensor, as_dims
from ..lipschitz import OpBound, extent, factor, key_count, least, spread
from ..overlap import Carry, Role
from ..rulelang import (COHERENT_SIZE, DX, G, INIT_COHERENT, K, X, Change, Expr, Flag, If, Input, Str, Sub, Sum,
                        SumGains, Var, activation_gain, claim, present, semantics, trained_common)
from .base import (first_order, KEYS, POSITION, Accumulation, Dependence, Primitive, attr_axes,
                   count_attrs, derived_factor, grown_attr_axes, passes, rescaled, key_position_count,
                   forward_accumulation, unknown_value)
from .base import coherent_sum
from . import softmax


def _coherent(op, assumptions) -> bool:
    """Whether the forward reads every contracted coordinate coherent at init (no CLT part left)."""
    return op.inputs[0] is op.inputs[1] or coherent_sum(op, assumptions, OVER)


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


OVER = Var("over_size")
SCORE = dict(a=X, b=Input(1), size=OVER, factor=K)


def _score_gradient(name: str, other: Expr, count: Expr) -> Expr:
    """An operand's gradient: the sum over ``count`` pairs (the keys a query sees for a, the queries that see a key
    for b) of the score gradient times the other operand."""
    return claim(name, grad=G, factor=K, count=count, noise=other,
                 mean=Sum(other, trained_common(count, Str("value_independence"))))


class Contract(Primitive):
    kind = "contract"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    carries_copies = True                   # every free axis's slices take the same inner products over ``over``
    assumes = (PRODUCT_CHANGE_MOMENTS,)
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

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        from ..copies import bilinear_centered
        return bilinear_centered(self, op, xs, g, p, factor, a, sym)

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
    rule_set = rulelang.RuleSet(
        "contract",
        # Operands with independent randomness at init: the CLT size (claims.CONTRACT_INIT_FORWARD). That claim is
        # conditional on the block's input, so it covers the self score of SEPARATE projections (q = W_q x, k = W_k x
        # of the same token: independent weights given x, though q and k are dependent through x) and any pair of
        # rows reading the same or correlated inputs. It reads the exponent a + b + d/2 + factor off the operands'
        # scales when their per-input second moments are bounded by those scales (rows after a norm: the norm
        # bounds its output for every draw); without that, E_x[sa^2 sb^2] can exceed the product of the means.
        # A tensor with itself: the diagonal score is a coherent sum (claims.CONTRACT_SELF_DIAGONAL), the largest
        # entry of a row. Operands coherent at init along some contracted dims (a SHARED weight matrix, e.g. shared
        # query / key projections, or copies along a dim; `provenance.init_coherence` derives this: the product of the
        # operands is even under every random source's sign flip but those read as copies along it): that coherent
        # sum over those dims, summed as a CLT sum over the rest.
        forward=If(Flag("same_inputs"), claim("CONTRACT_SELF_DIAGONAL", **SCORE),
                   If(INIT_COHERENT, Sum(claim("CONTRACT_SELF_DIAGONAL", **{**SCORE, "size": COHERENT_SIZE}),
                                         SumGains(Sub(OVER, COHERENT_SIZE), "independent")),
                      claim("CONTRACT_INIT_FORWARD", **SCORE))),
        delta=Sum(present("MUL_DELTA", a=X, da=DX, b=Input(1), db=Change(1)), activation_gain(OVER), K),
        # dS is treated as independent of the operands' noise (gradient independence); the init beta reading is exact
        # for repeated content only (claims.CONTRACT_BACKWARD_KEYS). Scores S_ij = a_i . b_j over the implicit key
        # positions: da_i = sum_j dS_ij b_j sums over the keys each query sees, db_j = sum_i dS_ij a_i over the queries
        # that see each key (coherent once training correlates dS with b) (claims.CONTRACT_BACKWARD_KEYS / _QUERIES).
        # The other operand's part aligned with dS: all of it once training correlates dS with it, else a common part
        # of relative size T^-beta/2 (value_independence), T the count of its sum.
        backward=(_score_gradient("CONTRACT_BACKWARD_KEYS", Input(1), softmax.VISIBLE),
                  _score_gradient("CONTRACT_BACKWARD_QUERIES", X, softmax.ATTENDING)))
    claims = rule_set.claims() + ("KEY_POSITION_NULL",)      # its invariance reads the key shift's null

    def own_stated(self, op, assumptions=None):
        if _coherent(op, assumptions):
            return super().own_stated(op, assumptions)
        return super().own_stated(op, assumptions) + (CONTRACT_FORWARD_PRODUCT_LAW, CONTRACT_FORWARD_MOMENTS)

    def certificates(self, op):
        return {CONTRACT_FORWARD_PRODUCT_LAW: _distinct_sources}

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 1})  # bilinear, times a fixed factor

    def linear_inputs(self, op):
        return (0, 1)

    def exchangeable_inputs(self, op):
        """Exchanging the operands transposes the (query, key) pairs: the rules read them alike where the keys and the
        queries are counted alike."""
        pairs = op.own_pairs
        alike = (op.attrs["keys"] == op.attrs["queries"] and "position_count" not in op.attrs
                 and (pairs is None or pairs.keys == pairs.queries))
        return (0, 1) if alike else ()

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

    def carried(self, op):
        return ()                           # a new space (scores over pairs of positions)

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

    def invariance(self, op, out, copies):
        # scores a_q . b_k: a shift of the keys' operand b by a vector b0 the same at every position adds a_q . b0, constant
        # along the keys (operand 1 is the keys', as in `backward`)
        shifted = KEYS in out and "contract_key_shift" in KEY_POSITION_NULL.facts
        return [passes(out), passes(out) | ({POSITION} if shifted else set())]

    # ----- parities ------------------------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        a, b = op.inputs
        if not provenance.grows(op.attrs["over"]):
            return provenance.par_mul(xs[0], xs[1])
        # per growing contracted dim, CLT where the product is odd under a source each term shares with boundedly few
        # (`provenance.product_coherence`): sources read at distinct coordinates flipped apart; a pretrained weight's
        # sign is no symmetry of its law. The operands share one layout (`axis_links`): a's summed axes are b's
        axes = [(a.dims[k], k) for k in grown_attr_axes(self, op, 0, "over")]
        grown = tuple(d for d, _ in axes)
        apart = provenance.apart(a, b, xs[1], sweep.out)
        pa, pb = (provenance.summed_parity(p, sweep.out) for p in (xs[0], apart))
        laid = [sweep.out.lineage[a.name], provenance.apart_read(a, b, sweep.out)]
        along, shared, unread, thin = provenance.product_coherence((a, b), laid, (pa, pb), axes, sweep.out)
        coherent, diluted = (tuple(d for d, on in zip(grown, flags) if on) for flags in (along, thin))
        if a is b:
            reason = "an operand with itself"
        elif coherent and provenance.odd_product(pa, pb):
            read = sorted(set().union(*(s for s, on in zip(shared, along) if on)))
            dims = ", ".join(dict.fromkeys(d.name for d in coherent))
            reason = (f"odd only under sources terms differing along {dims} share"
                      + f" ({', '.join(read)})" * bool(read)
                      + f" or the operands do not read entrywise ({', '.join(sorted(unread))})" * bool(unread))
        elif coherent:
            reason = provenance.coherent_reason("operands", xs[0], apart, sweep.out.pretrained)
        else:
            reason = "odd under " + ", ".join(k[:-1] + " (own values)" if k.endswith(provenance.OWN) else k
                                              for k in provenance.odd_sources(pa, pb))
        sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, grown, coherent, coherent,
                                                             reason, a is b, lineage=True, diluted=diluted))
        return provenance.own_mixed(provenance.par_mul(xs[0], xs[1]))

    def change_coherence(self, op, trained, assumptions, zero):
        if not provenance.grows(op.attrs["over"]):
            return None
        q, k = op.inputs
        derived = Coherence.ALIGNED if (trained[q.name] or trained[k.name]) else Coherence.INDEPENDENT
        reason = "dq ~ sum_k dS k, dk ~ sum_q dS q" if derived == Coherence.ALIGNED else "operands not trained"
        return provenance.ChangeCoherence(op.output.name, "activation_alignment", derived,
                                          rules.activation_alignment(op, assumptions), reason)

    def lipschitz(self, op, xs, weight, ctx):
        # per score entry |c a_h . b_h| <= |c| ||a_h|| ||b_h|| (Cauchy-Schwarz over the n contracted features; a head's
        # l2 norm is at most the slot's, sqrt(N) RMS, s sqrt(n) RMS under the spread premise, or sqrt(n) max);
        # a_h . b_h - a'_h . b'_h = da_h . b_h + a'_h db_h
        c, n = factor(ctx, op), extent(ctx, op.attrs["over"]) ** 0.5
        head = least(extent(ctx, op.inputs[0].dims) ** 0.5, spread(op) * n) if self.spread_heads(op) else n
        a, b = (least(head * x.size_in("rms"), n * x.size_in("max")) for x in xs)
        return OpBound(("rms", "rms"), (c * head * b, c * head * a), c * a * b, "max", keys=key_count(op, ctx))

    def spread_heads(self, op):
        over = op.attrs["over"]
        heads = {i: tuple(d for d in t.dims if d not in over) for i, t in enumerate(op.inputs)}
        return heads if any(heads.values()) else {}

    def constants(self, op, step):
        import torch
        from .dependence import einsum
        n = len(op.attrs["over"])
        q, k = (step.nonzero(i).flatten(-n) if n > 1 else step.nonzero(i) for i in (0, 1))
        return torch.where(einsum("bq...d,bk...d->bqk...", q, k), float("nan"), 0.0).to(torch.float64)

    # ----- execution -----------------------------------------------------------------------------------------------
    def predict(self, op, xs, ctx):
        # the output's positions are operand 0's rows (the layout, `constants`), two of which read one key:
        # E[z_ts z_t's] = rho_0 E z^2 for independent operands, the premise of the RMS's CLT product too
        return xs[0][0] * xs[1][0] * math.sqrt(ctx.numel(op.attrs["over"])) * ctx.factor(op), xs[0][1]

    def base_factor(self, op, value, ctx):
        """Unit scaling's base value: 1/sqrt(size summed over), so a product of unit entries stays unit (CLT)."""
        size = math.prod(ctx.base_size(d) for d in op.attrs["over"])
        return certified.times(value, [(Fraction(size), Fraction(-1, 2))])

    def limit(self, op, model, xs, layer, name):
        a, b = xs
        axes = ("B", "P", "K") + tuple(op.output.dims)
        grows = tuple(d for d in op.attrs["over"] if model.layout.grows(d))
        fn = model.fn(op)
        node = model.tape.bilinear(fn, a, b, axes, moment=grows, name=name)
        f = model.factor(op)
        model.record_fluctuation(name, fn, a.value, b.value, grows, f)
        return model.tape.scale(node, f, name)
