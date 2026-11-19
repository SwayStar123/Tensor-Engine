"""contract: scaled inner products of two activations over ``over`` for every (query, key) pair of positions (e.g.
attention scores); the ``factor`` is fused, as in attention kernels."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .. import measurable, provenance, rulelang, rules
from ..assumptions import (CONTRACT_FORWARD_MOMENTS, CONTRACT_FORWARD_PRODUCT_LAW, PRODUCT_CHANGE_MOMENTS,
                           TRAINED_GAIN_READING, Coherence, Stated)
from ..claims import KEY_POSITION_NULL
from ..errors import KernelRefused
from ..exponents import ONE, Mono
from ..graph import Dim, Graph, Tensor, as_dims
from ..lipschitz import OpBound, extent, factor, key_count, least, spread
from ..overlap import Carry, Role
from ..rulelang import (COHERENT_SIZE, DX, G, INIT_COHERENT, K, X, Change, Expr, Flag, If, Input, Str, Sub, Sum,
                        SumGains, Var, activation_gain, claim, present, semantics, trained_common)
from .base import (KEYS, POSITION, Accumulation, Dependence, Primitive, Sums, UnsupportedFirstStepError, attr_axes,
                   count_attrs, derived_factor, first_step_keys, grown_attr_axes, passes, rescaled, same_axes,
                   unknown_value)
from . import softmax
from .softmax import ScoreClasses


def _coherent(op, assumptions) -> bool:
    """Whether the forward reads every contracted coordinate coherent at init (no CLT part left)."""
    return op.inputs[0] is op.inputs[1] or (assumptions is not None and rules.init_coherent(op, assumptions)
                                            and rules.coherent_size(op, assumptions) == semantics.quantity(OVER, op))


def _distinct_sources(facts, op) -> bool:
    """Whether the operands' rows share no random source beyond their common upstream (else
    `CONTRACT_FORWARD_PRODUCT_LAW` stays stated): every op reached from one operand only whose weight is unknown at
    init (`unknown_value`: drawn, traced or pretrained) uses a random draw its input is independent of
    (`measurable.independent_of_weight`) and the other operand is independent of too (through a stream, say)."""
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


INDEPENDENT_ROWS = Stated(
    "independent contraction rows",
    "first-step covariances of a contraction's operand gradients when its gradient has no softmax row moments (linear "
    "attention, a soft-capped score, a score read by several paths): rows independent on both operands' position axes, "
    "the key side's loss kernel its own covariance")


OVER = Var("over_size")
SCORE = dict(a=X, b=Input(1), size=OVER, factor=K)


def _score_gradient(name: str, other: Expr, count: Expr) -> Expr:
    """An operand's gradient: the sum over ``count`` pairs (the keys a query sees for a, the queries that see a key
    for b) of the score gradient times the other operand."""
    return claim(name, grad=G, factor=K, count=count, noise=other,
                 mean=Sum(other, trained_common(count, Str("value_independence"))))


class Contract(Primitive):
    kind = "contract"
    carries_copies = True                   # every free axis's slices take the same inner products over ``over``
    sums = Sums.DECLARED
    assumes = (PRODUCT_CHANGE_MOMENTS,)
    contracts_pairs = True
    output_factor = True
    bilinear_score = True

    def axis_links(self, op):
        free = len(op.output.dims)                       # a, b: (*free, *over); the output: free
        over = len(op.inputs[0].dims) - free
        return (same_axes(op, [0, 1])
                + [[("in", 0, free + j), ("in", 1, free + j), ("attr", "over", j)] for j in range(over)])

    builders = ("contract",)

    def local_along(self, op, dim, index):
        return index == 0 and dim not in op.attrs["over"]       # a key position feeds every query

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
        sums = [Accumulation("contraction", semantics.quantity(OVER, op),
                             d.trained(out) - factor - d.trained(a.name) - d.trained(b.name), trained)]
        g = d.grad.get(out)
        if g is not None and d.grad.get(a.name) is not None and d.grad.get(b.name) is not None:
            da, db = self.backward(op, [d.trained(a.name), d.trained(b.name)], g, None, factor, d.assumptions)
            keys, queries = (semantics.quantity(e, op) for e in (softmax.VISIBLE, softmax.ATTENDING))
            sums += [Accumulation("query gradient", keys, da - g - factor - d.trained(b.name), trained),
                     Accumulation("key gradient", queries, db - g - factor - d.trained(a.name), trained)]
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

    # ----- structural zeros: a . b ---------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        # scores a_q . b_k: a shift of the keys' operand b by a vector b0 the same at every position adds a_q . b0, constant
        # along the keys (operand 1 is the keys', as in `backward`)
        shifted = KEYS in out and "contract_key_shift" in KEY_POSITION_NULL.facts
        return [passes(out), passes(out) | ({POSITION} if shifted else set())]

    def forward_zero(self, op, z, pz):
        return z[0] or z[1]

    def backward_zero(self, op, z, pz):
        return [z[1], z[0]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or (not z0[0] and d[1])     # da b1 + a0 db

    # ----- parities ------------------------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        a, b = op.inputs
        if not provenance.grows(op.attrs["over"]):
            return provenance.par_mul(xs[0], xs[1])
        # per growing contracted dim, CLT where the product is odd under a source no two terms differing along it share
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
        return {}                           # an LLN limit is deterministic

    def change_coherence(self, op, trained, assumptions, zero):
        if not provenance.grows(op.attrs["over"]):
            return None
        q, k = op.inputs
        derived = Coherence.ALIGNED if (trained[q.name] or trained[k.name]) else Coherence.INDEPENDENT
        reason = "dq ~ sum_k dS k, dk ~ sum_q dS q" if derived == Coherence.ALIGNED else "operands not trained"
        return provenance.ChangeCoherence(op.output.name, "activation_alignment", derived,
                                          assumptions.activation_alignment, reason)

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

    def demand(self, op, step, out):
        # scores (batch, queries, keys, *lead) = sum over the contracted features of q k: each factor is read where the
        # other is not an exact zero
        from .dependence import einsum, reduce_to
        n = len(op.attrs["over"])
        q, k = (step.nonzero(i).flatten(-n) if n > 1 else step.nonzero(i) for i in (0, 1))
        dq = einsum("bqk...,bk...d->bq...d", out, k)
        dk = einsum("bqk...,bq...d->bk...d", out, q)
        return [reduce_to(m.reshape(*m.shape[:-1], *s[len(s) - n:]), s) for m, s in zip((dq, dk), step.shapes)], None

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.contract(xs[0], xs[1], len(op.attrs["over"]), ctx.factor(op))

    def predict(self, op, xs, ctx):
        return xs[0][0] * xs[1][0] * math.sqrt(ctx.numel(op.attrs["over"])) * ctx.factor(op), 0.0

    def base_factor(self, op, value, ctx):
        """Unit scaling's base value: 1/sqrt(size summed over), so a product of unit entries stays unit (CLT)."""
        return value / math.sqrt(math.prod(ctx.base_size(d) for d in op.attrs["over"]))

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule, gaussian_read, wishart_inv_width
        from ..use_kernels import Uses, equicorrelated
        f = sc.ctx.factor(op)
        # a score gradient is carried as the row-summed mean square of its entries (`softmax`'s rule gives it that way):
        # dq_c = f Sum_k dS_qk k_kc, so ms(dq) = f^2 ms(k) Sum_k E dS_qk^2, likewise dk (claims.CONTRACT_BACKWARD_KEYS /
        # _QUERIES, independent keys); the position average of the row sums is that of the column sums when queries == keys
        a, b = xs
        queries = sc.extent(a)
        keys = first_step_keys(op, sc, b)
        classes = _score_classes(_shares(sc.uses_of(a).within), _normalised(sc.uses_of(b).within))
        query_independent = Uses(equicorrelated(queries, 0.0), 0.0)
        key_independent = Uses(equicorrelated(keys, 0.0), 0.0)

        # the other operand acts on each operand as a random map, block-diagonal over the free dims (heads): the Jacobian's
        # anisotropy adds the total fan-in, the operand's own size (a head's bottleneck is averaged over the heads)
        sizes = [sc.ctx.numel(t.dims) for t in op.inputs]

        def passed(g, i, other, uses, fan_in):
            return gaussian_read(sc, op.inputs[i], replace(
                g, rms=abs(f) * other.rms * g.rms, rho=uses.mean, rho_across=uses.across_mean, uses=uses, mixed=True,
                inv_width=wishart_inv_width(g.inv_width, fan_in), positions=uses.seq, score_rows=None))

        def through_rows(g, i, other, transport, fan_in):
            # a score gradient's rows (`softmax.ScoreRows`) carry its query-row correlations (signals, loss kernel) to an
            # operand's gradient; its mean variance relative to the rows' energy, which g.rms holds, rescales it
            raw = transport(sc.uses_of(g).within)
            scale = float(np.diag(raw).mean())
            if scale <= 0:
                raise UnsupportedFirstStepError(op.kind, op,
                                                "a score gradient with energy carries no covariance to an operand")
            kernel = None if g.loss_kernel is None else Uses(transport(g.loss_kernel.within) / scale, 0.0)
            out = passed(g, i, other, Uses(raw / scale, 0.0), fan_in)
            return replace(out, rms=out.rms * math.sqrt(scale / g.score_rows.energy), loss_kernel=kernel)

        def backward(g):
            rows = g.score_rows
            if rows is None:            # no softmax row moments (linear attention, a soft-capped score, ...)
                if g.rms > 0:           # else dS = 0 (every row sees one key): dq = dk = 0, nothing read
                    _require_independent_rows(op, classes, queries, keys)
                    sc.state(INDEPENDENT_ROWS)
                return (passed(g, 0, b, query_independent, sizes[0]),
                        replace(passed(g, 1, a, key_independent, sizes[1]), loss_kernel=key_independent))
            # dq_t = f Sum_s dS_ts k_s and dk_s = f Sum_t dS_ts q_t: the rows' second moments (`softmax.ScoreRows`; the key
            # side against the queries' position covariance Q); no between-sequence part
            if rows.visible.shape != (queries, keys):
                raise ValueError(f"score rows' visibility {rows.visible.shape} against ({queries}, {keys}) "
                                 "queries and keys")
            if rows.classes is not classes:
                raise UnsupportedFirstStepError(
                    op.kind, op, "its score rows were not built on its operands' zero or unequal per-position variances "
                                 "(an op between it and the softmax is not position-wise: it drops `Stat.score_classes`)")
            for statement in (rows.stated, *rows.unconfirmed):
                sc.state(statement)
            q = sc.uses_of(a).within
            return (through_rows(g, 0, b, rows.query, sizes[0]),
                    through_rows(g, 1, a, lambda lam: rows.source(lam * q), sizes[1]))
        return StepRule(backward, positions=queries, classes=classes)

    def limit(self, op, model, xs, layer, name):
        a, b = xs
        axes = ("B", "P", "K") + tuple(op.output.dims)
        grows = tuple(d for d in op.attrs["over"] if model.layout.grows(d))
        fn = model.fn(op)
        node = model.tape.bilinear(fn, a, b, axes, moment=grows, name=name)
        f = model.factor(op)
        model.record_fluctuation(name, fn, a.value, b.value, grows, f)
        return model.tape.scale(node, f, name)

    def value_number(self, op, numbering, xs, layer):
        """Per (query, key) pair the scaled inner product of the two rows: a symmetric bilinear map."""
        from ..tp.atoms import Undecided, rows_of
        if op.attrs["keys"] != op.attrs["queries"] or "position_count" in op.attrs:
            raise Undecided(f"contract {op.output.name}: keys counted apart from the queries")
        a, b = (rows_of(x, op.output.name) for x in xs)
        tag = ("dot", op.output.name, layer)
        out = np.empty((*a.shape, a.shape[1]), dtype=object)
        for i, t, u in np.ndindex(out.shape):
            out[i, t, u] = numbering.product(a[i, t], b[i, u], tag)
        return out

    def kernel(self, op, model, xs, layer, name):
        """f sum_over a(t) b(u) per (query t, key u): over a growing axis its LLN part n E[a b'] f (`Recursion.lln`);
        where that is zero, what leads instead (`Recursion.fluctuation`: its CLT fluctuation, or the LLN term of a part
        the operands do not carry) dropped below r^0, refused at or above it (random or growing scores); over fixed axes
        of a particle (heads at a fixed head dim) refused."""
        a, b = xs
        pairs, axes = _kernel_axes(op, model, name)
        if a.exp is None or b.exp is None:
            return model.zero(axes)
        over, particle = op.attrs["over"], a.grow if a.grow is not None else b.grow
        if particle is not None and not any(model.grows(d) for d in over):
            d, p = math.prod(model.size(x) for x in over), model.positions
            raise KernelRefused(
                f"{name}: scores contracted over the fixed axes {[x.name for x in over]} of each {particle.name} "
                f"particle: a pair moment of its softmax weights is an integral over the particle's (q, k) law of "
                f"dimension {d} x (2 + the keys both rows see), up to {d * (2 * p + 2)} at {p} positions (values enter "
                "linearly): no bounded cubature at that dimension")
        f = model.factor(op)
        x = model.paired(a, pairs, "P") * model.paired(b, pairs, "K")
        s = model.lln(x, axes)
        if s is not None:
            return s.scale(f.coef, f.exp)
        order = model.fluctuation(a, b) + f.exp
        if order < 0:
            return model.zero(axes)
        if order > x.exp + Fraction(1, 2) + f.exp:
            raise KernelRefused(f"{name}: its LLN part is zero, and its operands' parts below their leading order, at "
                                f"r^{x.below} in their product, are not carried: their LLN term, of order r^{order}, is "
                                "not derived")
        raise KernelRefused(f"{name}: its LLN part is zero and its CLT fluctuation is of order r^{order}: "
                            + (f"random scores at r^0, each row's softmax an integral over a jointly Gaussian score "
                               f"vector of dimension the keys it sees (up to {model.positions}): no bounded quadrature"
                               if order == 0 else "growing random scores"))

    def kernel_backward(self, op, model, xs, g, layer):
        """f sum_u g(t, u) b(u) into a, f sum_t g(t, u) a(t) into b."""
        a, b = xs
        pairs, _ = _kernel_axes(op, model, f"{op.output.name}@{layer}")
        f = model.factor(op)
        gp = model.onto(g, pairs)
        return model.slots(
            lambda: model.reduce(gp * model.paired(b, pairs, "K"), a.axes).merged().scale(f.coef, f.exp),
            lambda: model.reduce(gp * model.paired(a, pairs, "P"), ("B", "K", *a.axes[2:])).renamed("K", "P")
            .merged().scale(f.coef, f.exp))


def _kernel_axes(op, model, name: str) -> tuple[tuple, tuple]:
    """The (query, key) pair axes of the operands and the scores' axes; refused off the plain self-attention layout."""
    free, over = tuple(op.output.dims), tuple(op.attrs["over"])
    if op.attrs["keys"] != op.attrs["queries"] or "position_count" in op.attrs:
        raise KernelRefused(f"{name}: keys counted apart from the queries: no kernel map")
    if any(model.axes(t) != ("B", "P", *free, *over) for t in op.inputs):
        raise KernelRefused(f"{name}: operands off the (batch, position, features) layout: no kernel map")
    return ("B", "P", "K", *free, *over), ("B", "P", "K", *free)


def _require_independent_rows(op, classes: ScoreClasses | None, queries: int, keys: int) -> None:
    """Reject operands the independent rows (`INDEPENDENT_ROWS`) do not cover."""
    if classes is not None and not classes.one_law:
        raise UnsupportedFirstStepError(
            op.kind, op, "its score gradient carries no softmax row moments (no softmax, an elementwise map of the "
                         "scores, or several readers' gradients merged), and the independent rows that replace them "
                         "need its operands' positions at one law: these have zero positions or unequal per-position "
                         "query variances")
    if queries != keys:
        raise UnsupportedFirstStepError(
            op.kind, op, f"independent score rows with {queries} queries and {keys} keys: without softmax row moments "
                         "the score gradient does not record which queries see each key, so the key gradient's per-key "
                         "profile is not derived")


def _normalised(within: np.ndarray) -> np.ndarray:
    """A position covariance over its mean variance (all zero for a zero operand)."""
    mean = np.diag(within).mean()
    return within / mean if mean > 0 else np.zeros_like(within)


def _shares(within: np.ndarray) -> np.ndarray:
    """Each position's variance over the mean (all zero for a zero operand)."""
    return np.diag(_normalised(within))


def _score_classes(query_share: np.ndarray, keys: np.ndarray) -> ScoreClasses | None:
    """The score rows' classes of operands with these query variance shares and normalised key covariance (None: every
    position at one law, independent keys of one variance): a zero key is a constant key (score 0), a zero query a row
    of score RMS 0. The softmax law reads them (`softmax.classified`, which rejects what it has no class for)."""
    key_share = np.diag(keys)
    constant = key_share <= 1e-12
    nonzero = key_share[~constant]
    # the predicted score RMS averages over every (query, key) pair: the score variance at (t, s) is it times
    # query_share_t key_share_s, so a row's Gaussian keys sit at sqrt(query_share_t * the nonzero keys' share) times it
    # (their key-centred part: `softmax.classified`)
    classes = ScoreClasses(np.sqrt(query_share * (nonzero.mean() if nonzero.size else 0.0)), constant, keys)
    return None if classes.one_law and np.allclose(keys, np.eye(len(keys)), rtol=0.0, atol=1e-12) else classes
