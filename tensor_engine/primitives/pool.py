"""pool: learned softmax pooling over blocks of r consecutive positions, per channel:

    out_i[c] = sum_{j in block i} softmax_j(z_j[c] + B_{j mod r}[c]) v_j[c]

with values v and logits z (two activations of the same dims, e.g. two linear maps of the stream) and an optional
learned positional bias B (dims (block, *channels), the block a Dim of size r). With ``overlap`` each output pools 2r
entries: the current block from the second half of the last channel dim of v / z and the previous block from the first
half (DeepSeek-V4's CSA compressor; the first block's previous entries are empty), so the output's last dim is half the
input's. Executed (batch, T, *d) -> (batch, T // r, *d): causal at block granularity (output i reads blocks i and
i - 1 only; a consumer sees it once the block is complete, `keymask` mode "blocks").


General: DeepSeek-V4's compressed KV (CSA r = 4 overlapped, HCA r = 128) and V4.1's CSA2 (r = 2, 1, no overlap, no
bias); attention pooling over fixed windows of tokens, patches or frames (learned per-channel pooling, Set-Transformer
style pooling at a fixed group size, token merging by learned weights); r = 1 is the identity.

Theory, per channel a convex combination of n = r (2r) entries (claims.CONVEX_MEAN_PLUS_NOISE): at init (spread
weights, claims.BLOCK_SOFTMAX_WEIGHTS) independent positions average down by n^-1/2 and a common part is kept (the
values' independence across positions is `Assumptions.value_independence`, as for attention); the logits' gradient and
the weights' change are the softmax derivative (claims.BLOCK_SOFTMAX_DERIVATIVE): g + x - size and dz - size; the
values' gradient is the weight times g (g - size, exact per entry: every value entry feeds one output entry); the
weights' change acts on the values coherently over the block in training (activation alignment, as attention's). The
bias B is a vector parameter (no fan-in): a logit, O(1) at init and O(1) per step at most; its gradient per position
is the logits'. The number of the pooled tensor's positions is T / r (`index_map`, whence a parameter before the
pool reads the mean loss's r, `solve.mean_shares`); the per-op ``positions`` of a linear reading it (the P_eff its
weight gradient sums over) is the graph's over the ratio, which the builder of that linear must pass.
"""
from __future__ import annotations

from ..objectives import CROSS_ENTROPY
import collections
import dataclasses
from dataclasses import replace
import functools
import math
import sys

import numpy as np

from .. import measurable, provenance, rulelang, rules
from ..assumptions import (JOINT_CAPTURE_INDEPENDENCE, POOL_KEEPS_A_BLOCK, POOL_OUTPUT_CHECK, PRODUCT_CHANGE_MOMENTS,
                           SPREAD_POOLING, TRAINED_GAIN_READING, WEIGHTS_APART, Coherence, JointLaw, Stated)
from ..capture import Law, averaged
from ..graph import DENSE, Dim, Graph, Tensor, as_dims
from ..lipschitz import OpBound, extent, least
from ..rulelang import (COHERENT_AVERAGE, DX, G, NOTHING, UPDATE, X, Cat, Change, Do, Expr, Flag, If, Prune, Regime,
                        Require, Str, Sum, Term, Var, averaged_product_delta, claim, common_part, present, semantics)
from ..index_maps import IndexMap, Map, kept_unproven
from .base import (AT_LEAST, EXACT, PARAM, PREMISED, Accumulation, Base, BaseValue, Dependence, Premise, Primitive,
                   Sums, UnsupportedFirstStepError, backward_coherence, fixed_weights, rescaled, sign_symmetric_draw,
                   stored_std, weight_gradient, weight_std, use_positions, unmasked)
from .base import ForwardSum, forward_accumulation
from .gaussian_input import covariance_moments, gaussian_widths, shared_map_input

POOLED_FIRST_STEP = Stated(
    "pooled first-step law",
    "a pool's first step (`Pool.first_step`) reads each output as a softmax row over its block's slots "
    "(`softmax.SCORE_ROWS`), its values independent of its logits; the kurtoses of its output and gradients at values "
    "independent across slots; the overlap's two channel halves and the positional bias's slots at their "
    "energy-weighted mean law (exact for second moments: a sign step's gain reads their mean variance, high by the "
    "Jensen gap of their unequal variances)")
POOLED_SHARED_INPUT = Stated(
    "pooled values and logits of one input",
    "Conditional on the realised h from a dense Gaussian input through Gaussian maps, fresh value and logit maps "
    "are independent Gaussian (zero logits are allowed). With independent equal-variance output gradients independent "
    "of the forward draw, the logit-map energy factor F uses fixed-seed Monte Carlo with a delta-method SE at random logits. "
    "The independent readings for output moments, raw logit and bias gradients, and value-map gradients have no "
    "derived error bound. A sign step reads F as a uniform variance scale, high by the Jensen gap.")

GRAM_SAMPLES = 20000          # fixed-seed draws per slot layout
GRAM_MAX_RELATIVE_SE = 0.03   # 3% energy SE corresponds to 1.5% RMS SE by the delta method
USE_ROUNDOFF = 8 * np.finfo(np.float64).eps  # float64 covariance normalisation and transport


SIZE = Var("block_size")        # how the entries pooled per output grow (2r with overlap: the same exponent)
WEIGHT = Term(claim("BLOCK_SOFTMAX_WEIGHTS", size=SIZE), 0, 1)


def _moved(change: Expr) -> Expr:
    """The weights' change from a change of the logits (or of the bias)."""
    return present("BLOCK_SOFTMAX_DERIVATIVE", v=change, size=SIZE)


LOGIT_SHARE = 0.5   # the share of their base values' RMS a pool's values and logits are premised to keep


def tail_mean(rho: float, c: float) -> float:
    """E (rho N - c)_+ for a standard Gaussian N, rho > 0: a logit's given the input only for Gaussian logit-map
    entries (`init_law.InitLaw.GAUSSIAN`); 0, a lower bound, past c / rho = 30 (below 1e-195), where the closed form
    loses its relative precision in the subnormal range."""
    a = c / rho
    if a > 30:
        return 0.0
    return rho * math.exp(-a * a / 2) / math.sqrt(2 * math.pi) - c * math.erfc(a / math.sqrt(2)) / 2


def _shared_fresh_maps(op):
    """Pool ``op``'s values' and logits' producers where they are distinct fresh maps (`_fresh_map`) of one input;
    else None."""
    values, logits = (_fresh_map(t) for t in op.inputs)
    if values is None or logits is None or values is logits or values.inputs[0] is not logits.inputs[0]:
        return None
    return values, logits


def _fresh_map(t: Tensor):
    """``t``'s producer where it is one untied use of a zero-mean random draw (`sign_symmetric_draw`) read through no
    value-changing map, summing its whole input as a plain dense linear map (so each output entry is that draw's row
    dotted with an input row, independent of the input and of every other parameter); else None."""
    from .linear import executes_plain_linear, summed_side
    from ..param_geometry import is_lookup_input
    op = t.producer
    if op is None or not executes_plain_linear(op) or op.param.tied or op.value_mapped or not sign_symmetric_draw(op):
        return None
    x = op.inputs[0]
    return op if not is_lookup_input(x) and set(summed_side(op)) == set(x.dims) else None


class Pool(BaseValue, Primitive):
    kind = "pool"
    sums_operands = False
    unit_constant = False

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        # values, logits: same dims; the output: theirs, its last halved with overlap; a bias (block, *values.dims)
        rank = len(op.output.dims)
        kept = rank - 1 if op.attrs["overlap"] else rank
        links = [[("out", k), ("in", 0, k), ("in", 1, k)] for k in range(kept)]
        if op.attrs["overlap"]:
            links.append([("in", 0, rank - 1), ("in", 1, rank - 1)])
        if op.param is not None:
            for k in range(rank):
                links[k].append(("param", "out_dims", k + 1))
        return links

    assumes = (SPREAD_POOLING, PRODUCT_CHANGE_MOMENTS)
    normalises = (SIZE, (1,))                   # the bias, its parameter, adds to the logits

    builders = ("pool",)

    sums = Sums.DECLARED

    def index_map(self, op):
        # T / r blocks of the values' and logits' T positions; one slot a block: the weights are 1, no logit read. A
        # block of no fixed extent keeps one (`POOL_KEEPS_A_BLOCK`): no count of positions ever proves floor(T / r) >= 1
        values = Map(("block", op.attrs["block"]), "all")
        return IndexMap((values, replace(values, detached=one_slot(op))), None, kept=op.attrs["block"].extent is None)

    def upstream_stated(self, op, d, optimizer):
        return (POOL_KEEPS_A_BLOCK,) if self.index_map(op).kept and kept_unproven(d.graph, op) else ()

    def premise_reach(self, op, graph):
        # the pool's backward reaches the parameters upstream, its output every coefficient downstream
        return tuple(graph.downstream_tensors([op.output]))

    def gradient_order(self, op, i):
        # one slot a block: neither the logits nor the bias move the output (a softmax over one entry is 1)
        return None if one_slot(op) and i != 0 else 1

    def output_layout(self, op):
        # (batch, T, *dims) -> (batch, T // r, *out dims): the position axis floor-divided by the block size
        x = op.inputs[0]
        layout = x.physical_layout
        if layout is None or len(layout) != 2 + len(x.dims) or layout[0] != "batch" or layout[2:] != x.dims:
            return None
        return ("batch", ("floordiv", layout[1], op.attrs["block"]), *op.output.dims)

    def own_stated(self, op, assumptions=None):
        return super().own_stated(op, assumptions) + fixed_weights(op, assumptions) + (
            () if assumptions is None else rules.value_change_stated(semantics.quantity(SIZE, op), assumptions))

    def base_value(self, op, bases, graph):
        """One slot a block (n = 1): its values'. Else, where the values and the logits are fresh maps of one input
        (`_shared_fresh_maps`) and no bias moves the logits at init, claims.POOLED_BASE_LOWER at values and logits of
        RMS `LOGIT_SHARE` times their base values', `PREMISED` on the executed output keeping it (`Premise`): the bound is
        a population moment over the maps' Gaussian draws, not linear in the logit map's constant. A logit floor or
        a bound that underflows (zero or subnormal) places nothing: None."""
        block = op.attrs["block"].base_size
        if block is None:
            return None
        n = block * (2 if op.attrs["overlap"] else 1)
        if n == 1:
            return bases[0]
        maps, (v, z) = _shared_fresh_maps(op), bases[:2]
        if (maps is None or None in (v, z) or {v.side, z.side} - {EXACT, AT_LEAST} or z.value <= 0 or op.value_mapped
                or op.param is not None and not (op.param.zero_init and op.param.pretrained is None)):
            return None
        factor_v, factor_z = (abs(m.attrs.get("base_factor", 1.0)) for m in maps)
        floor = LOGIT_SHARE * z.value
        if floor < sys.float_info.min:
            return None
        low = factor_v / factor_z * tail_mean(floor, math.log(n)) / math.sqrt(n)
        if not sys.float_info.min <= low < math.inf:
            return None
        return Base(low, PREMISED, low, premises=frozenset({Premise(POOL_OUTPUT_CHECK, op.output.name, low)}))

    def certificates(self, op):
        return {WEIGHTS_APART: measurable.drawn_apart(values=0)}

    @staticmethod
    def pool(graph: Graph, values: Tensor, logits: Tensor, block: Dim, name: str, overlap: bool = False,
             bias: bool | str = True, out: Dim | tuple[Dim, ...] | None = None, zero_init: bool = True) -> Tensor:
        """Softmax pooling of ``values`` with ``logits`` (same dims) over blocks of r positions, r the size of the
        ``block`` dim (fixed, or growing along a compression axis: its size is the ratio). ``overlap``: each output
        also pools the previous block (the current one from the second half of the last channel dim, the previous
        from the first), so ``out`` (the output dims) must halve that dim. ``bias``: a learned positional bias of dims
        (block, *channels) added to the logits (True: named ``{name}_bias``; a str: that name; False: none), zero at
        init by default (uniform pooling)."""
        graph._same(values, logits)
        if out is None:
            if overlap:
                raise ValueError(f"pool {name}: with overlap the output halves the last channel dim; give out")
            out = values.dims
        out = as_dims(out)
        if len(out) != len(values.dims) or out[:-1] != values.dims[:-1] or (not overlap and out != values.dims):
            raise ValueError(f"pool {name}: output dims {out} do not fit the values' {values.dims}")
        param = None
        if bias:
            param = graph._param(bias if isinstance(bias, str) else f"{name}_bias", (block,) + values.dims,
                                 zero_init=zero_init)
        uses = graph._parameter_uses(logits, logits.dims, name=param.name) if param is not None else None
        return graph._op(Pool.kind, (values, logits), out, name, param=param, block=block, overlap=overlap, uses=uses)

    def capture_law(self, op, laws, scales):
        if scales.assumptions.capture_joint_law is JointLaw.UNKNOWN:
            return Law.UNKNOWN
        return averaged(laws[0])

    def capture_inputs(self, op, laws, scales):
        return (0,)

    def capture_stated(self, op, laws, scales):
        return (JOINT_CAPTURE_INDEPENDENCE,) if self.capture_law(op, laws, scales) is not Law.UNKNOWN else ()

    def forward_sums(self, op):
        size = semantics.quantity(SIZE, op)       # the softmax's normaliser (convex weights) and the weighted values
        return ForwardSum("denominator", size, True), ForwardSum("pooled values", size, False)

    def sum_rule(self, op, d):
        """Over a block's n slots: the softmax's normaliser (positive terms: aligned), the weighted values (terms the
        spread weight times a value, their gain the forward and change rules': a trained reading once the values,
        logits or bias change) and, backward, the softmax's sum_j p_j (g v)_j (`backward_coherence`); a positional
        bias's gradient: slot j's over the batch x T / r blocks, 1 / r of the logits' uses."""
        size, (values, logits), out = semantics.quantity(SIZE, op), op.inputs, op.output.name
        weight = semantics.quantity(WEIGHT, op)
        changes = [d.delta.get(t.name) for t in op.inputs] + [None if op.param is None else d.params[op.param.name].mu]
        trained = (TRAINED_GAIN_READING,) if any(c is not None for c in changes) else ()
        sums = (forward_accumulation(op, "denominator", rules.aligned_gain(size, Coherence.ALIGNED)),
                forward_accumulation(op, "pooled values", d.trained(out) - weight - d.trained(values.name),
                                     (SPREAD_POOLING,) + trained))
        if d.grad.get(out) is not None and d.grad.get(logits.name) is not None:
            how, stated = backward_coherence(d)
            sums += (Accumulation("weighted gradient", size, rules.aligned_gain(size, how), stated, forward=False),)
        if op.param is not None and op.param.trainable:
            # share 1 / r, overlap or not: slot j's entry reads slot j of every block, each in one output (its half)
            sums += (weight_gradient(op, d, use_positions(op, d.graph), -size),)
        return sums

    # ----- theory ----------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "pool",
        # a convex combination of the block's values: their common part (relative size n^-beta/2, value_independence;
        # the whole scale where the logits meet the values, `rules.average_coherence`, the bound of
        # claims.ATTEND_COHERENT_BOUND per channel) is kept, the rest averages down by n^-1/2
        # (claims.CONVEX_MEAN_PLUS_NOISE)
        forward=Do(Regime(1, "logits"), Do(If(Flag("owns_param"), Regime(None, "positional bias"), NOTHING), Prune(
            claim("CONVEX_MEAN_PLUS_NOISE", size=SIZE, noise=X,
                  mean=Sum(X, If(COHERENT_AVERAGE, common_part(SIZE, "aligned"),
                                 common_part(SIZE, Str("value_independence")))))))),
        # a logit (or bias) change moves the weights by the softmax derivative (claims.BLOCK_SOFTMAX_DERIVATIVE); the
        # change of the average as attention's (`averaged_product_delta`)
        delta=Do(Require(Change(1), "logits' change of {kind} {name} must be O(1)"),
                 Do(Require(UPDATE, "positional bias's change of {kind} {name} must be O(1)"),
                    averaged_product_delta(WEIGHT, Cat(_moved(Change(1)), _moved(UPDATE)), X, DX, SIZE))),
        # dv_j = p_j g (each value entry feeds one output entry); dz_j = p_j (v_j - out) g, the softmax derivative of
        # the values times g
        backward=(Sum(G, WEIGHT), Term(claim("BLOCK_SOFTMAX_DERIVATIVE", v=Sum(G, X), size=SIZE), 0, 1)),
        # the bias's gradient (per position) is the logits': p_j (v_j - out) times the output gradient
        param_activation=Term(claim("BLOCK_SOFTMAX_DERIVATIVE", v=X, size=SIZE), 0, 1))
    claims = rule_set.claims()

    def param_roles(self, op):
        return ("out",) + ("diag",) * (len(op.param.shape) - 1)     # a logit per block slot, per channel

    def rescaling(self, op):
        return rescaled(op, {0: 1})        # linear in the values; the logits and the bias pinned

    def linear_inputs(self, op):
        return (0,)  # softmax(logits)-weighted sums of the values

    def multiplicative_inputs(self, op):
        # the logits' softmax weights multiply the values, and so does the bias added to the logits (a gate, as W_z);
        # one slot a block: the weights are 1, nothing modulates the values
        if one_slot(op):
            return ()
        return ((0, 1),) + (((0, PARAM),) if op.param is not None else ())

    def flat_at(self, op, values):
        return [False, one_slot(op)]       # one slot a block: the output reads no logit

    def carried(self, op):
        return () if op.attrs["overlap"] else op.inputs[:1]    # per channel (overlap: two halves into one)

    def dependence(self, op):
        # claims.CONVEX_MEAN_PLUS_NOISE: the logits' weights fixed given the values (and, over a fixed block, the input
        # they share, as attend's), averaged over the block (2r entries with overlap: the same exponent). Values and
        # logits of one input meet across the block through its Gram: softmax(z) v ~ mean(v) + Cov_j(z_j, v_j), whose
        # covariance is Theta(1) for Theta(1) logits (exact for jointly Gaussian ones), read coherent; logits
        # shrinking as the block grows leave it an upper bound (an issue)
        size = op.attrs["block"].size
        return Dependence(((0, 1),), averaged=size, given_input=not provenance.count_grows(size), across=((0, 1),),
                          logits=op.inputs[1], across_moment=True, means=(0,))

    # ----- structural zeros: sum_j w_j v_j, w = softmax(z + B) is never zero ------------------------------------------
    def divisor_nonzero(self, op, z, step=None):
        """A block's softmax sum: nonzero unless all its logits are masked (-inf; an unknown one is taken finite)."""
        if step is None:
            return unmasked(op.inputs[1])
        return _slots(op, step)[3].any(2)

    def forward_zero(self, op, z, pz):
        return self.divisor_nonzero(op, z) and z[0]

    def backward_zero(self, op, z, pz):
        nonzero = self.divisor_nonzero(op, z)
        return [False, nonzero and z[0]], (nonzero and z[0] if op.param is not None else None)

    def changes(self, op, d, z0, z1, dp, pz0):
        if not (self.divisor_nonzero(op, z0) and self.divisor_nonzero(op, z1)):
            return True
        return d[0] or ((d[1] or dp) and not z1[0])         # dw v1 + w0 dv

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], provenance.par_generic(xs[1]))

    def lipschitz(self, op, xs, weight, ctx):
        # per output channel: |sum_j p_j dv_j| <= max_j |dv_j| (p fixed), and a logit change moves it by
        # Cov_p(dz, v) <= max_j |dz_j| max_j |v_j| (Popoviciu); sum_c max_j u_j[c]^2 over the m pooled positions is at
        # most min(m, D_out) times a position's sum of squares: RMS factor sqrt(min(m, D_out) D_in / D_out). The bias
        # is measured as columns (its largest per-channel RMS over its S slots), so max |db| <= sqrt(S) times it
        d_in, d_out = extent(ctx, op.inputs[0].dims), extent(ctx, op.output.dims)
        m = extent(ctx, (op.attrs["block"],)) * (2 if op.attrs["overlap"] else 1)
        spread = (least(m, d_out) * d_in / d_out) ** 0.5
        v = xs[0]
        top = v.size_in("max")
        slots = None if weight is None else extent(ctx, op.param.shape[:1]) ** 0.5
        return OpBound(("rms", "rms"), (spread, spread * top), least(top, spread * v.size_in("rms")),
                       weight=None if weight is None else slots * top, also={"max": top})

    def constants(self, op, step):
        import torch

        from .dependence import zero_unless
        _, values, _, finite = _slots(op, step)
        nonzero = torch.as_tensor(self.divisor_nonzero(op, [False, False], step))
        return zero_unless((values & finite).any(2) | ~nonzero, step.out_shape)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        """Each output a softmax row over its block's slots (`_SlotKeys`): the attend's transports over these rows
        carry the values' gradient p g, `softmax.ScoreRows` the logits' p (v - out) g; the bias's gradient is the
        logits' summed over each slot's blocks."""
        from dataclasses import replace

        from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT
        from ..step_constants import Column, GradientLaw, Stat, StepRule
        from ..use_kernels import Uses
        from .attend import (ATTEND_DEGREE, attend_across, attend_between_sequence_covariance,
                             attend_output_correlation, attend_value_covariance)
        from .softmax import SCORE_ROWS, build_score_rows, centred_share, row_law
        values, logits = xs
        if op.param is not None and weight_std(op, sc.ctx) != 0.0:
            raise UnsupportedFirstStepError(self.kind, op, "a random positional bias is shared by every block, so the "
                                                           "blocks' weights are dependent rows: their joint law is not "
                                                           "derived")
        keys = _SlotKeys(sc.ctx.size(op.attrs["block"]), op.attrs["overlap"], sc.extent(values))
        if keys.rows == 0:
            raise UnsupportedFirstStepError(self.kind, op, "no complete block: the output has no position")
        z, v = sc.uses_of(logits), sc.uses_of(values)
        variances = np.diag(z.within)
        if not np.allclose(variances, variances[0], rtol=USE_ROUNDOFF, atol=0.0):
            raise UnsupportedFirstStepError(self.kind, op, "unequal per-position logit variances: a block's logits are "
                                                           "not exchangeable")
        visible = keys.visible
        rms = logits.rms * np.sqrt(centred_share(visible, keys.lift(z.within)))
        sc.state(SCORE_ROWS)
        sc.state(POOLED_FIRST_STEP)
        rows = build_score_rows(visible, rms, SOFTMAX_BACKWARD_SECOND_MOMENT.formula)
        coupled = None
        if rows is not None and _sources(op.inputs[0]) & _sources(op.inputs[1]):
            coupled = _shared_input(op, sc, keys, logits.rms, rows)
            sc.state(POOLED_SHARED_INPUT)
        law = row_law(visible, rms, ATTEND_DEGREE)
        within, across = keys.lift(v.within), keys.lift(v.across_matrix)
        if not (visible & (np.diag(within) > 0)).any(axis=1).all():
            raise UnsupportedFirstStepError(self.kind, op, "a block of zero values: its output is exactly zero, so its "
                                                           "correlations are undefined")
        correlation, power = attend_output_correlation(law, within)
        rows = None if rows is None else replace(rows, values=within)
        out_kurt, value_kurt, logit_kurt = _slot_kurtoses(law, np.diag(within), values.kurt)

        def to_values(w, a):            # dv_s = p_s g: the attend's transport of its query signals onto its keys
            return attend_value_covariance(law, w), attend_between_sequence_covariance(law, a)

        def to_logits(w, a):            # dz_s = p_s (v_s - out) g: the score rows' (`softmax.ScoreRows`)
            return rows.source(w), rows.between(a, across)

        def normalised(cov):
            scale = float(np.diag(cov[0]).mean())
            return scale, (Uses(cov[0] / scale, cov[1] / scale) if scale > 0 else None)

        def silent(g, positions):
            return replace(g, rms=0.0, uses=None, loss_kernel=None, positions=positions, score_rows=None, key_uses=None)

        def carried(g, unit, transport, gather, kurt, share):
            # g's covariance and loss kernel mapped onto the slots by ``transport``, gathered onto an axis
            if g.loss_kernel is None:
                raise UnsupportedFirstStepError(self.kind, op, "its gradient carries no loss kernel to transport")
            u = sc.uses_of(g)
            cov = [gather(m) for m in transport(u.within, u.across_matrix)]
            scale, uses = normalised(cov)
            if uses is None:
                return silent(g, len(cov[0]))
            kernel = Uses(*(gather(m) / scale for m in transport(g.loss_kernel.within, g.loss_kernel.across_matrix)))
            return replace(g, rms=math.sqrt(unit * scale), abs_mean=None, kurt=kurt * g.kurt, rho=uses.mean,
                           rho_across=uses.across_mean, uses=uses, positions=len(cov[0]), loss_kernel=kernel,
                           share=share, score_rows=None, key_uses=None)

        @functools.cache
        def logit_share():
            # a gradient shared by every output stays shared on the logits in proportion to the pair correlation of
            # their factor p (v - out) (as `step_constants.product_stat`'s); on the values the weights keep it (as the
            # attend's)
            ones = np.ones((keys.rows, keys.rows))
            _, factor = normalised([keys.fold(m) for m in to_logits(ones, ones)])
            return sc.pair_correlation(Stat(1.0, uses=factor, positions=keys.positions))

        def logit_gradient(g, gather):
            if rows is None:            # one slot per output: its weight is 1, whatever its logit
                return silent(g, len(gather(within)))
            return carried(g, g.rms ** 2 * values.rms ** 2, to_logits, gather, logit_kurt, g.share * logit_share())

        def backward(g):
            if coupled is not None:
                uses = sc.uses_of(g, keys.rows)
                variance = np.diag(uses.within)
                correlated = (not np.allclose(uses.within, np.diag(variance), rtol=0.0, atol=USE_ROUNDOFF)
                              or not np.allclose(uses.across_matrix, 0.0, rtol=0.0, atol=USE_ROUNDOFF))
                if correlated:
                    raise UnsupportedFirstStepError(self.kind, op, "shared-input logit gradient requires zero "
                                                    "output gradient correlations within and between sequences")
                if not np.allclose(variance, 1.0, rtol=USE_ROUNDOFF, atol=0.0):
                    raise UnsupportedFirstStepError(self.kind, op, "shared-input logit gradient requires equal "
                                                    "per-row output gradient variances")
            return (carried(g, g.rms ** 2, to_values, keys.fold, value_kurt, g.share),
                    replace(logit_gradient(g, keys.fold), coupled=coupled))

        def gradient(g):
            # claims.BROADCAST_BACKWARD_SUM per slot: a bias entry sums the logits' gradient over its slot's blocks
            delta = logit_gradient(g, keys.per_slot)
            uses = sc.batch * keys.rows
            ones = Stat(1.0, 1.0, 1.0, 1.0, 1.0, sc.constant_uses(keys.rows), positions=keys.rows)
            return GradientLaw(sc.ctx.numel(op.param.shape), (Column(1, uses, uses ** 0.5),), sc.ctx.multiplier(op),
                               delta, uses, False, ones, stored_std(op, sc.ctx),
                               coherence=None if delta.rms == 0 else sc.coherence(op, ones, delta))
        return StepRule(backward, kurt=out_kurt, gradient=None if op.param is None else gradient,
                        uses=Uses(correlation, attend_across(law, across, power)), positions=keys.rows,
                        rms=values.rms * math.sqrt(power.mean()))

    # ----- execution -------------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        return pool(xs[0], xs[1], ctx.size(op.attrs["block"]), w, op.attrs["overlap"])

    def predict(self, op, xs, ctx):
        from .softmax import mean_sum_p2
        (x, rho), (z_rms, _) = xs
        n = ctx.size(op.attrs["block"]) * (2 if op.attrs["overlap"] else 1)
        bias = 0.0 if op.param is None else weight_std(op, ctx)
        # a random bias differs between the slots an output pools (with overlap the two blocks read its two channel halves)
        # and is independent of the logits: i.i.d. logits of the summed power; E|out|^2 = x^2 ((1 - rho) E[sum w^2] + rho)
        share = (1 - rho) * mean_sum_p2(n, round(math.hypot(z_rms, bias), 3)) + rho
        return x * math.sqrt(share), (rho / share if share > 0 else 0.0)

    def limit(self, op, model, xs, layer, name):
        """A smooth map of the values (linear), the logits (bounded) and the positional bias (bounded), expanded in the
        width; the blocks and the overlap are fixed index maps along the positions (the output has T / r of them)."""
        values, logits = xs
        block, overlap = model.ctx.size(op.attrs["block"]), op.attrs["overlap"]
        inputs = [values, logits]
        if op.param is not None:
            inputs.append(model.param(op, layer))
        return model.tape.smooth(lambda v, z, *b: pool(v, z, block, *b, overlap=overlap), inputs,
                                 [1, None, None][:len(inputs)], model.act_axes(op.output), name=name, linear=0)

    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, Deviation
        base = {"feats": 16, "d": 32, "d2": 64, "block": 2, "classes": 8}
        # a parameter whose gradient reaches the loss only through a pool's logits reads p_j (v_j - out) g, centred
        # over each block: at init its mean over the P_eff = T / r blocks is noise, +1/2 along compression. The logits'
        # maps reach it from below (their block sum is coherent through Cov(h, v) of the input h they share with the
        # values, an incoherent part competing up to n ~ rank(h), 16 feats): the default span (1, 2, 4) sees +0.24
        graph = conformance_graph()
        offsets = {name: float(-use_positions(op, graph).get("compression") / 2)
                   for op in graph.ops if op.kind == self.kind for name in _through_logits(graph, op)}
        pooled = ("a gradient through the logits, p_j (v_j - out) g, is centred over each block: at init its mean over "
                  "the batch x P_eff = T / r blocks is noise, P_eff^-1/2 above the coherent reading "
                  "(`rules.param_activation`); the logits' maps approach it from below (measured +0.3 to +0.4, the "
                  "bias +0.6 to +0.7)")
        return ConformanceCase(conformance_graph, allowance=SMALL_SIZES, axes=("width", "compression"),
                               kwargs=(("base", base), ("ratios", (1, 4, 16)), ("seq", 32), ("batch", 8),
                                       ("seeds", 14)),
                               deviations=lambda: tuple(
                                   Deviation("param", name, "lower", pooled, axis="compression", offset=offset,
                                             derived=True)
                                   for name, offset in offsets.items()))

    # ----- frontend --------------------------------------------------------------------------------------------------
    def traced(self):
        return (pool,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Axis, Value
        values, logits = args[0], args[1]
        if values.kind == "float" and logits.kind == "const":    # only zeros (zeros_like(v): the block average)
            if not (builder.traced_zero(node.args[1]) and builder.fixed_reads(builder.table_source(node.args[1]),
                                                                              zero=True)
                    and builder.shapes(node.args[1]) == builder.shapes(node.args[0])):
                raise FrontendError(f"{node.name}: pool's fixed logits must be a zero table of the values' shape")
            logits = dataclasses.replace(values, tensor=builder.g.zero(values.tensor, f"{node.name}_logits"))
        if values.kind != "float" or logits.kind != "float":
            raise FrontendError(f"{node.name}: pool reads activations, not {values.kind} values and {logits.kind} "
                                "logits")
        if values.axes[1].role != "pos" or values.axes[-1].role != "feat":
            raise FrontendError(f"{node.name}: pool needs (batch, positions, ..., channels)")
        block = builder.dim(*(int(r) for r in builder.literal(node, 2, "ratio")))
        overlap = bool(builder.literal(node, 4, "overlap", False)[0])
        axes = list(values.axes)
        source = axes[1].runtime_position
        if source is not None:
            axes[1] = Axis("pos", runtime_position=("floordiv", source, block))
        if overlap:
            axes[-1] = Axis("feat", builder.dim(*builder.sizes(node, -1)))
        bias = builder.argument(node, "bias", 3)
        name = False
        if bias is not None:
            if bias.kind != "param":
                raise FrontendError(f"{node.name}: the pool's bias must be a parameter used directly")
            name = bias.param
            weight = builder.params[0][name]
            expected = (int(builder.literal(node, 2, "ratio")[0]),) + tuple(builder.shapes(node.args[0])[0][2:])
            if tuple(weight.shape) != expected:
                raise FrontendError(f"{node.name}: bias shape {tuple(weight.shape)} is not (ratio, *channels) "
                                    f"{expected}")
            builder.record_param(name, weight)
        out = builder.g.pool(values.tensor, logits.tensor, block, node.name, overlap=overlap, bias=name,
                             out=builder.feat_dims(axes), zero_init=bool(name) and builder.is_zero(name))
        if name:     # the logits' count, as the builder's: the bias's gradient reads 1 / r of it (`sum_rule`)
            feature_axes = tuple(i for i, axis in enumerate(logits.axes) if axis.role == "feat")
            out.producer.attrs["uses"] = builder.parameter_uses(node.args[1].name, feature_axis=feature_axes)
        return Value(out, axes)


def one_slot(op) -> bool:
    """Whether every block of pool ``op`` has one slot (a fixed block of size 1, no overlap): each weight is 1."""
    block = op.attrs["block"]
    return not op.attrs["overlap"] and block.extent == 1


def conformance_graph() -> Graph:
    """A pooling of two linear maps of a dense input over blocks of r positions, plain and overlapped (CSA-style:
    2r entries from the two halves of a doubled channel dim), summed and read out at the T / r pooled positions; the
    block size grows along a ``compression`` axis. The logits' maps start at zero (uniform pooling at init: the spread
    weights the rules assume, exactly; random O(1) logits over a few entries are sharper, see SPREAD_POOLING)."""
    g = Graph()
    feats, d, d2 = g.dim("feats"), g.dim("d", width=1), g.dim("d2", width=1)
    block = g.dim("block", compression=1)
    h = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    plain = g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z", zero_init=True), block, "pooled")
    overlapped = g.pool(g.linear(h, d2, "W_v2"), g.linear(h, d2, "W_z2", zero_init=True), block, "pooled_overlap",
                        overlap=True, out=(d,))
    g.loss(g.linear(g.add(plain, overlapped, "pooled_sum"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


def _through_logits(graph: Graph, op) -> list[str]:
    """The trainable parameters every path of whose gradient to the loss passes through pool ``op``'s logits: its bias
    and the logits' own maps (upstream of the logits, not of the values, reaching no loss input but through ``op``).
    Not every parameter with the init-noise deviation: with random logits or a bias after the pool others carry it
    too (docs/todo.md)."""
    values, losses = set(Graph.upstream_ops(op.inputs[:1])), set(graph.loss_inputs)

    def bypasses(t) -> bool:
        seen, todo = set(), [t]
        while todo:
            x = todo.pop()
            if x in losses:
                return True
            if x not in seen:
                seen.add(x)
                todo += [o.output for o in graph.ops if o is not op and x in o.inputs]
        return False
    maps = [p.param.name for p in Graph.upstream_ops(op.inputs[1:2])
            if p.param is not None and p.param.trainable and p not in values and not bypasses(p.output)]
    return maps + ([op.param.name] if op.param is not None and op.param.trainable else [])


class _SlotKeys:
    """Each output's pool slots as keys of one softmax row: key (h, t) is position t of the values and logits in
    channel half h (one half without overlap; with it, half 0 is read by the next block's output)."""

    def __init__(self, ratio: int, overlap: bool, positions: int):
        self.ratio, self.halves, self.positions = ratio, 2 if overlap else 1, positions
        self.rows = positions // ratio
        self.visible = np.zeros((self.rows, self.halves * positions), dtype=bool)
        current = (self.halves - 1) * positions
        for i in range(self.rows):
            self.visible[i, current + i * ratio:current + (i + 1) * ratio] = True
            if overlap and i:
                self.visible[i, (i - 1) * ratio:i * ratio] = True

    def lift(self, m: np.ndarray) -> np.ndarray:
        """A position covariance on the keys: the halves are distinct channels (independent)."""
        return np.kron(np.eye(self.halves), m)

    def fold(self, m: np.ndarray) -> np.ndarray:
        """A key covariance on the positions, its halves' mean (each holds half the channels)."""
        t = self.positions
        return sum(m[h * t:(h + 1) * t, h * t:(h + 1) * t] for h in range(self.halves)) / self.halves

    def per_slot(self, m: np.ndarray) -> np.ndarray:
        """A key covariance on the blocks, its mean over the slots and halves (a bias entry's blocks)."""
        starts = [h * self.positions + j for h in range(self.halves) for j in range(self.ratio)]
        blocks = np.arange(self.rows) * self.ratio
        return sum(m[np.ix_(s + blocks, s + blocks)] for s in starts) / len(starts)


def _slot_kurtoses(law, variances: np.ndarray, kappa: float) -> tuple[float, float, float]:
    """The kurtoses of the output, of the weights p_s and of p_s (v_s - out) over ``law``'s keys, for values independent
    across keys of kurtosis ``kappa`` and the keys' relative ``variances`` (claims.WEIGHTED_SUM_FOURTH_MOMENT for fixed
    weights, the variances in the coefficients; claims.SOFTMAX_BACKWARD_SECOND_MOMENT's p_s^2 (1 - 2 p_s + Sum p^2) per
    slot at unit variances), averaged over each row's fixed-seed weight draws (`softmax.softmax_draws`). The gradients'
    are over every key: one no row reads has an exactly zero gradient."""
    from ..claims import WEIGHTED_SUM_FOURTH_MOMENT
    from .softmax import softmax_draws
    fourth = WEIGHTED_SUM_FOURTH_MOMENT.formula
    moments = np.zeros((3, 2))      # (output, weight, logit factor) x (second, fourth moment), summed over the rows
    if law.constant.any():
        raise ValueError("constant keys are not exchangeable with the Gaussian ones: the slots' variances cannot be "
                         "sorted")
    rows = collections.Counter((c, tuple(sorted(variances[seen]))) for c, seen in zip(law.compositions, law.visible))
    for ((gaussian, constant, rms), row_variances), count in rows.items():
        p = softmax_draws(gaussian, rms, constant)
        a = p ** 2 * np.array(row_variances)                    # c^2 for the output's c = p sigma
        a2 = a ** 2
        s2, s4 = a.sum(axis=1), a2.sum(axis=1)
        energy = a * (1 - 2 * p) + p ** 2 * s2[:, None]         # Sum_k c_k^2 for slot s: c = p_s (e_s - p) sigma
        quartic = a2 * ((1 - p) ** 4 - p ** 4) + p ** 4 * s4[:, None]
        moments += count * np.array([[s2.mean(), fourth(s2, s4, kappa).mean()],
                                     [(p ** 2).sum(axis=1).mean(), (p ** 4).sum(axis=1).mean()],
                                     [energy.sum(axis=1).mean(), fourth(energy, quartic, kappa).sum(axis=1).mean()]])
    keys = law.visible.shape[1]
    return tuple(float(n * m4 / m2 ** 2) for n, (m2, m4) in zip((len(law.compositions), keys, keys), moments))


def _shared_input(op, sc, keys: _SlotKeys, logit_rms: float, rows):
    """Ratio of the logit map's gradient energy to the independent score-row baseline's."""
    from ..step_constants import Coupling

    def refuse(why):
        raise UnsupportedFirstStepError("pool", op, f"values and logits of one input: {why}")
    h = shared_map_input(*op.inputs, sc, linear_right=logit_rms == 0)
    if h is None:
        logits = "a fresh Gaussian logit map" if logit_rms != 0 else "a plain linear zero-logit map"
        refuse(f"requires a fresh Gaussian value map and {logits} of one tensor "
               "(their joint law through a shared input or weight is not derived)")
    widths = gaussian_widths(h, sc, refuse)
    counts = keys.visible.reshape(keys.rows, keys.halves, keys.positions).sum(axis=-1)
    layouts = collections.Counter(tuple(int(n) for n in row if n) for row in counts)
    if logit_rms != 0:
        compositions = collections.Counter(rows.law.compositions)
        shared, shared_se, baseline_se = _shared_gram_energy(
            tuple(layouts.items()), widths, logit_rms, tuple(compositions.items()))
        if baseline_se > GRAM_MAX_RELATIVE_SE:
            detail = (f"relative SE {baseline_se:.2%}, limit {GRAM_MAX_RELATIVE_SE:.0%}"
                      if math.isfinite(baseline_se) else f"no resolved relative SE at mean {rows.unit_energy:.3g}")
            refuse(f"Monte Carlo i.i.d. score-row baseline energy is unresolved ({detail})")
        relative_se = math.hypot(shared_se, baseline_se)
        if not math.isfinite(shared_se):
            refuse(f"Monte Carlo conditional Gram energy has no resolved relative SE at mean {shared:.3g}")
        if relative_se > GRAM_MAX_RELATIVE_SE:
            refuse(f"Monte Carlo logit-map energy factor is unresolved "
                   f"(relative SE {relative_se:.2%}, limit {GRAM_MAX_RELATIVE_SE:.0%})")
        factor = shared / rows.unit_energy
        return Coupling(h, factor, factor * relative_se)

    a, b = covariance_moments(widths)
    energy = paired = 0.0
    for layout, count in layouts.items():
        slots = sum(layout)
        diagonal = (slots - 1) / slots ** 2       # both P_ii and tr(P^2) at uniform weights
        energy += count * diagonal
        paired += count * sum((n * diagonal) ** 2 + n * diagonal ** 2 + n * (n - 1) / slots ** 4 for n in layout)
    return Coupling(h, a + b * paired / energy)


def _gram_factor(rng, draws, slots, widths):
    """A factor L of the normalized Gram C = L L^T through the Gaussian chain."""
    root, size = None, slots
    for width in widths:
        # Bartlett's factor of Z Z^T / width, including the rectangular case width < slots.
        rank = min(size, width)
        factor = np.zeros((draws, size, rank))
        row, col = np.tril_indices(size, k=-1, m=rank)
        factor[:, row, col] = rng.standard_normal((draws, len(row)))
        diag = np.arange(rank)
        factor[:, diag, diag] = np.sqrt(rng.chisquare(width - diag, size=(draws, rank)))
        factor /= math.sqrt(width)
        root = factor if root is None else root @ factor
        size = rank
    return root


@functools.cache
def _shared_gram_energy(layouts, widths, logit_rms, compositions) -> tuple[float, float, float]:
    """Mean conditional energy and relative SEs of the two independent streams in its ratio."""
    from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    from .softmax import softmax_draws

    def moments(weighted_draws):
        mean = math.fsum(count * float(draws.mean()) for count, draws in weighted_draws)
        if not math.isfinite(mean) or mean <= 0.0:
            return mean, math.inf
        # Layouts reuse seeds with different draw shapes, so bound their joint SE by the sum of their SEs.
        se = sum(count * float((draws / mean).std(ddof=1)) / math.sqrt(len(draws))
                 for count, draws in weighted_draws if len(draws) > 1)
        return mean, se

    shared, shared_se = moments([(count, np.concatenate(list(_gram_energy_draws(layout, widths, logit_rms))))
                                 for layout, count in layouts])
    _, baseline_se = moments([(count, SOFTMAX_BACKWARD_SECOND_MOMENT.formula(softmax_draws(gaussian, rms, constant)))
                              for (gaussian, constant, rms), count in compositions])
    return shared / sum(count for _, count in layouts), shared_se, baseline_se


def _gram_energy_draws(layout, widths, logit_rms):
    """Batches of shared row energies at one slot layout."""
    rng = np.random.default_rng(1)   # separate from the score-row draws
    slots = sum(layout)
    starts = np.cumsum((0, *layout))
    batch = max(1, min(1024, 2 ** 18 // slots ** 2))

    for start in range(0, GRAM_SAMPLES, batch):
        draws = min(batch, GRAM_SAMPLES - start)
        root = _gram_factor(rng, draws, slots, widths)
        rank = root.shape[-1]
        # Shared upstream maps couple the halves' Grams. Their separate value and logit map rows make C block diagonal.
        factor = np.zeros((draws, slots, len(layout) * rank))
        for i, (lo, hi) in enumerate(zip(starts[:-1], starts[1:])):
            factor[:, lo:hi, i * rank:(i + 1) * rank] = root[:, lo:hi]
        z = (factor @ rng.standard_normal((draws, factor.shape[-1], 1)))[..., 0]
        p = np.exp((z - z.max(axis=1, keepdims=True)) * logit_rms)
        p /= p.sum(axis=1, keepdims=True)
        # L^T P L is a weighted covariance. Shift its origin to the heaviest slot before centering at sharp p.
        centered = factor - factor[np.arange(draws), p.argmax(axis=1), None, :]
        centered -= (p[..., None] * centered).sum(axis=1, keepdims=True)
        covariance = centered.swapaxes(-1, -2) @ (p[..., None] * centered)
        yield (covariance ** 2).sum(axis=(1, 2))


def _sources(t: Tensor) -> set:
    """The graph inputs (itself if it is one) and the parameters' names a tensor is computed from."""
    ops = list(Graph.upstream_ops((t,)))
    return ({x for x in (t, *(i for op in ops for i in op.inputs)) if x.producer is None} |
            {op.param.name for op in ops if op.param is not None})


def _slots(op, step):
    """Each output's pool slots (`blocks`): which value and logit entry each slot copies, which values are not exact
    zeros and which logits are not -inf."""
    from .dependence import copies, gather_constants
    ratio, overlap = step.ctx.size(op.attrs["block"]), op.attrs["overlap"]
    (value_index, _), inserted = copies(lambda xs: blocks(*xs, ratio, None, overlap)[0], step.shapes)
    values = gather_constants([value_index], inserted, step.constants[:1]) != 0
    (_, logit_index), inserted = copies(lambda xs: blocks(*xs, ratio, None, overlap)[1], step.shapes)
    finite = gather_constants([logit_index], inserted, step.constants[1:]) != float("-inf")
    return value_index, values, logit_index, finite


def pool(values, logits, ratio: int, bias=None, overlap: bool = False):
    """Softmax pooling over blocks of ``ratio`` positions, per channel (`Pool`): values, logits (batch, T, *d) ->
    (batch, T // ratio, *d) (the last dim halved with ``overlap``); ``bias``: (ratio, *d) added to the logits. Trailing
    positions of an incomplete block are dropped."""
    import torch
    v, z = blocks(values, logits, ratio, bias, overlap)
    return (torch.softmax(z, dim=2) * v).sum(dim=2)


def blocks(values, logits, ratio: int, bias=None, overlap: bool = False):
    """The values and (biased) logits of each output's pool, (batch, T // ratio, slots, *d): its block's positions,
    with ``overlap`` the previous block's first half-channels (none before the first: values 0, logits -inf)."""
    import torch
    B, T = values.shape[:2]
    blocks = T // ratio
    if not blocks:
        raise ValueError(f"pool: {T} positions hold no block of {ratio} (`assumptions.POOL_KEEPS_A_BLOCK`)")
    shape = (B, blocks, ratio) + tuple(values.shape[2:])
    v = values[:, :blocks * ratio].reshape(shape)
    z = logits[:, :blocks * ratio].reshape(shape)
    if bias is not None:
        z = z + bias
    if overlap:
        half = v.shape[-1] // 2
        prev_v = torch.cat([torch.zeros_like(v[:, :1, ..., :half]), v[:, :-1, ..., :half]], dim=1)
        prev_z = torch.cat([torch.full_like(z[:, :1, ..., :half], float("-inf")), z[:, :-1, ..., :half]], dim=1)
        v = torch.cat([prev_v, v[..., half:]], dim=2)
        z = torch.cat([prev_z, z[..., half:]], dim=2)
    return v, z
