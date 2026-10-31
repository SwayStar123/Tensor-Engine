"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import provenance, rules
from ..assumptions import ALIGNED_HEAD_CHANGE, SPREAD_ATTENTION, Coherence, GradientScale
from ..capture import averaged
from ..claims import ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, ATTEND_MEAN_PLUS_NOISE
from ..exponents import Mono, mono_max
from ..graph import Graph, Tensor, total_size
from ..lipschitz import OpBound, least
from .base import Primitive, RegimeRead, UnsupportedFirstStepError, count_attrs, finite_keys, first_step_keys, visible_keys
from .softmax import first_step_visibility


class Attend(Primitive):
    kind = "attend"
    assumes = (SPREAD_ATTENTION,)           # the average over keys at init
    unit_constant = True

    claims = ("ATTEND_MEAN_PLUS_NOISE", "ATTEND_BACKWARD_PROBS", "ATTEND_BACKWARD_VALUES")   # change: claims.MUL_DELTA

    builders = ("attend",)

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    def declared_regime_reads(self, op):
        # covers only scores that are a contraction behind a softmax; other score producers are not read
        softmax = op.inputs[0].producer
        if softmax is None or softmax.kind != "softmax":
            return ()
        scores = softmax.inputs[0]
        contract = scores.producer
        if contract is None or contract.kind != "contract":
            return ()
        contracted, retained = total_size(contract.attrs["over"]), total_size(scores.dims)
        if not any(power > 0 and retained.get(axis) == 0 for axis, power in contracted.powers):
            return ()       # no ray grows the contracted size while the retained (head) axes stay fixed
        return (RegimeRead(None, "head-specific score part", False, assumes=(ALIGNED_HEAD_CHANGE,),
                           ratio_of=scores, diagnostic=True),)

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        from ..copies import bilinear_centered
        return bilinear_centered(self, op, xs, g, p, factor, a, sym)

    @staticmethod
    def attend(graph: Graph, probs: Tensor, v: Tensor, name: str, keys: Mono | None = None,
               key_count=None) -> Tensor:
        """Attention-weighted sum of values over key positions (``keys`` of them; default: the keys its probabilities
        are spread over (`Primitive.visible_keys` of their softmax), else the graph's ``seq``); probs broadcast over v's
        trailing dims."""
        if v.dims[:len(probs.dims)] != probs.dims:
            raise ValueError(f"attend: probs dims {probs.dims} must prefix value dims {v.dims}")
        if keys is None:
            keys = visible_keys(probs)
        return graph._op(Attend.kind, (probs, v), v.dims, name, keys=graph.seq if keys is None else keys,
                         **count_attrs(key_count))

    def capture_law(self, op, laws, scales):
        return averaged(laws[1])             # an average of the values over the keys

    def capture_inputs(self, op, laws, scales):
        return (1,)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        # At init the weights (scale xs[0]) are spread over the T keys; how much the average shrinks
        # depends on how independent the values (scale xs[1]) are: T^beta effectively independent ones,
        # i.e. a common part of relative size T^-beta/2 (claims.ATTEND_MEAN_PLUS_NOISE).
        keys = op.attrs["keys"]
        common = -rules._effective_count(keys, ctx.assumptions.value_independence) / 2
        return rules._prune(ATTEND_MEAN_PLUS_NOISE.exponent(size=keys, weight=xs[0], mean=xs[1] + common,
                                                            noise=xs[1]))

    def delta(self, op, xs, dxs, p, ctx):
        # Learned changes of the weights (or of the values) are aligned with what is attended to, so they add
        # coherently over keys.
        gain = rules.aligned_gain(op.attrs["keys"], ctx.assumptions.activation_alignment)
        return rules._product_delta(xs[0], dxs[0], xs[1], dxs[1], gain)

    def backward(self, op, xs, g, p, factor, a):
        probs, v = op.inputs
        training = a.gradient_scale == GradientScale.TRAINING
        # d(probs) sums g * v over v's trailing dims (claims.ATTEND_BACKWARD_PROBS): aligned in training, else
        # independent terms
        summed = v.size - probs.size
        v_common = -rules._effective_count(summed, Coherence.ALIGNED if training else Coherence.INDEPENDENT) / 2
        d_probs = ATTEND_BACKWARD_PROBS.exponent(grad=g, count=summed, mean=xs[1] + v_common, noise=xs[1])
        # d(v) sums weight * g over the queries attending to it (claims.ATTEND_BACKWARD_VALUES): aligned in
        # training, else a common part of relative size T^-beta/2 (value_independence)
        keys = op.attrs["keys"]
        g_common = -rules._effective_count(keys, Coherence.ALIGNED if training else a.value_independence) / 2
        d_values = ATTEND_BACKWARD_VALUES.exponent(weight=xs[0], count=keys, mean=g + g_common, noise=g)
        return [mono_max(d_probs), mono_max(d_values)]

    def homogeneous(self, op):
        return (1,)  # sum_k p_k v_k: linear in the values

    def carried(self, op):
        return op.inputs[1:]                # mixes the values' coordinates over positions

    # ----- structural zeros: d probs = g . v, d v = p^T g; P is never zero -----------------------------------------
    def forward_zero(self, op, z, pz):
        return z[1]

    def backward_zero(self, op, z, pz):
        return [z[1], False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return (d[0] and not z1[1]) or d[1]                     # dP v1 + P0 dv

    def init_parity(self, op, xs, sweep):
        return provenance.par_mul(xs[0], xs[1])

    def lipschitz(self, op, xs, weight, ctx):
        # per query and head h, ||sum_k p_kh u_kh|| <= ||p_.h||_1 max_k ||u_kh|| (u: a value or its change), and
        # sum_h max_k ||u_kh||^2 <= H max_k ||u_k||^2: RMS at most sqrt(H) ||p|| RMS(u); entrywise at most ||p|| max |u|.
        # dout = dp v + p' dv
        p, v = xs
        heads = ctx.numel(op.inputs[0].dims)
        mass, values = p.size_in("keys_l1"), least(math.sqrt(heads) * v.size_in("rms"), v.size_in("max"))
        return OpBound(("keys_l1", "rms"), (values, math.sqrt(heads) * mass), mass * values,
                       also={"max": mass * v.size_in("max")})

    def constants(self, op, step):
        import torch
        p, v = _factors(step)
        return torch.where((p & v).any(2), float("nan"), 0.0).to(torch.float64)

    def demand(self, op, step, out):
        # out = sum over keys of p v: a weight is read where its value is not an exact zero and v.v. (a masked key's
        # weight is exactly zero)
        from .dependence import summed_product
        dp, dv = summed_product(out, *_factors(step), (2,))
        return [dp.reshape(step.shapes[0]), dv.squeeze(1)], None

    def run(self, op, xs, w, ctx):
        return attend(*xs)

    def predict(self, op, xs, ctx):
        score_rms, mask = ctx.notes[op.inputs[0]]
        return attend_out(ctx.seq_len, finite_keys(op, ctx), score_rms, xs[1][0], xs[1][1], mask)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule, mixed_gaussian
        from ..use_kernels import Uses
        score_rms, mask = sc.ctx.notes[op.inputs[0]]
        t = sc.extent(xs[0])                                            # the queries
        keys = first_step_keys(op, sc, xs[1])
        visible = first_step_visibility(op, mask, t, keys, sc.seq_len)
        value = xs[1].rho if xs[1].rho_across is None else xs[1].rho_across
        across = attend_across(visible, score_rms, value)
        probs, v = op.inputs
        d = sc.ctx.numel(v.dims[len(probs.dims):])                   # the value dims dp sums over
        ms_v = xs[1].rms ** 2
        overlap = attend_overlap(visible, score_rms)
        out = Uses(attend_output_correlation(visible, score_rms, sc.uses_of(xs[1]).within), across)

        value_uses = sc.uses_of(xs[1])
        value_across = float(np.diag(value_uses.across_matrix).mean())

        def backward(g):
            # dv_s = Sum_t p_ts g_t: its covariance is P^T G P on the source axis, and so is that of the loss kernel;
            # dprobs_ts = g_t . v_s has g's correlation over the query rows (times the values' between sequences) and the
            # values' over the keys (`softmax.ScoreRows` reads both)
            if g.loss_kernel is None:
                raise UnsupportedFirstStepError(op.kind, op, "its gradient carries no loss kernel to transport")
            gu = sc.uses_of(g)
            rows = Uses(gu.within, gu.across_matrix * value_across)
            # the map V's input per query is its probs row: the keys (per head)
            dprobs = replace(
                mixed_gaussian(g, d * g.rms ** 2 * ms_v, keys * sc.ctx.numel(probs.dims)),
                uses=rows, rho=rows.mean, rho_across=rows.across_mean, share=g.share * overlap, key_uses=value_uses.within)
            raw = attend_value_covariance(visible, score_rms, gu.within)
            scale = float(np.diag(raw).mean())
            if scale <= 0:
                raise UnsupportedFirstStepError(op.kind, op, "a value gradient with no energy carries no covariance")
            values = Uses(raw / scale, attend_between_sequence_covariance(visible, gu.across_matrix) / scale)
            return (dprobs, replace(
                mixed_gaussian(g, scale * g.rms ** 2), rho=values.mean, rho_across=values.across_mean, uses=values,
                positions=keys, loss_kernel=_transport_uses(g.loss_kernel, visible, score_rms, scale)))
        return StepRule(backward, rho_across=across, uses=out, positions=t)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output), name=name)


def _factors(step):
    """The nonzero masks of the weights and values laid out as `attend` multiplies them."""
    p, v = step.nonzero(0), step.nonzero(1)
    return p.reshape(*p.shape, *[1] * (v.dim() - (p.dim() - 1))), v.unsqueeze(1)


def attend(p, v):
    """Weighted sum of values over key positions."""
    extra = v.dim() - (p.dim() - 1)
    p = p.reshape(*p.shape, *([1] * extra))
    return (p * v.unsqueeze(1)).sum(2)


def weight_moments(visible: np.ndarray, score_rms: float, sink: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(S_t, M_tt') for i.i.d. Gaussian scores over each query row's ``visible`` keys (and a sink slot of logit ``sink``):
    S_t = E Sum_k p_tk^2, M_tt' = Sum over shared keys of the mean weights (independent rows)."""
    from .sink_softmax import mean_visible_weight_energy
    from .softmax import mean_sum_p2
    m = visible.astype(float)
    n = visible.sum(axis=1)
    energy = np.array([0.0 if c == 0 else mean_sum_p2(int(c), score_rms) if sink is None
                       else mean_visible_weight_energy(int(c), score_rms, sink) for c in n])
    slots = n + (sink is not None)
    return energy, np.divide(m @ m.T, np.outer(slots, slots), out=np.zeros((len(m), len(m))), where=np.outer(n, n) > 0)


@lru_cache(maxsize=None)
def attend_moments(queries: int, keys: int, score_rms: float, mask) -> tuple[np.ndarray, np.ndarray]:
    """`weight_moments` under ``mask`` (a `keymask.Visibility`) at an extent."""
    return weight_moments(mask.mask(queries, keys), score_rms, mask.sink)


def _rows(visible: np.ndarray, score_rms: float):
    """(visible keys, E p^2 and E p p' of a visible pair) of each query row, and the matrix of visible keys."""
    energy, _ = weight_moments(visible, round(score_rms, 3))
    n = visible.sum(axis=1)
    e11 = np.divide(1.0 - energy, n * (n - 1), out=np.zeros(len(n)), where=n > 1)
    return visible.astype(float), energy / n, e11, n


def attend_output_correlation(visible, score_rms, value_corr):
    allowed, e2, e11, n = _rows(visible, score_rms)
    pbar = allowed / n[:, None]
    cov = pbar @ value_corr @ pbar.T
    for t in range(len(allowed)):
        c = value_corr[np.ix_(allowed[t] > 0, allowed[t] > 0)]
        cov[t, t] = e2[t] * np.trace(c) + e11[t] * (c.sum() - np.trace(c))
    d = np.sqrt(np.diag(cov))
    return cov / d[:, None] / d[None, :]


def attend_value_covariance(visible, score_rms, query_corr):
    """Covariance on the source keys of Sum_t p_ts g_t for query signals g with correlation ``query_corr``: the rows' mean
    weights carry the cross-row terms, a row's own second moments (E p^2, E p p') its variance; a key no row sees has none."""
    allowed, e2, e11, n = _rows(visible, score_rms)
    pbar = allowed / n[:, None]
    variance = np.diag(query_corr)
    return (pbar.T @ (query_corr - np.diag(variance)) @ pbar + np.diag(((e2 - e11) * variance) @ allowed)
            + allowed.T @ (allowed * (e11 * variance)[:, None]))


def attend_between_sequence_covariance(visible, query_corr):
    """Covariance on source positions for two sequences, whose independently drawn weights have their row means."""
    allowed = visible.astype(float)
    pbar = allowed / allowed.sum(axis=1)[:, None]
    return pbar.T @ np.asarray(query_corr) @ pbar


def _transport_uses(uses, visible, score_rms, scale):
    """Push a query-axis covariance through the attention Jacobian, over the signals' mean source variance ``scale``."""
    from ..use_kernels import Uses
    within = attend_value_covariance(visible, score_rms, uses.within)
    across = attend_between_sequence_covariance(visible, uses.across_matrix)
    return Uses(within / scale, across / scale)


def attend_overlap(visible, score_rms):
    energy, overlap = weight_moments(visible, round(score_rms, 3))
    cos = overlap / np.sqrt(energy[:, None] * energy[None, :])
    t = len(cos)
    return float((cos.sum() - np.trace(cos)) / (t * (t - 1))) if t > 1 else 0.0


def attend_out(queries, keys, score_rms, value_rms, value_rho, mask):
    energy, overlap = attend_moments(queries, keys, round(score_rms, 3), mask)
    power = (1 - value_rho) * energy + value_rho
    cos = ((1 - value_rho) * overlap + value_rho) / np.sqrt(power[:, None] * power[None, :])
    rho = float((cos.sum() - np.trace(cos)) / (queries * (queries - 1))) if queries > 1 else 1.0
    return value_rms * math.sqrt(float(power.mean())), rho


def attend_across(visible, score_rms, value_rho):
    energy, _ = weight_moments(visible, round(score_rms, 3))
    power = (1 - value_rho) * energy + value_rho
    return float((value_rho / np.sqrt(power[:, None] * power[None, :])).mean())
