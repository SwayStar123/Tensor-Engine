"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import provenance, rules
from ..assumptions import ALIGNED_HEAD_CHANGE, SPREAD_ATTENTION, TRAINED_GAIN_READING, Coherence, GradientScale
from ..capture import averaged
from ..claims import ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, ATTEND_MEAN_PLUS_NOISE
from ..exponents import Mono, mono_max
from ..graph import Graph, Tensor, total_size
from ..lipschitz import OpBound, least
from .base import (Accumulation, Primitive, RegimeRead, Sums, UnsupportedFirstStepError, count_attrs, finite_keys,
                   require_square_first_step, visible_keys)
from .softmax import visibility


class Attend(Primitive):
    kind = "attend"
    sums = Sums.DECLARED
    assumes = (SPREAD_ATTENTION,)           # the average over keys at init
    unit_constant = True

    claims = ("ATTEND_MEAN_PLUS_NOISE", "ATTEND_BACKWARD_PROBS", "ATTEND_BACKWARD_VALUES")   # change: claims.MUL_DELTA

    builders = ("attend",)

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    def regime_reads(self, op):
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

    def sum_rule(self, op, d):
        """Trained readings: the values weighted over the keys; backward, a value's gradient over the queries (the
        graph's positions, `Graph.seq`) and the weights' gradient over the value dims."""
        probs, v = op.inputs
        out, trained = op.output.name, (TRAINED_GAIN_READING,)
        sums = [Accumulation("values", op.attrs["keys"], d.trained(out) - d.trained(probs.name) - d.trained(v.name),
                             trained, True)]
        g = d.grad.get(out)
        if g is not None and d.grad.get(v.name) is not None:
            sums.append(Accumulation("value gradient", d.graph.seq, d.grad[v.name] - d.trained(probs.name) - g,
                                     trained, True))
        if g is not None and d.grad.get(probs.name) is not None:
            sums.append(Accumulation("probability gradient", v.size - probs.size,
                                     d.grad[probs.name] - g - d.trained(v.name), trained, True))
        return tuple(sums)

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
        keys = finite_keys(op, ctx)
        return attend_out(ctx.seq_len, score_rms, xs[1][0], xs[1][1], mask=mask, key_count=keys)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule, mixed_gaussian
        from ..use_kernels import Uses
        score_rms, mask = sc.ctx.notes[op.inputs[0]]
        t = sc.seq_len
        require_square_first_step(op, finite_keys(op, sc.ctx), t)
        value = xs[1].rho if xs[1].rho_across is None else xs[1].rho_across
        across = attend_across(t, score_rms, value, mask)
        probs, v = op.inputs
        d = sc.ctx.numel(v.dims[len(probs.dims):])                   # the value dims dp sums over
        ms_v = xs[1].rms ** 2
        overlap = attend_overlap(t, score_rms, mask) if t > 1 else 0.0
        out = Uses(attend_output_correlation(t, score_rms, sc.uses_of(xs[1]).within, mask), across)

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
            dprobs = replace(
                mixed_gaussian(g, d * g.rms ** 2 * ms_v, t * sc.ctx.numel(probs.dims)),
                uses=rows, rho=rows.mean, rho_across=rows.across_mean, share=g.share * overlap, key_uses=value_uses.within)
            raw = attend_value_covariance(t, score_rms, gu.within, mask)
            scale = float(np.diag(raw).mean())
            values = Uses(raw / max(scale, 1e-12),
                          attend_between_sequence_covariance(t, gu.across_matrix, mask) / max(scale, 1e-12))
            return (dprobs, replace(
                mixed_gaussian(g, scale * g.rms ** 2), rho=values.mean, rho_across=values.across_mean, uses=values,
                loss_kernel=_transport_uses(g.loss_kernel, t, score_rms, mask, scale)))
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


@lru_cache(maxsize=None)
def attend_moments(seq_len: int, score_rms: float, mask="causal",
                   key_count: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weight energy per query and mean overlap between query rows."""
    if not isinstance(mask, str):
        return mask.moments(seq_len, score_rms, key_count)
    from .softmax import mean_sum_p2
    key_count = seq_len if key_count is None else key_count
    t = np.arange(seq_len)
    if mask == "none":
        return (np.full(seq_len, mean_sum_p2(key_count, score_rms)),
                np.full((seq_len, seq_len), 1.0 / key_count))
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    visible = np.minimum(t + 1, key_count)
    return (np.array([mean_sum_p2(int(k), score_rms) for k in visible]),
            1.0 / np.minimum(np.maximum(t[:, None], t[None, :]) + 1, key_count))


def _rows(seq_len: int, score_rms: float, mask: str):
    """(visible keys, E p^2 and E p p' of a visible pair) of each query row, and the matrix of visible keys."""
    energy, _ = attend_moments(seq_len, round(score_rms, 3), mask)
    allowed = visibility(seq_len, mask)
    keys = allowed.sum(axis=1)
    e11 = np.divide(1.0 - energy, keys * (keys - 1), out=np.zeros(seq_len), where=keys > 1)
    return allowed.astype(float), energy / keys, e11, keys


def attend_output_correlation(seq_len, score_rms, value_corr, mask="causal"):
    allowed, e2, e11, keys = _rows(seq_len, score_rms, mask)
    pbar = allowed / keys[:, None]
    cov = pbar @ value_corr @ pbar.T
    for t in range(seq_len):
        c = value_corr[np.ix_(allowed[t] > 0, allowed[t] > 0)]
        cov[t, t] = e2[t] * np.trace(c) + e11[t] * (c.sum() - np.trace(c))
    d = np.sqrt(np.diag(cov))
    return cov / d[:, None] / d[None, :]


def attend_value_covariance(seq_len, score_rms, query_corr, mask="causal"):
    """Covariance on the source keys of Sum_t p_ts g_t for query signals g with correlation ``query_corr``: the rows' mean
    weights carry the cross-row terms, a row's own second moments (E p^2, E p p') its variance."""
    allowed, e2, e11, keys = _rows(seq_len, score_rms, mask)
    pbar = allowed / keys[:, None]
    variance = np.diag(query_corr)
    return (pbar.T @ (query_corr - np.diag(variance)) @ pbar + np.diag(((e2 - e11) * variance) @ allowed)
            + allowed.T @ (allowed * (e11 * variance)[:, None]))


def attend_between_sequence_covariance(seq_len, query_corr, mask="causal"):
    """Covariance on source positions for two sequences, whose independently drawn weights have their row means."""
    allowed = visibility(seq_len, mask).astype(float)
    pbar = allowed / allowed.sum(axis=1)[:, None]
    return pbar.T @ np.asarray(query_corr) @ pbar


def _transport_uses(uses, seq_len, score_rms, mask, scale):
    """Push a query-axis covariance through the attention Jacobian, over the signals' mean source variance ``scale``."""
    from ..use_kernels import Uses
    within = attend_value_covariance(seq_len, score_rms, uses.within, mask)
    across = attend_between_sequence_covariance(seq_len, uses.across_matrix, mask)
    return Uses(within / scale, across / scale)


def attend_overlap(seq_len, score_rms, mask="causal"):
    energy, overlap = attend_moments(seq_len, round(score_rms, 3), mask)
    cos = overlap / np.sqrt(energy[:, None] * energy[None, :])
    return float((cos.sum() - np.trace(cos)) / (seq_len * (seq_len - 1))) if seq_len > 1 else 0.0


def attend_out(seq_len, score_rms, value_rms, value_rho, mask="causal", key_count=None):
    energy, overlap = attend_moments(seq_len, round(score_rms, 3), mask, key_count)
    power = (1 - value_rho) * energy + value_rho
    cos = ((1 - value_rho) * overlap + value_rho) / np.sqrt(power[:, None] * power[None, :])
    rho = float((cos.sum() - np.trace(cos)) / (seq_len * (seq_len - 1))) if seq_len > 1 else 1.0
    return value_rms * math.sqrt(float(power.mean())), rho


def attend_across(seq_len, score_rms, value_rho, mask="causal"):
    energy, _ = attend_moments(seq_len, round(score_rms, 3), mask)
    power = (1 - value_rho) * energy + value_rho
    return float((value_rho / np.sqrt(power[:, None] * power[None, :])).mean())
