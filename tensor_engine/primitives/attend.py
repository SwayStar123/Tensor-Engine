"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .. import provenance, rules
from ..assumptions import SPREAD_ATTENTION, Coherence, GradientScale
from ..claims import ATTEND_BACKWARD_PROBS, ATTEND_BACKWARD_VALUES, ATTEND_MEAN_PLUS_NOISE
from ..exponents import Mono, mono_max
from ..graph import Graph, Tensor
from .base import Primitive, visible_keys


class Attend(Primitive):
    kind = "attend"
    assumes = (SPREAD_ATTENTION,)           # the average over keys at init
    unit_constant = True

    claims = ("ATTEND_MEAN_PLUS_NOISE", "ATTEND_BACKWARD_PROBS", "ATTEND_BACKWARD_VALUES")   # change: claims.MUL_DELTA

    builders = ("attend",)

    @staticmethod
    def attend(graph: Graph, probs: Tensor, v: Tensor, name: str, keys: Mono | None = None) -> Tensor:
        """Attention-weighted sum of values over key positions (``keys`` of them; default: the keys its probabilities
        are spread over (`Primitive.visible_keys` of their softmax), else the graph's ``seq``); probs broadcast over v's
        trailing dims."""
        if v.dims[:len(probs.dims)] != probs.dims:
            raise ValueError(f"attend: probs dims {probs.dims} must prefix value dims {v.dims}")
        if keys is None:
            keys = visible_keys(probs)
        return graph._op(Attend.kind, (probs, v), v.dims, name, keys=graph.seq if keys is None else keys)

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

    def run(self, op, xs, w, ctx):
        return attend(*xs)

    def predict(self, op, xs, ctx):
        score_rms, mask = ctx.notes[op.inputs[0]]
        return attend_out(ctx.seq_len, score_rms, xs[1][0], xs[1][1], mask=mask)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule, mixed_gaussian
        from ..use_kernels import Uses, equicorrelated
        score_rms, mask = sc.ctx.notes[op.inputs[0]]
        t = sc.seq_len
        value = xs[1].rho if xs[1].rho_across is None else xs[1].rho_across
        across = attend_across(t, score_rms, value, mask)
        probs, v = op.inputs
        d = sc.ctx.numel(v.dims[len(probs.dims):])                   # the value dims dp sums over
        ms_v = xs[1].rms ** 2
        overlap = attend_overlap(t, score_rms, mask) if t > 1 else 0.0
        out = Uses(attend_output_correlation(t, score_rms, sc.uses_of(xs[1]).within, mask), across)

        def backward(g):
            # claims.ATTEND_BACKWARD_PROBS: dp_qk = Sum_c g_qc v_kc, ms = d g ms(v) per entry; claims.ATTEND_BACKWARD_VALUES:
            # dv_k = Sum_q p_qk g_q, ms = (position-averaged Sum_q p_qk^2) g. The values' gradients are correlated across keys
            # (two keys are read by overlapping sets of queries): cov(dv_s, dv_s') = Sum_tt' E[p_ts p_t's'] G_tt'; the
            # probabilities' gradients (towards the scores of the queries and keys) have independent rows and the queries'
            # Jacobians overlap by the rows' weight overlap; the values act on the probabilities as a random map whose fan-in
            # is the keys of every head (`mixed_gaussian`'s anisotropy)
            dprobs = replace(mixed_gaussian(g, d * g.rms ** 2 * ms_v, t * sc.ctx.numel(probs.dims)), uses=Uses(equicorrelated(t, 0.0), 0.0), rho=0.0,
                             rho_across=0.0, share=g.share * overlap, rows_sum_zero=False)
            gu = sc.uses_of(g)
            cov = attend_value_covariance(t, score_rms, gu.within, mask)
            diag = np.sqrt(np.diag(cov))
            denom = diag[:, None] * diag[None, :]
            within = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)
            mean_power = float(np.diag(cov).mean())
            across_v = min(1.0, gu.across / mean_power) if mean_power > 0 else 0.0
            keys = len(cov)
            rho = float((within.sum() - np.trace(within)) / (keys * (keys - 1))) if keys > 1 else 0.0
            return (dprobs, replace(mixed_gaussian(g, mean_power * g.rms ** 2), rho=rho, rho_across=across_v,
                uses=Uses(within, across_v), rows_sum_zero=False))
        return StepRule(backward, rho_across=across, uses=out)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output.dims), name=name)


def attend(p, v):
    """Weighted sum of values over key positions."""
    extra = v.dim() - (p.dim() - 1)
    p = p.reshape(*p.shape, *([1] * extra))
    return (p * v.unsqueeze(1)).sum(2)


@lru_cache(maxsize=None)
def attend_moments(seq_len: int, score_rms: float, mask="causal") -> tuple[np.ndarray, np.ndarray]:
    """Weight energy per query and mean overlap between query rows."""
    if not isinstance(mask, str):
        return mask.moments(seq_len, score_rms)
    from .softmax import mean_sum_p2
    t = np.arange(seq_len)
    if mask == "none":
        return np.full(seq_len, mean_sum_p2(seq_len, score_rms)), np.full((seq_len, seq_len), 1.0 / seq_len)
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    return (np.array([mean_sum_p2(k + 1, score_rms) for k in range(seq_len)]),
            1.0 / (np.maximum(t[:, None], t[None, :]) + 1))


def _rows(seq_len: int, score_rms: float, mask):
    energy, _ = attend_moments(seq_len, round(score_rms, 3), mask)
    visibility = None if isinstance(mask, str) else mask.mask(seq_len)
    rows = []
    for t in range(seq_len):
        allowed = (np.arange(seq_len) <= t if mask == "causal" else np.ones(seq_len, dtype=bool)) \
            if visibility is None else visibility[t]
        keys = int(allowed.sum())
        if not isinstance(mask, str) and mask.sink is not None:
            from .sink_softmax import visible_weight_moments
            _, mean, pair = visible_weight_moments(keys, score_rms, mask.sink)
        else:
            if keys == 0:
                raise ValueError("attention visibility has an empty row without a sink")
            mean = 1.0 / keys
            pair = (1.0 - energy[t]) / (keys * (keys - 1)) if keys > 1 else 0.0
        rows.append((allowed, energy[t] / keys if keys else 0.0, mean, pair))
    return rows


def attend_output_correlation(seq_len, score_rms, value_corr, mask="causal"):
    rows = _rows(seq_len, score_rms, mask)
    pbar = np.array([allowed * mean for allowed, _, mean, _ in rows], dtype=float)
    cov = pbar @ value_corr @ pbar.T
    for t, (allowed, e2, _, e11) in enumerate(rows):
        c = value_corr[np.ix_(allowed, allowed)]
        cov[t, t] = e2 * np.trace(c) + e11 * (c.sum() - np.trace(c))
    d = np.sqrt(np.diag(cov))
    denom = d[:, None] * d[None, :]
    return np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)


def attend_value_covariance(seq_len, score_rms, query_corr, mask="causal"):
    rows = _rows(seq_len, score_rms, mask)
    pbar = np.array([allowed * mean for allowed, _, mean, _ in rows], dtype=float)
    cov = pbar.T @ (query_corr - np.diag(np.diag(query_corr))) @ pbar
    for t, (allowed, e2, _, e11) in enumerate(rows):
        block = np.outer(allowed, allowed).astype(float)
        cov += (e2 - e11) * np.diag(allowed.astype(float)) * query_corr[t, t] + e11 * block * query_corr[t, t]
    return cov


def attend_overlap(seq_len, score_rms, mask="causal"):
    energy, overlap = attend_moments(seq_len, round(score_rms, 3), mask)
    denom = np.sqrt(energy[:, None] * energy[None, :])
    cos = np.divide(overlap, denom, out=np.zeros_like(overlap), where=denom > 0)
    return float((cos.sum() - np.trace(cos)) / (seq_len * (seq_len - 1))) if seq_len > 1 else 0.0


def _visible_mass_moments(seq_len, score_rms, mask):
    rows = _rows(seq_len, score_rms, mask)
    counts = np.array([allowed.sum() for allowed, _, _, _ in rows])
    mean = np.array([count * row[2] for count, row in zip(counts, rows)])
    second = np.array([count * row[1] + count * (count - 1) * row[3] for count, row in zip(counts, rows)])
    joint = np.outer(mean, mean)
    np.fill_diagonal(joint, second)
    return mean, joint


def attend_out(seq_len, score_rms, value_rms, value_rho, mask="causal"):
    energy, overlap = attend_moments(seq_len, round(score_rms, 3), mask)
    _, mass_joint = _visible_mass_moments(seq_len, round(score_rms, 3), mask)
    power = (1 - value_rho) * energy + value_rho * np.diag(mass_joint)
    covariance = (1 - value_rho) * overlap + value_rho * mass_joint
    denom = np.sqrt(power[:, None] * power[None, :])
    # A deterministic zero row has zero correlation, including with itself.
    cos = np.divide(covariance, denom, out=np.zeros_like(overlap), where=denom > 0)
    rho = float((cos.sum() - np.trace(cos)) / (seq_len * (seq_len - 1))) if seq_len > 1 else 1.0
    if seq_len == 1 and power[0] == 0:
        rho = 0.0
    return value_rms * math.sqrt(float(power.mean())), rho


def attend_across(seq_len, score_rms, value_rho, mask="causal"):
    energy, _ = attend_moments(seq_len, round(score_rms, 3), mask)
    mass_mean, mass_joint = _visible_mass_moments(seq_len, round(score_rms, 3), mask)
    power = (1 - value_rho) * energy + value_rho * np.diag(mass_joint)
    denom = np.sqrt(power[:, None] * power[None, :])
    covariance = value_rho * np.outer(mass_mean, mass_mean)
    correlation = np.divide(covariance, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(correlation.mean())
