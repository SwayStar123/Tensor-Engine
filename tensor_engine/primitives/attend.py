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
from ..regime import ScaleComparison, ScaleComponent
from .base import Primitive, RelativeRegimeRead, count_attrs, finite_keys, visible_keys


class Attend(Primitive):
    kind = "attend"
    assumes = (SPREAD_ATTENTION,)
    unit_constant = True

    claims = ("ATTEND_MEAN_PLUS_NOISE", "ATTEND_BACKWARD_PROBS", "ATTEND_BACKWARD_VALUES")   # change: claims.MUL_DELTA

    builders = ("attend",)

    def regime_reads(self, op):
        softmax = op.inputs[0].producer
        if softmax is None or softmax.kind != "softmax":
            return ()
        scores = softmax.inputs[0]
        contract = scores.producer
        if contract is None or contract.kind != "contract":
            return ()
        contracted = total_size(contract.attrs["over"])
        if not any(power > 0 for _, power in contracted.powers):
            return ()
        retained = total_size(scores.dims)
        if any(power > 0 and retained.get(axis) > 0 for axis, power in contracted.powers):
            return ()
        comparison = ScaleComparison(scores, ScaleComponent.INITIAL, ScaleComponent.TRAINED)
        return (RelativeRegimeRead(comparison, "head-specific score part", False,
                                   assumes=(ALIGNED_HEAD_CHANGE,), diagnostic=True),)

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

    def run(self, op, xs, w, ctx):
        return attend(*xs)

    def predict(self, op, xs, ctx):
        score_rms, mask = ctx.notes[op.inputs[0]]
        keys = finite_keys(op, ctx, ctx.seq_len)
        return attend_out(ctx.seq_len, score_rms, xs[1][0], xs[1][1], mask=mask, key_count=keys)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from .softmax import softmax_forward_energy
        from ..step_constants import StepRule, mixed_gaussian
        from ..use_kernels import Uses, equicorrelated
        score_rms, mask = sc.ctx.notes[op.inputs[0]]
        t = sc.seq_len
        keys = finite_keys(op, sc.ctx, t)
        energy = softmax_forward_energy(t, score_rms, mask, keys)
        value = xs[1].rho if xs[1].rho_across is None else xs[1].rho_across
        across = attend_across(t, score_rms, value, mask, keys)
        probs, v = op.inputs
        d = sc.ctx.numel(v.dims[len(probs.dims):])                   # the value dims dp sums over
        ms_v = xs[1].rms ** 2
        graded = isinstance(mask, str)                               # the correlations need the keys' weights
        overlap = attend_overlap(t, score_rms, mask, keys) if graded and t > 1 else 0.0
        out = Uses(attend_output_correlation(t, score_rms, sc.uses_of(xs[1], keys).within, mask, keys),
                   across) if graded else None

        def backward(g):
            # claims.ATTEND_BACKWARD_PROBS: dp_qk = Sum_c g_qc v_kc, ms = d g ms(v) per entry; claims.ATTEND_BACKWARD_VALUES:
            # dv_k = Sum_q p_qk g_q, ms = (position-averaged Sum_q p_qk^2) g. The values' gradients are correlated across keys
            # (two keys are read by overlapping sets of queries): cov(dv_s, dv_s') = Sum_tt' E[p_ts p_t's'] G_tt'; the
            # probabilities' gradients (towards the scores of the queries and keys) have independent rows and the queries'
            # Jacobians overlap by the rows' weight overlap; the values act on the probabilities as a random map whose fan-in
            # is the keys of every head (`mixed_gaussian`'s anisotropy)
            dprobs = replace(
                mixed_gaussian(g, d * g.rms ** 2 * ms_v, keys * sc.ctx.numel(probs.dims)),
                uses=Uses(equicorrelated(t, 0.0), 0.0), rho=0.0, rho_across=0.0,
                share=g.share * overlap, rows_sum_zero=False)
            if not graded:
                return (dprobs, mixed_gaussian(g, energy * g.rms ** 2))
            gu = sc.uses_of(g)
            cov = attend_value_covariance(t, score_rms, gu.within, mask, keys)
            diag = np.sqrt(np.diag(cov))
            within = cov / diag[:, None] / diag[None, :]
            across_v = min(1.0, gu.across / max(float(np.diag(cov).mean()), 1e-12))
            return (dprobs, replace(mixed_gaussian(g, float(np.diag(cov).mean()) * g.rms ** 2), rho=float(
                (within.sum() - np.trace(within)) / (keys * (keys - 1)) if keys > 1 else 0.0), rho_across=across_v,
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
def attend_moments(seq_len: int, score_rms: float, mask="causal",
                   key_count: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weight energy per query and mean overlap between query rows."""
    if not isinstance(mask, str):
        return mask.moments(seq_len, score_rms)
    from .softmax import mean_sum_p2
    key_count = seq_len if key_count is None else key_count
    t = np.arange(seq_len)
    if mask == "none":
        return (np.full(seq_len, mean_sum_p2(key_count, score_rms)),
                np.full((seq_len, seq_len), 1.0 / key_count))
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    return (np.array([mean_sum_p2(k + 1, score_rms) for k in range(seq_len)]),
            1.0 / (np.maximum(t[:, None], t[None, :]) + 1))


def _rows(seq_len: int, score_rms: float, mask, key_count: int | None = None):
    if not isinstance(mask, str):
        raise NotImplementedError("attention correlations for a key restriction other than causal / none")
    key_count = seq_len if key_count is None else key_count
    energy, _ = attend_moments(seq_len, round(score_rms, 3), mask, key_count)
    rows = []
    for t in range(seq_len):
        allowed = np.arange(key_count) <= t if mask == "causal" else np.ones(key_count, dtype=bool)
        keys = int(allowed.sum())
        rows.append((allowed, energy[t] / keys,
                     (1.0 - energy[t]) / (keys * (keys - 1)) if keys > 1 else 0.0, keys))
    return rows


def attend_output_correlation(seq_len, score_rms, value_corr, mask="causal", key_count=None):
    rows = _rows(seq_len, score_rms, mask, key_count)
    pbar = np.array([allowed / keys for allowed, _, _, keys in rows], dtype=float)
    cov = pbar @ value_corr @ pbar.T
    for t, (allowed, e2, e11, _) in enumerate(rows):
        c = value_corr[np.ix_(allowed, allowed)]
        cov[t, t] = e2 * np.trace(c) + e11 * (c.sum() - np.trace(c))
    d = np.sqrt(np.diag(cov))
    return cov / d[:, None] / d[None, :]


def attend_value_covariance(seq_len, score_rms, query_corr, mask="causal", key_count=None):
    rows = _rows(seq_len, score_rms, mask, key_count)
    pbar = np.array([allowed / keys for allowed, _, _, keys in rows], dtype=float)
    cov = pbar.T @ (query_corr - np.diag(np.diag(query_corr))) @ pbar
    for t, (allowed, e2, e11, _) in enumerate(rows):
        block = np.outer(allowed, allowed).astype(float)
        cov += (e2 - e11) * np.diag(allowed.astype(float)) * query_corr[t, t] + e11 * block * query_corr[t, t]
    return cov


def attend_overlap(seq_len, score_rms, mask="causal", key_count=None):
    energy, overlap = attend_moments(seq_len, round(score_rms, 3), mask, key_count)
    cos = overlap / np.sqrt(energy[:, None] * energy[None, :])
    return float((cos.sum() - np.trace(cos)) / (seq_len * (seq_len - 1))) if seq_len > 1 else 0.0


def attend_out(seq_len, score_rms, value_rms, value_rho, mask="causal", key_count=None):
    energy, overlap = attend_moments(seq_len, round(score_rms, 3), mask, key_count)
    power = (1 - value_rho) * energy + value_rho
    cos = ((1 - value_rho) * overlap + value_rho) / np.sqrt(power[:, None] * power[None, :])
    rho = float((cos.sum() - np.trace(cos)) / (seq_len * (seq_len - 1))) if seq_len > 1 else 1.0
    return value_rms * math.sqrt(float(power.mean())), rho


def attend_across(seq_len, score_rms, value_rho, mask="causal", key_count=None):
    energy, _ = attend_moments(seq_len, round(score_rms, 3), mask, key_count)
    power = (1 - value_rho) * energy + value_rho
    return float((value_rho / np.sqrt(power[:, None] * power[None, :])).mean())
