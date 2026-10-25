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
from .base import Primitive, RegimeRead, count_attrs, finite_keys, visible_keys


class Attend(Primitive):
    kind = "attend"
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
            # dv covariance is P^T G P on the source-key axis; dprobs preserves query rows.
            dprobs = replace(
                mixed_gaussian(g, d * g.rms ** 2 * ms_v, keys * sc.ctx.numel(probs.dims)),
                uses=Uses(equicorrelated(t, 0.0), 0.0), rho=0.0, rho_across=0.0,
                share=g.share * overlap, rows_sum_zero=False)
            if not graded or (mask == "causal" and keys != t):
                raise NotImplementedError(
                    "first-step attention with nonuniform source-key query mass needs cross-position "
                    "between-sequence covariance and source-axis loss/Jacobian transport")
            gu = sc.uses_of(g, t)
            cov = attend_value_covariance(t, score_rms, gu.within, mask, keys)
            mean_diag = float(np.diag(cov).mean())
            within = cov / max(mean_diag, 1e-12)
            across_v = gu.across / max(mean_diag, 1e-12)
            return (dprobs, replace(mixed_gaussian(g, mean_diag * g.rms ** 2), rho=float(
                (within.sum() - np.trace(within)) / (keys * (keys - 1)) if keys > 1 else 0.0), rho_across=across_v,
                uses=Uses(within, across_v), rows_sum_zero=False, positions=keys))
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


def _rows(seq_len: int, score_rms: float, mask, key_count: int | None = None):
    key_count = seq_len if key_count is None else key_count
    energy, _ = attend_moments(seq_len, round(score_rms, 3), mask, key_count)
    visibility = None if isinstance(mask, str) else mask.mask(seq_len, key_count)
    rows = []
    for t in range(seq_len):
        allowed = (visibility[t] if visibility is not None else
                   np.arange(key_count) <= t if mask == "causal" else np.ones(key_count, dtype=bool))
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
