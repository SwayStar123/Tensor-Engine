"""attend: the attention-weighted sum of values over the key positions (probs broadcast over v's trailing dims)."""
from __future__ import annotations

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
        from .. import torch_ops
        return torch_ops.attend(*xs)

    def predict(self, op, xs, ctx):
        from ..constants import attend_out
        score_rms, mask = ctx.notes[op.inputs[0]]
        return attend_out(ctx.seq_len, score_rms, xs[1][0], xs[1][1], mask=mask)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        import numpy as np

        from ..constants import (attend_across, attend_output_correlation, attend_overlap, attend_value_covariance,
                                 softmax_forward_energy)
        from ..step_constants import StepRule, mixed_gaussian
        from ..use_kernels import Uses, equicorrelated
        score_rms, mask = sc.ctx.notes[op.inputs[0]]
        t = sc.seq_len
        energy = softmax_forward_energy(t, score_rms, mask)
        value = xs[1].rho if xs[1].rho_across is None else xs[1].rho_across
        across = attend_across(t, score_rms, value, mask)
        probs, v = op.inputs
        d = sc.ctx.numel(v.dims[len(probs.dims):])                   # the value dims dp sums over
        ms_v = xs[1].rms ** 2
        graded = isinstance(mask, str)                               # the correlations need the keys' weights
        overlap = attend_overlap(t, score_rms, mask) if graded and t > 1 else 0.0
        out = Uses(attend_output_correlation(t, score_rms, sc.uses_of(xs[1]).within, mask), across) if graded else None

        def backward(g):
            # claims.ATTEND_BACKWARD_PROBS: dp_qk = Sum_c g_qc v_kc, ms = d g ms(v) per entry; claims.ATTEND_BACKWARD_VALUES:
            # dv_k = Sum_q p_qk g_q, ms = (position-averaged Sum_q p_qk^2) g. The values' gradients are correlated across keys
            # (two keys are read by overlapping sets of queries): cov(dv_s, dv_s') = Sum_tt' E[p_ts p_t's'] G_tt'; the
            # probabilities' gradients (towards the scores of the queries and keys) have independent rows and the queries'
            # Jacobians overlap by the rows' weight overlap; the values act on the probabilities as a random map whose fan-in
            # is the keys of every head (`mixed_gaussian`'s anisotropy)
            dprobs = replace(mixed_gaussian(g, d * g.rms ** 2 * ms_v, t * sc.ctx.numel(probs.dims)), uses=Uses(equicorrelated(t, 0.0), 0.0), rho=0.0,
                             rho_across=0.0, share=g.share * overlap, rows_sum_zero=False)
            if not graded:
                return (dprobs, mixed_gaussian(g, energy * g.rms ** 2))
            gu = sc.uses_of(g)
            cov = attend_value_covariance(t, score_rms, gu.within, mask)
            diag = np.sqrt(np.diag(cov))
            within = cov / diag[:, None] / diag[None, :]
            across_v = min(1.0, gu.across / max(float(np.diag(cov).mean()), 1e-12))
            return (dprobs, replace(mixed_gaussian(g, float(np.diag(cov).mean()) * g.rms ** 2), rho=float(
                (within.sum() - np.trace(within)) / (t * (t - 1)) if t > 1 else 0.0), rho_across=across_v,
                uses=Uses(within, across_v), rows_sum_zero=False))
        return StepRule(backward, rho_across=across, uses=out)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], xs[1], model.act_axes(op.output.dims), name=name)
