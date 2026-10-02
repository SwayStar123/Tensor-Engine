"""linear: y = factor * W x, contracting all of x's dims with a weight matrix (also convolutions and tied uses)."""
from __future__ import annotations

import math

from .. import provenance
from ..assumptions import Propagation
from .base import Primitive, weight_std


def summed_side(op) -> tuple:
    """The dims a linear use sums over (its input side as used: a transposed shared weight sums its out dims)."""
    p = op.param
    return p.out_dims if op.attrs.get("transpose") else p.in_dims


class Linear(Primitive):
    kind = "linear"
    output_factor = True

    # ----- structure -----------------------------------------------------------------------------------------------
    def carried(self, op):
        return ()                           # a new coordinate space

    # ----- structural zeros: y = W x, dx = W^T g, dW = g x^T --------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] or pz

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dW x1 + W0 dx

    # ----- parities ------------------------------------------------------------------------------------------------
    def init_parity(self, op, xs, sweep):
        p, x = op.param, xs[0]
        src = provenance.source(p.name)
        if p.zero_init:
            return {}
        if provenance.kind_of(p) == "nn":
            transpose = bool(op.attrs.get("transpose"))
            # Flipping a source flips W x with x (exact). In the limit Z-hat^{Wx} is a leaf of W's Gaussian family,
            # whose law depends on its inputs only through deterministic Gram entries: the own-values flip (key~)
            # of another source fixes every W-leaf and W's own negates them all, so x's ~ keys are reset (`source`)
            y = provenance.par_mul(provenance.without_own(x), src)
            if (p.name, not transpose) in sweep.hist:          # x passed through the other side: Z-dot term,
                sweep.out.zdot.append(op.output.name)          # a combination of the vectors fed to it
                fed = sweep.fed[(p.name, not transpose)]
                leaf = provenance.par_mul(provenance.without_own(fed), src)
                y = provenance.par_merge(y, provenance.zdot_parity(fed, x, leaf))
            key = (p.name, transpose)
            sweep.fed[key] = provenance.par_merge(sweep.fed[key], x) if key in sweep.fed else dict(x)
            sweep.hist = sweep.hist | {key}
            return y
        if provenance.grows(summed_side(op)):                  # a moment of the weight's vectors with x
            coherent = not provenance.odd_product(src, x)
            reason = f"input shares source {p.name}" if coherent else f"input independent of {p.name}"
            sweep.out.contractions.append(provenance.Contraction(op.output.name, self.kind, coherent, coherent, reason))
            return {}                                          # an LLN limit is deterministic
        return provenance.par_mul(x, src)                      # columns times fixed-size inputs

    def change_coherence(self, op, trained, assumptions):
        if provenance.kind_of(op.param) == "nn" or not provenance.grows(summed_side(op)) or op.param.zero_init:
            return None
        x = op.inputs[0].name
        derived = Propagation.SPECTRAL if trained[x] else Propagation.INDEPENDENT
        reason = "input changes by updates whose gradient passed through W^T" if trained[x] else "input not trained"
        return provenance.ChangeCoherence(op.output.name, "delta_propagation", derived, assumptions.delta_propagation,
                                          reason)

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.linear(xs[0], w, len(op.param.out_dims), len(op.param.in_dims), ctx.factor(op),
                                transpose=bool(op.attrs.get("transpose")))

    def predict(self, op, xs, ctx):
        x, rho = xs[0]
        fan_in = ctx.numel(summed_side(op))
        return weight_std(op, ctx) * (1.0 if _selects(op) else x * math.sqrt(fan_in)) * ctx.factor(op), rho

    def base_gain(self, op, ctx):
        """1/sqrt(base fan-in) for dense inputs (CLT), 1 for one-hot graph inputs (token / position ids select one
        column)."""
        if _selects(op):
            return 1.0
        return 1 / math.sqrt(math.prod(ctx.base_size(d) for d in op.param.in_dims))

    # ----- the infinite-width limit --------------------------------------------------------------------------------
    def limit(self, op, model, xs, layer, name):
        out = _product(op, model, xs[0], layer, name)
        f = model.factor(op)
        if (f.coef, f.exp) != (1.0, 0):
            out = model.tape.scale(out, f, name)
            if model.at_init and name in model.fluctuations:     # once: forward runs at every step
                e, c = model.fluctuations[name]
                model.fluctuations[name] = (e + f.exp, c * abs(f.coef))
        return out


def _selects(op) -> bool:
    """Whether the op's input is a one-hot graph input, so the map selects one weight column."""
    from ..torch_ops import selects_column
    return selects_column(op.inputs[0])


def _product(op, model, x, layer: int, name: str):
    """W x at factor 1: a Gaussian matrix with its updates (both sides grow), or a moment over the growing side."""
    p = op.param
    transpose = bool(op.attrs.get("transpose"))
    out_dims, in_dims = (p.in_dims, p.out_dims) if transpose else (p.out_dims, p.in_dims)
    axes = model.act_axes(out_dims)
    w = model.param(op, layer)
    if model.is_grown(w):
        return model.grown(w, x, transpose, out_dims, axes, name)
    summed = tuple(d for d in in_dims if model.layout.grows(d))
    fn = model.fn(op)

    def moment(ww, xx):
        return fn(xx, ww)
    node = model.tape.bilinear(moment, w, x, axes, moment=summed, name=name)
    if summed and model.at_init and node.value.is_zero:
        out = model.moment_fluctuation(moment, w.value, x.value, summed)
        if out is not None:
            model.fluctuations[node.name] = out
    return node
