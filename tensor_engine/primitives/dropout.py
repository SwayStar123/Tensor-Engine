"""dropout: inverted dropout y = m x / q, a fresh random mask m every step (keep probability q = 1 - p).

Write y = x (1 + r xi) with xi of mean 0 and variance 1 and r^2 = p / q, the *noise ratio* r: the op's ``factor``.
Its exponent is what the engine derives (fixed: a given scaling of r, ONE = a constant rate; None: derived), its O(1)
base value comes from the base rate ``p`` and is not derived (like a base learning rate). The executed rate is
p = r^2 / (1 + r^2) with r = r0 x factor, r0 = sqrt(p / (1 - p)).

The output's mean is the input (claims.DROPOUT_FORWARD), so its exponents and every change pass through; the mask
adds a fresh-per-step noise of relative size r (claims.DROPOUT_NOISE), injected into a noise channel
(`rules.NOISE_CHANNELS`) which every other op propagates with its change rules under `rules.noise_assumptions`:
independent through every sum for a per-coordinate mask (claims.DROPOUT_NOISE_SUM), as the signal within a block for
a per-example mask (``per="example"``: drop-path, the mask shared over positions and features).

Desideratum (the engine's choice for a derived ratio, stated): the mask's noise at its own output is at most its
signal, r = O(1); maximal, so r = Theta(1): a constant rate. Where the noise then fades (e.g. muP logits, the stream
of a depth-alpha > 1/2 residual stack) is reported by `solve.Derivation.noise_ratio`.
"""
from __future__ import annotations

import math

from .. import rules
from ..assumptions import Stated
from ..claims.dropout import DROPOUT_FORWARD, DROPOUT_NOISE
from ..exponents import ONE, Mono, mono_max
from ..graph import Graph, Tensor
from .base import Primitive

PER = ("coordinate", "example")

MASK_INDEPENDENCE = Stated(
    "fresh masks",
    "a dropout mask is drawn fresh every step, independently per block and of the inputs and weights; per coordinate "
    "(independent across coordinates, positions and examples) or per example (one value per example, shared over "
    "its positions and features). Scales are second moments: for a growing ratio r (keep probability -> 0) the kept "
    "entries are rare and large, and an RMS reading of 'entries O(1)' says less")

MASK_INDEPENDENT_GRADIENT = Stated(
    "mask-independent gradient",
    "the backward rule reads the input gradient m g / q with claims.DROPOUT_FORWARD, which needs the mask independent "
    "of the output gradient g; in a real backward pass g = dL/dy depends on the mask through the downstream "
    "computation, so this is an approximation (exact for a loss linear in y, and asymptotically when the mask's "
    "effect on g is spread over many coordinates)")


class Dropout(Primitive):
    kind = "dropout"

    claims = ("DROPOUT_FORWARD", "DROPOUT_NOISE")
    assumes = (MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT)

    builders = ("dropout",)

    @staticmethod
    def dropout(graph: Graph, x: Tensor, p: float = 0.1, name: str | None = None, ratio: Mono | None = ONE,
                per: str = "coordinate", free_axes: tuple[str, ...] | None = None) -> Tensor:
        """Inverted dropout with base rate ``p`` (at the base shape). ``ratio``: how the noise ratio
        r = sqrt(p / (1 - p)) scales (ONE: a constant rate; None: derived by the engine, varying only along
        ``free_axes``). ``per``: "coordinate" (dropout) or "example" (one mask per example: drop-path)."""
        if per not in PER:
            raise ValueError(f"per must be one of {PER}, not {per!r}")
        if not 0 <= p < 1:
            raise ValueError(f"dropout rate {p} is not in [0, 1)")
        return graph._op(Dropout.kind, (x,), x.dims, name or f"dropout({x.name})", factor=ratio, p=p, per=per,
                         free_axes=free_axes)

    # ----- theory: mean passes, noise of relative size r is injected -----------------------------------------------
    def forward(self, op, xs, p, ctx):
        r = ctx.factor(op)
        if not isinstance(r, Mono):
            # a derived ratio (an LP variable): the desideratum, noise at most the signal at the op's own output
            ctx.require_le(r, ONE, f"{op.output.name}: the mask's noise is at most its signal (r = O(1))")
        return DROPOUT_FORWARD.exponent(x=xs[0], ratio=r)

    def delta(self, op, xs, dxs, p, ctx):
        r = ctx.factor(op)
        if ctx.channel in rules.NOISE_CHANNELS:
            # input noise is masked as the input is (second moment times 1 + r^2, claims.DROPOUT_FORWARD), and the
            # op's own channel gets the fresh noise of the input at its trained scale (which bounds its change, so
            # this also holds the masked part of a change, r dx: noise, independent over blocks)
            passed = [] if dxs[0] is None else DROPOUT_FORWARD.exponent(x=dxs[0], ratio=r)
            return passed + (DROPOUT_NOISE.exponent(x=xs[0], ratio=r) if ctx.channel == self.noise_channel(op) else [])
        # a change: its mean passes with factor exactly 1 (a fresh mask has mean 1, claims.DROPOUT_FRESH_PAIR); its
        # masked part r dx is fresh noise, counted in the noise channel above
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        # m g / q: the same identity; its terms are a max for the one input (a list entry per input)
        return [mono_max(DROPOUT_FORWARD.exponent(x=g, ratio=factor))]

    def noise_channel(self, op):
        return rules.Channel.NOISE if op.attrs["per"] == "coordinate" else rules.Channel.EXAMPLE_NOISE

    def homogeneous(self, op):
        return (0,)  # m x / q

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]                       # the mask's mean is 1

    # ----- structural zeros: m x / q -------------------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # odd in x; the mask is independent of every source

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        if not ctx.training:
            return xs[0]
        return torch_ops.dropout(xs[0], rate(op, ctx), per_example=op.attrs["per"] == "example")

    def predict(self, op, xs, ctx):
        x, rho = xs[0]
        if not ctx.training:
            return x, rho
        q = 1 - rate(op, ctx)
        # E[y^2] = E[x^2] / q; across positions a per-coordinate mask keeps the covariance (independent masks), a
        # per-example mask scales it by 1 / q as well
        return x / math.sqrt(q), (rho * q if op.attrs["per"] == "coordinate" else rho)


def rate(op, ctx) -> float:
    """The executed dropout rate: p = r^2 / (1 + r^2) with r = r0 x the op's factor, r0 from the base rate."""
    p0 = op.attrs["p"]
    r = math.sqrt(p0 / (1 - p0)) * ctx.factor(op)
    return r * r / (1 + r * r)
