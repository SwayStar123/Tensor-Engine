"""Inverted Bernoulli draws: signal passes, fresh noise enters the channel of the draw's shared axes."""
import functools
import math
from dataclasses import dataclass

from .. import rules
from ..assumptions import Stated
from ..exponents import ONE
from ..graph import Op
from ..rulelang import K, NOTHING, And, Cat, Do, Flag, If, Or, Require, Str, StrIn, claim, present, str_eq


@dataclass(frozen=True)
class Inverted:
    """An inverted draw at a given rate or with its noise ratio scaled by a fused multiplier."""
    rate: float = 0.
    attention_layout: bool = False
    ratio: Op | None = None

    @classmethod
    def of(cls, op):
        return cls(op.attrs["p"], bool(op.attrs.get("attention_layout")), op)

    def _scaled(self, factor):
        r = math.sqrt(self.rate / (1 - self.rate)) * factor
        return r * r / (1 + r * r)

    @property
    def fixed_rate(self):
        if self.ratio is None:
            return self.rate
        if self.ratio.factor == ONE and "base_factor" not in self.ratio.attrs:
            return self._scaled(1.)
        return None

    def probability(self, ctx):
        if not ctx.training:
            return 0.
        return self.rate if self.ratio is None else self._scaled(ctx.factor(self.ratio))

    def __call__(self, ctx, like):
        p = self.probability(ctx)
        if not p:
            return like.fill_(1)
        if self.attention_layout and like.ndim >= 4:
            order = (0, *range(3, like.ndim), 1, 2)
            like = like.new_empty(tuple(like.shape[k] for k in order))
            like.bernoulli_(1 - p).div_(1 - p)
            return like.permute(tuple(order.index(i) for i in range(like.ndim)))
        return like.bernoulli_(1 - p).div_(1 - p)


# mask granularity -> channel
NOISE_CHANNEL = {"coordinate": rules.Channel.NOISE, "example": rules.Channel.EXAMPLE_NOISE}
NOISE = StrIn(Str("channel"), tuple(c.value for c in rules.NOISE_CHANNELS))
# the context's channel is the one the op's own mask injects its noise into (`Dropout.noise_channel`)
OWN_CHANNEL = functools.reduce(Or, (And(str_eq(Str("per"), per), str_eq(Str("channel"), channel.value))
                                    for per, channel in NOISE_CHANNEL.items()))

MASK_INDEPENDENCE = Stated(
    "fresh masks",
    "a dropout mask is drawn fresh every step, independently per block and of the inputs and weights; per coordinate "
    "(independent across coordinates, positions and examples) or per example (one value per example, shared over "
    "its positions and features). Scales are second moments: for a growing ratio r (keep probability -> 0) the kept "
    "entries are rare and large, and an RMS reading of 'entries O(1)' says less",
    consequence=("dropout_forward", "dropout_noise", "dropout_fresh_pair"))

MASK_INDEPENDENT_GRADIENT = Stated(
    "mask-independent gradient",
    "the backward rule reads the input gradient m g / q with claims.DROPOUT_FORWARD, which needs the mask independent "
    "of the output gradient g; in a real backward pass g = dL/dy depends on the mask through the downstream "
    "computation, so this is an approximation (exact for a loss linear in y, and asymptotically when the mask's "
    "effect on g is spread over many coordinates)",
    consequence=("dropout_forward",))


def masked(x):
    from .rules import Transfer
    budget = Require(K, "{name}: the mask's noise is at most its signal (r = O(1))")
    value = Do(If(Flag("factor_unknown"), budget, NOTHING), claim("DROPOUT_FORWARD", x=x.value, ratio=K))
    injected = If(OWN_CHANNEL, claim("DROPOUT_NOISE", x=x.value, ratio=K), NOTHING)
    change = If(NOISE, Cat(present("DROPOUT_FORWARD", x=x.change, ratio=K), injected), x.change)
    return Transfer(value, change, lambda g: x.pull(claim("DROPOUT_FORWARD", x=g, ratio=K)),
                   (MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT))
