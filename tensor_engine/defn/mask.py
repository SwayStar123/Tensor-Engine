"""Inverted Bernoulli draws: signal passes, fresh noise enters the channel of the draw's shared axes."""
import functools
import math
from dataclasses import dataclass

from .. import rules
from ..assumptions import MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT
from ..rulelang import K, NOTHING, And, Cat, Do, Flag, If, Or, Require, Str, StrIn, claim, present, str_eq


@dataclass(frozen=True)
class Inverted:
    rate: float = 0.            # the drop probability; with ``factor``, its base value at a unit factor
    attention_layout: bool = False
    factor: object = None       # the op whose fused multiplier scales the noise ratio (None: a fixed rate)
    mean = 1.0      # the samples' expectation (`term.Draw`): a kept entry is divided by the keep probability

    def dropped(self, ctx):
        if not ctx.training:
            return 0.0
        return self.rate if self.factor is None else probability(self.rate, ctx.factor(self.factor))

    def sup(self, ctx):
        """A `lipschitz.Bound` on every draw: 1 / (1 - p) = 1 + r^2 in training (r the noise ratio, growing with
        ``factor``), 1 in eval."""
        from ..lipschitz import UNIT_BOUND, const, factor
        if not ctx.training:
            return UNIT_BOUND
        ratio = self.rate / (1 - self.rate)
        return const(1 / (1 - self.rate)) if self.factor is None else 1 + ratio * factor(ctx, self.factor) ** 2

    def moments(self, ctx):
        """Mean and second moment of one draw."""
        return 1.0, 1 / (1 - self.dropped(ctx))

    def __call__(self, ctx, like):
        p = self.dropped(ctx)
        if not p:
            return like.fill_(1)
        if self.attention_layout and like.ndim >= 4:
            order = (0, *range(3, like.ndim), 1, 2)
            like = like.new_empty(tuple(like.shape[k] for k in order))
            like.bernoulli_(1 - p).div_(1 - p)
            return like.permute(tuple(order.index(i) for i in range(like.ndim)))
        return like.bernoulli_(1 - p).div_(1 - p)


def probability(p0, ratio):
    """The drop probability r^2 / (1 + r^2) at noise ratio r = r0 x ``ratio``, r0 that of base probability ``p0``.
    Refused where it rounds to 1: the keep probability q = 1 / (1 + r^2) > 0 the dropout claims read would execute as 0."""
    r = math.sqrt(p0 / (1 - p0)) * ratio
    p = r * r / (1 + r * r)
    if not p < 1:
        raise ValueError(f"dropout: noise ratio r = {r:.3g} rounds the executed drop probability r^2 / (1 + r^2) to "
                         "1, a keep probability of 0 (every entry dropped)")
    return p


# mask granularity -> channel
NOISE_CHANNEL = {"coordinate": rules.Channel.NOISE, "example": rules.Channel.EXAMPLE_NOISE}
NOISE = StrIn(Str("channel"), tuple(c.value for c in rules.NOISE_CHANNELS))
# the context's channel is the one the op's own mask injects its noise into (`Dropout.noise_channel`)
OWN_CHANNEL = functools.reduce(Or, (And(str_eq(Str("per"), per), str_eq(Str("channel"), channel.value))
                                    for per, channel in NOISE_CHANNEL.items()))

def masked(x):
    from .rules import Transfer
    budget = Require(K, "{name}: the mask's noise is at most its signal (r = O(1))")
    value = Do(If(Flag("factor_unknown"), budget, NOTHING), claim("DROPOUT_FORWARD", x=x.value, ratio=K))
    injected = If(OWN_CHANNEL, claim("DROPOUT_NOISE", x=x.value, ratio=K), NOTHING)
    change = If(NOISE, Cat(present("DROPOUT_FORWARD", x=x.change, ratio=K), injected), x.change)
    return Transfer(value, change, lambda g: x.pull(claim("DROPOUT_FORWARD", x=g, ratio=K)),
                   (MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT))
