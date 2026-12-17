"""Inverted Bernoulli draws: signal passes, fresh noise enters the channel of the draw's shared axes."""
import functools
from collections.abc import Callable
from dataclasses import dataclass

from .. import rules
from ..assumptions import MASK_INDEPENDENCE, MASK_INDEPENDENT_GRADIENT
from ..rulelang import K, NOTHING, And, Cat, Do, Flag, If, Or, Require, Str, StrIn, claim, present, str_eq


@dataclass(frozen=True)
class Inverted:
    rate: Callable | float = 0.
    attention_layout: bool = False
    mean = 1.0      # the samples' expectation (`term.Draw`): a kept entry is divided by the keep probability

    def dropped(self, ctx):
        return (self.rate(ctx) if callable(self.rate) else self.rate) if ctx.training else 0.0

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
