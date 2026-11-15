"""Channel laws: how a tensor's per-channel moments over positions vary across its channels at init, the weights fixed.

A channel's pre-activation z_c,t = (M_m ... M_1 x_t)_c reads a dense graph input x through a chain of Gaussian maps;
with x isotropic (Cov x = I, `ISOTROPIC_SOURCE`) its variance over positions is ||M_1^T ... M_m^T e_c||^2. Peeling the
maps from the outside, M_j^T y given y is N(0, ||y||^2 std_j^2 I) over M_j's fan-in n_j, so a channel's variance is the
pooled one times prod_j chi^2_{n_j} / n_j, independent factors (exact at every width): the variances concentrate only
where every fan-in grows. An elementwise map f after the chain makes the channel's moments
E[f(s_c zeta)^p]. Each primitive's `channel_law` rule says how its output's law follows from its input's (None: not
derived).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .assumptions import Stated
from .graph import DENSE, Op, Tensor

ISOTROPIC_SOURCE = Stated(
    "isotropic gate source",
    "a gate's per-channel law (`channel_law`) reads its dense graph input's features as uncorrelated, of one variance "
    "and Gaussian (as `act` reads every pre-activation), the chain's maps drawn i.i.d. Gaussian (the default `InitLaw`; "
    "another refuses the prediction): each channel's variance over positions is then the pooled one times "
    "prod_j chi^2_{n_j} / n_j over the chain's fan-ins n_j; a correlated or anisotropic source spreads it further")

NODES, ATOMS = 16, 1024        # Gauss nodes per chi-square factor, at most; atoms of the product, at most


@dataclass(frozen=True)
class ChannelLaw:
    """``fan_ins``: the chain's maps' summed dims (one chi^2 factor each); ``params``: their parameters; ``act``: the
    elementwise op applied after the chain (None: the chain's output itself)."""
    fan_ins: tuple[tuple, ...] = ()
    params: frozenset[str] = frozenset()
    act: Op | None = None

    def mapped(self, op: Op) -> ChannelLaw | None:
        return replace(self, act=op) if self.act is None else None

    def through(self, op: Op, fan_in: tuple) -> ChannelLaw | None:
        """After a Gaussian map summing ``fan_in``; not derived once an act has run (the chain is no longer Gaussian) or
        for a weight already on the chain (its factors are then dependent)."""
        if self.act is not None or op.param.name in self.params:
            return None
        return replace(self, fan_ins=self.fan_ins + (fan_in,), params=self.params | {op.param.name})

    def scales(self, numel):
        """Atoms (variance ratio S, probability) of prod_j chi^2_{n_j} / n_j, ``numel`` sizing dims."""
        import numpy as np
        from .gaussian_quadrature import gamma_nodes
        ratio, weight = np.ones(1), np.ones(1)
        count = min(NODES, max(2, int(ATOMS ** (1 / max(1, len(self.fan_ins))))))
        for dims in self.fan_ins:
            n = numel(dims)
            nodes, weights = gamma_nodes(count, n / 2)
            ratio = np.multiply.outer(ratio, 2 * nodes / n).ravel()
            weight = np.multiply.outer(weight, weights).ravel()
        return ratio, weight


def channel_law(tensor: Tensor) -> ChannelLaw | None:
    """The law of ``tensor``'s channels, from its producers' `channel_law` rules; a dense graph input is one law."""
    from .primitives import of
    op = tensor.producer
    if op is None:
        return ChannelLaw() if tensor.encoding == DENSE else None
    return of(op).channel_law(op, lambda: channel_law(op.inputs[0]))
