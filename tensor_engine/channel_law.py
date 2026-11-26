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

import math

from .assumptions import GAUSSIAN_INPUTS, POOLED_ROWS, Stated, Unverifiable
from .graph import DENSE, Op, Tensor, total_size

ISOTROPIC_SOURCE_BEYOND_SAMPLE = Stated(
    "isotropic gate source beyond the sample",
    "a gate's dense source is isotropic Gaussian on the user's whole data, past the batches read and the moments "
    "tested: a law's form, which finitely many sampled moments do not fix", unverifiable=Unverifiable.IDEALISED)
ISOTROPIC_SOURCE = Stated(
    "isotropic gate source",
    "a gate's per-channel law (`channel_law`) reads its dense graph input's features as uncorrelated, of one variance "
    "and Gaussian (as `act` reads every pre-activation), the chain's maps drawn i.i.d. Gaussian (the default `InitLaw`; "
    "another refuses the prediction): each channel's variance over positions is then the pooled one times "
    "prod_j chi^2_{n_j} / n_j over the chain's fan-ins n_j; a correlated or anisotropic source spreads it further. On "
    "declared data at the base build, the source's sampled batches are not rejected against it (their features' "
    "second moments, mean absolute value and kurtosis); " + POOLED_ROWS, check=GAUSSIAN_INPUTS,
    remainder=ISOTROPIC_SOURCE_BEYOND_SAMPLE)

NORM_LIMIT = Stated(
    "norm statistic limit",
    "a norm on a gate's chain (`channel_law`) is read at its width limit: over a growing statistic whose maps since "
    "the source widen, ||M x||^2 / n -> std^2 ||x||^2 (LLN), so the channels project the source's direction "
    "(z_c = s_c sqrt(n0) u_1, u uniform on the sphere of R^n0, integrated by quadrature). Dropped at the executed width: "
    "the statistic's fluctuation about its limit (O(n0 / n) in the energy), LayerNorm's centring and eps (O(1 / n)), "
    "and the O(1 / n) correlation of two gates' laws through a widening map their chains share",
    unverifiable=Unverifiable.LIMIT)

NODES, STEP, LOG_TAIL = 32, 0.01, 40.0   # Gauss nodes in log S; the log grid's step and tail span (`scales`)
PANEL, GL_ORDER = 0.5, 8       # `sphere_moment`'s panel width in units of its feature scale, nodes per panel


@dataclass(frozen=True)
class ChannelLaw:
    """``source``, ``origin``: the dense input's dims and name; ``fan_ins``: the chain's maps' summed dims (one chi^2
    factor each); ``params``: their parameters (no weight twice; independence from the other slots), of which another
    slot may share only those in ``grown`` (output grows) other than ``last`` (the chain's last map), an O(1 / n)
    correlation (`primitives.delta_rule.gate_laws`); ``narrowed``: a map with a fixed output on the chain, after which
    no norm is derived (so none since the last norm either); ``sphere``: after a norm, the source dims n0 whose
    direction the channels project (z_c = s_c sqrt(n0) u_1, u uniform on the sphere; None: Gaussian);
    ``directional``: normed over a fixed statistic, a direction per group whose channel law is not derived (only
    `primitives.delta_rule.independent_inputs` reads its chain); ``act``: the elementwise op applied after the chain
    (None: the chain's output itself)."""
    source: tuple = ()
    origin: str = ""
    directional: bool = False
    fan_ins: tuple[tuple, ...] = ()
    params: frozenset[str] = frozenset()
    grown: frozenset[str] = frozenset()
    last: str | None = None
    narrowed: bool = False
    sphere: tuple | None = None
    act: Op | None = None

    def mapped(self, op: Op) -> ChannelLaw | None:
        return replace(self, act=op) if self.act is None and not self.directional else None

    def through(self, op: Op, fan_in: tuple, out: tuple) -> ChannelLaw | None:
        """After a Gaussian map summing ``fan_in`` into ``out``; not derived once an act has run (the chain is no
        longer Gaussian) or for a weight already on the chain (its factors are then dependent)."""
        name = op.param.name
        if self.act is not None or self.directional or name in self.params:
            return None
        grows = growing(out)
        return replace(self, fan_ins=self.fan_ins + (fan_in,), params=self.params | {name}, last=name,
                       grown=self.grown | ({name} if grows else set()), narrowed=self.narrowed or not grows)

    def normed(self, over: tuple) -> ChannelLaw | None:
        """After a norm over ``over``: where it grows and every map on the chain widens, its statistic is the LLN limit
        std ||x|| (`NORM_LIMIT`), so the channels project the source's direction: the first map (or the first norm)
        must read the whole source. Over a fixed statistic it is a direction per group (``directional``)."""
        whole = self.sphere is not None or (self.fan_ins[0] if self.fan_ins else tuple(over)) == tuple(self.source)
        if self.act is not None or self.directional:
            return None
        if not growing(over):
            return replace(self, directional=True)
        if self.narrowed or not whole:
            return None
        return replace(self, sphere=self.source if self.sphere is None else self.sphere)

    def scales(self, numel):
        """Atoms (variance ratio S, probability) of prod_j chi^2_{n_j} / n_j, ``numel`` sizing dims: the density of
        log S, the convolution of each factor's on a grid fine against the narrowest, then NODES Gauss nodes in log S
        (the moment functionals are smooth in it)."""
        import numpy as np
        from scipy.special import gammaln
        from .gaussian_quadrature import discrete_nodes
        if not self.fan_ins:
            return np.ones(1), np.ones(1)
        shapes = [numel(dims) / 2 for dims in self.fan_ins]
        step = min(STEP, STEP / math.sqrt(max(shapes)))
        density, start = np.ones(1), 0.0
        for k in shapes:          # log X, X ~ Gamma(k, 1 / k): density k^k e^(k y - k e^y) / Gamma(k)
            low = -LOG_TAIL * (1 / k + 1 / (4 * math.sqrt(k)))     # the e^(k y) tail, and k^-1/2 widths
            y = np.arange(low, math.log1p(LOG_TAIL / math.sqrt(k)), step)
            density = np.convolve(density, np.exp(k * math.log(k) + k * y - k * np.exp(y) - gammaln(k)) * step)
            start += low
        y = start + step * np.arange(len(density))
        nodes, weights = discrete_nodes(y, density / density.sum(), NODES)
        return np.exp(nodes), weights


def growing(dims: tuple) -> bool:
    """Whether the dims' total size grows along some axis and shrinks along none."""
    powers = total_size(dims).powers
    return bool(powers) and all(p > 0 for _, p in powers)


def sphere_moment(f, scales, n: int, p: int):
    """E[f(s sqrt(n) u_1)^p] for each scale s, u uniform on the unit sphere of R^n: u_1 = cos theta, theta's density
    proportional to sin^(n - 2) on [0, pi], composite Gauss-Legendre on panels resolving f's scale 1 / (s sqrt(n)) and
    the density's width n^-1/2."""
    import numpy as np
    scales = np.asarray(scales, dtype=float)
    if n == 1:
        return (f(scales) ** p + f(-scales) ** p) / 2
    width = PANEL / (1 + float(scales.max()) * math.sqrt(n))
    edges = np.linspace(0, math.pi, math.ceil(math.pi / width) + 1)
    nodes, weights = np.polynomial.legendre.leggauss(GL_ORDER)
    half = (edges[1:] - edges[:-1])[:, None] / 2
    theta = (half * nodes + (edges[1:] + edges[:-1])[:, None] / 2).ravel()
    density = (half * weights).ravel() * np.sin(theta) ** (n - 2)
    density /= density.sum()
    t = math.sqrt(n) * np.cos(theta)
    with np.errstate(over="ignore"):
        return (f(np.multiply.outer(scales, t)) ** p) @ density


def channel_law(tensor: Tensor) -> ChannelLaw | None:
    """The law of ``tensor``'s channels, from its producers' `channel_law` rules; a dense graph input is one law."""
    from .primitives import of
    op = tensor.producer
    if op is None:
        return ChannelLaw(source=tensor.dims, origin=tensor.name) if tensor.encoding == DENSE else None
    return of(op).channel_law(op, lambda: channel_law(op.inputs[0]))
