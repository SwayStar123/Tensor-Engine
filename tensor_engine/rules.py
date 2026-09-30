"""Per-op scale rules.

Each op gets three rules, all in terms of log-scale exponents of typical (RMS)
entry sizes:

* forward: size of the output at initialisation;
* delta:   size of the output's change after an update step (training dynamics);
* backward: size of the loss gradient w.r.t. each input, given the output's.

Parameters enter through two gauge-invariant exponents (see `ParamScales`):
``sigma`` for entries of the *effective* weight (multiplier x stored weight) at
init, and ``mu`` for entries of the effective weight's change per step. The
optimizer and the gauge only matter later, when (sigma, mu) are turned into
multipliers, init stds and learning rates.

Forward and delta rules return a list of terms whose max is the output scale.
They are generic over `Affine` (while building the linear program) and `Mono`
(when evaluating a solution). Constraints and assumptions go through `ctx`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .exponents import ONE, Mono
from .graph import BOUNDED_INPUT, Op


@dataclass(frozen=True)
class Assumptions:
    """Modelling choices that the derivation depends on. They are config, not truths.

    update_alignment: how the update dW acts on the layer's input.
        "aligned": dW is built from past inputs, which are correlated with current
        inputs, so dW @ x sums coherently over fan_in (law of large numbers). This is
        the muP assumption. "independent": treat the sum as random (CLT).
    delta_propagation: how a fixed initial W acts on a *change* of its input.
        "spectral": worst case, bounded by W's operator norm. This covers the
        correlation created by backprop through W^T (e.g. readout weights and
        feature updates), and is what the spectral condition for feature learning
        uses. "independent": CLT, as at initialisation.
    """

    update_alignment: str = "aligned"
    delta_propagation: str = "spectral"


class Context(Protocol):
    assumptions: Assumptions

    def require_le(self, expr: Any, bound: Mono, why: str) -> None: ...

    def exact(self, expr: Any, value: Mono, why: str) -> Any: ...


@dataclass(frozen=True)
class ParamScales:
    sigma: Any  # exponent of effective-weight entries at init
    mu: Any     # exponent of effective-weight entry changes per step


# ----- gains of a linear map with fan_in fi and fan_out fo (all exponents) ----------------

def init_gain(fi: Mono) -> Mono:
    """W @ x with W independent of x: sum of fan_in random terms (CLT)."""
    return fi / 2


def update_gain(fi: Mono, a: Assumptions) -> Mono:
    return fi if a.update_alignment == "aligned" else fi / 2


def propagation_gain(fi: Mono, fo: Mono, a: Assumptions) -> Mono:
    """RMS-to-RMS gain of a Gaussian W (entry scale 1) acting on a change of its input.

    Spectral: ||W||_op ~ sqrt(fi) + sqrt(fo), and RMS gain = ||W||_op * sqrt(fi / fo).
    """
    if a.delta_propagation == "independent":
        return fi / 2
    return fi.max(fo) / 2 + (fi - fo) / 2


# ----- rules --------------------------------------------------------------------------------

def forward(op: Op, xs: list, p: ParamScales | None, ctx: Context) -> list:
    x = xs[0]
    if op.kind == "linear":
        return [p.sigma + init_gain(op.param.fan_in) + x]
    if op.kind == "bias":
        return [x, p.sigma]
    if op.kind == "act":
        if op.attrs["fn"] in BOUNDED_INPUT:
            ctx.require_le(x, ONE, f"{op.attrs['fn']} input must be O(1) ({op.output.name})")
        return [x]
    if op.kind == "norm":
        return [p.sigma] if p else [ONE]
    if op.kind == "add":
        return list(xs)
    if op.kind == "scale":
        return [x + op.attrs["factor"]]
    raise NotImplementedError(op.kind)


def delta(op: Op, xs: list, dxs: list, p: ParamScales | None, ctx: Context) -> list:
    """Terms for the change of op's output. ``dxs[i] is None`` means input i never changes."""
    a = ctx.assumptions
    x, dx = xs[0], dxs[0]
    if op.kind == "linear":
        fi, fo = op.param.fan_in, op.param.fan_out
        terms = [p.mu + update_gain(fi, a) + x]                 # dW @ x
        if dx is not None:
            terms.append(p.sigma + propagation_gain(fi, fo, a) + dx)  # W @ dx
            terms.append(p.mu + update_gain(fi, a) + dx)             # dW @ dx
        return terms
    if op.kind == "bias":
        return [t for t in (dx, p.mu) if t is not None]
    if op.kind == "act":
        if dx is None:
            return []
        if op.attrs["fn"] in BOUNDED_INPUT:
            ctx.require_le(dx, ONE, f"{op.attrs['fn']} input change must be O(1) ({op.output.name})")
        return [dx]
    if op.kind == "norm":
        # A norm divides by its input's scale, so it passes on the *relative* change.
        # Using that needs the input scale exactly, not just an upper bound.
        x_exact = ctx.exact(x, ONE, f"input of norm {op.output.name} has O(1) scale")
        terms = []
        if dx is not None:
            terms.append((p.sigma if p else ONE) + dx - x_exact)
        if p:
            terms.append(p.mu)
        return terms
    if op.kind == "add":
        return [d for d in dxs if d is not None]
    if op.kind == "scale":
        return [] if dx is None else [dx + op.attrs["factor"]]
    raise NotImplementedError(op.kind)


def backward(op: Op, xs: list[Mono], g: Mono, p: ParamScales | None) -> list[Mono]:
    """Gradient scale w.r.t. each input, given gradient scale ``g`` of the output (at init)."""
    if op.kind == "linear":
        return [g + p.sigma + op.param.fan_out / 2]   # W^T @ g, CLT over fan_out
    if op.kind in ("bias", "act"):
        return [g]
    if op.kind == "norm":
        return [g + (p.sigma if p else ONE) - xs[0]]
    if op.kind == "add":
        return [g, g]
    if op.kind == "scale":
        return [g + op.attrs["factor"]]
    raise NotImplementedError(op.kind)


def param_activation(op: Op, xs: list[Mono]) -> Mono:
    """Scale of the activation that multiplies the parameter in its gradient.

    Gradient entries of the effective parameter are (output grad) x (this).
    """
    if op.kind == "linear":
        return xs[0]
    if op.kind == "bias":
        return ONE
    if op.kind == "norm":
        return ONE   # the normalised input
    raise NotImplementedError(op.kind)
