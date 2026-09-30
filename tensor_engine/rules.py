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
multipliers, init stds and learning rates. Free multipliers (``graph.scale(x)``
without a factor) enter through ``ctx.factor(op)``.

Forward and delta rules return a list of terms whose max is the output scale.
They are generic over `Affine` (while building the linear program) and `Mono`
(when evaluating a solution). Constraints and assumptions go through `ctx`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from .exponents import ONE, Mono
from .graph import BOUNDED_INPUT, Op, total_size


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
    activation_alignment: how the *change* of one activation contracts with another
        (e.g. dq . k in attention). "aligned": training correlates them (LLN), which is
        why muP uses 1/d attention. "independent": CLT.
    gradient_scale: which gradient scales to report (they set SGD learning rates and
        Adam epsilon). "init": sums of independent terms cancel (CLT), as at init.
        "training": training correlates the terms of sums such as sum_j g_j v_j or a
        shared parameter's gradient across heads, so they add coherently (LLN), and the
        update dW contributes to backprop through W^T. Training scales are the larger,
        so they are the ones stability needs.
    """

    update_alignment: str = "aligned"
    delta_propagation: str = "spectral"
    activation_alignment: str = "aligned"
    gradient_scale: str = "training"


class Context(Protocol):
    assumptions: Assumptions

    def require_le(self, expr: Any, bound: Mono, why: str) -> None: ...

    def exact(self, expr: Any, value: Mono, why: str) -> Any: ...

    def factor(self, op: Op) -> Any: ...


@dataclass(frozen=True)
class ParamScales:
    sigma: Any  # exponent of effective-weight entries at init
    mu: Any     # exponent of effective-weight entry changes per step


# ----- gains of a sum over `size` terms (all exponents) -------------------------------------

def init_gain(size: Mono) -> Mono:
    """Sum of `size` independent random terms (CLT)."""
    return size / 2


def aligned_gain(size: Mono, how: str) -> Mono:
    """Sum of `size` terms that training has correlated (LLN), unless assumed independent."""
    return size if how == "aligned" else size / 2


def propagation_gain(fi: Mono, fo: Mono, a: Assumptions) -> Mono:
    """RMS-to-RMS gain of a Gaussian W (entry scale 1) acting on a change of its input.

    Spectral: ||W||_op ~ sqrt(fi) + sqrt(fo), and RMS gain = ||W||_op * sqrt(fi / fo).
    """
    if a.delta_propagation == "independent":
        return fi / 2
    return fi.max(fo) / 2 + (fi - fo) / 2


def gradient_sum_gain(size: Mono, a: Assumptions) -> Mono:
    """Sum over `size` terms in a gradient (e.g. over heads for a shared parameter)."""
    return size if a.gradient_scale == "training" else size / 2


def _broadcast(op: Op) -> Mono:
    """Size of the dims a vector parameter is shared (broadcast) across."""
    return op.output.size - op.param.fan_out


def _bounded(ctx: Context, op: Op, x, what: str) -> None:
    ctx.require_le(x, ONE, f"{what} of {op.kind} {op.output.name} must be O(1)")


def _product_delta(a, da, b, db, gain: Mono) -> list:
    """Change of a bilinear product a*b (summed over `gain`): da*b + a*db + da*db."""
    terms = []
    if da is not None:
        terms.append(da + b + gain)
    if db is not None:
        terms.append(a + db + gain)
    if da is not None and db is not None:
        terms.append(da + db + gain)
    return terms


# ----- rules --------------------------------------------------------------------------------

def forward(op: Op, xs: list, p: ParamScales | None, ctx: Context) -> list:
    x = xs[0]
    kind = op.kind
    if kind == "linear":
        return [p.sigma + init_gain(op.param.fan_in) + x]
    if kind == "bias":
        return [x, p.sigma]
    if kind == "act":
        if op.attrs["fn"] in BOUNDED_INPUT:
            _bounded(ctx, op, x, "input")
        return [x]
    if kind == "norm":
        return [p.sigma] if p else [ONE]
    if kind == "add":
        return list(xs)
    if kind == "mul":
        return [xs[0] + xs[1]]
    if kind == "scale":
        return [x + ctx.factor(op)]
    if kind == "reshape":
        return [x]
    if kind == "contract":
        a, b = op.inputs
        size = total_size(op.attrs["over"])
        # Independent activations at init (CLT); a tensor with itself sums coherently.
        return [xs[0] + xs[1] + (size if a is b else init_gain(size)) + ctx.factor(op)]
    if kind == "softmax":
        _bounded(ctx, op, x, "input")
        return [ONE]
    if kind == "attend":
        return [xs[0] + xs[1]]   # weighted average over fixed key positions
    raise NotImplementedError(kind)


def delta(op: Op, xs: list, dxs: list, p: ParamScales | None, ctx: Context) -> list:
    """Terms for the change of op's output. ``dxs[i] is None`` means input i never changes."""
    a = ctx.assumptions
    x, dx = xs[0], dxs[0]
    kind = op.kind
    if kind == "linear":
        fi, fo = op.param.fan_in, op.param.fan_out
        terms = [p.mu + aligned_gain(fi, a.update_alignment) + x]           # dW @ x
        if dx is not None:
            terms.append(p.sigma + propagation_gain(fi, fo, a) + dx)       # W @ dx
            terms.append(p.mu + aligned_gain(fi, a.update_alignment) + dx)  # dW @ dx
        return terms
    if kind == "bias":
        return [t for t in (dx, p.mu) if t is not None]
    if kind == "act":
        if dx is not None and op.attrs["fn"] in BOUNDED_INPUT:
            _bounded(ctx, op, dx, "input change")
        return [] if dx is None else [dx]
    if kind == "norm":
        # A norm divides by its input's scale, so it passes on the *relative* change.
        # Using that needs the input scale exactly, not just an upper bound.
        x_exact = ctx.exact(x, ONE, f"input of norm {op.output.name} has O(1) scale")
        terms = []
        if dx is not None:
            terms.append((p.sigma if p else ONE) + dx - x_exact)
        if p:
            terms.append(p.mu)
        return terms
    if kind == "add":
        return [d for d in dxs if d is not None]
    if kind == "mul":
        return _product_delta(xs[0], dxs[0], xs[1], dxs[1], ONE)
    if kind == "scale":
        return [] if dx is None else [dx + ctx.factor(op)]
    if kind == "reshape":
        return [] if dx is None else [dx]
    if kind == "contract":
        gain = aligned_gain(total_size(op.attrs["over"]), a.activation_alignment) + ctx.factor(op)
        return _product_delta(xs[0], dxs[0], xs[1], dxs[1], gain)
    if kind == "softmax":
        if dx is not None:
            _bounded(ctx, op, dx, "input change")
        return [] if dx is None else [dx]
    if kind == "attend":
        return _product_delta(xs[0], dxs[0], xs[1], dxs[1], ONE)
    raise NotImplementedError(kind)


def backward(op: Op, xs: list[Mono], g: Mono, p: ParamScales | None, factor: Mono | None,
             a: Assumptions) -> list[Mono]:
    """Gradient scale w.r.t. each input, given gradient scale ``g`` of the output."""
    kind = op.kind
    if kind == "linear":
        through_init = g + p.sigma + init_gain(op.param.fan_out)     # W^T @ g, CLT over fan_out
        if a.gradient_scale != "training":
            return [through_init]
        return [through_init.max(g + p.mu + op.param.fan_out)]       # + dW^T @ g, aligned
    if kind in ("bias", "act", "reshape", "softmax"):
        return [g]
    if kind == "norm":
        return [g + (p.sigma if p else ONE) - xs[0]]
    if kind == "add":
        return [g, g]
    if kind == "mul":
        return [g + xs[1], g + xs[0]]
    if kind == "scale":
        return [g + factor]
    if kind == "contract":
        return [g + factor + xs[1], g + factor + xs[0]]
    if kind == "attend":
        probs, v = op.inputs
        summed = v.size - probs.size   # d(probs) sums g * v over v's trailing dims
        return [g + xs[1] + gradient_sum_gain(summed, a), g + xs[0]]
    raise NotImplementedError(kind)


def param_activation(op: Op, xs: list[Mono], a: Assumptions) -> Mono:
    """Gradient entries of the effective parameter are (output grad) + this.

    A shared (broadcast) vector parameter's gradient sums over its copies.
    """
    if op.kind == "linear":
        return xs[0]
    if op.kind in ("bias", "norm"):
        return gradient_sum_gain(_broadcast(op), a)   # times the normalised input / 1
    raise NotImplementedError(op.kind)
