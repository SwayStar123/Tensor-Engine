"""Per-op scale rules: the shared helpers, and the dispatch to each op's primitive (`tensor_engine.primitives`).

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

The rule bodies live in the primitives; this module keeps what they share (`ParamScales`, the channels, the
sum and update gains, the term helpers). Rules read claims and these helpers through module globals at call
time, so tests can patch a claim in every module that holds it (`tests/patching.py`): every claim the rules
read is importable from here by name (`CLAIMS_USED`).
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, replace
from typing import Any, Protocol

from .assumptions import Assumptions, Choice, Coherence, GradientScale, Propagation, Structure, coherence
# Every claim the rules read (`CLAIMS_USED`: the helpers' below and the primitives'), importable here by name so a
# test can patch one in every module holding it (`tests/patching.py`); most are read in the primitives.
from .claims import (ACT_BACKWARD, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ, ACT_RELU_FORWARD, ACT_SIGMOID_FORWARD,
                     ADD_BACKWARD, ADD_BOUND, ADD_FORWARD, ALIGNED_UPDATE_ACTION, ATTEND_BACKWARD_PROBS,
                     ATTEND_BACKWARD_VALUES, ATTEND_MEAN_PLUS_NOISE, BROADCAST_BACKWARD_SUM, CONCAT_FORWARD,
                     CONTRACT_BACKWARD_KEYS, CONTRACT_BACKWARD_QUERIES, CONTRACT_INIT_FORWARD, CONTRACT_SELF_DIAGONAL,
                     EQUICORRELATED_SUM, EXPAND_FORWARD, FLAT_UPDATE_ACTION, GAIN_BACKWARD, GAIN_DELTA, GAIN_FORWARD,
                     GAIN_PARAM_GRADIENT, INDEPENDENT_UPDATE_ACTION, L2_NORM_BACKWARD, L2_NORM_OUTPUT, LERP_BACKWARD,
                     LERP_DELTA, LERP_FORWARD, LINEAR_BACKWARD_ALIGNED, LINEAR_BACKWARD_RANDOM, LINEAR_INIT_COHERENT, LINEAR_INIT_FORWARD,
                     LINEAR_ZERO_INIT_GROWN, MUL_BACKWARD, MUL_DELTA, MUL_FORWARD, NORMALIZED_RESIDUAL_BACKWARD,
                     NORMALIZED_RESIDUAL_FORWARD, RESHAPE_FORWARD, RESIDUAL_BACKWARD, RESIDUAL_DEPTH_BOUND,
                     RESIDUAL_FORWARD, RMS_NORM_BACKWARD, RMS_NORM_OUTPUT, ROPE_ROTATION, SIGN_UPDATE_COHERENCE,
                     SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT, SUM_OF_MEAN_PLUS_NOISE, TRANSPOSE_REUSE_ACTION)
from .exponents import ONE, Affine, Mono, frac, mono_max
from .graph import Op


class Channel(Choice):
    """Where a change per step comes from, which sets how it adds up over residual blocks (see `delta`)."""
    SHARED = "shared"   # set directly by a parameter update: blocks share its direction
    LOCAL = "local"     # update-driven, then rotated by a random init matrix: a random sum over blocks
    PROP = "prop"       # inherited from the residual stream: a random sum over blocks


class Context(Protocol):
    assumptions: Assumptions
    channel: Channel   # see `delta`

    def emit(self, channel: Channel, term: Any) -> None: ...

    def require_le(self, expr: Any, bound: Mono, why: str) -> None: ...

    def exact(self, op: Op, x: Any) -> Any: ...   # exact scale of a norm's input

    def factor(self, op: Op) -> Any: ...


@dataclass(frozen=True)
class ParamScales:
    """A weight is a random init part plus a grown part (the sum of its updates).

    sigma: entry scale of the random init part (None: zero init, no random part);
    mu:    entry scale of one update step (None: parameters frozen, i.e. the "prop" and "local"
           channels, which follow changes of the inputs only);
    grown: entry scale of the accumulated updates, present whether or not updates are live.
    The random part acts like a random matrix (CLT / spectral gains, rotating changes into the
    "local" channel); the grown part acts like an update (aligned, keeping its channel).
    """
    sigma: Any
    mu: Any
    grown: Any = None


# ----- gains of a sum over `size` terms (all exponents) -------------------------------------

def init_gain(size: Mono) -> Mono:
    """Sum of `size` independent random terms (CLT): the noise term of `claims.SUM_OF_MEAN_PLUS_NOISE`."""
    return size * SUM_OF_MEAN_PLUS_NOISE.coef(1, "size")


def sum_gains(size: Mono, how: Coherence | str, diluted_by: Mono = ONE) -> list[Mono]:
    """A sum of K = `size` terms of size 1, as a list of terms whose max is its size.

    Every sum in the engine is modelled the same way: each term is a common (coherent) direction
    of relative size K_eff^-1/2 plus an independent fluctuation, so the sum is
    K / sqrt(K_eff) + sqrt(K), i.e. max(K - K_eff/2, K/2) in exponents. ``how`` sets K_eff:
    "aligned" 1 (training has correlated the terms: LLN), "independent" K (CLT), "diluted"
    ``diluted_by`` (a shared direction diluted by that many independent contributions, e.g. the
    graph's P_eff positions), or a fraction beta: K^beta.
    When the axes of K and K_eff differ, neither term dominates everywhere; the solver then finds
    the min-of-power-laws rule (`solve._couplings`).
    """
    # claims.EQUICORRELATED_SUM: K unit terms of average pairwise correlation c = 1/K_eff have
    # E[(sum)^2] = K + K(K-1)c, within a factor 2 of K + K^2/K_eff (1 <= K_eff): max(K - K_eff/2, K/2) in
    # exponents. Only aligned (exact) and independent (factor 2) are covered; the c of "diluted" / beta is assumed.
    return _prune(EQUICORRELATED_SUM.exponent(size=size, effective=_effective_count(size, how, diluted_by)))


def _effective_count(size: Mono, how: Coherence | str, diluted_by: Mono = ONE) -> Mono:
    """K_eff of a sum of K = `size` terms (see `sum_gains`); ``how`` a `Coherence` or a fraction beta."""
    how = coherence(how)
    if how == Coherence.ALIGNED:        # c = 1 = K^-aligned_fraction (claims.EQUICORRELATED_SUM)
        return size * EQUICORRELATED_SUM.value("aligned_fraction")
    if how == Coherence.INDEPENDENT:    # c = 0, read as K_eff = K^independent_fraction
        return size * EQUICORRELATED_SUM.value("independent_fraction")
    effective = diluted_by if how == Coherence.DILUTED else size * frac(how)
    # claims.EQUICORRELATED_SUM's reading needs K_eff >= 1 (a correlation c = 1/K_eff <= 1)
    if isinstance(effective, Mono) and not ONE.le(effective):
        raise ValueError(f"effective count K_eff = {effective} < 1 ({how})")
    return effective


def _prune(terms: list) -> list:
    """Drop terms another term dominates on every axis (of two equal ones, the first is kept).

    Terms are compared through their difference, so this also works on `Affine` terms that differ by a
    constant (the same unknowns in each)."""
    def le(a, b) -> bool:
        diff = b - a
        if isinstance(diff, Affine):
            if diff.coeffs:
                return False
            diff = diff.const
        return ONE.le(diff)

    kept = []
    for i, t in enumerate(terms):
        if any(le(t, u) and (j < i or not le(u, t)) for j, u in enumerate(terms) if j != i):
            continue
        kept.append(t)
    return kept


def aligned_gain(size: Mono, how: Coherence | str) -> Mono:
    """Single-term `sum_gains` ("aligned" or "independent")."""
    (gain,) = sum_gains(size, how)
    return gain


def update_gains(fi: Mono, fo: Mono, how: Structure | str, positions: Mono = ONE, rank: Mono | None = None) -> list[Mono]:
    """RMS-to-RMS gain of an update dW with entries of size 1 on the layer's input (terms of a max).

    "flat" (flat spectrum over r = min(rank, fi, fo) directions; Muon, whose rank is that of the gradient it
        orthogonalises, ``rank`` = R, e.g. ~ the positions per step; None: R >= every fan): ||dW||_op =
        sqrt(fi fo / r), gain = fi - r/2 = max(fi - min(fi, fo)/2, fi - R/2). R = 1 is the aligned gain fi.
    Otherwise dW @ x is a sum over fan-in (`sum_gains`):
    "aligned" (rank one, built from past inputs): gain fi (LLN), the muP assumption.
    "sign" (Adam, sign descent: dW = sign(sum_p g_p x_p^T) over P positions): by Stein's lemma each
        input coordinate contributes a coherent sqrt(2/pi) c with c^2 ~ 1/P_eff plus an O(1)
        fluctuation: diluted by P_eff, gain max(fi - P_eff/2, fi/2). Derivation and
        checks: docs/findings.md.
    "independent": fi/2 (CLT).
    """
    if how == Structure.FLAT:            # claims.FLAT_UPDATE_ACTION: rank min(rank cap, fi, fo), one term per cap
        return _prune(_present(FLAT_UPDATE_ACTION, update=ONE, fan_in=fi, rank=fi.min(fo), cap=rank, x=ONE))
    if how == Structure.ALIGNED:         # claims.ALIGNED_UPDATE_ACTION
        return [fi * ALIGNED_UPDATE_ACTION.coef(0, "fan_in")]
    if how == Structure.SIGN:            # claims.SIGN_UPDATE_COHERENCE (Stein's lemma)
        return _prune(SIGN_UPDATE_COHERENCE.exponent(fan_in=fi, positions=positions))
    if how == Structure.INDEPENDENT:     # claims.INDEPENDENT_UPDATE_ACTION
        return [fi * INDEPENDENT_UPDATE_ACTION.coef(0, "fan_in")]
    return sum_gains(fi, how, positions)   # fractional coherences ("1/2", ...); validates ``how``


def propagation_gain(fi: Mono, fo: Mono, a: Assumptions) -> Mono:
    """RMS-to-RMS gain of a Gaussian W (entry scale 1) acting on a change of its input.

    Spectral: ||W||_op ~ sqrt(fi) + sqrt(fo), and RMS gain = ||W||_op * sqrt(fi / fo).
    """
    if a.delta_propagation == Propagation.INDEPENDENT:             # claims.LINEAR_INIT_FORWARD (input independent of W)
        return fi * LINEAR_INIT_FORWARD.coef(0, "fan_in")
    # claims.TRANSPOSE_REUSE_ACTION: attained by a change built by backprop through W itself, dx = W^T dy; applied to
    # every input change of W (for other dx an operator-norm upper bound, not proved)
    return mono_max(TRANSPOSE_REUSE_ACTION.exponent(sigma=ONE, fan_in=fi, fan_out=fo, dx=ONE, factor=ONE))


def _broadcast(op: Op) -> Mono:
    """Size of the dims a vector parameter is shared (broadcast) across."""
    return op.output.size - op.param.fan_out


def _bounded(ctx: Context, op: Op, x, what: str) -> None:
    ctx.require_le(x, ONE, f"{what} of {op.kind} {op.output.name} must be O(1)")


def _sum(*parts):
    """Sum of exponents, or None if any part is absent (a change that does not occur)."""
    if any(x is None for x in parts):
        return None
    total = parts[0]
    for x in parts[1:]:
        total = total + x
    return total


def _keep(*terms) -> list:
    return [t for t in terms if t is not None]


def _present(claim, **inputs) -> list:
    """The claim's exponent terms whose inputs are all present (None: no change in this channel)."""
    present = {name: value for name, value in inputs.items() if value is not None}
    kept = tuple(term for term in claim.terms if all(name in present for name, _ in term))
    return replace(claim, terms=kept).exponent(**present)


def _pick(terms: list, a: "Assumptions"):
    """Of a sum's coherent (training) and independent (CLT) terms, the one the assumptions select."""
    return terms[0] if a.gradient_scale == GradientScale.TRAINING else terms[1]


def _product_delta(a, da, b, db, gain: Mono) -> list:
    """Change of a bilinear product a*b (summed over `gain`): da*b + a*db + da*db (claims.MUL_DELTA)."""
    return [term + gain for term in _present(MUL_DELTA, a=a, da=da, b=b, db=db)]


# ----- rules: dispatched to the op's primitive ------------------------------------------------------------------

def forward(op: Op, xs: list, p: ParamScales | None, ctx: Context) -> list:
    """Terms of the output's scale at init (their max), from the inputs' scales ``xs`` (`Primitive.forward`)."""
    return primitives.of(op).forward(op, xs, p, ctx)


def delta(op: Op, xs: list, dxs: list, p: ParamScales | None, ctx: Context) -> list:
    """Terms for the change of op's output, for one change channel (``ctx.channel``) (`Primitive.delta`).

    Channels differ in how they add up over the L blocks of a residual stack:
    * "shared": set directly by a parameter update (dW @ x, a bias or gain update). Its
      direction comes from the backward signal, which all blocks share, so blocks add
      coherently.
    * "local": update-driven change that has since passed through a random init matrix
      (W @ dx). Each block's W is independent, so this adds like a random sum.
    * "prop": change inherited from the residual stream itself; also a random sum.
    Parameters are live only in the "shared" call (``p.mu is None`` otherwise).
    ``dxs[i] is None`` means input i has no change in this channel. A rule sends a term to
    another channel with ``ctx.emit``.
    """
    return primitives.of(op).delta(op, xs, dxs, p, ctx)


def backward(op: Op, xs: list[Mono], g: Mono, p: ParamScales | None, factor: Mono | None,
             a: Assumptions) -> list[Mono]:
    """Gradient scale w.r.t. each input, given gradient scale ``g`` of the output (`Primitive.backward`)."""
    return primitives.of(op).backward(op, xs, g, p, factor, a)


def param_activation(op: Op, xs: list[Mono], a: Assumptions, factor: Mono = ONE) -> Mono:
    """Gradient entries of the effective parameter are (output grad) + this (`Primitive.param_activation`).

    A shared (broadcast) vector parameter's gradient sums over its copies. A multiplier fused
    into a linear use scales that use's gradient contribution.

    Convention (audit item 11): this is the gradient of one position's loss. A weight's gradient over a
    batch also sums over positions (G = sum_p delta_p x_p^T), which adds sqrt(P) (independent positions)
    up to P (coherent) relative to this; the engine does not model that sum here, and the batch axis in
    `sde.py` (eps ~ B^-1/2 for the per-step noise of the mean-reduced loss) is not reconciled with the
    positions axis. Measured on the seq axis: parameter gradients carry +1/2 in log T (conformance).
    """
    return primitives.of(op).param_activation(op, xs, a, factor)


# The claims the shared helpers above read; each primitive declares its own (`Primitive.claims`).
HELPER_CLAIMS = ("SUM_OF_MEAN_PLUS_NOISE", "EQUICORRELATED_SUM", "FLAT_UPDATE_ACTION", "ALIGNED_UPDATE_ACTION",
                 "SIGN_UPDATE_COHERENCE", "INDEPENDENT_UPDATE_ACTION", "LINEAR_INIT_FORWARD", "TRANSPOSE_REUSE_ACTION",
                 "MUL_DELTA")

# names of the rules' own helpers that moved into a primitive's module, still readable from here
_MOVED = {"_l2_shift": ("norm", "l2_shift"), "concat_total": ("concat", "total")}


def __getattr__(name: str):
    """Read from the primitive registry on first use (the primitives import this module, so not at import):
    ``KINDS``, the registered op kinds; ``PARAM_KINDS``, those with a `param_activation` rule (the kinds whose ops
    can carry a parameter); ``CLAIMS_USED``, the names of every claim the rules read (the primitives' declared
    claims and the helpers'); and the helpers that moved into a primitive (``_MOVED``)."""
    if name == "KINDS":
        return primitives.KINDS
    if name == "PARAM_KINDS":
        return frozenset(kind for kind, prim in primitives.PRIMITIVES.items()
                         if type(prim).param_activation is not primitives.Primitive.param_activation)
    if name == "CLAIMS_USED":
        return frozenset(HELPER_CLAIMS).union(*(prim.claims for prim in primitives.PRIMITIVES.values()))
    if name in _MOVED:
        module, attr = _MOVED[name]
        return getattr(importlib.import_module(f"{__package__}.primitives.{module}"), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


from . import primitives  # noqa: E402  (last: the primitives import this module's helpers)
