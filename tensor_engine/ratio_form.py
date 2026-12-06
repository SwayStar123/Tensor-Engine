"""A step's ratio form and the AdamSde claims each form carries.

A step has a ratio form where one entry's step is N / (sqrt(V) + eps): N a sum of first-moment `Part`s of that entry's
gradients, V a running mean of squared gradients (the entry's own, or its row's or column's). Transforms derive their
form (`calculus.Transform.ratio_form`); each claim group below states the forms it proves something about, so a
composed step carries every claim its form meets, whatever transform built it.
"""
from __future__ import annotations

import dataclasses
import functools
from fractions import Fraction
from typing import Callable

from .claims import (ADAM_SDE_CENTRING, ADAM_SDE_CROSS_COVARIANCE, ADAM_SDE_EMA_INTEGRATED_COVARIANCE_EFREE,
                     ADAM_SDE_EMA_LINEAR_RESPONSE, ADAM_SDE_EMA_LINEAR_RESPONSE_EFREE, ADAM_SDE_EMA_NEG_MOMENT,
                     ADAM_SDE_EXECUTED_TIE, ADAM_SDE_INTEGRATED_COVARIANCE, ADAM_SDE_LIMIT_CLASSES,
                     ADAM_SDE_LIMIT_COLUMN_SUMS, ADAM_SDE_LIMIT_DECAY, ADAM_SDE_LINEAR_RESPONSE,
                     ADAM_SDE_LINEAR_RESPONSE_UNIFORM, ADAM_SDE_MIXTURE_COVARIANCE_EFREE, ADAM_SDE_MIXTURE_EFREE,
                     ADAM_SDE_MIXTURE_LINEAR_RESPONSE, ADAM_SDE_MIXTURE_TIE, ADAM_SDE_NEG_MOMENT,
                     ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SCALED_LINEAR_RESPONSE, ADAM_SDE_SCALED_SUSCEPTIBILITY_BOUNDS,
                     ADAM_SDE_SCALED_VAR_M_LOWER, ADAM_SDE_SUSCEPTIBILITY, ADAM_SDE_SUSCEPTIBILITY_BOUNDS,
                     ADAM_SDE_VAR_M_LOWER)
from .linear_filter import Filter, Part
from .symbolic_betas import Gaps, NotEvaluated, as_gaps, depends_on


@dataclasses.dataclass(frozen=True)
class ResponseScope:
    """What a transform's ``response_claims`` prove and leave open, in the words `sde.schedule` states them in."""
    proved: str     # what the claims prove, with the hypotheses it holds under
    gaps: str       # what only papers prove, and what stays assumed
    window: str     # the condition on the betas under which they hold uniformly over the window
    window_why: str  # what the condition is for: the claim constant that needs it, and what does not
    window_holds: Callable[[tuple[float, float]], bool]


@dataclasses.dataclass(frozen=True)
class RatioForm:
    """One entry's step N / (sqrt(V) + eps): N the ``numerator`` parts' filters of the entry's gradients, V the
    ``second`` part's filter of squared gradients, the entry's own (``per_entry``) or its block's mean."""
    numerator: tuple[Part, ...]
    second: Part
    per_entry: bool


def adam_update(betas) -> RatioForm:
    """The form `Ops.adamUpdate` executes: bias-corrected EMAs of g at beta1 and of g^2 at beta2, per entry."""
    return RatioForm((Part(Filter.ema(betas[0]), corrected=True),), Part(Filter.ema(betas[1]), corrected=True), True)


@functools.cache
def symbolic_form(transform) -> RatioForm | None:
    """``transform``'s ratio form at symbolic betas; None also where its filters are not rational in them (no claim
    reads a form it cannot compare exactly)."""
    try:
        return transform.ratio_form(Gaps.betas())
    except NotEvaluated:
        return None


def executes_adam_update(transform) -> bool:
    """Whether ``transform``'s step is `Ops.adamUpdate`'s form at every betas."""
    return symbolic_form(transform) == adam_update(Gaps.betas())


def diagonal_metric(transform) -> bool:
    """Whether ``transform``'s step is P N per entry, P = 1 / (sqrt(V_hat) + eps) with V_hat the bias-corrected EMA of
    g^2 at beta2: a fixed diagonal quadratic metric on its first moment."""
    form = symbolic_form(transform)
    return form is not None and form.per_entry and form.second == adam_update(Gaps.betas()).second


def _weight(part: Part) -> Fraction | None:
    """w where ``part`` is an uncorrected EMA scaled by a constant w >= 0 (w (1 - r) r^k), else None."""
    f = part.filter
    if part.corrected or len(f.taps) != 1 or len(f.tails) != 1 or f.taps[0] != f.tails[0][0]:
        return None
    w = as_gaps(f.taps[0] / (1 - f.tails[0][1]))
    if any(depends_on(w, i) for i in range(w.size)):
        return None
    value = w.num.get((0,) * w.size, Fraction(0))
    return value if value >= 0 else None


def _mixture(form: RatioForm, betas) -> bool:
    """Adam's update with uncorrected scaled EMAs added to its numerator (`adam_sde_mixture_tie`'s rows)."""
    adam = adam_update(betas)
    head, *slow = form.numerator
    return (form.second == adam.second and form.per_entry and head == adam.numerator[0] and bool(slow)
            and all(_weight(part) is not None for part in slow))


def _second_moment_memory_positive(betas) -> bool:
    return 0 < betas[1] < 1


ADAM_RESPONSE_SCOPE = ResponseScope(
    proved="centring, R'(0) = J with two-sided bounds, the r^2 remainder and the integrated covariance at r = 0 "
           "within two-sided bounds, and, for every memory class (any beta clocks with beta2 >= bmin > 0), the "
           "horizon increment's drift and diffusion of order sqrt(K) and K, so lr ~ (B/D)^(1/2), and decay ~ B/D for a "
           "fixed retention over the horizon (the trajectory-matching convention), with explicit bounds for K >= phi^2 "
           "(thresholds in docs/formalization.md; Theta only, no limit constants), all at a frozen parameter with "
           "the weak force f/s = phi/sqrt(K) of K executed steps and eps = e s co-scaled with the noise s",
    gaps="Paper proofs only (docs/research/adam_sde_theorem.md): the sharp (1 - beta2) log N regime (C5, and its "
         "block converse C6), the Var M_K asymptotics beyond Theta(K) (D3). Not derived: the beta-clock exponents (no "
         "claim derives 1 - beta ~ B/D; the frozen model is indifferent to the clocks, they come from the memory "
         "class), the moving-parameter SDE limit (Lean proves the frozen-parameter horizon increment, so the joint "
         "limit stays assumed), non-Gaussian innovations.",
    window="beta2 > 0",
    window_why="the horizon result uses adam_sde_ema_linear_response_efree from step 7 (steps 1-6 bounded "
               "pathwise, |u_t| <= sqrt(Lambda_t), Lambda^2 <= 6/bmin^5), uniform in t and K when beta2(K) >= bmin "
               "across scales (constant betas: automatic), with no condition on beta1",
    window_holds=_second_moment_memory_positive)
MIXTURE_RESPONSE_SCOPE = ResponseScope(
    proved="at a frozen parameter with constant f, s over the window and eps = e s co-scaled with the noise: "
           "centring; R'(0) = J with the scaled susceptibility's lower bound, its upper bound A/e (A = 1 + "
           "alpha (1 - beta3^t), vacuous at the shipped e) and the e-free J <= (1 + alpha) sqrt(3 K1) from "
           "step 3; the r^2 remainder, e-free for |r| <= 1 from step 7 ((1 + alpha)(K1 + 2 sqrt(2 K3)), "
           "adam_sde_mixture_efree) and with 1/e^2 constants, linear in 1 + alpha, at steps 1-6 and for "
           "|r| > 1; Var M_K >= K; the integrated covariance at r = 0, e-free as sqrt(Var S_K) <= (1 + alpha) "
           "((3 K2)^(1/4) sqrt(6K) + 8/bmin^(3/2)) (adam_sde_mixture_covariance_efree), its two-sided bounds "
           "keeping 1/e^2 and (sqrt 3 + e)^-2 constants (K1, K2, K3: the beta2 row's negative moments, "
           "adam_sde_ema_neg_moment)",
    gaps="Paper proofs only (docs/research/adam_sde_theorem.md): the covariance for r != 0 near 0, the "
         "Var M_K asymptotics beyond Var M_K >= K (D3 for the fast rows; the slow rows add at most alpha to "
         "each W_k), the sharp (1 - beta2) log N regime (C5, C6). Not derived: the horizon increment's "
         "exponents (adam_sde_limit_classes is Adam's rows, not the mixture's), the beta-clock exponents (no "
         "claim derives 1 - beta ~ B/D; the frozen model is indifferent to the clocks, they come from the "
         "memory class), the moving-parameter SDE limit, non-Gaussian innovations.",
    window=ADAM_RESPONSE_SCOPE.window,
    window_why="the remainder constants are uniform in t for beta2 > 0 (adam_sde_mixture_linear_response, "
               "adam_sde_mixture_efree; the beta2 row alone sets the denominator), linear in 1 + alpha, with "
               "no condition on beta1 or beta3",
    window_holds=ADAM_RESPONSE_SCOPE.window_holds)


@dataclasses.dataclass(frozen=True)
class RatioClaims:
    """The claims proving a form's step centred under sign-symmetric innovations, its fixed-memory response, and what
    those leave open (`calculus.Transform.centring_claims`)."""
    centring: tuple = ()
    response: tuple = ()
    scope: ResponseScope | None = None


@functools.cache
def ratio_claims(form: RatioForm | None) -> RatioClaims:
    """Each claim group's forms, read at symbolic betas: `Ops.adamUpdate`'s carries the tie and Adam's response;
    Adam's with uncorrected scaled EMAs added, the mixture tie and its response; any other form centring alone (one
    coordinate's Σ a g / (√(Σ c g²) + eps) over its window, a block's other entries in V with a = 0)."""
    betas = Gaps.betas()
    if form is None:
        return RatioClaims()
    if form == adam_update(betas):
        centring = (ADAM_SDE_EXECUTED_TIE, ADAM_SDE_CENTRING)
        return RatioClaims(centring, centring + (
            ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SUSCEPTIBILITY, ADAM_SDE_SUSCEPTIBILITY_BOUNDS,
            ADAM_SDE_LINEAR_RESPONSE, ADAM_SDE_NEG_MOMENT, ADAM_SDE_LINEAR_RESPONSE_UNIFORM,
            ADAM_SDE_EMA_LINEAR_RESPONSE, ADAM_SDE_INTEGRATED_COVARIANCE, ADAM_SDE_CROSS_COVARIANCE,
            ADAM_SDE_VAR_M_LOWER, ADAM_SDE_EMA_NEG_MOMENT, ADAM_SDE_EMA_LINEAR_RESPONSE_EFREE,
            ADAM_SDE_EMA_INTEGRATED_COVARIANCE_EFREE, ADAM_SDE_LIMIT_COLUMN_SUMS, ADAM_SDE_LIMIT_CLASSES,
            ADAM_SDE_LIMIT_DECAY), ADAM_RESPONSE_SCOPE)
    if _mixture(form, betas):
        centring = (ADAM_SDE_MIXTURE_TIE, ADAM_SDE_CENTRING)
        return RatioClaims(centring, centring + (
            ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SUSCEPTIBILITY, ADAM_SDE_SCALED_SUSCEPTIBILITY_BOUNDS,
            ADAM_SDE_SCALED_LINEAR_RESPONSE, ADAM_SDE_MIXTURE_LINEAR_RESPONSE, ADAM_SDE_MIXTURE_EFREE,
            ADAM_SDE_INTEGRATED_COVARIANCE, ADAM_SDE_MIXTURE_COVARIANCE_EFREE, ADAM_SDE_CROSS_COVARIANCE,
            ADAM_SDE_SCALED_VAR_M_LOWER), MIXTURE_RESPONSE_SCOPE)
    return RatioClaims((ADAM_SDE_CENTRING,))
