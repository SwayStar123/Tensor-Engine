"""Optimizer update upper bounds that hold for any gradient history (P448 T3 §6): Muon's Newton-Schulz peak and damped
Adam's history-max bound.

Lean: statements generated into `formal/TensorEngine/Generated/UpdateBounds.lean`; proofs in
`formal/TensorEngine/Proofs/UpdateBounds.lean`."""
from __future__ import annotations

from .core import F, Bounds, Claim, claim_exports
from .updates import NEWTON_SCHULZ_BAND

AREA = "UpdateBounds"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.OpsReal.Updates",)
EXTRA_THEOREMS: tuple[str, ...] = ()

_QUINTIC = "(fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5)"

NEWTON_SCHULZ_PEAK = Claim(
    name="newton_schulz_peak",
    bounds=Bounds.UPPER,
    used_by=("calculus.Orthogonal.entry (Muon's spectral upper bound: the upper half of "
             "newton_schulz.orthogonal_saturated_branch, and the band's hi in newton_schulz.spectrum_status)"),
    statement=("The executed quintic p(t) = 3.4445 t - 4.7750 t^3 + 2.0315 t^5 keeps every normalised singular value "
               "t in [0, hi] below the peak 1.2024 after any number k >= 1 of steps, and p^k(t) >= 0: the maximum "
               "of p on [0, hi] is 1.202369. The factor p(t)/t = 3.4445 - 4.7750 t^2 + 2.0315 t^4 is positive for "
               "every real t (its discriminant in t^2 is -5.19 < 0), so p(t) > 0 for t > 0. So Muon's update has "
               "operator norm at most 1.2024 lr at any K >= 1, with no hypothesis on the gradient's spectrum."),
    terms=(),
    constants=(("hi", NEWTON_SCHULZ_BAND.value("hi")), ("peak", F(1503, 1250))),
    lean_identity=f"""
(∀ (k : ℕ) (t : ℝ), 1 ≤ k → 0 ≤ t → t ≤ {{k_hi}} →
  0 ≤ {_QUINTIC}^[k] t ∧
    {_QUINTIC}^[k] t ≤ {{k_peak}}) ∧
∀ x : ℝ, 0 < 3.4445 + -4.7750 * x ^ 2 + 2.0315 * x ^ 4
""",
)

ADAM_DAMPED_HISTORY = Claim(
    name="adam_damped_history",
    bounds=Bounds.UPPER,
    used_by=("calculus.Elementwise.eps (damped Adam: the step below its eps is the gradient over eps) and "
             "onset.orders (the accumulated change reads the history max of the gradient orders, sound under "
             "momentum; a per-step reading of the current gradient alone is not an upper bound once gradients "
             "fall)"),
    statement=("On the executed damped Adam update (`Ops.adamUpdate`, 1-based step t over the gradients g_1..g_t, "
               "eps > 0, b1 >= 0, any b2): |u_t| <= (sum_k a_k |g_{k+1}|) / eps with a = `Ops.emaWeights b1 t`, the "
               "bias-corrected first-moment weights, which are nonnegative. With b1 < 1 they sum to one, so "
               "|u_t| <= max_{l <= t} |g_l| / eps: the damped step is bounded by the history max of the gradient, "
               "not by the current one (T3 §6, the damped branch lr + min(0, max_l G_l - ord eps))."),
    terms=(),
    lean_identity="""
(∀ (b1 b2 eps : ℝ) (g : ℕ → ℝ) (t : ℕ), 0 ≤ b1 → 0 < eps →
  |Ops.adamUpdate b1 b2 eps g t| ≤ (∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)|) / eps) ∧
∀ (b1 b2 eps M : ℝ) (g : ℕ → ℝ) (t : ℕ), 0 ≤ b1 → b1 < 1 → 0 < eps → 1 ≤ t →
  (∀ l, 1 ≤ l → l ≤ t → |g l| ≤ M) → |Ops.adamUpdate b1 b2 eps g t| ≤ M / eps
""",
)

CLAIMS = (NEWTON_SCHULZ_PEAK, ADAM_DAMPED_HISTORY)

__all__ = claim_exports(globals())
