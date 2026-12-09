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
    used_by=("the upper end of `newton_schulz_band` (hi = 121/100, read by newton_schulz.spectrum_status and "
             "newton_schulz.orthogonal_saturated_branch), sharpened to the iterate's peak 1503/1250 for k >= 1; the "
             "engine still reads 121/100 (exponents unchanged)"),
    statement=("The executed quintic p(t) = 3.4445 t - 4.7750 t^3 + 2.0315 t^5 maps every normalised singular value "
               "t in [0, hi] into [0, 1.2024] after any k >= 1 steps: p's maximum on [0, hi] is 1.202369, and "
               "p(t)/t = 3.4445 - 4.7750 t^2 + 2.0315 t^4 is positive for every real t."),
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
    used_by=("calculus.Elementwise.below_damping_degree (degree 1 below eps) and onset.orders' accumulated "
             "change, the running max of the step orders (its grown state, T3 §6)"),
    statement=("On the executed damped Adam update (`Ops.adamUpdate`, step t over g_1..g_t, eps > 0, b1 >= 0, any "
               "b2): |u_t| <= (sum_k a_k |g_{k+1}|) / eps with a = `Ops.emaWeights b1 t`, the nonnegative "
               "bias-corrected first-moment weights. With b1 < 1 they sum to one, so |u_t| <= max_{l <= t} |g_l| / "
               "eps: the history max of the gradient, not the current one. The undamped half (|u_t| at most a "
               "constant of b1, b2, t: the update at most lr) is `adam_step_bound`'s."),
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
