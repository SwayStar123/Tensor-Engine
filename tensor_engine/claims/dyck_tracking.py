"""P479: projected fluctuations for Borel tracking with variable widths."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "DyckTracking"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.DyckTracking.Projected",)
LEAN_OPENS: tuple[str, ...] = ("MeasureTheory", "ProbabilityTheory", "Matrix", "TensorEngine.Programs",
                               "TensorEngine.DyckTracking")
EXTRA_THEOREMS: tuple[str, ...] = ()

DYCK_PROJECTED_EXPONENTIAL = Claim(
    name="dyck_projected_exponential",
    used_by="No rule reads it: the bounded part of the projected fluctuation estimate in P479",
    statement=(
        "Lemma II.2(2) for the engine's standardised projected innovations with leverages at most one half. "
        "For Borel tests bounded by B, the average centred at the standard Gaussian means has two-sided "
        "tail at most 2 exp(-n eta^2/(4 B^2)), with no rank restriction."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}, Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) →
  ∀ {f : Fin n → ℝ → ℝ}, 0 < n → (∀ i, Measurable (f i)) → ∀ {B η : ℝ},
  0 < B → (∀ i x, |f i x| ≤ B) → 0 < η →
  stdPi n {e | η ≤ |deviation P f e|} ≤ ENNReal.ofReal (2 * Real.exp (-(n * η^2) / (4 * B^2)))
""",
)

DYCK_PROJECTED_VARIANCE = Claim(
    name="dyck_projected_variance",
    used_by="No rule reads it: the unbounded part of the projected fluctuation estimate in P479",
    statement=(
        "Mehler variance estimate for the same innovations, proved by taking the quadratic term of the log "
        "product inequality. For square-integrable Borel tests the mean square deviation is at most 2/n "
        "times the average marginal second moment, for projections of any rank."),
    terms=(),
    lean_identity="""
∀ {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ}, Pᵀ = P → P * P = P → (∀ i, P i i ≤ 1 / 2) →
  ∀ {f : Fin n → ℝ → ℝ}, (∀ i, Measurable (f i)) → (∀ i, MemLp (f i) 2 (gaussianReal 0 1)) →
  ∫ e, deviation P f e ^ 2 ∂stdPi n ≤ 2 / (n : ℝ)^2 * ∑ i, ∫ x, f i x ^ 2 ∂gaussianReal 0 1
""",
)

CLAIMS = (DYCK_PROJECTED_EXPONENTIAL, DYCK_PROJECTED_VARIANCE)

__all__ = claim_exports(globals())
