import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.RouteFlips.Gate

/-!
# The flip part's mean square is `p` times its conditional size (p22 Theorem 6, (14), (16))

The flip part vanishes off the flip event, so its mean square is the flip probability times its
conditional mean square: its RMS is `Θ(√p)` when the conditional jump energy is two-sided bounded. The
expert-contrast condition (14) supplies that two-sided bound pointwise; (16) is the moment version
for an unbounded diameter.
-/

namespace TensorEngine.RouteFlips

open MeasureTheory Finset

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Theorem 6: if the flip part `j` (any real "size" variable, e.g. `‖J‖`) vanishes off the flip event
`Φ` and its conditional mean square on `Φ` lies in `[j₋², j₊²]`, its RMS lies in `[j₋ √p, j₊ √p]`,
`p = μ Φ`. -/
theorem flip_rms_bounds (j : Ω → ℝ) (Φ : Set Ω) (hΦ : MeasurableSet Φ)
    (hj : Integrable (fun ω => j ω ^ 2) μ) (hoff : ∀ ω ∉ Φ, j ω = 0) (jlo jhi : ℝ)
    (hjlo : 0 ≤ jlo) (hjhi : 0 ≤ jhi)
    (hlo : jlo ^ 2 * (μ Φ).toReal ≤ ∫ ω in Φ, j ω ^ 2 ∂μ)
    (hhi : ∫ ω in Φ, j ω ^ 2 ∂μ ≤ jhi ^ 2 * (μ Φ).toReal) :
    (∫ ω, j ω ^ 2 ∂μ = ∫ ω in Φ, j ω ^ 2 ∂μ) ∧
      jlo * Real.sqrt (μ Φ).toReal ≤ Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ∧
      Real.sqrt (∫ ω, j ω ^ 2 ∂μ) ≤ jhi * Real.sqrt (μ Φ).toReal := by
  sorry

/-- (16): with `|j| ≤ D` and `j = 0` off `Φ`, the mean square is at most `R² p + E[D² 1{D > R}]`. -/
theorem flip_moment_le (j D : Ω → ℝ) (Φ : Set Ω) (hΦ : MeasurableSet Φ) (hD : Measurable D)
    (hD2 : Integrable (fun ω => D ω ^ 2) μ) (hj : AEStronglyMeasurable j μ)
    (hjD : ∀ ω, |j ω| ≤ D ω) (hoff : ∀ ω ∉ Φ, j ω = 0) (R : ℝ) (hR : 0 ≤ R) :
    ∫ ω, j ω ^ 2 ∂μ ≤ R ^ 2 * (μ Φ).toReal + ∫ ω in {ω | R < D ω}, D ω ^ 2 ∂μ := by
  sorry

variable {E : ℕ} {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- (14), pointwise: if the post-step experts' Gram form is two-sided bounded on zero-sum weight
vectors (`λ‖x‖² ≤ ‖Σ x_e F' e‖² ≤ Λ‖x‖²` for `Σ x = 0`) and the post-step scores of the old and new
selections span at most `B0`, a flip's part satisfies `2λ e^{-2B0}/k² ≤ ‖J‖² ≤ 2Λ`. -/
theorem flip_part_sq_bounds (k : ℕ) (hk : 0 < k) (A B : Finset (Fin E)) (s' : Fin E → ℝ)
    (F' : Fin E → V) (lam Lam B0 : ℝ) (hAk : A.card = k) (hB : TopK k B s') (hflip : A ≠ B)
    (hspan : ∀ i ∈ A ∪ B, ∀ j ∈ A ∪ B, s' i - s' j ≤ B0)
    (hgram : ∀ x : Fin E → ℝ, ∑ e, x e = 0 →
      lam * ∑ e, x e ^ 2 ≤ ‖∑ e, x e • F' e‖ ^ 2 ∧ ‖∑ e, x e • F' e‖ ^ 2 ≤ Lam * ∑ e, x e ^ 2) :
    2 * lam * Real.exp (-2 * B0) / k ^ 2 ≤ ‖routed B s' F' - routed A s' F'‖ ^ 2 ∧
      ‖routed B s' F' - routed A s' F'‖ ^ 2 ≤ 2 * Lam := by
  sorry

end TensorEngine.RouteFlips
