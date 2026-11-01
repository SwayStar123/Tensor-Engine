/- Structural facts about the real-ratio recursion: stages extend each other, rows read only their prefix, the
   hat covariance is positive semidefinite, the first k hats of a later stage have stage k's law, and only the
   ratios of ρ matter. -/
import TensorEngine.Proofs.VardimReal.RealRecursion
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

theorem Spec.stage_cov_of_le {k T : ℕ} (hk : k ≤ T) {i j : ℕ} (hi : i < k) (hj : j < k) :
    (S.stage ρ T).cov i j = (S.stage ρ k).cov i j := by
  sorry

theorem Spec.stage_coef_of_le {k T : ℕ} (hk : k ≤ T) {i : ℕ} (hi : i < k) (j : ℕ) :
    (S.stage ρ T).coef i j = (S.stage ρ k).coef i j := by
  sorry

theorem Spec.row_congr {a a' : ℕ → ℕ → ℝ} {h h' : ℕ → ℝ} {k : ℕ}
    (ha : ∀ i < k, ∀ j, a i j = a' i j) (hh : ∀ i < k, h i = h' i) : S.row a h k = S.row a' h' k := by
  sorry

theorem Spec.row_castLE (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) {k k' : ℕ} (hk : k ≤ k') (t : Fin k) :
    S.row a h k' (Fin.castLE hk t) = S.row a h k t := by
  sorry

theorem Spec.stage_posSemidef {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (hρ : ∀ c, 0 < ρ c)
    {k : ℕ} (hk : k ≤ T) : ((S.stage ρ k).hatCov k).PosSemidef := by
  sorry

/-- The first k hats of stage T have the law of stage k's hats. -/
theorem Spec.expect_stage_of_le {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (hρ : ∀ c, 0 < ρ c)
    {k : ℕ} (hk : k ≤ T) (f : (ℕ → ℝ) → ℝ) (hf : ∀ h h', (∀ i < k, h i = h' i) → f h = f h')
    (hm : AEStronglyMeasurable (fun h : EuclideanSpace ℝ (Fin k) => f (padHats h))
      (multivariateGaussian 0 ((S.stage ρ k).hatCov k))) :
    (S.stage ρ T).expect T f = (S.stage ρ k).expect k f := by
  sorry

/-- Only the ratios of ρ enter the recursion. -/
theorem Spec.stage_smul {κ : ℝ} (hκ : κ ≠ 0) (k : ℕ) : S.stage (fun c => κ * ρ c) k = S.stage ρ k := by
  sorry

theorem Spec.realLimit_smul {κ : ℝ} (hκ : κ ≠ 0) {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) :
    S.realLimit (fun c => κ * ρ c) c ψ = S.realLimit ρ c ψ := by
  sorry

end TensorEngine.VardimReal
