import TensorEngine.Proofs.Programs.Rate.Param
import TensorEngine.Proofs.RankFree.RateAdapter

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- The existing inverse-square Cholesky calculus applies to polynomially weighted measures. -/
lemma cholRec_cv_fast {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {C : ℕ} (c : ℕ → Fin C) (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (hΓ : ∀ a b, Rate.CvI Rate.FastRate μ (fun n ω => Γ n ω a b) (Γ₀ a b))
    (k : ℕ) (hp : ∀ j < k, c j = c k → cholRec c Γ₀ j j ≠ 0 ∨
      Rate.FastRate fun n => μ n {ω | cholRec c (Γ n ω) j j ≠ 0}) (s : ℕ) :
    Rate.CvI Rate.FastRate μ (fun n ω => cholRec c (Γ n ω) k s) (cholRec c Γ₀ k s) := by
  apply (Rate.cvIFast_iff_weighted μ _ _).mpr
  intro p
  refine Rate.cholRec_cvI_deg c Rate.rateIdeal_invSqRate Γ Γ₀
    (fun a b => (Rate.cvIFast_iff_weighted μ _ _).mp (hΓ a b) p) k ?_ s
  exact fun j hj hc => (hp j hj hc).imp_right fun h =>
    (Rate.fast_event_iff_weighted μ _).mp h p

/-- Invert a convergent pivot whose zero limit is exactly stable outside fast tails. -/
lemma inv_pivot_cv_fast {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {Y : ∀ n, Ω n → ℝ} {y : ℝ} (hY : Rate.CvI Rate.FastRate μ Y y)
    (hy : y ≠ 0 ∨ Rate.FastRate fun n => μ n {ω | Y n ω ≠ 0}) :
    Rate.CvI Rate.FastRate μ (fun n ω => (Y n ω)⁻¹) y⁻¹ := by
  apply (Rate.cvIFast_iff_weighted μ _ _).mpr
  intro p
  exact Rate.inv_pivot_cvI_deg Rate.rateIdeal_invSqRate
    ((Rate.cvIFast_iff_weighted μ _ _).mp hY p)
    (hy.imp_right fun h => (Rate.fast_event_iff_weighted μ _).mp h p)

end TensorEngine.Programs.RankFree
