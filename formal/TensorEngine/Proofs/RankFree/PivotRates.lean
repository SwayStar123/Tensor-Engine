import TensorEngine.Proofs.Programs.Rate.Param
import TensorEngine.Proofs.Programs.Rate.Fast

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Fast means that multiplying the tails by any polynomial still gives the inverse-square rate. -/
lemma fastRate_iff_scaled_invSqRate (a : ℕ → ℝ≥0∞) :
    Rate.FastRate a ↔ ∀ p : ℕ, Rate.InvSqRate (fun n => (n : ℝ≥0∞) ^ p * a n) := by
  constructor
  · intro h p
    obtain ⟨C, hC, hb⟩ := h (p + 2)
    refine ⟨C, hC, fun n hn => ?_⟩
    have h0 : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
    have htop := ENNReal.natCast_ne_top n
    have hmul := (ENNReal.le_div_iff_mul_le (Or.inl (pow_ne_zero _ h0))
      (Or.inl (ENNReal.pow_ne_top htop))).mp (hb n hn)
    apply (ENNReal.le_div_iff_mul_le (Or.inl (pow_ne_zero _ h0))
      (Or.inl (ENNReal.pow_ne_top htop))).mpr
    simpa only [pow_add, ← mul_assoc, mul_comm ((n : ℝ≥0∞) ^ p) (a n)] using hmul
  · intro h p
    obtain ⟨C, hC, hb⟩ := h p
    refine ⟨C, hC, fun n hn => ?_⟩
    have h0 : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
    have htop := ENNReal.natCast_ne_top n
    have hn1 : (1 : ℝ≥0∞) ≤ n := by exact_mod_cast hn
    apply (ENNReal.le_div_iff_mul_le (Or.inl (pow_ne_zero _ h0))
      (Or.inl (ENNReal.pow_ne_top htop))).mpr
    rw [mul_comm]
    have hd : (1 : ℝ≥0∞) ≤ (n : ℝ≥0∞) ^ 2 := one_le_pow₀ hn1
    exact (hb n hn).trans (by simpa only [div_one] using (ENNReal.div_le_div_left hd C))

/-- The existing inverse-square Cholesky calculus applies to polynomially weighted measures. -/
lemma cholRec_cv_fast {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {C : ℕ} (c : ℕ → Fin C) (Γ : ∀ n, Ω n → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (hΓ : ∀ a b, Rate.CvI Rate.FastRate μ (fun n ω => Γ n ω a b) (Γ₀ a b))
    (k : ℕ) (hp : ∀ j < k, c j = c k → cholRec c Γ₀ j j ≠ 0 ∨
      Rate.FastRate fun n => μ n {ω | cholRec c (Γ n ω) j j ≠ 0}) (s : ℕ) :
    Rate.CvI Rate.FastRate μ (fun n ω => cholRec c (Γ n ω) k s) (cholRec c Γ₀ k s) := by
  intro ε hε
  apply (fastRate_iff_scaled_invSqRate _).2
  intro p
  let ν (n : ℕ) := (n : ℝ≥0∞) ^ p • μ n
  have hg (a b : ℕ) : Rate.CvI Rate.InvSqRate ν (fun n ω => Γ n ω a b) (Γ₀ a b) := by
    intro δ hδ
    simpa only [ν, Measure.smul_apply, smul_eq_mul] using
      (fastRate_iff_scaled_invSqRate _).1 (hΓ a b δ hδ) p
  have hz (j : ℕ) (hj : j < k) (hc : c j = c k) :
      cholRec c Γ₀ j j ≠ 0 ∨ Rate.InvSqRate (fun n => ν n {ω | cholRec c (Γ n ω) j j ≠ 0}) :=
    (hp j hj hc).imp_right fun h => by
      simpa only [ν, Measure.smul_apply, smul_eq_mul] using (fastRate_iff_scaled_invSqRate _).1 h p
  simpa only [ν, Measure.smul_apply, smul_eq_mul] using
    Rate.cholRec_cvI_deg c Rate.rateIdeal_invSqRate Γ Γ₀ hg k hz s ε hε

/-- Invert a convergent pivot whose zero limit is exactly stable outside fast tails. -/
lemma inv_pivot_cv_fast {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {Y : ∀ n, Ω n → ℝ} {y : ℝ} (hY : Rate.CvI Rate.FastRate μ Y y)
    (hy : y ≠ 0 ∨ Rate.FastRate fun n => μ n {ω | Y n ω ≠ 0}) :
    Rate.CvI Rate.FastRate μ (fun n ω => (Y n ω)⁻¹) y⁻¹ := by
  intro ε hε
  apply (fastRate_iff_scaled_invSqRate _).2
  intro p
  let ν (n : ℕ) := (n : ℝ≥0∞) ^ p • μ n
  have hg : Rate.CvI Rate.InvSqRate ν Y y := by
    intro δ hδ
    simpa only [ν, Measure.smul_apply, smul_eq_mul] using
      (fastRate_iff_scaled_invSqRate _).1 (hY δ hδ) p
  have hz : y ≠ 0 ∨ Rate.InvSqRate (fun n => ν n {ω | Y n ω ≠ 0}) :=
    hy.imp_right fun h => by
      simpa only [ν, Measure.smul_apply, smul_eq_mul] using (fastRate_iff_scaled_invSqRate _).1 h p
  simpa only [ν, Measure.smul_apply, smul_eq_mul] using
    Rate.inv_pivot_cvI_deg Rate.rateIdeal_invSqRate hg hz ε hε

end TensorEngine.Programs.RankFree
