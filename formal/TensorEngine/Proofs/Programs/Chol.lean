/- The Cholesky / Gram-Schmidt coefficient map `cholRec`: unfolding equations and measurability in the Gram
   matrix. Its continuity in probability (`cholRec_cvp`, `cholRec_cvp_deg`) is in `ProgramsAS/Param.lean`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M)

lemma cholRec_lt_same (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (h : s < k) (hm : mat s = mat k) :
    cholRec mat Γ k s = (Γ k s - ∑ t : Fin s, if mat t = mat k then cholRec mat Γ s t * cholRec mat Γ k t
      else 0) / cholRec mat Γ s s := by
  rw [cholRec, dif_pos h, if_pos hm]

lemma cholRec_lt_ne (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (h : s < k) (hm : mat s ≠ mat k) :
    cholRec mat Γ k s = 0 := by
  rw [cholRec, dif_pos h, if_neg hm]

lemma cholRec_diag (Γ : ℕ → ℕ → ℝ) (k : ℕ) :
    cholRec mat Γ k k = Real.sqrt (Γ k k - ∑ t : Fin k, if mat t = mat k then cholRec mat Γ k t ^ 2 else 0) := by
  rw [cholRec, dif_neg (lt_irrefl k), dif_pos rfl]

lemma cholRec_gt (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (h : k < s) : cholRec mat Γ k s = 0 := by
  rw [cholRec, dif_neg (by omega), dif_neg (by omega)]

lemma cholRec_eq_zero_of_ne (Γ : ℕ → ℕ → ℝ) {k s : ℕ} (hm : mat s ≠ mat k) : cholRec mat Γ k s = 0 := by
  rcases lt_trichotomy s k with h | rfl | h
  · exact cholRec_lt_ne mat Γ h hm
  · exact absurd rfl hm
  · exact cholRec_gt mat Γ h

theorem measurable_cholRec {Ω : Type*} [MeasurableSpace Ω] {Γ : Ω → ℕ → ℕ → ℝ}
    (hΓ : ∀ a b, Measurable fun ω => Γ ω a b) : ∀ k s, Measurable fun ω => cholRec mat (Γ ω) k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s k with h | rfl | h
  · by_cases hm : mat s = mat k
    · simp_rw [cholRec_lt_same mat _ h hm]
      refine ((hΓ k s).sub (Finset.measurable_sum _ fun t _ => ?_)).div (ihk s h s)
      by_cases ht : mat (t : ℕ) = mat k
      · simp only [ht, ite_true]
        exact (ihk s h t).mul (ihs t (t.isLt))
      · simp only [ht, ite_false]
        exact measurable_const
    · simp_rw [cholRec_lt_ne mat _ h hm]
      exact measurable_const
  · simp_rw [cholRec_diag]
    refine ((hΓ s s).sub (Finset.measurable_sum _ fun t _ => ?_)).sqrt
    by_cases ht : mat (t : ℕ) = mat s
    · simp only [ht, ite_true]
      exact (ihs t t.isLt).pow_const 2
    · simp only [ht, ite_false]
      exact measurable_const
  · simp_rw [cholRec_gt mat _ h]
    exact measurable_const

end TensorEngine.Programs
