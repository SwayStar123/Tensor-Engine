import TensorEngine.Proofs.WidthRegion.ClassB

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi stdG)

noncomputable section

namespace TensorEngine.WidthRegion

section
variable {h v : ℝ → ℝ} {Ch Cv : ℝ} {ph pv : ℕ}

lemma growth_mean (hh : ∀ t, |h t| ≤ Ch * (1 + |t| ^ ph)) :
    ∀ t, |t * h t| ≤ (2 * Ch) * (1 + |t| ^ (ph + 1)) := by
  intro t
  have hC := nonneg_of_growth hh
  have h1 : |t| ≤ 1 + |t| ^ (ph + 1) := by
    rcases le_total |t| 1 with h | h
    · linarith [pow_nonneg (abs_nonneg t) (ph + 1)]
    · have : |t| ^ 1 ≤ |t| ^ (ph + 1) := pow_le_pow_right₀ h (by omega)
      linarith
  calc |t * h t| = |t| * |h t| := abs_mul _ _
    _ ≤ |t| * (Ch * (1 + |t| ^ ph)) := mul_le_mul_of_nonneg_left (hh t) (abs_nonneg _)
    _ = Ch * (|t| + |t| ^ (ph + 1)) := by ring
    _ ≤ Ch * (2 * (1 + |t| ^ (ph + 1))) := by
        refine mul_le_mul_of_nonneg_left ?_ hC
        linarith
    _ = _ := by ring

lemma growth_sq_h (hh : ∀ t, |h t| ≤ Ch * (1 + |t| ^ ph)) :
    ∀ t, |h t ^ 2| ≤ (2 * Ch ^ 2) * (1 + |t| ^ (ph * 2)) := by
  intro t
  have hC := nonneg_of_growth hh
  rw [abs_pow]
  calc |h t| ^ 2 ≤ (Ch * (1 + |t| ^ ph)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hh t) 2
    _ = Ch ^ 2 * (1 + |t| ^ ph) ^ 2 := by ring
    _ ≤ Ch ^ 2 * (2 * (1 + |t| ^ (ph * 2))) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
        have : (|t| ^ ph) ^ 2 = |t| ^ (ph * 2) := by rw [← pow_mul]
        nlinarith [sq_nonneg (|t| ^ ph - 1)]
    _ = _ := by ring


lemma measurable_meanProd (hhm : Measurable h) (a : ℕ) : Measurable (meanProd h : (Fin a → ℝ) → ℝ) := by
  unfold meanProd
  have := hhm
  fun_prop

lemma measurable_meanSq (hhm : Measurable h) (a : ℕ) : Measurable (meanSq h : (Fin a → ℝ) → ℝ) := by
  unfold meanSq
  have := hhm
  fun_prop

lemma measurableSet_badProd (hhm : Measurable h) (hvm : Measurable v) (a b : ℕ) (ε : ℝ) :
    MeasurableSet {p : (Fin a → ℝ) × (Fin b → ℝ) |
      ε ≤ |(∑ j, v (mixture h p.1 p.2 j)) / b - centre h v (√((a : ℝ) / b))|} := by
  refine measurableSet_le measurable_const (continuous_abs.measurable.comp ?_)
  unfold mixture meanProd meanSq
  have := hhm
  have := hvm
  fun_prop

end

end TensorEngine.WidthRegion
