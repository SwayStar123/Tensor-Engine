/- p8 Lemma 4: the corrected momentum of a slowly decreasing positive residual, and the age of its history. -/
import TensorEngine.Proofs.UniformInTime.Adam.Defs

open Finset

noncomputable section

namespace TensorEngine.UniformInTime.Adam

variable {β : ℝ} {t s : ℕ}

lemma piW_nonneg (hβ : 0 ≤ β) : 0 ≤ piW β t s := by
  sorry

lemma sum_piW (hβ : 0 ≤ β) : ∑ s ∈ range (t + 1), piW β t s = 1 := by
  sorry

/-- p8 (4.4) and (4.6): R_t ≤ H_t ≤ min(R̄, 4/3 R_t), and the residual-weighted history age is at most 2/(1 − β₁). -/
theorem momentum_bounds {β₁ Rb : ℝ} (h0 : 0 ≤ β₁) (h1 : β₁ < 1) {R : ℕ → ℝ} {t : ℕ}
    (hpos : ∀ s ≤ t, 0 < R s) (hle : ∀ s ≤ t, R s ≤ Rb)
    (hratio : ∀ s < t, (1 - (1 - β₁) / 4) * R s ≤ R (s + 1) ∧ R (s + 1) ≤ R s) :
    R t ≤ Hm β₁ R t ∧ Hm β₁ R t ≤ Rb ∧ Hm β₁ R t ≤ 4 / 3 * R t ∧
      ∑ s ∈ range (t + 1), piW β₁ t s * R s / Hm β₁ R t * ((t - s : ℕ) : ℝ) ≤ 2 / (1 - β₁) := by
  sorry

end TensorEngine.UniformInTime.Adam
