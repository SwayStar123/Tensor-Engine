import TensorEngine.Proofs.WidthRegion.Fibre

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdPi stdG)

noncomputable section

namespace TensorEngine.WidthRegion

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

lemma nonneg_of_growth (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) : 0 ≤ C := by
  have h0 := hv 0
  have hpos : 0 < 1 + |(0 : ℝ)| ^ p := by positivity
  exact nonneg_of_mul_nonneg_left (le_trans (abs_nonneg _) h0) hpos

/-- Concentration of the average of a polynomially bounded function of iid standard coordinates. -/
lemma class_tail (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) {s : ℕ} (hs : 0 < s)
    {ε : ℝ} (hε : 0 < ε) {a : ℕ} (ha : 0 < a) :
    stdPi a {g | ε ≤ |(∑ i, v (g i)) / a - ∫ t, v t ∂gaussianReal 0 1|} ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) *
        ((2 * C) ^ (2 * s) * 2 ^ (p * (2 * s)) * kap (p * (2 * s)))) / (ε ^ (2 * s) * (a : ℝ) ^ s)) := by
  have hC := nonneg_of_growth hv
  have hR : 1 + |(0 : ℝ)| + √(1 : ℝ) ≤ 2 := by
    simp
    norm_num
  have h := iid_fibre_tail hvm hv hC hs hε ha 0 1 2 zero_le_one hR
  simpa [Psi] using h

end

end TensorEngine.WidthRegion
