import TensorEngine.Proofs.WidthRegion.NecCore

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.WidthRegion

lemma missB_anti {a b : ℕ} (h v : ℝ → ℝ) {ε ε' : ℝ} (hε : ε ≤ ε') : missB a b h v ε' ≤ missB a b h v ε :=
  measure_mono fun _ hω => le_trans hε hω

/-- The ratio log(1+γ)/log ν of the width-region condition. -/
def regionRatio (a b : ℕ) : ℝ := Real.log (1 + √((a : ℝ) / b)) / Real.log (min a b : ℕ)

lemma regionRatio_nonneg {a b : ℕ} (ha : 0 < a) (hb : 0 < b) : 0 ≤ regionRatio a b := by
  unfold regionRatio
  refine div_nonneg (Real.log_nonneg ?_) (Real.log_nonneg ?_)
  · have : (0 : ℝ) ≤ √((a : ℝ) / b) := Real.sqrt_nonneg _
    linarith
  · exact_mod_cast Nat.le_min.2 ⟨ha, hb⟩

/-- Tracking in probability of the sign-gate monomials forces the width region. -/
theorem width_necessity {a b : ℕ → ℕ} (ha : ∀ j, 0 < a j) (hb : ∀ j, 0 < b j)
    (hν : Tendsto (fun j => min (a j) (b j)) atTop atTop)
    (h : ∀ n : ℕ, Tendsto (fun j => missB (a j) (b j) hSign (fun x => x ^ (n + 2)) 1) atTop (𝓝 0)) :
    Tendsto (fun j => regionRatio (a j) (b j)) atTop (𝓝 0) := by
  by_contra hnot
  rw [Metric.tendsto_nhds] at hnot
  push_neg at hnot
  obtain ⟨δ, hδ, hfreq⟩ := hnot
  sorry

end TensorEngine.WidthRegion
