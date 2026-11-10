/- `damped_entry_share`: a weight share of entries at least c r gives the damped step-one entries
   g / (|g| + ε), ε ≤ d r, weighted squared magnitude at least η (c / (c + d))². -/
import TensorEngine.Generated.StepShare

open Finset

namespace TensorEngine
namespace StepShare

/-- t ↦ t / (t + ε) is monotone on t > 0 for ε ≥ 0. -/
lemma ratio_mono {a b ε : ℝ} (ha : 0 < a) (hab : a ≤ b) (hε : 0 ≤ ε) : a / (a + ε) ≤ b / (b + ε) := by
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  nlinarith

theorem damped_entry_share : damped_entry_share_identity := by
  refine ⟨?_, by norm_num [Finset.filter_true_of_mem]⟩
  intro n w g r c d ε η hw hr hc hd hε hεd hη
  have hcr : 0 < c * r := mul_pos hc hr
  have hq : ∀ k ∈ univ.filter (fun k => c * r ≤ |g k|), (c / (c + d)) ^ 2 ≤ (g k / (|g k| + ε)) ^ 2 := by
    intro k hk
    have hk' : c * r ≤ |g k| := (mem_filter.1 hk).2
    have e1 : c * r / (c * r + ε) ≤ |g k| / (|g k| + ε) := ratio_mono hcr hk' hε
    have e2 : c * r / (c * r + d * r) ≤ c * r / (c * r + ε) :=
      div_le_div_of_nonneg_left hcr.le (by linarith) (by linarith)
    have e3 : c * r / (c * r + d * r) = c / (c + d) := by
      rw [← add_mul, mul_div_mul_right _ _ hr.ne']
    have hsq : (g k / (|g k| + ε)) ^ 2 = (|g k| / (|g k| + ε)) ^ 2 := by rw [div_pow, div_pow, sq_abs]
    rw [hsq]
    exact pow_le_pow_left₀ (by positivity) (e3 ▸ e2.trans e1) 2
  calc η * (c / (c + d)) ^ 2 ≤ (∑ k ∈ univ.filter (fun k => c * r ≤ |g k|), w k) * (c / (c + d)) ^ 2 :=
        mul_le_mul_of_nonneg_right hη (sq_nonneg _)
    _ = ∑ k ∈ univ.filter (fun k => c * r ≤ |g k|), w k * (c / (c + d)) ^ 2 := by rw [sum_mul]
    _ ≤ ∑ k ∈ univ.filter (fun k => c * r ≤ |g k|), w k * (g k / (|g k| + ε)) ^ 2 :=
        sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (hq k hk) (hw k)
    _ ≤ ∑ k, w k * (g k / (|g k| + ε)) ^ 2 :=
        sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun k _ _ => mul_nonneg (hw k) (sq_nonneg _)

end StepShare
end TensorEngine
