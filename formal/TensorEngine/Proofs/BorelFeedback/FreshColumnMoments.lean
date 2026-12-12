import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.Measurable.Design
import TensorEngine.Proofs.Programs.Rate.MomentLLN

open MeasureTheory

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (winAvg_self)

/-- A fixed power of the fresh Gaussian coordinate has a uniform empirical moment cutoff. -/
lemma fresh_column_power_cutoff (k p : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ resRate (k := k+1) fun n => {E |
      C ≤ avg (fun i => |E i (Fin.last k)|^p)} := by
  let f (x : Row (k + 1)) := |x (Fin.last k)| ^ p
  let μ := ∫ x, f x ∂stdPi (k + 1)
  have hμ : 0 ≤ μ := integral_nonneg fun x => pow_nonneg (abs_nonneg _) _
  have hb (x : Row (k + 1)) : |f x| ≤ 1 * (1 + ‖x‖) ^ p := by
    rw [abs_of_nonneg (show 0 ≤ f x from pow_nonneg (abs_nonneg _) _), one_mul]
    exact pow_le_pow_left₀ (abs_nonneg _)
      ((norm_le_pi_norm x (Fin.last k)).trans (le_add_of_nonneg_left zero_le_one)) p
  have hf : Measurable f := (measurable_pi_apply _).abs.pow_const _
  refine ⟨μ + 1, by positivity, Rate.FastRate.mono ?_ (Rate.avg_tail_pow hf hb one_pos)⟩
  intro n _
  apply measure_mono
  intro E hE
  change μ + 1 ≤ avg (fun i => f (E i)) at hE
  rw [avg, winAvg_self, ← div_eq_inv_mul] at hE
  exact (le_sub_iff_add_le'.mpr hE).trans (le_abs_self _)

end TensorEngine.BorelFeedback
