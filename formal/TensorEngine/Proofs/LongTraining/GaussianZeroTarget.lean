/- Exact executed-to-limit contraction for zero-target squared loss.
   The limiting trajectory is stationary. This is deliberately distinguished from
   the nonzero-target all-time result in GaussianExecutedPath. -/
import TensorEngine.Proofs.LongTraining.GaussianExecutedPath

open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.LongTraining
open Programs Programs.GenX Programs.Stab GaussianLinear

lemma gaussian_zero_initial_residual {n : ℕ} {θ : GaussianNetwork n}
    (h : GaussianLinearInit gaussianTrainingTarget θ) :
    |out (ofNetwork θ) - 0| ≤ 1 / 10000 := by
  rw [sub_zero, out_ofNetwork]
  exact h.2.2.2.2.2.trans (by norm_num [gaussianTrainingTarget])

lemma gaussian_zero_output_bound {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    {n : ℕ} (hn : 0 < n) {θ : GaussianNetwork n}
    (h : GaussianLinearInit gaussianTrainingTarget θ) (t : ℕ) :
    |gaussianLinearOutput η 0 n θ t| ≤ |gaussianLinearOutput η 0 n θ 0| := by
  have ht := trajectory_residual_bound hn hη hη' (y := 0)
    (s := ofNetwork θ) ⟨h.1, h.2.1⟩ ⟨h.2.2.1, h.2.2.2.1⟩ h.2.2.2.2.1
    (gaussian_zero_initial_residual h) t
  rw [gaussianLinearOutput_trajectory hn, gaussianLinearOutput_zero, ← out_ofNetwork]
  simp only [sub_zero] at ht
  exact ht.trans (mul_le_of_le_one_left (abs_nonneg _) (pow_le_one₀ (by linarith) (by linarith)))

/-- At the zero target, the entire output path tends to the stationary zero path. -/
theorem gaussian_zero_uniform_all_times {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000) :
    ∀ ε > 0, Tendsto (fun n => netLawD 2 n {θ | ∃ t, ε ≤ |gaussianLinearOutput η 0 n θ t|})
      atTop (𝓝 0) := by
  intro ε hε
  have hi := gaussianLinearInit_high_probability (δ := gaussianTrainingTarget)
    (by norm_num [gaussianTrainingTarget])
  have hf := gaussianLinearOutput_init η 0 ε hε
  have hsum := hi.add hf
  rw [add_zero] at hsum
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun _ => zero_le)
  filter_upwards [eventually_gt_atTop 0] with n hn
  apply (measure_mono (t := {θ | ¬ GaussianLinearInit gaussianTrainingTarget θ} ∪
    {θ | ε ≤ |gaussianLinearOutput η 0 n θ 0 - 0|}) ?_).trans (measure_union_le _ _)
  rintro θ ⟨t, ht⟩
  by_cases h : GaussianLinearInit gaussianTrainingTarget θ
  · right
    simpa only [Set.mem_setOf_eq, sub_zero] using ht.trans (gaussian_zero_output_bound hη hη' hn h t)
  · exact Or.inl h

lemma gaussianLinearLimit_zero {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000) (t : ℕ) :
    gaussianLinearLimit η 0 t = 0 := by
  apply (gaussianLinearOutput_fixed η 0 t).unique
  intro ε hε
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (gaussian_zero_uniform_all_times hη hη' ε hε) (fun _ => zero_le)
  intro n
  apply measure_mono
  intro θ hθ
  exact ⟨t, by simpa only [Set.mem_setOf_eq, sub_zero] using hθ⟩

/-- Exact output-discrepancy contraction, with κ = η/32 and C = 0, on one
    Gaussian event whose probability tends to one. Its limit path is stationary. -/
theorem gaussian_zero_discrepancy_contraction {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    {n : ℕ} (hn : 0 < n) {θ : GaussianNetwork n}
    (h : GaussianLinearInit gaussianTrainingTarget θ) (t : ℕ) :
    |gaussianLinearOutput η 0 n θ (t + 1) - gaussianLinearLimit η 0 (t + 1)| ≤
      (1 - η / 32) * |gaussianLinearOutput η 0 n θ t - gaussianLinearLimit η 0 t| := by
  simp_rw [gaussianLinearLimit_zero hη hη', gaussianLinearOutput_trajectory hn]
  exact trajectory_residual_contraction hn hη hη' (y := 0)
    (s := ofNetwork θ) ⟨h.1, h.2.1⟩ ⟨h.2.2.1, h.2.2.2.1⟩ h.2.2.2.2.1
    (gaussian_zero_initial_residual h) t

/-- The probability of a failure at any step of the exact discrepancy contraction tends to zero. -/
theorem gaussian_zero_discrepancy_contraction_high_probability {η : ℝ}
    (hη : 0 < η) (hη' : η ≤ 1 / 1000) :
    Tendsto (fun n => netLawD 2 n {θ | ¬ ∀ t,
      |gaussianLinearOutput η 0 n θ (t + 1) - gaussianLinearLimit η 0 (t + 1)| ≤
        (1 - η / 32) * |gaussianLinearOutput η 0 n θ t - gaussianLinearLimit η 0 t|})
      atTop (𝓝 0) := by
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (gaussianLinearInit_high_probability (δ := gaussianTrainingTarget)
      (by norm_num [gaussianTrainingTarget])) (Eventually.of_forall fun _ => zero_le)
  filter_upwards [eventually_gt_atTop 0] with n hn
  apply measure_mono
  intro θ hθ hG
  exact hθ (gaussian_zero_discrepancy_contraction hη hη' hn hG)

#print axioms gaussian_zero_discrepancy_contraction
#print axioms gaussian_zero_discrepancy_contraction_high_probability

end TensorEngine.LongTraining
