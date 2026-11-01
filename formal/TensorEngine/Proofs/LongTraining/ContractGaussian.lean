/- Uniform-in-time Gaussian width limits in the fixed-feature subfamily of executed MLPs. -/
import TensorEngine.Proofs.LongTraining.ContractProbability
import TensorEngine.Proofs.LongTraining.ConstantExec

open MeasureTheory ProbabilityTheory Finset Filter
open scoped Topology

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

/-- Squared output loss gives an exact error recurrence in the executed constant-feature network. -/
theorem constantOut_squared_error (y η : ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    constantOut 1 (fun _ => 0) (fun f => f - y) η T Ws t -
      y * (1 - (1 - η) ^ t) =
      (1 - η) ^ t * initOutput (fun _ => 0) (fun f => f - y) η T Ws := by
  induction t with
  | zero => simp [constantOut, initOutput]
  | succ t ih =>
    rw [constantOut_step 1 (fun _ => 0) (fun f => f - y) η T hn Ws t, pow_succ]
    simp only [one_pow, mul_one]
    linear_combination (1 - η) * ih

/-- At lr `2`, squared-loss training reflects the output: no strict contraction, but the width error is constant. -/
theorem constantOut_squared_critical_error (y : ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    |constantOut 1 (fun _ => 0) (fun f => f - y) 2 T Ws t -
      y * (1 - (-1 : ℝ) ^ t)| = |initOutput (fun _ => 0) (fun f => f - y) 2 T Ws| := by
  have h := constantOut_squared_error y 2 T hn Ws t
  norm_num at h
  rw [h, abs_mul, abs_pow]
  norm_num

/-- The entire error path is controlled by one initialization fluctuation, without a union bound. -/
theorem constantOut_squared_event (y η : ℝ) (hη0 : 0 ≤ η) (hη2 : η ≤ 2) (T : ℕ)
    {n : ℕ} (hn : 0 < n) (ε : ℝ) :
    {Ws : Idx (tK T + 1) n → ℝ | ∃ t : ℕ,
      ε ≤ |constantOut 1 (fun _ => 0) (fun f => f - y) η T Ws t - y * (1 - (1 - η) ^ t)|} =
    {Ws | ε ≤ |initOutput (fun _ => 0) (fun f => f - y) η T Ws|} := by
  ext Ws
  simp only [Set.mem_ofPred_eq]
  constructor
  · rintro ⟨t, ht⟩
    rw [constantOut_squared_error y η T hn Ws t, abs_mul, abs_pow] at ht
    have hq : |1 - η| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
    exact ht.trans ((mul_le_mul_of_nonneg_right (pow_le_one₀ (abs_nonneg _) hq)
      (abs_nonneg _)).trans_eq (one_mul _))
  · intro h
    refine ⟨0, ?_⟩
    rw [constantOut_squared_error y η T hn Ws 0]
    simpa only [pow_zero, one_mul] using h

/-- Exact Gaussian initialization yields a uniform tail for every time, including every growing horizon. -/
theorem constantOut_squared_uniform_tail (y η : ℝ) (hη0 : 0 ≤ η) (hη2 : η ≤ 2) (T : ℕ)
    {n : ℕ} (hn : 0 < n) {ε : ℝ} (hε : 0 < ε) :
    matsLaw (tK T + 1) n {Ws | ∃ t : ℕ,
      ε ≤ |constantOut 1 (fun _ => 0) (fun f => f - y) η T Ws t - y * (1 - (1 - η) ^ t)|} ≤
      ENNReal.ofReal (1 / ((n : ℝ) * ε ^ 2)) := by
  rw [constantOut_squared_event y η hη0 hη2 T hn ε]
  exact initOutput_tail _ _ _ _ hn hε

private lemma gaussianRate_tendsto (ε : ℝ) :
    Tendsto (fun n : ℕ => ENNReal.ofReal (1 / ((n : ℝ) * ε ^ 2))) atTop (𝓝 0) := by
  rw [← ENNReal.ofReal_zero]
  apply ENNReal.tendsto_ofReal
  have h : Tendsto (fun n : ℕ => (1 / ε ^ 2) / (n : ℝ)) atTop (𝓝 0) :=
    tendsto_const_div_atTop_nhds_zero_nat _
  exact h.congr fun n => by rw [div_div, mul_comm (ε ^ 2)]

/-- Arbitrary duration and learning-rate rays in `[0,2]` commute with the width limit in this class. -/
theorem constantOut_squared_uniform_limit (y : ℝ) (η : ℕ → ℝ) (T : ℕ → ℕ)
    (hη0 : ∀ n, 0 ≤ η n) (hη2 : ∀ n, η n ≤ 2) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => matsLaw (tK (T n) + 1) n {Ws | ∃ t : ℕ,
      ε ≤ |constantOut 1 (fun _ => 0) (fun f => f - y) (η n) (T n) Ws t -
        y * (1 - (1 - η n) ^ t)|}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (gaussianRate_tendsto ε)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  exact constantOut_squared_uniform_tail y (η n) (hη0 n) (hη2 n) (T n) hn hε

/-- The squared-loss witness trains nontrivially almost surely, for every nonzero learning rate. -/
theorem constantOut_squared_nonconstant_ae (y η : ℝ) (hη : η ≠ 0) (T : ℕ)
    {n : ℕ} (hn : 0 < n) :
    matsLaw (tK T + 1) n {Ws |
      constantOut 1 (fun _ => 0) (fun f => f - y) η T Ws 1 =
        constantOut 1 (fun _ => 0) (fun f => f - y) η T Ws 0} = 0 := by
  have hmeas : Measurable (initOutput (fun _ => 0) (fun f => f - y) η T (n := n)) := by
    change Measurable fun Ws => initOutput (fun _ => 0) (fun f => f - y) η T Ws
    simp_rw [initOutput_eq]
    fun_prop
  have hset : {Ws : Idx (tK T + 1) n → ℝ |
      constantOut 1 (fun _ => 0) (fun f => f - y) η T Ws 1 =
        constantOut 1 (fun _ => 0) (fun f => f - y) η T Ws 0} =
      (initOutput (fun _ => 0) (fun f => f - y) η T) ⁻¹' {y} := by
    ext Ws
    simp only [Set.mem_ofPred_eq, Set.mem_preimage, Set.mem_singleton_iff]
    rw [constantOut_step 1 (fun _ => 0) (fun f => f - y) η T hn Ws 0]
    simp only [one_pow, mul_one]
    change (initOutput (fun _ => 0) (fun f => f - y) η T Ws -
      η * (initOutput (fun _ => 0) (fun f => f - y) η T Ws - y) =
      initOutput (fun _ => 0) (fun f => f - y) η T Ws) ↔ _
    simp only [sub_eq_self, mul_eq_zero, hη, false_or, sub_eq_zero]
  let := nullSingletonClass_gaussianReal (μ := 0) (v := (1 / (n : ℝ)).toNNReal)
    (ne_of_gt (Real.toNNReal_pos.mpr (by positivity)))
  rw [hset, ← Measure.map_apply hmeas (measurableSet_singleton y), initOutput_law _ _ _ _ hn]
  exact measure_singleton y

/-- A translating trained output is an isometry: strict contraction is not necessary for uniform width convergence. -/
theorem constantOut_linear_error (η : ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    constantOut 1 (fun _ => 0) (fun _ => -1) η T Ws t - η * t =
      initOutput (fun _ => 0) (fun _ => -1) η T Ws := by
  rw [constantOut_constant_loss 1 (-1) (fun _ => 0) η T hn Ws t]
  change constantOut 1 (fun _ => 0) (fun _ => -1) η T Ws 0 - _ - _ =
    constantOut 1 (fun _ => 0) (fun _ => -1) η T Ws 0
  ring

/-- Uniform Gaussian tail for a noncontractive, nonconstant executed training path. -/
theorem constantOut_linear_uniform_tail (η : ℝ) (T : ℕ) {n : ℕ} (hn : 0 < n)
    {ε : ℝ} (hε : 0 < ε) :
    matsLaw (tK T + 1) n {Ws | ∃ t : ℕ,
      ε ≤ |constantOut 1 (fun _ => 0) (fun _ => -1) η T Ws t - η * t|} ≤
      ENNReal.ofReal (1 / ((n : ℝ) * ε ^ 2)) := by
  simp_rw [constantOut_linear_error η T hn]
  simp only [exists_const]
  exact initOutput_tail _ _ _ _ hn hε

/-- The noncontractive translating network has a uniform width limit on arbitrary horizon and lr rays. -/
theorem constantOut_linear_uniform_limit (η : ℕ → ℝ) (T : ℕ → ℕ) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => matsLaw (tK (T n) + 1) n {Ws | ∃ t : ℕ,
      ε ≤ |constantOut 1 (fun _ => 0) (fun _ => -1) (η n) (T n) Ws t - (η n) * t|})
      atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (gaussianRate_tendsto ε)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  exact constantOut_linear_uniform_tail (η n) (T n) hn hε

/-- Every sample trains nontrivially when the constant gradient and learning rate are nonzero. -/
theorem constantOut_linear_nonconstant (η : ℝ) (hη : η ≠ 0) (T : ℕ) {n : ℕ}
    (hn : 0 < n) (Ws : Idx (tK T + 1) n → ℝ) :
    constantOut 1 (fun _ => 0) (fun _ => -1) η T Ws 1 ≠
      constantOut 1 (fun _ => 0) (fun _ => -1) η T Ws 0 := by
  rw [constantOut_constant_loss 1 (-1) (fun _ => 0) η T hn Ws 1]
  simpa using hη

#print axioms constantOut_squared_critical_error
#print axioms constantOut_squared_uniform_tail
#print axioms constantOut_squared_uniform_limit
#print axioms constantOut_squared_nonconstant_ae
#print axioms constantOut_linear_uniform_tail
#print axioms constantOut_linear_uniform_limit
#print axioms constantOut_linear_nonconstant

end TensorEngine.LongTraining
