/- Uniform-in-time width convergence for a full Gaussian three-layer linear MLP,
   trained at a fixed positive learning rate on a fixed nonzero squared-loss target.
   The proof combines a common geometric optimization tail with fixed-time tensor
   program limits. It does not claim an O(n^{-1/2}) one-step discrepancy recursion. -/
import TensorEngine.Proofs.LongTraining.GaussianLinearExec
import TensorEngine.Proofs.LongTraining.GaussianLinearInvariant
import TensorEngine.Proofs.LongTraining.GaussianUniform

open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.LongTraining
open Programs Programs.GenX Programs.Stab GaussianLinear

/-- The strictly positive target used for the explicit invariant basin. -/
def gaussianTrainingTarget : ℝ := 1 / 20000

lemma ofNetwork_sgdRun {n : ℕ} (hn : 0 < n) (θ : GaussianNetwork n) (y η : ℝ) (t : ℕ) :
    ofNetwork (sgdRun id (fun _ => 1) (fun f => f - y) η θ t) =
      trajectory y η (ofNetwork θ) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [sgdRun, trajectory]
    rw [ofNetwork_step hn, ih]

lemma gaussianLinearOutput_trajectory {n : ℕ} (hn : 0 < n) (θ : GaussianNetwork n)
    (y η : ℝ) (t : ℕ) :
    gaussianLinearOutput η y n θ t = out (trajectory y η (ofNetwork θ) t) := by
  rw [← ofNetwork_sgdRun hn, out_ofNetwork]
  rfl

lemma gaussian_initial_residual {n : ℕ} {θ : GaussianNetwork n}
    (h : GaussianLinearInit gaussianTrainingTarget θ) :
    |out (ofNetwork θ) - gaussianTrainingTarget| ≤ 1 / 10000 := by
  rw [out_ofNetwork]
  have htri := abs_sub_le (netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]) 0 gaussianTrainingTarget
  have hf := h.2.2.2.2.2
  norm_num [gaussianTrainingTarget] at hf htri ⊢
  linarith

/-- The actual Gaussian network's optimization residual contracts at every step
    on the same initial event; the constants do not depend on time or width. -/
theorem gaussianLinearOutput_residual_contraction {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    {n : ℕ} (hn : 0 < n) {θ : GaussianNetwork n}
    (h : GaussianLinearInit gaussianTrainingTarget θ) (t : ℕ) :
    |gaussianLinearOutput η gaussianTrainingTarget n θ (t + 1) - gaussianTrainingTarget| ≤
      (1 - η / 32) * |gaussianLinearOutput η gaussianTrainingTarget n θ t - gaussianTrainingTarget| := by
  simp_rw [gaussianLinearOutput_trajectory hn]
  exact trajectory_residual_contraction hn hη hη'
    (s := ofNetwork θ) ⟨h.1, h.2.1⟩ ⟨h.2.2.1, h.2.2.2.1⟩ h.2.2.2.2.1
    (gaussian_initial_residual h) t

/-- A width- and time-independent optimization tail on the actual Gaussian network's initial event. -/
theorem gaussianLinearOutput_residual_bound {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    {n : ℕ} (hn : 0 < n) {θ : GaussianNetwork n}
    (h : GaussianLinearInit gaussianTrainingTarget θ) (t : ℕ) :
    |gaussianLinearOutput η gaussianTrainingTarget n θ t - gaussianTrainingTarget| ≤
      (1 - η / 32) ^ t / 10000 := by
  rw [gaussianLinearOutput_trajectory hn]
  have hr := gaussian_initial_residual h
  have ht := trajectory_residual_bound hn hη hη'
    (s := ofNetwork θ) ⟨h.1, h.2.1⟩ ⟨h.2.2.1, h.2.2.2.1⟩ h.2.2.2.2.1 hr t
  calc
    _ ≤ (1 - η / 32) ^ t * |out (ofNetwork θ) - gaussianTrainingTarget| := ht
    _ ≤ (1 - η / 32) ^ t * (1 / 10000) :=
      mul_le_mul_of_nonneg_left hr (pow_nonneg (by linarith) _)
    _ = _ := by ring

/-- On iid Gaussian data, the output's width limit holds uniformly over every training time. -/
theorem gaussian_linear_uniform_all_times {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000) :
    ∀ ε > 0, Tendsto (fun n => netLawD 2 n {θ | ∃ t, ε ≤
      |gaussianLinearOutput η gaussianTrainingTarget n θ t -
        gaussianLinearLimit η gaussianTrainingTarget t|}) atTop (𝓝 0) := by
  let G : ∀ n, Set (GaussianNetwork n) := fun n =>
    {θ | 0 < n ∧ GaussianLinearInit gaussianTrainingTarget θ}
  have hG : Tendsto (fun n => netLawD 2 n (G n)ᶜ) atTop (𝓝 0) := by
    apply (gaussianLinearInit_high_probability (δ := gaussianTrainingTarget)
      (by norm_num [gaussianTrainingTarget])).congr'
    filter_upwards [eventually_gt_atTop 0] with n hn
    simp only [G, Set.compl_setOf, hn, true_and]
  apply uniform_path_of_common_tail (y := gaussianTrainingTarget)
    (b := fun t => (1 - η / 32) ^ t / 10000)
    (gaussianLinearOutput_fixed η gaussianTrainingTarget) hG
  · intro n θ hθ t
    exact gaussianLinearOutput_residual_bound hη hη' hθ.1 hθ.2 t
  · have hp := tendsto_pow_atTop_nhds_zero_of_lt_one
      (show 0 ≤ 1 - η / 32 by linarith) (show 1 - η / 32 < 1 by linarith)
    simpa using hp.div_const 10000

#print axioms gaussianLinearOutput_residual_bound
#print axioms gaussianLinearOutput_residual_contraction
#print axioms gaussian_linear_uniform_all_times

end TensorEngine.LongTraining
