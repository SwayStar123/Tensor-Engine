/- The all-time Gaussian result stated directly for the executed `tState` network. -/
import TensorEngine.Proofs.LongTraining.GaussianLongTraining

open MeasureTheory Filter Topology

noncomputable section
namespace TensorEngine.LongTraining
open Programs Programs.GenX

def gaussianFullInit (T n : ℕ) (Ws : Idx (tK T + 1) n → ℝ) : GaussianNetwork n :=
  blockNetworkD Ws (blkI (three_lt_tK T) 0) (blkI (three_lt_tK T) 2)
    ![blkI (three_lt_tK T) 1, blkI (three_lt_tK T) 3]

lemma gaussianFullInit_measurable (T n : ℕ) : Measurable (gaussianFullInit T n) :=
  measurable_blockNetworkD _ _ _

lemma gaussianFullInit_law (T n : ℕ) :
    (matsLaw (tK T + 1) n).map (gaussianFullInit T n) = netLawD 2 n := by
  apply matsLaw_map_blockNetworkD
  · intro a b h
    fin_cases a <;> fin_cases b <;> simp [blkI, Fin.ext_iff] at h ⊢
  · intro j
    fin_cases j <;> simp [blkI, Fin.ext_iff]
  · intro j
    fin_cases j <;> simp [blkI, Fin.ext_iff]
  · simp [blkI, Fin.ext_iff]

lemma gaussianFullInit_output (η y : ℝ) (T n : ℕ) (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    gaussianLinearOutput η y n (gaussianFullInit T n Ws) t =
      executedOutput id (fun _ => 1) (fun f => f - y) η T n t Ws := by
  let θ₀ := tState id (fun _ => 1) (fun f => f - y) η T Ws 0
  have h0 := tG_zero_eq_gaussianColumn id (fun _ => 1) (fun f => f - y) η T n Ws
  have h1 := tG_one_eq_gaussianColumn id (fun _ => 1) (fun f => f - y) η T n Ws
  have hfull : gaussianFullInit T n Ws =
      (replaceSecond θ₀.1 (gaussianColumn Ws (blkI (three_lt_tK T) 3)), θ₀.2) := by
    apply Prod.ext
    · funext i j
      fin_cases j
      · exact (congrFun h0 i).symm
      · rfl
    · apply Prod.ext
      · rfl
      · exact h1.symm
  rw [hfull]
  unfold gaussianLinearOutput
  rw [sgdRun_out_replace_second]
  unfold executedOutput
  rw [tState_eq_sgdRun]
  rfl

/-- Full iid Gaussian initialization, constant positive learning rate, nonzero target:
    the executed-to-limit output discrepancy vanishes uniformly over all times.
    In particular this applies to every polynomial training horizon. -/
theorem gaussian_tState_uniform_all_times {η : ℝ} (hη : 0 < η) (hη' : η ≤ 1 / 1000)
    (H : ℕ → ℕ) : ∀ ε > 0,
    Tendsto (fun n => matsLaw (tK (H n) + 1) n {Ws | ∃ t, ε ≤
      |executedOutput id (fun _ => 1) (fun f => f - gaussianTrainingTarget) η (H n) n t Ws -
        gaussianLinearLimit η gaussianTrainingTarget t|}) atTop (𝓝 0) := by
  intro ε hε
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (gaussian_linear_uniform_all_times hη hη' ε hε) (fun _ => zero_le)
  intro n
  have hm := Measure.le_map_apply (μ := matsLaw (tK (H n) + 1) n)
    (gaussianFullInit_measurable (H n) n).aemeasurable
    {θ | ∃ t, ε ≤ |gaussianLinearOutput η gaussianTrainingTarget n θ t -
      gaussianLinearLimit η gaussianTrainingTarget t|}
  rw [gaussianFullInit_law] at hm
  simpa only [Set.preimage_setOf_eq, gaussianFullInit_output] using hm

#print axioms gaussian_tState_uniform_all_times

end TensorEngine.LongTraining
