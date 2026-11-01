/- Width-independent initialization event for the one-step learning-rate modulus. -/
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Limits.MLP

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Stab

/-- The normalized squared norm of a fresh Gaussian readout converges to one. -/
theorem gaussianColumn_ms_limit {M : ℕ} (w : Fin M) :
    CvP (matsLaw M) (fun _ Ws => ms (gaussianColumn Ws w)) 1 := by
  have hp : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 1) := by
    apply (memLp_two_iff_integrable_sq (by fun_prop)).2
    exact (Limits.integrable_abs_pow_gaussian 4 1).congr (ae_of_all _ fun x => by
      dsimp only
      rw [show 4 = 2 * 2 from rfl, pow_mul, sq_abs])
  have hi : (∫ x : ℝ, x ^ 2 ∂gaussianReal 0 1) = 1 := Limits.gaussAvg_sq 1
  have h := CvP.pi_mean (gaussianReal 0 1) hp
  rw [hi] at h
  intro ε hε
  refine (h ε hε).congr fun n => ?_
  have hm : MeasurableSet {x : Fin n → ℝ | ε ≤ |(∑ i, x i ^ 2) / n - 1|} := by
    measurability
  change stdPi n {x : Fin n → ℝ | ε ≤ |(∑ i, x i ^ 2) / n - 1|} = _
  rw [← matsLaw_map_gaussianColumn w, Measure.map_apply (measurable_gaussianColumn w) hm]
  rfl

/-- This event controls both norms used in the executed one-step Lipschitz bound. -/
def oneStepGood {n : ℕ} (Ws : Idx 5 n → ℝ) : Prop :=
  OpNormLe (fun i j => blk Ws 3 i j / Real.sqrt n) 8 ∧ ms (gaussianColumn Ws 2) ≤ 2

/-- The single initialization event works for every candidate learning rate. -/
theorem oneStepGood_bad_limit :
    Tendsto (fun n => matsLaw 5 n {Ws | ¬ oneStepGood Ws}) atTop (𝓝 0) := by
  have hv := gaussianColumn_ms_limit (M := 5) 2 1 (by norm_num)
  have hw := opNormBoundC_eight 5 (3 : Fin 5)
  have hlim := hw.add hv
  simp only [add_zero] at hlim
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le)
  intro n
  calc
    matsLaw 5 n {Ws | ¬ oneStepGood Ws} ≤ matsLaw 5 n
        ({Ws | ¬ OpNormLe (fun i j => blk Ws 3 i j / Real.sqrt n) 8} ∪
         {Ws | 1 ≤ |ms (gaussianColumn Ws 2) - 1|}) := by
      apply measure_mono
      intro Ws h
      by_cases hw : OpNormLe (fun i j => blk Ws 3 i j / Real.sqrt n) 8
      · right
        have hv : 2 < ms (gaussianColumn Ws 2) := lt_of_not_ge (fun hv => h ⟨hw, hv⟩)
        exact (by linarith : 1 ≤ ms (gaussianColumn Ws 2) - 1).trans (le_abs_self _)
      · exact Or.inl hw
    _ ≤ _ := measure_union_le _ _

end TensorEngine.Programs.GenX

#print axioms TensorEngine.Programs.GenX.gaussianColumn_ms_limit
#print axioms TensorEngine.Programs.GenX.oneStepGood_bad_limit
