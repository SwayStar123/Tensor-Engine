/- The moment-feedback witness's empirical moment and later input are genuinely random
   in the actual dense evaluator, already at width one. -/
import TensorEngine.Proofs.Blocks.CDCMomentWitness
import Mathlib.MeasureTheory.Measure.OpenPos

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC.MomentWitness

open Programs Programs.GenX

lemma first_output (W : DIdx spec.blocks 1 → ℝ) (b : Fin 2) :
    bvars spec.blocks 1 W 2 0 0 b = W ⟨(0 : Fin 3), b, (0 : Fin 1)⟩ := by
  change bnext spec.blocks 1 W (bvars spec.blocks 1 W 0) 0 b = _
  have hb : b.val < 2 := b.isLt
  simp [bnext, binp, readOut, flatIn, wblk, Ops.linear_apply,
    spec, Spec.input, hb, finProdFinEquiv]
  rfl

lemma second_output (W : DIdx spec.blocks 1 → ℝ) (b : Fin 2) :
    bvars spec.blocks 1 W 2 0 1 b = W ⟨(1 : Fin 3), b, (0 : Fin 1)⟩ := by
  change bnext spec.blocks 1 W (bvars spec.blocks 1 W 1) 0 b = _
  have hb : b.val < 2 := b.isLt
  simp [bnext, binp, readOut, flatIn, wblk, Ops.linear_apply,
    spec, Spec.input, hb, finProdFinEquiv]
  rfl

/-- The empirical moment actually read at stage two is the average of two sampled squares. -/
theorem empirical_moment (W : DIdx spec.blocks 1 → ℝ) :
    bmom spec.blocks 1 (bvars spec.blocks 1 W 2) 1 =
      ((W ⟨(0 : Fin 3), (0 : Fin 2), (0 : Fin 1)⟩) ^ 2 +
        (W ⟨(0 : Fin 3), (1 : Fin 2), (0 : Fin 1)⟩) ^ 2) / 2 := by
  rw [bmom]
  norm_num [spec, Spec.moment, Spec.history, Spec.outputClass, rd,
    Fin.sum_univ_succ, first_output]

/-- Every width executes the same empirical feedback, before taking any limit. -/
theorem final_input_reads_moment (m : ℕ) (W : DIdx spec.blocks m → ℝ)
    (j : Fin m) (b : Fin 2) :
    binp spec.blocks m (bvars spec.blocks m W 2) j b =
      (1 + bmom spec.blocks m (bvars spec.blocks m W 2) 1) *
        bvars spec.blocks m W 2 j 1 b := by
  simp [binp, Spec.input, Spec.history, Spec.inputClass, Spec.outputClass, spec, rd]

/-- The final input multiplies the second sampled output by one plus the first output's
    empirical mean square; the feedback is not replaced by a deterministic limit. -/
theorem final_input (W : DIdx spec.blocks 1 → ℝ) (b : Fin 2) :
    binp spec.blocks 1 (bvars spec.blocks 1 W 2) 0 b =
      (1 + ((W ⟨(0 : Fin 3), (0 : Fin 2), (0 : Fin 1)⟩) ^ 2 +
        (W ⟨(0 : Fin 3), (1 : Fin 2), (0 : Fin 1)⟩) ^ 2) / 2) *
        W ⟨(1 : Fin 3), b, (0 : Fin 1)⟩ := by
  rw [final_input_reads_moment, empirical_moment, second_output]

private lemma denseLaw_openPos : (denseLaw spec.blocks 1).IsOpenPosMeasure := by
  have : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun U hU hne h0 =>
      (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
  unfold denseLaw
  infer_instance

/-- The empirical feedback moment is not almost surely any deterministic scalar. -/
theorem empirical_moment_not_ae_constant (c : ℝ) :
    ¬ (fun W => bmom spec.blocks 1 (bvars spec.blocks 1 W 2) 1) =ᵐ[denseLaw spec.blocks 1]
      (fun _ => c) := by
  have := denseLaw_openPos
  intro h
  have hc : Continuous (fun W => bmom spec.blocks 1 (bvars spec.blocks 1 W 2) 1) := by
    simp_rw [empirical_moment]
    fun_prop
  have he := Measure.eq_of_ae_eq h hc continuous_const
  have hzero := congrFun he (fun _ => 0)
  have hone := congrFun he (fun _ => 1)
  rw [empirical_moment] at hzero hone
  norm_num at hzero hone
  linarith

/-- The later input is also genuinely random under the actual dense Gaussian law. -/
theorem final_input_not_ae_constant (c : ℝ) :
    ¬ (fun W => binp spec.blocks 1 (bvars spec.blocks 1 W 2) 0 0) =ᵐ[denseLaw spec.blocks 1]
      (fun _ => c) := by
  have := denseLaw_openPos
  intro h
  have hc : Continuous (fun W => binp spec.blocks 1 (bvars spec.blocks 1 W 2) 0 0) := by
    simp_rw [final_input]
    fun_prop
  have he := Measure.eq_of_ae_eq h hc continuous_const
  have hzero := congrFun he (fun _ => 0)
  have hone := congrFun he (fun _ => 1)
  rw [final_input] at hzero hone
  norm_num at hzero hone
  linarith

/-- No deterministic multiplier can replace the empirical feedback in the finite execution. -/
theorem final_input_not_ae_fixed_scale (c : ℝ) :
    ¬ (fun W => binp spec.blocks 1 (bvars spec.blocks 1 W 2) 0 0) =ᵐ[denseLaw spec.blocks 1]
      (fun W => c * bvars spec.blocks 1 W 2 0 1 0) := by
  have := denseLaw_openPos
  intro h
  have hc : Continuous (fun W => binp spec.blocks 1 (bvars spec.blocks 1 W 2) 0 0) := by
    simp_rw [final_input]
    fun_prop
  have hd : Continuous (fun W => c * bvars spec.blocks 1 W 2 0 1 0) := by
    simp_rw [second_output]
    fun_prop
  have he := Measure.eq_of_ae_eq h hc hd
  have hone := congrFun he (fun _ => 1)
  have htwo := congrFun he (fun _ => 2)
  rw [final_input, second_output] at hone htwo
  norm_num at hone htwo
  linarith

#print axioms empirical_moment
#print axioms final_input_reads_moment
#print axioms final_input
#print axioms empirical_moment_not_ae_constant
#print axioms final_input_not_ae_constant
#print axioms final_input_not_ae_fixed_scale

end TensorEngine.Blocks.CDC.MomentWitness
