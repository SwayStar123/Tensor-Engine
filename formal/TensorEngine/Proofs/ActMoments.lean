/- Proofs of the generated claim statements of area ActMoments (`TensorEngine/Generated/ActMoments.lean`, generated
   from `tensor_engine/claims/act_moments.py`): the Gaussian second moments the AbsInt init witnesses use
   (`Proofs/ActGaussMoments.lean`), read from the same lemmas. -/
import TensorEngine.Proofs.ActGaussMoments
import TensorEngine.Generated.ActMoments

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem act_gelu_tanh_lower_identity_holds : act_gelu_tanh_lower_identity :=
  AbsInt.gauss_pair_sq AbsInt.measurable_geluTanh (fun z => (AbsInt.geluTanh_pair z).1)
    (fun z => (AbsInt.geluTanh_pair z).2)

theorem act_hardswish_lower_identity_holds : act_hardswish_lower_identity := by
  have hm : Measurable (Ops.hardSwish : ℝ → ℝ) := by
    rw [funext hardSwish_real]
    exact measurable_id.mul measurable_hardSigmoid
  exact AbsInt.gauss_pair_sq hm (fun z => (act_bounded_forward_identity_holds.2.2.2.2.1 z).2.1)
    (fun z => (act_bounded_forward_identity_holds.2.2.2.2.1 z).2.2)

theorem act_relu6_lower_identity_holds : act_relu6_lower_identity := by
  intro v
  have hv : (0 : ℝ) ≤ v := v.2
  refine ⟨?_, (integral_mono (AbsInt.gauss_sq_le AbsInt.measurable_relu6 AbsInt.relu6_sq_le v).1
    (AbsInt.gauss_sq_le measurable_relu AbsInt.relu_sq_le v).1 AbsInt.relu6_sq_le_relu).trans_eq
      (by rw [gaussian_relu_sq]; ring)⟩
  rcases le_or_gt (v : ℝ) 12 with h | h
  · have := AbsInt.gauss_relu6_quad 1 zero_le_one le_rfl v
    exact (min_le_left _ _).trans (by nlinarith)
  · have := AbsInt.gauss_relu6_quad (12 / v) (by positivity) ((div_le_one (by linarith)).mpr h.le) v
    have e : 12 / (v : ℝ) * (1 / 2) * v = 6 ∧ (12 / (v : ℝ)) ^ 2 * (1 / 48) * (v : ℝ) ^ 2 = 3 := by
      constructor <;> field_simp <;> ring
    exact (min_le_right _ _).trans (by linarith [e.1, e.2])

theorem act_sin_moment_identity_holds : act_sin_moment_identity := fun v => by
  have e : ∫ z, Ops.Scalar.sin z ^ 2 ∂(gaussianReal 0 v) = (1 - Real.exp (-2 * (v : ℝ))) / 2 := by
    simpa using AbsInt.gauss_sin_sq v
  have hv : (0 : ℝ) ≤ v := v.2
  have hpos : 0 < 1 + 2 * (v : ℝ) := by linarith
  have h1 : 1 + 2 * (v : ℝ) ≤ Real.exp (2 * v) := by linarith [Real.add_one_le_exp (2 * (v : ℝ))]
  have h2 : 1 + -2 * (v : ℝ) ≤ Real.exp (-2 * v) := by linarith [Real.add_one_le_exp (-2 * (v : ℝ))]
  have hm : Real.exp (-2 * (v : ℝ)) * Real.exp (2 * v) = 1 := by
    rw [← Real.exp_add]
    simp
  refine ⟨e, ?_, ?_⟩
  · rw [e, div_le_iff₀ hpos]
    nlinarith [Real.exp_pos (-2 * (v : ℝ))]
  · rw [e]
    linarith

end TensorEngine
