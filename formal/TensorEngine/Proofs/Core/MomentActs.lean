/- The activations whose Gaussian second moments the engine reads from the core (`Activation.term`: relu, abs, leaky
   relu): `Moment.sound` gives E f(z)² = v c with c the decided rational (`moments (pow t 2) = [0, 0, c]`, by kernel
   evaluation). Relu and abs equal their term's meaning; the leaky member goes through leaky² = relu² + s² (relu - z)²
   (the engine's `leaky s` term answers the same c, checked by the differential tests). -/
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.Proofs.Core.Moment

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Core.Moment

theorem relu_second (v : NNReal) : ∫ z, (Ops.relu z) ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * ((1 : ℝ) / 2) := by
  have hr : ∀ z, (Ops.relu z) ^ 2 = sem (.pow .relu 2) z := fun z => by simp [sem]
  simp_rw [hr]
  rw [sound _ v (Or.inr (by decide +kernel))]
  have hm : moments (.pow .relu 2) = [0, 0, 1 / 2] := by decide +kernel
  rw [hm]
  simp [momVal, κ]
  ring

theorem abs_second (v : NNReal) : ∫ z, Ops.absAct z ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * 1 := by
  have hr : ∀ z, Ops.absAct z ^ 2 = sem (.pow .abs 2) z := fun z => by simp [sem, Ops.absAct_real]
  simp_rw [hr]
  rw [sound _ v (Or.inr (by decide +kernel))]
  have hm : moments (.pow .abs 2) = [0, 0, 1] := by decide +kernel
  rw [hm]
  simp [momVal, κ]

/-- Every real slope: leaky_s(z)² = relu(z)² + s² (relu(z) − z)², two decided terms. -/
theorem leaky_second (s : ℝ) (v : NNReal) :
    ∫ z, (Ops.leakyRelu s z) ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * (1 / 2 + 1 / 2 * s ^ 2) := by
  rcases eq_or_ne v 0 with rfl | hv
  · simp [gaussianReal_zero_var, integral_dirac, Ops.leakyRelu_real]
  have hr : ∀ z, (Ops.leakyRelu s z) ^ 2 =
      sem (.pow .relu 2) z + s ^ 2 * sem (.pow (.add .relu (.neg .var)) 2) z := fun z => by
    simp only [sem, Ops.leakyRelu_real]
    by_cases hz : 0 < z
    · simp [hz, max_eq_left hz.le]
    · simp [hz, max_eq_right (not_lt.1 hz)]
      ring
  simp_rw [hr]
  have h1 := integrable_sem (.pow .relu 2) v hv
  have h2 := (integrable_sem (.pow (.add .relu (.neg .var)) 2) v hv).const_mul (s ^ 2)
  rw [integral_add h1 h2, integral_const_mul, sound _ v (Or.inl hv), sound _ v (Or.inl hv)]
  have hm1 : moments (.pow .relu 2) = [0, 0, 1 / 2] := by decide +kernel
  have hm2 : moments (.pow (.add .relu (.neg .var)) 2) = [0, 0, 1 / 2] := by decide +kernel
  rw [hm1, hm2]
  simp [momVal, κ]
  ring

end TensorEngine.Core.Moment
