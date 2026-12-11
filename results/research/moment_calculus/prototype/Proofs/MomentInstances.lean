/- Existing claims' Gaussian-moment conjuncts re-proved through the decider `Moment.sound`: each is a reflection
   lemma (the executed op equals `sem t`), the soundness theorem, then `decide +kernel` on the rational normal form. -/
import TensorEngine.MomentProto.Proofs.Moment
import TensorEngine.OpsReal.ElementwiseVjp
import TensorEngine.Generated.Elementwise
import TensorEngine.Generated.ShiftExp
import TensorEngine.Generated.ActLower
import TensorEngine.Generated.StepConstants

open MeasureTheory ProbabilityTheory
open TensorEngine.Core.Moment
open TensorEngine.MomentProto

namespace TensorEngine.MomentProto

/-- 2 √(2/π) = 4/√(2π), the constant in the claims' absolute moments. -/
lemma two_sqrt_two_div_pi : Real.sqrt (2 / Real.pi) = 2 * (Real.sqrt (2 * Real.pi))⁻¹ := by
  have hp : 0 < Real.sqrt (2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
  have hs : Real.sqrt (2 * Real.pi) * Real.sqrt (2 / Real.pi) = 2 := by
    rw [← Real.sqrt_mul (by positivity), show 2 * Real.pi * (2 / Real.pi) = 2 ^ 2 by field_simp; ring]
    exact Real.sqrt_sq (by norm_num)
  field_simp
  linarith

lemma sqrt_nnreal_sq (v : NNReal) : Real.sqrt v ^ 2 = v := Real.sq_sqrt v.coe_nonneg

/-! ### act_relu_forward, act_abs_forward: E relu(z)², E |z|² -/

theorem act_relu_forward_gaussian :
    ∀ (v : NNReal), ∫ z, (Ops.relu z) ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * ((1 : ℝ) / 2) := by
  intro v
  have hr : ∀ z, (Ops.relu z) ^ 2 = sem (.pow .relu 2) z := fun z => by simp [sem]
  simp_rw [hr]
  rw [sound _ v (Or.inr (by decide +kernel))]
  have hm : moments (.pow .relu 2) = [0, 0, 1 / 2] := by decide +kernel
  rw [hm]
  simp [momVal, κ, sqrt_nnreal_sq]
  ring

example (h : ∀ (c z : ℝ), 0 ≤ c → Ops.relu (c * z) = c * Ops.relu z) : act_relu_forward_identity :=
  ⟨h, act_relu_forward_gaussian⟩

theorem act_abs_forward_gaussian :
    ∀ (v : NNReal), ∫ z, Ops.absAct z ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) * (1 : ℝ) := by
  intro v
  have hr : ∀ z, Ops.absAct z ^ 2 = sem (.pow .abs 2) z := fun z => by simp [sem, Ops.absAct_real]
  simp_rw [hr]
  rw [sound _ v (Or.inr (by decide +kernel))]
  have hm : moments (.pow .abs 2) = [0, 0, 1] := by decide +kernel
  rw [hm]
  simp [momVal, κ, sqrt_nnreal_sq]

example (h : ∀ (c z : ℝ), 0 ≤ c → Ops.absAct (c * z) = c * Ops.absAct z) : act_abs_forward_identity :=
  ⟨h, act_abs_forward_gaussian⟩

/-! ### act_leaky_relu_forward: every real slope s, from two decided terms -/

theorem act_leaky_relu_forward_gaussian (s : ℝ) :
    ∀ (v : NNReal), ∫ z, (Ops.leakyRelu s z) ^ 2 ∂(gaussianReal 0 v) =
      (v : ℝ) * (((1 : ℝ) / 2) + ((1 : ℝ) / 2) * s ^ 2) := by
  intro v
  rcases eq_or_ne v 0 with rfl | hv
  · simp [gaussianReal_zero_var, integral_dirac, Ops.leakyRelu_real]
  -- leaky_s(z)² = relu(z)² + s² (relu(z) − z)²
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
  simp [momVal, κ, sqrt_nnreal_sq]
  ring

example (h : ∀ s : ℝ, ∀ (c z : ℝ), 0 ≤ c → Ops.leakyRelu s (c * z) = c * Ops.leakyRelu s z)
    (h3 : ∀ s : ℝ, 0 ≤ s → s ≤ 1 → ∀ z : ℝ, s ^ 2 * z ^ 2 ≤ Ops.leakyRelu s z ^ 2 ∧
      Ops.leakyRelu s z ^ 2 ≤ z ^ 2) : act_leaky_relu_forward_identity :=
  ⟨fun s => ⟨h s, act_leaky_relu_forward_gaussian s⟩, h3⟩

/-! ### shift_gaussian_moments -/

theorem shift_gaussian_moments : shift_gaussian_moments_identity := by
  intro τ _
  have hs : Real.sqrt ((τ ^ 2 : NNReal) : ℝ) = τ := by simp
  constructor
  · have hr : ∀ u : ℝ, u ^ 2 = sem (.pow .var 2) u := fun u => by simp [sem]
    simp_rw [hr]
    rw [sound _ _ (Or.inr (by decide +kernel)), hs]
    have hm : moments (.pow .var 2) = [0, 0, 1] := by decide +kernel
    rw [hm]
    simp [momVal, κ]
  · have hr : ∀ u : ℝ, |u| ^ 3 = sem (.pow .abs 3) u := fun u => by simp [sem]
    simp_rw [hr]
    rw [sound _ _ (Or.inr (by decide +kernel)), hs]
    have hm : moments (.pow .abs 3) = [0, 0, 0, 4] := by decide +kernel
    rw [hm, two_sqrt_two_div_pi]
    simp [momVal, κ]
    ring

/-! ### act_backward_lower: E (relu' z)² = 1/2 -/

theorem act_backward_lower_relu :
    ∀ v : NNReal, v ≠ 0 → ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = ((1 : ℝ) / 2) := by
  intro v hv
  have hr : ∀ z, (Ops.reluVjp 1 z) ^ 2 = sem (.pow .reluD 2) z := fun z => by
    simp [sem, Ops.reluVjp_real]
  simp_rw [hr]
  rw [sound _ v (Or.inl hv)]
  have hm : moments (.pow .reluD 2) = [1 / 2] := by decide +kernel
  rw [hm]
  simp [momVal, κ]

example (h : act_backward_lower_identity) :
    ∀ v : NNReal, v ≠ 0 → ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) = ((1 : ℝ) / 2) := h.2.1

/-! ### act_homogeneous_mean (E|z|), step_gaussian_atoms (E|z|, E z², E z sign z) -/

theorem gaussian_abs :
    ∀ v : NNReal, ∫ z, |z| ∂(gaussianReal 0 v) = 2 * Real.sqrt (v / (2 * Real.pi)) := by
  intro v
  have hr : ∀ z : ℝ, |z| = sem .abs z := fun z => by simp [sem]
  simp_rw [hr]
  rw [sound _ v (Or.inr (by decide +kernel))]
  have hm : moments .abs = [0, 2] := by decide +kernel
  rw [hm]
  simp [momVal, κ]
  rcases eq_or_ne v 0 with rfl | hv
  · simp
  · rw [Real.sqrt_div v.coe_nonneg, Real.sqrt_mul (by norm_num)]
    field_simp

example (h : act_homogeneous_mean_identity) :
    ∀ v : NNReal, ∫ z, |z| ∂(gaussianReal 0 v) = 2 * Real.sqrt (v / (2 * Real.pi)) := h.2.2.1

theorem step_atoms_abs :
    ∀ v : NNReal, v ≠ 0 → ∫ z, |z| ∂(gaussianReal 0 v) = (Real.sqrt (2 / Real.pi)) * Real.sqrt v := by
  intro v hv
  have hr : ∀ z : ℝ, |z| = sem .abs z := fun z => by simp [sem]
  simp_rw [hr]
  rw [sound _ v (Or.inl hv)]
  have hm : moments .abs = [0, 2] := by decide +kernel
  rw [hm, two_sqrt_two_div_pi]
  simp [momVal, κ]
  ring

theorem step_atoms_sq : ∀ v : NNReal, ∫ z, z ^ 2 ∂(gaussianReal 0 v) = (v : ℝ) := by
  intro v
  have hr : ∀ z : ℝ, z ^ 2 = sem (.pow .var 2) z := fun z => by simp [sem]
  simp_rw [hr]
  rw [sound _ v (Or.inr (by decide +kernel))]
  have hm : moments (.pow .var 2) = [0, 0, 1] := by decide +kernel
  rw [hm]
  simp [momVal, κ, sqrt_nnreal_sq]

theorem step_atoms_sign :
    ∀ v : NNReal, v ≠ 0 → ∫ z, z * Real.sign z ∂(gaussianReal 0 v) =
      (Real.sqrt (2 / Real.pi)) * Real.sqrt v := by
  intro v hv
  have hr : ∀ z : ℝ, z * Real.sign z = sem (.mul .var .sign) z := fun z => by simp [sem]
  simp_rw [hr]
  rw [sound _ v (Or.inl hv)]
  have hm : moments (.mul .var .sign) = [0, 2] := by decide +kernel
  rw [hm, two_sqrt_two_div_pi]
  simp [momVal, κ]
  ring

example (h : step_gaussian_atoms_identity) :
    (∀ v : NNReal, v ≠ 0 → ∫ z, |z| ∂(gaussianReal 0 v) = (Real.sqrt (2 / Real.pi)) * Real.sqrt v) ∧
    (∀ v : NNReal, ∫ z, z ^ 2 ∂(gaussianReal 0 v) = (v : ℝ)) ∧
    (∀ v : NNReal, v ≠ 0 → ∫ z, z * Real.sign z ∂(gaussianReal 0 v) =
      (Real.sqrt (2 / Real.pi)) * Real.sqrt v) := ⟨h.1, h.2.1, h.2.2.1⟩

/-- Out-of-claim spot check: the constant of `TP4bDich`'s `∫ v, max v 0 ∂gaussianReal 0 1`. -/
theorem gaussian_max_zero : ∫ v : ℝ, max v 0 ∂gaussianReal 0 1 = (Real.sqrt (2 * Real.pi))⁻¹ := by
  have hr : ∀ z : ℝ, max z 0 = sem .relu z := fun z => rfl
  simp_rw [hr]
  rw [sound _ 1 (Or.inl one_ne_zero)]
  have hm : moments .relu = [0, 1] := by decide +kernel
  rw [hm]
  simp [momVal, κ]

end TensorEngine.MomentProto
