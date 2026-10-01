/- Proofs of the generated claim statements of area Linear (`TensorEngine/Generated/Linear.lean`, generated
   from `tensor_engine/claims/linear.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Linear.lean` checks they use no
   `sorry`. -/
import TensorEngine.Generated.Linear
import TensorEngine.Proofs.Common

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem linear_init_forward_scaling_holds : linear_init_forward_scaling := by
  intro N f σ ξ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem linear_init_forward_identity_holds : linear_init_forward_identity := by
  intro Ω _ _ m n k s W x i hL2 hind hmean hvar
  simp only [linear_apply]
  have h := second_moment_weighted n s (W i) x hL2 hind hmean hvar
  calc ∫ ω, ((∑ j, W i j ω * x j) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ j, W i j ω * x j) ^ 2 := by
        congr 1; ext ω; ring
    _ = k ^ 2 * (s ^ 2 * ∑ j, x j ^ 2) := by rw [integral_const_mul, h]

/-! ### Backward of the linear map -/

/-- The exact adjoint identity: `linearT` is the transpose of `linear`. -/
theorem linear_adjoint {m n : ℕ} (k : ℝ) (W : Fin m → Fin n → ℝ) (g : Fin m → ℝ) (x : Fin n → ℝ) :
    ∑ i, g i * Ops.linear k W x i = ∑ j, Ops.linearT k W g j * x j := by
  simp only [linear_apply, linearT_apply]
  calc ∑ i, g i * ((∑ j, W i j * x j) * k)
      = ∑ i, ∑ j, g i * W i j * x j * k := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ j, ∑ i, g i * W i j * x j * k := Finset.sum_comm
    _ = ∑ j, (∑ i, g i * W i j) * k * x j := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul, Finset.sum_mul]
        exact Finset.sum_congr rfl fun i _ => by ring

theorem linear_backward_adjoint_identity_holds : linear_backward_adjoint_identity := by
  intro m n k W g x v
  refine ⟨linear_adjoint k W g x, ?_⟩
  -- t ↦ <g, linear (x + t v)> is affine in t, with slope <g, linear v> = <linearT g, v>
  have hrow : ∀ (i : Fin m) (t : ℝ), ∑ j, W i j * (x j + t * v j)
      = ∑ j, W i j * x j + t * ∑ j, W i j * v j := by
    intro i t
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hlin : ∀ t : ℝ, ∑ i, g i * Ops.linear k W (fun j => x j + t * v j) i
      = ∑ i, g i * Ops.linear k W x i + t * ∑ i, g i * Ops.linear k W v i := by
    intro t
    simp only [linear_apply, hrow]
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp_rw [hlin]
  rw [← linear_adjoint k W g v]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (∑ i, g i * Ops.linear k W v i)).const_add
    (∑ i, g i * Ops.linear k W x i)

theorem linear_backward_random_scaling_holds : linear_backward_random_scaling := by
  intro N f σ γ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem linear_backward_random_identity_holds : linear_backward_random_identity := by
  intro Ω _ _ m n k s W g j hL2 hind hmean hvar
  simp only [linearT_apply]
  have h := second_moment_weighted m s (fun i => W i j) g hL2 hind hmean hvar
  calc ∫ ω, ((∑ i, g i * W i j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ i, W i j ω * g i) ^ 2 := by
        congr 1; ext ω
        rw [show (∑ i, g i * W i j ω) = ∑ i, W i j ω * g i from
          Finset.sum_congr rfl fun i _ => mul_comm _ _]
        ring
    _ = k ^ 2 * (s ^ 2 * ∑ i, g i ^ 2) := by rw [integral_const_mul, h]

theorem linear_backward_aligned_scaling_holds : linear_backward_aligned_scaling := by
  intro N f γ υ κ hN
  rw [rpow_sq_eq hN]
  simp only [← Real.rpow_add hN]
  congr 1; ring

theorem linear_backward_aligned_identity_holds : linear_backward_aligned_identity := by
  intro m n k a g x c j
  have key : ∀ b : Fin m → ℝ, (∑ i, g i * (b i * x j)) * k = k * (x j * ∑ i, b i * g i) := by
    intro b
    rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  constructor
  · simp only [linearT_apply]
    exact key a
  · simp only [linearT_apply]
    rw [show (∑ i, g i * (c * g i * x j)) = ∑ i, g i * ((c * g i) * x j) from rfl, key (fun i => c * g i)]
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

end TensorEngine
