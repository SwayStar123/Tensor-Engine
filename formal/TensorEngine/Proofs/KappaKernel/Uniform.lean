/- The uniform logits: u = 1/K, the residual r0 = u - e_y and H0 = diag u - u uᵀ. Residuals and their combinations sum
   to zero, where H0 acts as 1/K. -/
import Mathlib.LinearAlgebra.Matrix.PosDef

namespace TensorEngine
namespace KappaKernel

variable {K : ℕ}

lemma dot_mulVec (v w : Fin K → ℝ) (H : Matrix (Fin K) (Fin K) ℝ) :
    v ⬝ᵥ Matrix.mulVec H w = ∑ i, ∑ j, v i * (H i j * w j) := by
  simp [dotProduct, Matrix.mulVec, Finset.mul_sum]


lemma H0_mulVec {v : Fin K → ℝ} (hv : ∑ i, v i = 0) :
    Matrix.mulVec (Matrix.diagonal (fun _ => (K : ℝ)⁻¹) - Matrix.vecMulVec (fun _ => (K : ℝ)⁻¹)
      (fun _ => (K : ℝ)⁻¹)) v = (K : ℝ)⁻¹ • v := by
  funext i
  simp [Matrix.vecMulVec, Matrix.mulVec, dotProduct, Matrix.diagonal_apply, sub_mul, Finset.sum_sub_distrib,
    ← Finset.mul_sum, hv]

lemma sum_r0 (hK : 0 < K) (y : Fin K) : ∑ i, (((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ) : Fin K → ℝ) i) = 0 := by
  have : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  simp [this]

lemma r0_dot (hK : 0 < K) (y : Fin K) :
    ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ)) ⬝ᵥ ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ))
      = 1 - (K : ℝ)⁻¹ := by
  have : (K : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  simp only [dotProduct, Pi.sub_apply]
  have e : ∀ i, ((K : ℝ)⁻¹ - (Pi.single y (1 : ℝ) : Fin K → ℝ) i) * ((K : ℝ)⁻¹ - (Pi.single y (1 : ℝ) : Fin K → ℝ) i)
      = (K : ℝ)⁻¹ * (K : ℝ)⁻¹ - 2 * (K : ℝ)⁻¹ * (Pi.single y (1 : ℝ) : Fin K → ℝ) i + (Pi.single y (1 : ℝ) : Fin K → ℝ) i := by
    intro i
    by_cases h : i = y
    · subst h; simp; ring
    · simp [h]
  simp only [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_pi_single',
    Finset.mem_univ, ite_true, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp
  ring

/-- Σ_y π_y (u - e_y) = u - π for a probability vector π. -/
lemma mix_r0 {π : Fin K → ℝ} (hπ : ∑ y, π y = 1) :
    ∑ y, π y • ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ)) = (fun _ => (K : ℝ)⁻¹) - π := by
  funext i
  simp [Finset.sum_apply, smul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hπ, Pi.single_apply]

/-- A combination of sum-zero vectors sums to zero. -/
lemma sum_comb_zero {ι : Type*} (s : Finset ι) (c : ι → ℝ) (v : ι → Fin K → ℝ) (h : ∀ a, ∑ i, v a i = 0) :
    ∑ i, (∑ a ∈ s, c a • v a) i = 0 := by
  simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_comm]
  simp [← Finset.mul_sum, h]

/-- The quadratic form of H0 on sum-zero vectors is |·|² / K. -/
lemma H0_quad {v : Fin K → ℝ} (hv : ∑ i, v i = 0) :
    v ⬝ᵥ Matrix.mulVec (Matrix.diagonal (fun _ => (K : ℝ)⁻¹) - Matrix.vecMulVec (fun _ => (K : ℝ)⁻¹)
      (fun _ => (K : ℝ)⁻¹)) v = (K : ℝ)⁻¹ * (v ⬝ᵥ v) := by
  rw [H0_mulVec hv, dotProduct_smul, smul_eq_mul]

end KappaKernel
end TensorEngine
