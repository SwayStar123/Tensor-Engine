/- Matrix facts shared by the Gaussian-row arguments: growth of a bounded test under `z ↦ B z`, and the
   positive semidefinite square root. -/
import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Basic

open Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.CLT

variable {ι : Type*} [Fintype ι]

/-- The entrywise ℓ¹ size of a matrix. -/
def absSum {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) : ℝ := ∑ i, ∑ j, |B i j|

lemma absSum_nonneg {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) : 0 ≤ absSum B := by
  unfold absSum
  positivity

lemma norm_mulVec_le {κ : Type*} [Fintype κ] (B : Matrix ι κ ℝ) (z : κ → ℝ) :
    ‖B *ᵥ z‖ ≤ absSum B * ‖z‖ := by
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (absSum_nonneg B) (norm_nonneg z))).2 fun i => ?_
  rw [Real.norm_eq_abs]
  calc |(B *ᵥ z) i| ≤ ∑ j, |B i j| * ‖z‖ := by
        refine (Finset.abs_sum_le_sum_abs (fun j => B i j * z j) Finset.univ).trans
          (Finset.sum_le_sum fun j _ => ?_)
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm z j) (abs_nonneg _)
    _ = (∑ j, |B i j|) * ‖z‖ := (Finset.sum_mul _ _ _).symm
    _ ≤ absSum B * ‖z‖ :=
        mul_le_mul_of_nonneg_right
          (Finset.single_le_sum (f := fun i => ∑ j, |B i j|) (fun i _ => by positivity)
            (Finset.mem_univ i)) (norm_nonneg z)

/-- A polynomially bounded function of `B z` is polynomially bounded in `z`. -/
lemma growth_mulVec {k : ℕ} {G : (ι → ℝ) → ℝ} {C : ℝ} {p : ℕ}
    (hG : ∀ u, G u ≤ C * (1 + ‖u‖ ^ p)) {B : Matrix ι (Fin k) ℝ} {M : ℝ} (hM : absSum B ≤ M)
    (z : Fin k → ℝ) : G (B *ᵥ z) ≤ |C| * (1 + M ^ p) * (1 + ‖z‖) ^ (p + 1) := by
  have hM0 : 0 ≤ M := (absSum_nonneg B).trans hM
  have hn : ‖B *ᵥ z‖ ≤ M * ‖z‖ := (norm_mulVec_le B z).trans (by gcongr)
  have h1 : ‖B *ᵥ z‖ ^ p ≤ M ^ p * (1 + ‖z‖) ^ p :=
    calc ‖B *ᵥ z‖ ^ p ≤ (M * ‖z‖) ^ p := by gcongr
      _ = M ^ p * ‖z‖ ^ p := mul_pow _ _ _
      _ ≤ M ^ p * (1 + ‖z‖) ^ p := by
          gcongr
          linarith
  have h2 : (1 : ℝ) ≤ (1 + ‖z‖) ^ p := one_le_pow₀ (by linarith [norm_nonneg z])
  have h3 : (1 + ‖z‖) ^ p ≤ (1 + ‖z‖) ^ (p + 1) :=
    pow_le_pow_right₀ (by linarith [norm_nonneg z]) (Nat.le_succ p)
  calc G (B *ᵥ z) ≤ |C| * (1 + ‖B *ᵥ z‖ ^ p) :=
        (hG _).trans (mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity))
    _ ≤ |C| * ((1 + M ^ p) * (1 + ‖z‖) ^ (p + 1)) := by
        gcongr
        nlinarith [pow_nonneg hM0 p]
    _ = |C| * (1 + M ^ p) * (1 + ‖z‖) ^ (p + 1) := by ring

lemma sqrt_mul_transpose [DecidableEq ι] {S : Matrix ι ι ℝ} (hS : S.PosSemidef) :
    CFC.sqrt S * (CFC.sqrt S)ᵀ = S := by
  have hsa : IsSelfAdjoint (CFC.sqrt S) := (CFC.sqrt_nonneg S).isSelfAdjoint
  rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
  change CFC.sqrt S * star (CFC.sqrt S) = S
  rw [hsa.star_eq]
  exact CFC.sqrt_mul_sqrt_self S (Matrix.nonneg_iff_posSemidef.2 hS)

lemma continuousOn_sqrt_matrix [DecidableEq ι] :
    ContinuousOn (CFC.sqrt : Matrix ι ι ℝ → Matrix ι ι ℝ) {S | S.PosSemidef} := by
  have h : {S : Matrix ι ι ℝ | S.PosSemidef} = {S | 0 ≤ S} := by
    ext S
    exact Matrix.nonneg_iff_posSemidef.symm
  rw [h]
  open scoped Matrix.Norms.L2Operator in exact CFC.continuousOn_sqrt

omit [Fintype ι] in
lemma isClosed_posSemidef : IsClosed {S : Matrix ι ι ℝ | S.PosSemidef} := by
  have h : {S : Matrix ι ι ℝ | S.PosSemidef} = {S | 0 ≤ S} := by
    ext S
    exact Matrix.nonneg_iff_posSemidef.symm
  rw [h]
  open scoped Matrix.Norms.L2Operator in exact isClosed_le continuous_const continuous_id

end TensorEngine.CLT
