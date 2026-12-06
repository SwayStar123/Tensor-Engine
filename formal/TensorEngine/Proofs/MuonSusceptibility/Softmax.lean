import TensorEngine.Proofs.AttnCalc.SoftmaxBound
import TensorEngine.Generated.MuonSusceptibility

open Matrix Finset

namespace TensorEngine

theorem softmax_jacobian_semidefinite_identity_holds : softmax_jacobian_semidefinite_identity := by
  intro n p hp hsum
  dsimp only
  set B := diagonal p - vecMulVec p p
  have hsym : B.IsHermitian := by
    change Bᴴ = B
    simp [B, conjTranspose_eq_transpose_of_trivial, transpose_sub, diagonal_transpose, transpose_vecMulVec]
  have hmul (v : Fin n → ℝ) : B *ᵥ v = AttnCalc.smBack p v := by
    funext i
    simp only [B, sub_mulVec, vecMulVec_mulVec]
    change (diagonal p *ᵥ v) i - p i * (p ⬝ᵥ v) = _
    rw [mulVec_diagonal, dotProduct_comm p v]
    unfold AttnCalc.smBack AttnCalc.wmean dotProduct
    ring
  have hquad (v : Fin n → ℝ) : v ⬝ᵥ (B *ᵥ v) = ∑ i, p i * (v i - AttnCalc.wmean p v) ^ 2 := by
    rw [AttnCalc.weighted_var p v hsum, hmul]
    calc
      v ⬝ᵥ AttnCalc.smBack p v =
          ∑ i, (p i * v i ^ 2 - AttnCalc.wmean p v * (v i * p i)) := by
        refine sum_congr rfl fun i _ => ?_
        unfold AttnCalc.smBack
        ring
      _ = _ := by
        rw [sum_sub_distrib, ← mul_sum]
        rw [show ∑ i, v i * p i = AttnCalc.wmean p v from rfl, pow_two]
  refine ⟨.of_dotProduct_mulVec_nonneg hsym fun v => ?_,
    .of_dotProduct_mulVec_nonneg ((isHermitian_one.smul (IsSelfAdjoint.all (1 / 2 : ℝ))).sub hsym) fun v => ?_⟩
  · rw [star_trivial, hquad]
    exact sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)
  · rw [star_trivial, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul,
      hquad, sub_nonneg]
    simpa only [dotProduct, sq] using AttnCalc.weighted_var_le_half p v hp hsum

end TensorEngine
