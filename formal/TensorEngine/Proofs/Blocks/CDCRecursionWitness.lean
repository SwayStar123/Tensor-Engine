/- A four-to-one transpose witnesses the rectangular Gaussian covariance with all hypotheses discharged. -/
import TensorEngine.Proofs.Blocks.CDCRecursionCov
import TensorEngine.Proofs.Blocks.CDCRegularity

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

/-- Multiplication by a four-by-one Gaussian matrix (or its transpose) on an all-ones input. -/
def constantUse (transpose : Bool) : Spec Bool 4 :=
  { expansion 4 (by decide) with tr := fun _ => transpose, φ := fun _ _ _ => 1 }

lemma constantUse_regular (transpose : Bool) : BlockPL (constantUse transpose).blocks := by
  apply blockPL_of_jointPL
  · intro k
    exact ⟨0, 0, pl_const 1⟩
  · intro k
    exact ⟨0, 0, pl_const 0⟩

lemma constantUse_free (transpose : Bool) : BlockMomentFree (constantUse transpose).blocks :=
  momentFree_blocks (by intro k μ μ' u; rfl)

lemma constantUse_inputCov (transpose : Bool) :
    inputCov (constantUse transpose) 0 0 (show 0 ≤ 1 by omega) (show 0 ≤ 1 by omega) = 1 := by
  unfold inputCov
  have htest : (fun r : Fin 1 → ℝ => inputTest (constantUse transpose) 0 (by omega) r *
      inputTest (constantUse transpose) 0 (by omega) r) = fun _ => 1 := by
    funext r
    simp [inputTest, constantUse, expansion]
  rw [htest]
  unfold classLimit blockLimit classTest
  cases transpose
  · have hs : (constantUse false).size ((constantUse false).inputClass 0) = 1 := by decide
    simp only [hs]
    norm_num [Fin.sum_univ_succ]
  · have hs : (constantUse true).size ((constantUse true).inputClass 0) = 4 := by decide
    simp only [hs]
    norm_num [Fin.sum_univ_succ]

/-- Forward multiplication has variance one at each of its four output coordinates. -/
theorem constantUse_forward_variance (a : Fin 4) :
    ∫ ξ, blockHat (constantUse false) (0 : Fin 1) a ξ *
      blockHat (constantUse false) (0 : Fin 1) a ξ ∂stdPi 16 = 1 := by
  rw [blockHat_kernel_forward _ (constantUse_regular false) (constantUse_free false)
    (0 : Fin 1) 0 a a.isLt a.isLt rfl rfl rfl]
  exact constantUse_inputCov false

/-- The same stored matrix, used in transpose, has variance four at its single output coordinate. -/
theorem constantUse_transpose_variance :
    ∫ ξ, blockHat (constantUse true) (0 : Fin 1) (0 : Fin 4) ξ *
      blockHat (constantUse true) (0 : Fin 1) (0 : Fin 4) ξ ∂stdPi 16 = 4 := by
  rw [blockHat_kernel_transpose _ (constantUse_regular true) (constantUse_free true)
    (0 : Fin 1) 0 (0 : Fin 4) (by decide) (by decide) rfl rfl rfl]
  have hO : (constantUse true).size ((constantUse true).target ((constantUse true).mat 0)) = 4 := by decide
  have hI : (constantUse true).size ((constantUse true).source ((constantUse true).mat 0)) = 1 := by decide
  simp only [Fin.val_zero]
  rw [hO, hI, constantUse_inputCov]
  norm_num

#print axioms constantUse_forward_variance
#print axioms constantUse_transpose_variance

end TensorEngine.Blocks.CDC
