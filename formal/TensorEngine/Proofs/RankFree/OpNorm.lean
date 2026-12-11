-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.TransferDefs
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma fast_op_norm_eight :
    Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8} := by
  sorry

end TensorEngine.Programs.RankFree
