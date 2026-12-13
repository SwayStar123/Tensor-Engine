import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Rate.Stab

open MeasureTheory

namespace TensorEngine.Programs.RankFree

lemma fast_op_norm_eight {M : ℕ} :
    Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8} := by
  intro s
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, ENNReal.one_ne_top, fun n _ => ?_⟩
    rw [pow_zero, div_one]
    exact prob_le_one
  have hI := Rate.rateIdeal_invPow hs
  refine hI.mono (fun n => ?_) (hI.finset_sum Finset.univ fun w _ => Rate.opNorm_I hI (M := M) w)
  refine (measure_mono ?_).trans (measure_iUnion_fintype_le _ _)
  rintro W ⟨w, hw⟩
  exact Set.mem_iUnion.mpr ⟨w, hw⟩

end TensorEngine.Programs.RankFree
