import TensorEngine.Proofs.Programs.Rate.Stab

open MeasureTheory

namespace TensorEngine.Programs.RankFree

lemma fast_op_norm_eight {M : ℕ} :
    Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 8} := by
  refine Rate.rateClosed_fastRate.subset (fun n W hW => ?_)
    (Rate.rateClosed_fastRate.biUnion Finset.univ fun w _ => Rate.opNorm_fast (M := M) w)
  obtain ⟨w, hw⟩ := hW
  exact Set.mem_iUnion₂.mpr ⟨w, Finset.mem_univ _, hw⟩

end TensorEngine.Programs.RankFree
