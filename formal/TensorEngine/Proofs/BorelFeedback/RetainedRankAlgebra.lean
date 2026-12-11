-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.GramKernelNormalize

open Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.BorelFeedback

/-- A square matrix whose retained minor is invertible and whose columns lie in the
    retained column span has rank equal to the retained count. -/
lemma rank_eq_of_retained_minor {I J : Type*} [Fintype I] [Fintype J] [DecidableEq J]
    (A : Matrix I I ℝ) (f : J → I) (hDet : (A.submatrix f f).det ≠ 0)
    (hSpan : ∀ i, A.col i ∈ Submodule.span ℝ (Set.range fun j => A.col (f j))) :
    A.rank = Fintype.card J := by
  classical
  apply le_antisymm
  · rw [Matrix.rank_eq_finrank_span_cols]
    exact (Submodule.finrank_mono (Submodule.span_le.2 (Set.range_subset_iff.2 hSpan))).trans
      (finrank_range_le_card (R := ℝ) _)
  · rw [← Matrix.rank_of_det_ne_zero hDet]
    exact Matrix.rank_submatrix_le A f f

/-- A retained minor of the feature Gram gives a lower bound on the full data rank. -/
lemma retained_minor_le_class_rank {M L k n : ℕ} {P : Program M L} (hn : 0 < n)
    (w : Fin (2*M)) (G : Fin n → Row k) {J : Type*} [Fintype J] [DecidableEq J]
    (f : J → Fin k) (hdet : IsUnit
      ((empiricalGram P (P.classInputFeatures w) G).submatrix f f).det) :
    Fintype.card J ≤ Module.finrank ℝ (finiteInputSpan P w G) := by
  classical
  rw [classInputSpan_rank_eq_gram hn]
  rw [← Matrix.rank_of_det_ne_zero hdet.ne_zero]
  exact Matrix.rank_submatrix_le _ _ _

end TensorEngine.BorelFeedback
