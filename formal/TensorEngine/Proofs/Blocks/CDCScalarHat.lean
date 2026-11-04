/- Original-instruction Cholesky expansion of the actual assembled Gaussian hats. -/
import TensorEngine.Proofs.Blocks.CDCRecursionCov
import TensorEngine.Proofs.Blocks.CDCScalarDirection
import TensorEngine.Proofs.Programs.General.X.MYang

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

theorem squareHat_eq_scalar_sum (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (j : Fin K) (a b : Fin D)
    (ha : a.val < S.blocks.outD j) (hb : b.val < S.blocks.inD j)
    (ξ : Fin (K * (D * D)) → ℝ) :
    squareHat S j a b ξ = ∑ s : Fin K, if cls S.mat S.tr s = cls S.mat S.tr j then
      scalarChol S K j s * ξ ⟨subIndex s a b, subIndex_lt s.isLt a b⟩ else 0 := by
  have he : (∑ s : Fin K, if cls S.mat S.tr s = cls S.mat S.tr j then
      scalarChol S K j s * ξ ⟨subIndex s a b, subIndex_lt s.isLt a b⟩ else 0) =
      ∑ s : Fin K, if cls S.mat S.tr s = cls S.mat S.tr j then
        scalarChol S K j s * eg ξ (subIndex s a b) else 0 := by
    apply sum_congr rfl
    intro s _
    rw [GenX.eg_of_lt ξ ⟨subIndex s a b, subIndex_lt s.isLt a b⟩]
  rw [he, GenX.sum_fin_upto (f := fun s => if cls S.mat S.tr s = cls S.mat S.tr j then
      scalarChol S K j s * eg ξ (subIndex s a b) else 0) j.isLt
      (fun s hs => by simp only [scalarChol, cholRec_gt _ _ hs, zero_mul, ite_self])]
  unfold squareHat
  rw [hatG_star_eq _ _ _ _ _ (jointPL_eφ S.blocks hPL)]
  rw [(classReindex_subIndex S a b).sum (subIndex_strictMono a b) j j
    (fun t => pg (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D))) 0 (subIndex j a b) t * eg ξ t)]
  simp only [ite_true]
  congr 1
  · apply sum_congr rfl
    intro s _
    split_ifs
    · rw [embedded_chol_eq_scalar S hPL hMF j.isLt s.isLt.le a b ha hb]
    · rfl
  · rw [embedded_chol_eq_scalar S hPL hMF j.isLt le_rfl a b ha hb]

/-- One Gaussian hat is the scalar Cholesky row applied to the sums of submatrix innovations. -/
theorem blockHat_eq_scalar_sum (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (j : Fin K) (a : Fin D) (ha : a.val < S.blocks.outD j)
    (ξ : Fin (K * (D * D)) → ℝ) :
    blockHat S j a ξ = ∑ s : Fin K, if cls S.mat S.tr s = cls S.mat S.tr j then
      scalarChol S K j s *
        (∑ b ∈ inputChannels S j, ξ ⟨subIndex s a b, subIndex_lt s.isLt a b⟩) else 0 := by
  unfold blockHat
  rw [sum_congr rfl (fun b hb => squareHat_eq_scalar_sum S hPL hMF j a b ha
    ((mem_inputChannels S j b).mp hb) ξ), sum_comm]
  apply sum_congr rfl
  intro s _
  split_ifs with hc
  · simp only [hc, ite_true, mul_sum]
  · simp only [hc, ite_false, sum_const_zero]

/-- Only instructions through j contribute; the expansion can be read at any later prefix. -/
theorem blockHat_eq_scalar_prefix (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K k : ℕ} (hk : k ≤ K) (j : Fin K) (hjk : j.val < k)
    (a : Fin D) (ha : a.val < S.blocks.outD j) (ξ : Fin (K * (D * D)) → ℝ) :
    blockHat S j a ξ = ∑ s : Fin k, if cls S.mat S.tr s = cls S.mat S.tr j then
      scalarChol S K j s *
        (∑ b ∈ inputChannels S j, ξ ⟨subIndex s a b, subIndex_lt (s.isLt.trans_le hk) a b⟩) else 0 := by
  rw [blockHat_eq_scalar_sum S hPL hMF j a ha ξ]
  let f := fun s : ℕ => if cls S.mat S.tr s = cls S.mat S.tr j then
    scalarChol S K j s * (∑ b ∈ inputChannels S j, eg ξ (subIndex s a b)) else 0
  have hleft : (∑ s : Fin K, if cls S.mat S.tr s = cls S.mat S.tr j then
      scalarChol S K j s * (∑ b ∈ inputChannels S j, ξ ⟨subIndex s a b, subIndex_lt s.isLt a b⟩) else 0) =
      ∑ s : Fin K, f s := by
    apply sum_congr rfl
    intro s _
    dsimp only [f]
    congr 2
    apply sum_congr rfl
    intro b _
    exact (GenX.eg_of_lt ξ ⟨subIndex s a b, subIndex_lt s.isLt a b⟩).symm
  have hright : (∑ s : Fin k, if cls S.mat S.tr s = cls S.mat S.tr j then
      scalarChol S K j s *
        (∑ b ∈ inputChannels S j, ξ ⟨subIndex s a b, subIndex_lt (s.isLt.trans_le hk) a b⟩) else 0) =
      ∑ s : Fin k, f s := by
    apply sum_congr rfl
    intro s _
    dsimp only [f]
    congr 2
    apply sum_congr rfl
    intro b _
    exact (GenX.eg_of_lt ξ ⟨subIndex s a b, subIndex_lt (s.isLt.trans_le hk) a b⟩).symm
  rw [hleft, hright, Fin.sum_univ_eq_sum_range, Fin.sum_univ_eq_sum_range,
    ← sum_range_add_sum_Ico f hk]
  have hz : (∑ s ∈ Ico k K, f s) = 0 := by
    apply sum_eq_zero
    intro s hs
    have hjs : j.val < s := hjk.trans_le (mem_Ico.mp hs).1
    simp only [f, scalarChol, cholRec_gt _ _ hjs, zero_mul, ite_self]
  rw [hz, add_zero]

#print axioms blockHat_eq_scalar_sum
#print axioms blockHat_eq_scalar_prefix

end TensorEngine.Blocks.CDC
