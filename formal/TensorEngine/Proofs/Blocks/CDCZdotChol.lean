/- The square submatrices of one CDC matrix share their input Cholesky coefficients. -/
import TensorEngine.Proofs.Blocks.CDCZdotIndex
import TensorEngine.Proofs.Programs.General.X.MPivot

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

lemma dims_of_cls {i k : ℕ} (hc : cls S.mat S.tr i = cls S.mat S.tr k) :
    S.blocks.outD i = S.blocks.outD k ∧ S.blocks.inD i = S.blocks.inD k := by
  obtain ⟨hm, ht⟩ := (cls_eq_iff S.mat S.tr).1 hc
  simp [Blocks.Spec.outD, Blocks.Spec.inD, hm, ht]

/-- Every active channel pair has the same input Cholesky row, even at zero pivots. -/
theorem pg_chol_channels_eq (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K k s : ℕ} (hk : k < K) (hs : s ≤ k) (a a' b b' : Fin D)
    (ha : a.val < S.blocks.outD k) (ha' : a'.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD k) (hb' : b'.val < S.blocks.inD k) :
    pg (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) 0 (subIndex k a b) (subIndex s a b) =
      pg (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) 0 (subIndex k a' b') (subIndex s a' b') := by
  let θ := thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
    (K * (D * D)) (K * (D * D))
  let Γ := gramG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D)) θ
  have hp := jointPL_eφ S.blocks hPL
  rw [pg_star_chol (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eψ S.blocks) hp
      (subIndex_lt hk a b) ((subIndex_strictMono a b).monotone hs),
    pg_star_chol (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eψ S.blocks) hp
      (subIndex_lt hk a' b') ((subIndex_strictMono a' b').monotone hs)]
  change cholRec (cls (eMat S.blocks) (eTr S.blocks)) Γ (subIndex k a b) (subIndex s a b) =
    cholRec (cls (eMat S.blocks) (eTr S.blocks)) Γ (subIndex k a' b') (subIndex s a' b')
  have hreindex (a b : Fin D) :
      cholRec (cls (eMat S.blocks) (eTr S.blocks)) Γ (subIndex k a b) (subIndex s a b) =
        cholRec (cls S.mat S.tr) (fun i j => Γ (subIndex i a b) (subIndex j a b)) k s :=
    cholRec_reindex (classReindex_subIndex S a b) (subIndex_strictMono a b) K
      (fun _ _ _ _ _ => rfl) k hk s
  rw [hreindex a b, hreindex a' b']
  apply cholRec_congr_class k
  intro i hi j hj hic hjc
  have hdi := dims_of_cls S hic
  have hdj := dims_of_cls S hjc
  have hai : a.val < S.blocks.outD i := by rwa [hdi.1]
  have haj : a.val < S.blocks.outD j := by rwa [hdj.1]
  have hai' : a'.val < S.blocks.outD i := by rwa [hdi.1]
  have haj' : a'.val < S.blocks.outD j := by rwa [hdj.1]
  have hbi : b.val < S.blocks.inD i := by rwa [hdi.2]
  have hbj : b.val < S.blocks.inD j := by rwa [hdj.2]
  have hbi' : b'.val < S.blocks.inD i := by rwa [hdi.2]
  have hbj' : b'.val < S.blocks.inD j := by rwa [hdj.2]
  have hij := (cls_eq_iff S.mat S.tr).1 (hic.trans hjc.symm)
  change GenX.gramG _ _ _ _ _ _ _ _ = GenX.gramG _ _ _ _ _ _ _ _
  dsimp only [θ, subIndex]
  rw [embedded_gram S hPL hMF (hi.trans_lt hk) (hj.trans_lt hk) a b a hai hbi haj hbj hij.1 hij.2,
    embedded_gram S hPL hMF (hi.trans_lt hk) (hj.trans_lt hk) a' b' a' hai' hbi' haj' hbj' hij.1 hij.2]

/-- In particular, changing only the output channel leaves the Cholesky row unchanged. -/
theorem pg_chol_output_eq (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K k s : ℕ} (hk : k < K) (hs : s ≤ k) (a a' b : Fin D)
    (ha : a.val < S.blocks.outD k) (ha' : a'.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD k) :
    pg (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) 0 (subIndex k a b) (subIndex s a b) =
      pg (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) 0 (subIndex k a' b) (subIndex s a' b) :=
  pg_chol_channels_eq S hPL hMF hk hs a a' b b ha ha' hb hb

#print axioms pg_chol_channels_eq
#print axioms pg_chol_output_eq

end TensorEngine.Blocks.CDC
