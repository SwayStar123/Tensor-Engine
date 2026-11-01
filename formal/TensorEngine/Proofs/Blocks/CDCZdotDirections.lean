/- Common Gram-Schmidt directions of square blocks with the same scalar input channel. -/
import TensorEngine.Proofs.Blocks.CDCZdotChol
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- A square submatrix's direction in the actual embedded limit state. -/
def embeddedDirection (K k : ℕ) (a b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) : ℝ :=
  sg (stG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D))
    (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D))) ξ) 1 (subIndex k a b)

/-- Square blocks sharing an input channel have the same normalized direction, including zero pivots.
    A later use of the original matrix guarantees that the directions are retained by the row state. -/
theorem embeddedDirection_output_eq (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K k l : ℕ} (hkl : k < l) (hlK : l < K) (hm : S.mat l = S.mat k)
    (a a' b : Fin D) (ha : a.val < S.blocks.outD k) (ha' : a'.val < S.blocks.outD k)
    (hb : b.val < S.blocks.inD k) (ξ : Fin (K * (D * D)) → ℝ) :
    embeddedDirection S K k a b ξ = embeddedDirection S K k a' b ξ := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    have hkK := hkl.trans hlK
    let θ := thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D))
    let state := stG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D)) θ ξ
    have hφ := jointPL_eφ S.blocks hPL
    have hi : inpM (eσ S.blocks) (eφ S.blocks) θ (K * (D * D)) (subIndex k a b)
          (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D)) θ ξ) =
        inpM (eσ S.blocks) (eφ S.blocks) θ (K * (D * D)) (subIndex k a' b)
          (zG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D)) θ ξ) := by
      simp only [subIndex]
      rw [embedded_input S hMF hkK a b ha hb, embedded_input S hMF hkK a' b ha' hb]
    have hlam : pg θ 3 (subIndex k a b) (subIndex k a b) =
        pg θ 3 (subIndex k a' b) (subIndex k a' b) := by
      dsimp only [θ]
      rw [pg_star_lam _ _ _ _ _ hφ (subIndex_lt hkK a b),
        pg_star_lam _ _ _ _ _ hφ (subIndex_lt hkK a' b),
        if_pos (usedLater_subIndex S hkl hlK hm a b),
        if_pos (usedLater_subIndex S hkl hlK hm a' b)]
      congr 1
      exact pg_chol_output_eq S hPL hMF hkK le_rfl a a' b ha ha' hb
    change sg state 1 (subIndex k a b) = sg state 1 (subIndex k a' b)
    rw [sg_dir_rec _ _ _ _ (subIndex_lt hkK a b), sg_dir_rec _ _ _ _ (subIndex_lt hkK a' b)]
    rw [hlam, hi]
    congr 2
    rw [(classReindex_subIndex S a b).sum (subIndex_strictMono a b) k k
        (fun t => pg θ 0 (subIndex k a b) t * sg state 1 t),
      (classReindex_subIndex S a' b).sum (subIndex_strictMono a' b) k k
        (fun t => pg θ 0 (subIndex k a' b) t * sg state 1 t)]
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs with hc
    · have hdim := dims_of_cls S hc
      have has : a.val < S.blocks.outD s := by simpa only [hdim.1] using ha
      have ha's : a'.val < S.blocks.outD s := by simpa only [hdim.1] using ha'
      have hbs : b.val < S.blocks.inD s := by simpa only [hdim.2] using hb
      have hms : S.mat l = S.mat s := hm.trans ((cls_eq_iff S.mat S.tr).mp hc).1.symm
      have hd := ih s s.isLt (s.isLt.trans hkl) hms has ha's hbs
      have hL := pg_chol_output_eq S hPL hMF hkK s.isLt.le a a' b ha ha' hb
      change pg θ 0 _ _ * embeddedDirection S K s a b ξ =
        pg θ 0 _ _ * embeddedDirection S K s a' b ξ
      rw [hL, hd]
    · rfl

#print axioms embeddedDirection_output_eq

end TensorEngine.Blocks.CDC
