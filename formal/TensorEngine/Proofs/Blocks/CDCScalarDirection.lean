/- Scalar CDC Gram-Schmidt directions. The Gram is computed from the proved class limit law. -/
import TensorEngine.Proofs.Blocks.CDCZdotDirections
import TensorEngine.Proofs.Blocks.CDCRegressionDefs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The source-normalized scalar input Gram, extended by zero outside the finite program. -/
def scalarGram (K i j : ℕ) : ℝ :=
  if hi : i < K then if hj : j < K then
    (S.size (S.source (S.mat i)) : ℝ)⁻¹ * inputCov S i j hi.le hj.le else 0 else 0

def scalarChol (K : ℕ) : ℕ → ℕ → ℝ := cholRec (cls S.mat S.tr) (scalarGram S K)

def scalarInput (K i : ℕ) (r : Fin K → ℝ) : ℝ :=
  if hi : i < K then (1 / Real.sqrt (S.size (S.source (S.mat i)))) * inputTest S i hi.le r else 0

/-- Normal coordinates for scalar input functions, with zero at every singular pivot. -/
def scalarDirection (K t : ℕ) (r : Fin K → ℝ) : ℝ :=
  cholSolve (cls S.mat S.tr) (scalarChol S K) (fun i => scalarInput S K i r) (cls S.mat S.tr t) t

theorem embedded_chol_eq_scalar (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K k s : ℕ} (hk : k < K) (hs : s ≤ k) (a b : Fin D)
    (ha : a.val < S.blocks.outD k) (hb : b.val < S.blocks.inD k) :
    pg (thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
        (K * (D * D)) (K * (D * D))) 0 (subIndex k a b) (subIndex s a b) =
      scalarChol S K k s := by
  let θ := thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
    (K * (D * D)) (K * (D * D))
  let Γ := gramG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D)) θ
  rw [pg_star_chol _ _ _ _ (jointPL_eφ S.blocks hPL) (subIndex_lt hk a b)
    ((subIndex_strictMono a b).monotone hs)]
  change cholRec (cls (eMat S.blocks) (eTr S.blocks)) Γ (subIndex k a b) (subIndex s a b) = _
  rw [cholRec_reindex (classReindex_subIndex S a b) (subIndex_strictMono a b) K
    (fun _ _ _ _ _ => rfl) k hk s]
  apply cholRec_congr_class k
  intro i hi j hj hic hjc
  have hdi := dims_of_cls S hic
  have hdj := dims_of_cls S hjc
  have hai : a.val < S.blocks.outD i := by rwa [hdi.1]
  have haj : a.val < S.blocks.outD j := by rwa [hdj.1]
  have hbi : b.val < S.blocks.inD i := by rwa [hdi.2]
  have hbj : b.val < S.blocks.inD j := by rwa [hdj.2]
  have hij := (TensorEngine.Programs.GenX.cls_eq_iff S.mat S.tr).mp (hic.trans hjc.symm)
  dsimp only [Γ, θ, subIndex]
  rw [embedded_gram S hPL hMF (hi.trans_lt hk) (hj.trans_lt hk) a b a hai hbi haj hbj hij.1 hij.2]
  rw [scalarGram, dif_pos (hi.trans_lt hk), dif_pos (hj.trans_lt hk)]

lemma scalarDirection_rec (K k : ℕ) (r : Fin K → ℝ) :
    scalarDirection S K k r = (scalarChol S K k k)⁻¹ *
      (scalarInput S K k r - ∑ t : Fin k, if cls S.mat S.tr t = cls S.mat S.tr k then
        scalarChol S K k t * scalarDirection S K t r else 0) := by
  rw [scalarDirection, cholSolve_eq]
  simp only [smul_eq_mul]
  congr 2
  apply sum_congr rfl
  intro t _
  split_ifs with hc
  · simp only [scalarDirection, hc]
  · rfl

lemma scalarInput_pl (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks) (K i : ℕ) :
    PLx (scalarInput S K i) := by
  unfold scalarInput
  split_ifs with hi
  · exact (inputTest_pl S hPL hMF i hi.le).const_mul _
  · exact PLx.const 0

lemma scalarDirection_pl (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks) (K t : ℕ) :
    PLx (scalarDirection S K t) := by
  induction t using Nat.strong_induction_on with
  | h t ih =>
    rw [show scalarDirection S K t = fun r => (scalarChol S K t t)⁻¹ *
      (scalarInput S K t r - ∑ s : Fin t, if cls S.mat S.tr s = cls S.mat S.tr t then
        scalarChol S K t s * scalarDirection S K s r else 0) from funext (scalarDirection_rec S K t)]
    apply PLx.const_mul
    have hsum : PLx (fun r => ∑ s : Fin t, if cls S.mat S.tr s = cls S.mat S.tr t then
        scalarChol S K t s * scalarDirection S K s r else 0) := by
      apply PLx.sum
      intro s _
      split_ifs
      · exact (ih s s.isLt).const_mul _
      · exact PLx.const 0
    simpa only [neg_one_mul, sub_eq_add_neg] using
      (scalarInput_pl S hPL hMF K t).add (hsum.const_mul (-1))

/-- Retained square directions are exactly the intrinsic scalar directions of their input CDC.
    No positive-pivot assumption is needed. -/
theorem embeddedDirection_eq_scalar (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K k l : ℕ} (hkl : k < l) (hlK : l < K) (hm : S.mat l = S.mat k)
    (a b : Fin D) (ha : a.val < S.blocks.outD k) (hb : b.val < S.blocks.inD k)
    (ξ : Fin (K * (D * D)) → ℝ) :
    embeddedDirection S K k a b ξ =
      scalarDirection S K k (S.history (S.inputClass k) (blockZ S.blocks K ξ) b) := by
  induction k using Nat.strong_induction_on with
  | h k ih =>
    have hkK := hkl.trans hlK
    let θ := thetaStarG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (eψ S.blocks)
      (K * (D * D)) (K * (D * D))
    let state := stG (eMat S.blocks) (eTr S.blocks) (eσ S.blocks) (eφ S.blocks) (K * (D * D)) θ ξ
    have hφ := jointPL_eφ S.blocks hPL
    have hlam : pg θ 3 (subIndex k a b) (subIndex k a b) = (scalarChol S K k k)⁻¹ := by
      dsimp only [θ]
      rw [pg_star_lam _ _ _ _ _ hφ (subIndex_lt hkK a b),
        if_pos (usedLater_subIndex S hkl hlK hm a b)]
      congr 1
      exact embedded_chol_eq_scalar S hPL hMF hkK le_rfl a b ha hb
    change sg state 1 (subIndex k a b) = _
    rw [sg_dir_rec _ _ _ _ (subIndex_lt hkK a b), hlam, scalarDirection_rec]
    congr 1
    apply congrArg₂ (· - ·)
    · unfold scalarInput
      rw [dif_pos hkK]
      exact embedded_input S hMF hkK a b ha hb θ _
    · rw [(classReindex_subIndex S a b).sum (subIndex_strictMono a b) k k
        (fun t => pg θ 0 (subIndex k a b) t * sg state 1 t)]
      apply sum_congr rfl
      intro t _
      split_ifs with hc
      · have hdim := dims_of_cls S hc
        have hat : a.val < S.blocks.outD t := by rwa [hdim.1]
        have hbt : b.val < S.blocks.inD t := by rwa [hdim.2]
        have hmt : S.mat l = S.mat t := hm.trans ((TensorEngine.Programs.GenX.cls_eq_iff S.mat S.tr).mp hc).1.symm
        have hd := ih t t.isLt (t.isLt.trans hkl) hmt hat hbt
        have hL := embedded_chol_eq_scalar S hPL hMF hkK t.isLt.le a b ha hb
        have hclass : S.inputClass t = S.inputClass k := by
          obtain ⟨hm', ht'⟩ := (TensorEngine.Programs.GenX.cls_eq_iff S.mat S.tr).mp hc
          simp only [Spec.inputClass, hm', ht']
        change pg θ 0 _ _ * embeddedDirection S K t a b ξ = _
        rw [hL, hd, hclass]
      · rfl

#print axioms embedded_chol_eq_scalar
#print axioms embeddedDirection_eq_scalar

end TensorEngine.Blocks.CDC
