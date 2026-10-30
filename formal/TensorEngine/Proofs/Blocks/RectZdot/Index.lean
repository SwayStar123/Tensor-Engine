/- Rectangular-class Ż: the embedding's index facts. The embedded instruction `eIdx k a b` of the pair (a, b) of block
   instruction k reads its matrix, orientation and scale off k; the pairs sharing a class with (k; a, b) are the pairs
   (s; a, b) of the uses s in k's class, those of the opposite class the pairs (t; b, a) of the opposite uses (the
   labels are injective, `LabInj`). The embedded input at a pair is the block input of channel b over √(dI w), and the
   block input is pseudo-Lipschitz in the horizon row. -/
import TensorEngine.Proofs.Blocks.RectZdot.Defs
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.Programs.General.X.MRowLoc

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-! ### Reading an instruction off its index -/

lemma eMat_eIdx (k : ℕ) (a b : Fin D) :
    eMat S (eIdx k a b) = S.lab (S.mat k) (if S.tr k then b else a) (if S.tr k then a else b) := by
  unfold eMat eIdx
  rw [sub_block S k a b, block_div S.hD k a b]

lemma eTr_eIdx (k : ℕ) (a b : Fin D) : eTr S (eIdx k a b) = S.tr k := by
  unfold eTr eIdx
  rw [block_div S.hD k a b]

lemma eσ_eIdx (k : ℕ) (a b : Fin D) : eσ S (eIdx k a b) = S.σ k / Real.sqrt (S.dI (S.mat k)) := by
  unfold eσ eIdx
  rw [block_div S.hD k a b]

/-! ### The index is a bijection onto the pairs -/

lemma eIdx_div (k : ℕ) (a b : Fin D) : eIdx k a b / (D * D) = k :=
  block_div (Fin.pos a) k a b

lemma eIdx_injective {k k' : ℕ} {a b a' b' : Fin D} (h : eIdx k a b = eIdx k' a' b') : k = k' ∧ a = a' ∧ b = b' := by
  have hk : k = k' := by
    rw [← eIdx_div k a b, ← eIdx_div k' a' b', h]
  subst hk
  have h2 : (b : ℕ) + D * (a : ℕ) = (b' : ℕ) + D * (a' : ℕ) := Nat.add_left_cancel h
  have h3 : finProdFinEquiv (a, b) = finProdFinEquiv (a', b') := Fin.ext h2
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (finProdFinEquiv.injective h3)
  exact ⟨rfl, rfl, rfl⟩

lemma exists_eIdx (hD : 0 < D) (e : ℕ) : ∃ k a b, e = eIdx (D := D) k a b := by
  obtain ⟨⟨a, b⟩, hab⟩ : ∃ p : Fin D × Fin D, finProdFinEquiv p = ⟨e % (D * D), Nat.mod_lt _ (Nat.mul_pos hD hD)⟩ :=
    ⟨finProdFinEquiv.symm ⟨e % (D * D), Nat.mod_lt _ (Nat.mul_pos hD hD)⟩, Equiv.apply_symm_apply _ _⟩
  have h1 : (b : ℕ) + D * (a : ℕ) = e % (D * D) := congrArg Fin.val hab
  refine ⟨e / (D * D), a, b, ?_⟩
  unfold eIdx
  rw [h1, Nat.div_add_mod' e (D * D)]

lemma le_eIdx (k : ℕ) (a b : Fin D) : k * (D * D) ≤ eIdx k a b := by
  unfold eIdx
  omega

/-- Embedded instructions of an earlier block instruction come first. -/
lemma eIdx_lt_eIdx_of_lt {s k : ℕ} (h : s < k) (a b a' b' : Fin D) : eIdx s a b < eIdx k a' b' := by
  calc eIdx s a b < (s + 1) * (D * D) := by
        have hlt : (b : ℕ) + D * (a : ℕ) < D * D := by
          have hb := b.isLt
          have ha := a.isLt
          calc (b : ℕ) + D * a < D + D * a := by omega
            _ = D * (a + 1) := by ring
            _ ≤ D * D := Nat.mul_le_mul_left D ha
        unfold eIdx
        nlinarith
    _ ≤ k * (D * D) := Nat.mul_le_mul_right _ h
    _ ≤ eIdx k a' b' := le_eIdx k a' b'

/-! ### Classes of the pairs -/

/-- The pair's own class: the pairs (s; a, b) of the uses s in k's class (needs distinct labels). -/
lemma cls_eIdx_iff (hlab : LabInj S) {k : ℕ} (a : Fin (S.outD k)) (b : Fin (S.inD k)) (e : ℕ) :
    cls (eMat S) (eTr S) e = cls (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) ↔
      ∃ s, e = eIdx s (S.chO k a) (S.chI k b) ∧ cls S.mat S.tr s = cls S.mat S.tr k := by
  rw [cls_eq_iff]
  obtain ⟨s, a', b', rfl⟩ := exists_eIdx S.hD e
  simp only [eMat_eIdx, eTr_eIdx]
  constructor
  · rintro ⟨h1, h2⟩
    obtain ⟨hw, ha, hb⟩ := hlab _ _ _ _ _ _ h1
    refine ⟨s, ?_, (cls_eq_iff S.mat S.tr).2 ⟨hw, h2⟩⟩
    rw [h2] at ha hb
    cases htr : S.tr k <;> simp only [htr, Bool.false_eq_true, if_false, if_true] at ha hb
    · rw [ha, hb]
    · rw [ha, hb]
  · rintro ⟨s', hs', hc⟩
    obtain ⟨rfl, rfl, rfl⟩ := eIdx_injective hs'
    obtain ⟨hw, htr⟩ := (cls_eq_iff S.mat S.tr).1 hc
    rw [hw, htr]
    exact ⟨rfl, rfl⟩

/-- The opposite class: the pairs (t; b, a) of the opposite uses t (needs distinct labels). -/
lemma oppClass_eIdx_iff (hlab : LabInj S) {k : ℕ} (a : Fin (S.outD k)) (b : Fin (S.inD k)) (e : ℕ) :
    cls (eMat S) (eTr S) e = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) (S.chI k b)) ↔
      ∃ t, e = eIdx t (S.chI k b) (S.chO k a) ∧ OppUse S t k := by
  rw [cls_eq_opp_iff]
  obtain ⟨s, a', b', rfl⟩ := exists_eIdx S.hD e
  simp only [eMat_eIdx, eTr_eIdx]
  constructor
  · rintro ⟨h1, h2⟩
    have h2' : S.tr s = !S.tr k := by
      cases hs : S.tr s <;> cases hk : S.tr k <;> simp_all
    have hOpp : OppUse S s k := (cls_eq_opp_iff S.mat S.tr).2 (by
      refine ⟨?_, h2⟩
      obtain ⟨hw, -, -⟩ := hlab _ _ _ _ _ _ h1
      exact hw)
    refine ⟨s, ?_, hOpp⟩
    obtain ⟨-, ha, hb⟩ := hlab _ _ _ _ _ _ h1
    cases hk : S.tr k <;> simp only [hk, h2', Bool.not_false, Bool.not_true, Bool.false_eq_true, if_false,
      if_true] at ha hb
    · rw [ha, hb]
    · rw [ha, hb]
  · rintro ⟨t, ht, hc⟩
    obtain ⟨rfl, rfl, rfl⟩ := eIdx_injective ht
    obtain ⟨hw, htr⟩ := (cls_eq_opp_iff S.mat S.tr).1 hc
    have h2' : S.tr s = !S.tr k := by
      cases hs : S.tr s <;> cases hk : S.tr k <;> simp_all
    rw [hw]
    refine ⟨?_, htr⟩
    cases hk : S.tr k <;> simp only [hk, h2', Bool.not_false, Bool.not_true, Bool.false_eq_true, if_false,
      if_true]

/-! ### The embedded input at a pair -/

/-- The embedded input at the pair (k; a, b), at the horizon, is the block input of channel b over √(dI w). -/
lemma inpM_eIdx {K k : ℕ} (hk : k < K) (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) :
    inpM (eσ S) (eφ S) (rθ S K) (K * (D * D)) (eIdx k (S.chO k a) (S.chI k b))
        (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ)
      = bInp S K k (S.chI k b) ξ / Real.sqrt (S.dI (S.mat k)) := by
  have hle := (eIdx_lt hk (S.chO k a) (S.chI k b)).le
  have hv : (S.chO k a : ℕ) < S.outD k ∧ (S.chI k b : ℕ) < S.inD k := ⟨a.isLt, b.isLt⟩
  have hφ : eφ S (eIdx k (S.chO k a) (S.chI k b))
        (fun c : Fin (eIdx k (S.chO k a) (S.chI k b)) => GenX.pg (rθ S K) 4 c c)
        (fun c : Fin (eIdx k (S.chO k a) (S.chI k b)) =>
          GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ (Fin.castLE hle c))
      = S.Φ k (mrect D (fun c : Fin (eIdx k (S.chO k a) (S.chI k b)) => GenX.pg (rθ S K) 4 c c) k)
          (fun t : Fin k => asmRow D (fun c : Fin (eIdx k (S.chO k a) (S.chI k b)) =>
            GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ (Fin.castLE hle c)) t) (S.chI k b) := by
    exact (eφ_block S k (S.chO k a) (S.chI k b) _ _).trans (if_pos hv)
  have hm : mrect D (fun c : Fin (eIdx k (S.chO k a) (S.chI k b)) =>
        GenX.pg (rθ S K) 4 c c) k = fun c : Fin k => GenX.pg (rθ S K) 4 (c * (D * D)) (c * (D * D)) := by
    funext t
    have ht : (t : ℕ) * (D * D) < eIdx k (S.chO k a) (S.chI k b) :=
      (Nat.mul_lt_mul_of_pos_right t.isLt (Nat.mul_pos S.hD S.hD)).trans_le (le_eIdx k _ _)
    unfold mrect
    rw [rd, dif_pos ht]
  have hr : (fun t : Fin k => asmRow D (fun c : Fin (eIdx k (S.chO k a) (S.chI k b)) =>
        GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ (Fin.castLE hle c)) t)
      = fun t : Fin k => asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t := by
    funext t
    refine asmRow_restrict hle _ ?_
    have := Nat.mul_le_mul_right (D * D) (Nat.succ_le_of_lt t.isLt)
    have h2 := le_eIdx k (S.chO k a) (S.chI k b)
    nlinarith
  unfold inpM
  rw [dif_pos hle, eσ_eIdx, hφ, hm, hr]
  unfold bInp
  ring

/-! ### The block input is pseudo-Lipschitz in the horizon row -/

lemma plx_bInp (hPL : BlockPL S) (K k : ℕ) (b : Fin D) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (bInp S K k b) L p := by
  have hD1 : (1 : ℝ) ≤ D := by exact_mod_cast S.hD
  let ψ : (a : ℕ) → (Fin a → ℝ) → (Fin a → ℝ) → ℝ := fun _ m u =>
    S.σ k * S.Φ k (mrect D m k) (fun t : Fin k => asmRow D u t) b
  have hψ : JointPL ψ := by
    intro a
    obtain ⟨L, p, hf⟩ := (hPL k).1 b
    have h := pl_comp_lin hf (asmMap (D := D) k a) D hD1 (asmMap_zero S.hD _ _) (asmMap_lip S.hD _ _)
    obtain ⟨L', p', h'⟩ := PLx.const_mul (S.σ k) (⟨_, _, h⟩ : PLx _)
    refine ⟨L', p', ?_⟩
    convert h' using 2
    simp only [ψ, asmMap_viewM, asmMap_viewB]
  obtain ⟨L, p, h⟩ := (locPL_mom_zGM (eMat S) (eTr S) (eσ S) (eφ S) (jointPL_eφ S hPL) hψ (rθ S K)).pl_at
  have hb : bInp S K k b = fun ξ => ψ (K * (D * D)) (fun c : Fin (K * (D * D)) => GenX.pg (rθ S K) 4 c c)
      (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) := by
    funext ξ
    simp only [ψ, bInp]
    congr 3
    funext t
    unfold mrect rd
    split_ifs with ht
    · rfl
    · unfold GenX.pg
      rw [dif_neg ht]
  exact ⟨L, p, hb ▸ h⟩

end TensorEngine.Blocks
