/- Rectangular-class Ż: the rectangular witness. First-use rows (a use whose matrix was not used before in either
   orientation has no earlier class member and no opposite member): its embedded G-vars are the Gaussian parts
   L_i ξ_e (`zG_first`), so the assembled block row is the sum of the Gaussian parts (`asmRow_first`, `bGauss_first`).
   The witness `rzSpec` (W transposed on the constant 1, then forward on that output) is evaluated with them: class
   coefficient 1, Ż term exactly the transposed input, Bessel with equality, and the observable limit dO (the adjoint
   identity and the exact law of the transposed output). -/
import TensorEngine.Proofs.Blocks.RectZdot.Factor
import TensorEngine.Proofs.Blocks.RectZdot.Gain
import TensorEngine.Proofs.Blocks.RectZdot.Ray
import TensorEngine.Proofs.Blocks.ClassExp

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-! ### First-use rows -/

/-- No earlier use of the matrix of k in either orientation. -/
abbrev FirstUse (k : ℕ) : Prop :=
  ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k ∧ ¬ OppUse S s k

/-- A pair in the opposite class of (k; a, b) is (s; a', b') of an opposite use s. -/
lemma exists_opp_of_cls (hlab : LabInj S) {k : ℕ} (a b : Fin D) {e : ℕ}
    (h : cls (eMat S) (eTr S) e = oppClass (eMat S) (eTr S) (eIdx k a b)) :
    ∃ (s : ℕ) (a' b' : Fin D), e = eIdx s a' b' ∧ OppUse S s k := by
  obtain ⟨s, a', b', rfl⟩ := exists_eIdx S.hD e
  rw [cls_eq_opp_iff] at h
  simp only [eMat_eIdx, eTr_eIdx] at h
  obtain ⟨h1, h2⟩ := h
  obtain ⟨hw, -, -⟩ := hlab _ _ _ _ _ _ h1
  exact ⟨s, a', b', rfl, (cls_eq_opp_iff S.mat S.tr).2 ⟨hw, h2⟩⟩

/-- The class sum of a pair of a first use is empty. -/
lemma sum_cls_first (hlab : LabInj S) {k : ℕ} (hF : FirstUse S k) (a b : Fin D) (F : ℕ → ℝ) :
    (∑ t : Fin (eIdx k a b), if cls (eMat S) (eTr S) t = cls (eMat S) (eTr S) (eIdx k a b) then F t else 0) = 0 := by
  rw [sum_pair S hlab a b k F]
  exact Finset.sum_eq_zero fun t _ => by simp [(hF t t.isLt).1]

/-- The opposite sum of a pair of a first use is empty. -/
lemma sum_opp_first (hlab : LabInj S) {k : ℕ} (hF : FirstUse S k) (a b : Fin D) (F : ℕ → ℝ) :
    (∑ t : Fin (eIdx k a b), if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k a b) then F t else 0)
      = 0 := by
  refine Finset.sum_eq_zero fun t _ => ?_
  rw [if_neg]
  intro h
  obtain ⟨s, a', b', hs, hopp⟩ := exists_opp_of_cls S hlab a b h
  have hlt : eIdx s a' b' < eIdx k a b := hs ▸ t.isLt
  have hsk : s < k := by
    by_contra hge
    exact absurd hlt (not_lt.2 (by
      rcases (not_lt.1 hge).eq_or_lt with rfl | hlt'
      · have := (cls_eq_opp_iff S.mat S.tr).1 hopp
        exact absurd rfl this.2
      · exact (eIdx_lt_eIdx_of_lt hlt' _ _ _ _).le))
  exact (hF s hsk).2 hopp

variable {S}

/-- The embedded input at a padding pair is 0. -/
lemma inpM_eIdx_pad {K k : ℕ} (hk : k < K) (a b : Fin D) (hv : ¬ ((a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k))
    (ξ : Fin (K * (D * D)) → ℝ) :
    inpM (eσ S) (eφ S) (rθ S K) (K * (D * D)) (eIdx k a b)
        (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) = 0 := by
  unfold inpM
  rw [dif_pos (eIdx_lt hk a b).le]
  have : eφ S (eIdx k a b) (fun c : Fin (eIdx k a b) => GenX.pg (rθ S K) 4 c c)
      (fun c : Fin (eIdx k a b) => GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ
        (Fin.castLE (eIdx_lt hk a b).le c)) = 0 :=
    (eφ_block S k a b _ _).trans (if_neg hv)
  rw [this, mul_zero]

variable (S)

/-- The Gram of a pair of a first use: the channel Gram over dI w inside the block sizes, 0 on padding. -/
lemma gram_first_diag {K k : ℕ} (hk : k < K) (a b : Fin D) :
    GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (eIdx k a b) (eIdx k a b)
      = if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then bGram S K b k k / S.dI (S.mat k) else 0 := by
  split_ifs with hv
  · exact gram_pair S hk hk rfl a b hv.1 hv.2
  · unfold GenX.gramG
    simp only [inpM_eIdx_pad hk a b hv, mul_zero, integral_zero]

/-- The Cholesky pivot of a pair of a first use. -/
lemma pg_first (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (hF : FirstUse S k) (a b : Fin D) :
    GenX.pg (rθ S K) 0 (eIdx k a b) (eIdx k a b)
      = if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then Real.sqrt (bGram S K b k k / S.dI (S.mat k)) else 0 := by
  rw [pg_star_chol (eMat S) (eTr S) (eσ S) (eψ S) (jointPL_eφ S hPL) (eIdx_lt hk a b) le_rfl, cholRec_diag,
    sum_cls_first S hlab hF a b (fun t => cholRec (cls (eMat S) (eTr S))
      (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K)) (eIdx k a b) t ^ 2),
    sub_zero, gram_first_diag S hk a b]
  split_ifs <;> simp

/-- The Gaussian part of a pair of a first use. -/
lemma eGauss_first (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (hF : FirstUse S k) (a b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    eGauss S K (eIdx k a b) ξ
      = if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then
          Real.sqrt (bGram S K b k k / S.dI (S.mat k)) * rd ξ (eIdx k a b) else 0 := by
  rw [eGauss_eq S (eIdx_lt hk a b), sum_cls_first S hlab hF a b (fun s => GenX.pg (rθ S K) 0 (eIdx k a b) s * eg ξ s),
    zero_add, pg_first S hPL hlab hk hF a b]
  split_ifs <;> simp [eg, rd]

/-- **The G-var of a first use is its Gaussian part.** -/
lemma zG_first (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (hF : FirstUse S k) (a b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ ⟨eIdx k a b, eIdx_lt hk a b⟩
      = if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then
          Real.sqrt (bGram S K b k k / S.dI (S.mat k)) * rd ξ (eIdx k a b) else 0 := by
  rw [zG_eq S hPL (eIdx_lt hk a b), eGauss_first S hPL hlab hk hF a b]
  have h0 := sum_opp_first S hlab hF a b (fun t => cxU (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D))
    (K * (D * D)) (eIdx k a b) t * sg (rSt S K ξ) 1 t)
  exact (congrArg (fun x => _ + x) h0).trans (add_zero _)

/-- The assembled block row of a first use at output channel o: the sum of the Gaussian parts over the input channels. -/
lemma asmRow_first (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (hF : FirstUse S k) (o : Fin D)
    (ho : (o : ℕ) < S.outD k) (ξ : Fin (K * (D * D)) → ℝ) :
    asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) k o
      = ∑ i : Fin (S.inD k), Real.sqrt (bGram S K (S.chI k i) k k / S.dI (S.mat k))
          * rd ξ (eIdx k o (S.chI k i)) := by
  unfold asmRow
  have h1 : ∀ i : Fin D, rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ)
      (k * (D * D) + ((i : ℕ) + D * (o : ℕ)))
      = if (i : ℕ) < S.inD k then Real.sqrt (bGram S K i k k / S.dI (S.mat k)) * rd ξ (eIdx k o i) else 0 := by
    intro i
    have := zG_first S hPL hlab hk hF o i ξ
    have hrd : rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) (eIdx k o i)
        = GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ ⟨eIdx k o i, eIdx_lt hk o i⟩ :=
      dif_pos _
    refine hrd.trans (this.trans ?_)
    simp [ho]
  simp only [h1]
  exact sum_fin_pad (S.inD k) (S.inD_le k) (fun i => Real.sqrt (bGram S K i k k / S.dI (S.mat k))
    * rd ξ (eIdx k o i))

/-- The Gaussian part of channel o of the output of a first use is its assembled row. -/
lemma bGauss_first (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (hF : FirstUse S k) (o : Fin D)
    (ho : (o : ℕ) < S.outD k) (ξ : Fin (K * (D * D)) → ℝ) :
    bGauss S K k o ξ
      = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) k o := by
  rw [asmRow_first S hPL hlab hk hF o ho]
  unfold bGauss
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [eGauss_first S hPL hlab hk hF, if_pos ⟨ho, i.isLt⟩]

end TensorEngine.Blocks
