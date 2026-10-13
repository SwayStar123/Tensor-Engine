/- The first-step gradient at the attention logits vanishes in the limit, and with it the first-step scores.

   Two exact-symmetry arguments, run on the FROZEN program (`FrozenEval.lean`: the program with every moment in its forms
   replaced by its limit value, whose averages converge to the limit moments):
   (1) `hdMomStar_dp_zero`: the limit of dP_0 = ⟨gA^h_0p, V^h_0q⟩_n is 0 for every head. In the frozen program
       gA^h_0p = (W_O^h)ᵀ(c_p v_0)/√n with the constant c_p = ℓ_p'(f*_0p), so the frozen average is ODD under the sign flip
       of the fresh Gaussian block that makes up the readout v_0, while V^h_0q does not involve v_0. (The program's own dP_0
       is c = ℓ_p'(f_0p) times a quantity odd in v_0, with f_0p itself odd in v_0: the flip is not an exact symmetry of the
       program for a nonlinear ℓ', but it is of the frozen program, which has the same limit.)
   (2) `hdMomStar_sc_one_zero`: the limit scores of block 1 are 0 for every head. With dP_0* = 0 the limit softmax
       derivative dS_0 vanishes, so in the frozen program the input of the backward uses of W_Q^h and W_K^h at step 0 is
       the zero vector (their G-vars vanish) and the input H_1p reaches W_Q^h, W_K^h only through bz^V, which does not
       involve them: the frozen average of ⟨fz^Q_1p, fz^K_1q⟩ is ODD under W_Q^h ↦ −W_Q^h. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.FrozenEval
import TensorEngine.Proofs.AttentionHeads.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Heads

open Programs.AttnNet (nMat nIns freshMat flipW flipE flipE_apply flipE_measurePreserving cvp_zero_of_odd)

variable {H S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

/-- The limit moments by tag. -/
abbrev msT (H T : ℕ) (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ) : Tag H S d T → ℝ :=
  Fz.mstar (numbering H S d T) (attnSpec x η dl)

/-- The frozen program's G-var row at coordinate i, by instruction index. -/
abbrev rwF {n : ℕ} (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (i : Fin n) : ℕ → ℝ :=
  Fz.rwF (numbering H S d T) (attnSpec x η dl) Ws i

/-- A linear form evaluated at coordinate i of the frozen program. -/
abbrev evF {n : ℕ} (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) (c : Tag H S d T → ℝ) (i : Fin n) : ℝ :=
  Fz.evF (numbering H S d T) (attnSpec x η dl) Ws c i

lemma msT_eq (a : Tag H S d T) :
    msT H T x η dl a = hdMomStar H T x η dl ((numbering H S d T).idx a) := rfl

/-! ### The forms of a block without history -/

section Block0

variable {x η dl} (m : Tag H S d T → ℝ) (t : Fin (T + 1))

lemma sdF0_Hf (ht : t.val = 0) (p : Fin S) : (sdF x η dl m t).Hf p = h0 x p := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [sdF_Hf]
  simp [hfF]

lemma sdF0_Z (ht : t.val = 0) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).Z k hd p = bs (Tag.fz k hd t p) := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [sdF_Z]
  simp [zF]

lemma sdF0_v (ht : t.val = 0) : (sdF x η dl m t).v = bs Tag.rd := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [sdF_v]
  simp [rdF]

lemma sdF0_gy (ht : t.val = 0) (p : Fin S) : (sdF x η dl m t).gy p = dl p (m (Tag.fm t p)) • bs Tag.rd := by
  rw [sdF_gy]
  unfold gyF
  rw [← sdF_v, sdF0_v m t ht]

lemma sdF0_gA (ht : t.val = 0) (hd : Fin H) (p : Fin S) : (sdF x η dl m t).gA hd p = bs (Tag.bo hd t p) := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [sdF_gA]
  simp [gAF]

lemma sdF0_gQ (ht : t.val = 0) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).gZ 0 hd p = ∑ q, dSF m t hd p q • bs (Tag.fz 1 hd t q) := by
  rw [sdF_gZ]
  show gQF η m t _ hd p = _
  unfold gQF
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [← sdF_Z, sdF0_Z m t ht]

lemma sdF0_gK (ht : t.val = 0) (hd : Fin H) (q : Fin S) :
    (sdF x η dl m t).gZ 1 hd q = ∑ p, dSF m t hd p q • bs (Tag.fz 0 hd t p) := by
  rw [sdF_gZ]
  show gKF η m t _ hd q = _
  unfold gKF
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [← sdF_Z, sdF0_Z m t ht]

lemma sdF0_gV (ht : t.val = 0) (hd : Fin H) (q : Fin S) :
    (sdF x η dl m t).gZ 2 hd q = ∑ p, pw m t hd p q • bs (Tag.bo hd t p) := by
  rw [sdF_gZ]
  show gVF η m t _ hd q = _
  unfold gVF
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [← sdF_gA, sdF0_gA m t ht]

lemma sdF0_gH (ht : t.val = 0) (p : Fin S) :
    (sdF x η dl m t).gH p = ∑ hd, ∑ k : Fin 3, bs (Tag.bz k hd t p) := by
  haveI : IsEmpty (Fin t.val) := ⟨fun r => by have := r.isLt; omega⟩
  rw [sdF_gH]
  simp [gHF]

end Block0

/-! ### Blocks with one earlier step -/

section Block1

variable {x η dl} (m : Tag H S d T → ℝ) (t t' : Fin (T + 1))

lemma sum_fin_val_one {β : Type*} [AddCommMonoid β] (ht : t.val = 1) (f : Fin t.val → β) :
    ∑ r, f r = f ⟨0, by omega⟩ := by
  rw [Finset.sum_eq_single (⟨0, by omega⟩ : Fin t.val)]
  · intro r _ hr
    exfalso
    apply hr
    ext
    have := r.isLt
    simp only
    omega
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma stp_one (ht : t.val = 1) (ht' : t'.val = 0) : stp t ⟨0, by omega⟩ = t' := Fin.ext ht'.symm

lemma sdF1_Hf (ht : t.val = 1) (ht' : t'.val = 0) (p : Fin S) :
    (sdF x η dl m t).Hf p = h0 x p - η • ∑ p', Gx x p p' • (sdF x η dl m t').gH p' := by
  rw [sdF_Hf]
  unfold hfF
  rw [sum_fin_val_one t ht]
  beta_reduce
  rw [stp_one t t' ht ht']

lemma sdF1_Z (ht : t.val = 1) (ht' : t'.val = 0) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    (sdF x η dl m t).Z k hd p
      = bs (Tag.fz k hd t p) - η • ∑ p', m (Tag.gh t t' p' p) • (sdF x η dl m t').gZ k hd p' := by
  rw [sdF_Z]
  unfold zF
  rw [sum_fin_val_one t ht]
  beta_reduce
  rw [stp_one t t' ht ht']

end Block1


/-! ### The frozen program's G-vars at the tags -/

/-- The shared matrix w as an index of the matrix family. -/
def wmat (H S d T : ℕ) (w : Fin (4 * H)) : Fin (nMat (numbering H S d T) (4 * H)) :=
  ⟨w.val, by have := w.isLt; unfold nMat; omega⟩

lemma blk_flipW {M n : ℕ} (tg : Fin M) (Ws : Idx M n → ℝ) (m : Fin M) (i j : Fin n) :
    blk (flipW tg Ws) m i j = if m = tg then - blk Ws m i j else blk Ws m i j := by
  simp [blk, flipW]

lemma fresh_ne_wmat (a : Tag H S d T) (w : Fin (4 * H)) :
    freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx a) ≠ wmat H S d T w := by
  intro h
  have h1 := congrArg Fin.val h
  have h2 := w.isLt
  simp [freshMat, wmat] at h1
  omega

lemma fresh_inj {a b : Tag H S d T} (hab : a ≠ b) :
    freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx a)
      ≠ freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx b) := by
  intro h
  have h1 := congrArg Fin.val h
  have ha := (numbering H S d T).lt_card a
  have hb := (numbering H S d T).lt_card b
  simp only [freshMat] at h1
  rw [min_eq_left ha.le, min_eq_left hb.le] at h1
  exact hab ((numbering H S d T).inj (by omega))

section Frozen

variable {x η dl} {n : ℕ} (Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ)

lemma hW_attn (x : Fin S → Fin d → ℝ) :
    Programs.AttnNet.WellOrdered (numbering H S d T) (attnSpec x η dl) := attn_wellOrdered x

/-- The G-var of the embedding column u_c of the frozen program. -/
lemma rwF_emb (c : Fin d) (i : Fin n) :
    rwF x η dl Ws i ((numbering H S d T).idx (Tag.emb c))
      = (∑ j, blk Ws (freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx (Tag.emb c))) i j)
        * (1 / Real.sqrt n) := by
  have h := Fz.gvarF_ph (hW_attn (η := η) (dl := dl) x) Ws (Tag.emb c) rfl i
  simp only [Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have e1 : (attnSpec x η dl).cst (Tag.emb c) (msT H T x η dl) = 1 := by simp [attnSpec, attnCst, attnUse]
  have e2 : (attnSpec x η dl).inp (Tag.emb c) (msT H T x η dl) = 0 := rfl
  rw [e1, e2]
  simp [Fz.evF_zero]

/-- The G-var of the initial readout v_0 of the frozen program. -/
lemma rwF_rd (i : Fin n) :
    rwF x η dl Ws i ((numbering H S d T).idx Tag.rd)
      = (∑ j, blk Ws (freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx Tag.rd)) i j)
        * (1 / Real.sqrt n) := by
  have h := Fz.gvarF_ph (hW_attn (η := η) (dl := dl) x) Ws (Tag.rd : Tag H S d T) rfl i
  simp only [Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have e1 : (attnSpec x η dl).cst (Tag.rd : Tag H S d T) (msT H T x η dl) = 1 := by simp [attnSpec, attnCst, attnUse]
  have e2 : (attnSpec x η dl).inp (Tag.rd : Tag H S d T) (msT H T x η dl) = 0 := rfl
  rw [e1, e2]
  simp [Fz.evF_zero]

/-- G-var of a use of W_k^h (forward) on H_tp, frozen. -/
lemma rwF_fz (k : Fin 3) (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p))
      = (∑ j, blk Ws (wmat H S d T (wi k.castSucc hd)) i j
          * evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).Hf p) j) * (1 / Real.sqrt n) := by
  have h := Fz.gvarF_use (hW_attn (η := η) (dl := dl) x) Ws (Tag.fz k hd t p) (wi k.castSucc hd) false rfl i
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.fz k hd t p) rfl, zero_add]
  rfl

/-- G-var of W_O^h transposed on gy_tp, frozen. -/
lemma rwF_bo (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwF x η dl Ws i ((numbering H S d T).idx (Tag.bo hd t p))
      = (∑ l, evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).gy p) l
          * blk Ws (wmat H S d T (wi 3 hd)) l i) * (1 / Real.sqrt n) := by
  have h := Fz.gvarF_use (hW_attn (η := η) (dl := dl) x) Ws (Tag.bo hd t p) (wi 3 hd) true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.bo hd t p) rfl, zero_add]
  rfl

/-- G-var of W_k^h transposed on gZ^k_tp, frozen. -/
lemma rwF_bz (k : Fin 3) (hd : Fin H) (t : Fin (T + 1)) (p : Fin S) (i : Fin n) :
    rwF x η dl Ws i ((numbering H S d T).idx (Tag.bz k hd t p))
      = (∑ l, evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).gZ k hd p) l
          * blk Ws (wmat H S d T (wi k.castSucc hd)) l i) * (1 / Real.sqrt n) := by
  have h := Fz.gvarF_use (hW_attn (η := η) (dl := dl) x) Ws (Tag.bz k hd t p) (wi k.castSucc hd) true rfl i
  simp only [if_true, Ops.linearT_apply] at h
  refine h.trans ?_
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [attn_cst_use (x := x) (η := η) (dl := dl) (a := Tag.bz k hd t p) rfl, zero_add]
  rfl

/-! The frozen evaluation of the block-0 forms -/

section Ev0

variable (m : Tag H S d T → ℝ) (t : Fin (T + 1)) (ht : t.val = 0)
include ht

lemma evF_Hf0 (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).Hf p) i = ∑ c, x p c * rwF x η dl Ws i ((numbering H S d T).idx (Tag.emb c)) := by
  rw [sdF0_Hf m t ht]
  simp only [h0, bs, Fz.evF_sum, Fz.evF_smul, Fz.evF_single]

lemma evF_gH0 (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).gH p) i
      = ∑ hd, ∑ k : Fin 3, rwF x η dl Ws i ((numbering H S d T).idx (Tag.bz k hd t p)) := by
  rw [sdF0_gH m t ht]
  simp only [bs, Fz.evF_sum, Fz.evF_single]

lemma evF_gy0 (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).gy p) i
      = dl p (m (Tag.fm t p)) * rwF x η dl Ws i ((numbering H S d T).idx Tag.rd) := by
  rw [sdF0_gy m t ht]
  simp only [bs, Fz.evF_smul, Fz.evF_single]

lemma evF_gA0 (hd : Fin H) (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).gA hd p) i = rwF x η dl Ws i ((numbering H S d T).idx (Tag.bo hd t p)) := by
  rw [sdF0_gA m t ht]
  simp only [bs, Fz.evF_single]

lemma evF_Z0 (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).Z k hd p) i = rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p)) := by
  rw [sdF0_Z m t ht]
  simp only [bs, Fz.evF_single]

lemma evF_gQ0 (hd : Fin H) (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).gZ 0 hd p) i
      = ∑ q, dSF m t hd p q * rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz 1 hd t q)) := by
  rw [sdF0_gQ m t ht]
  simp only [bs, Fz.evF_sum, Fz.evF_smul, Fz.evF_single]

lemma evF_gK0 (hd : Fin H) (q : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).gZ 1 hd q) i
      = ∑ p, dSF m t hd p q * rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz 0 hd t p)) := by
  rw [sdF0_gK m t ht]
  simp only [bs, Fz.evF_sum, Fz.evF_smul, Fz.evF_single]

lemma evF_gV0 (hd : Fin H) (q : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).gZ 2 hd q) i
      = ∑ p, pw m t hd p q * rwF x η dl Ws i ((numbering H S d T).idx (Tag.bo hd t p)) := by
  rw [sdF0_gV m t ht]
  simp only [bs, Fz.evF_sum, Fz.evF_smul, Fz.evF_single]

end Ev0

section Ev1

variable (m : Tag H S d T → ℝ) (t t' : Fin (T + 1)) (ht : t.val = 1) (ht' : t'.val = 0)
include ht ht'

lemma evF_Hf1 (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).Hf p) i
      = (∑ c, x p c * rwF x η dl Ws i ((numbering H S d T).idx (Tag.emb c)))
        - η * ∑ p', Gx x p p' * ∑ hd, ∑ k : Fin 3, rwF x η dl Ws i ((numbering H S d T).idx (Tag.bz k hd t' p')) := by
  rw [sdF1_Hf m t t' ht ht']
  simp only [h0, bs, Fz.evF_sub, Fz.evF_smul, Fz.evF_sum, Fz.evF_single, evF_gH0 Ws m t' ht']

lemma evF_Z1 (k : Fin 3) (hd : Fin H) (p : Fin S) (i : Fin n) :
    evF x η dl Ws ((sdF x η dl m t).Z k hd p) i
      = rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz k hd t p))
        - η * ∑ p', m (Tag.gh t t' p' p) * evF x η dl Ws ((sdF x η dl m t').gZ k hd p') i := by
  rw [sdF1_Z m t t' ht ht']
  simp only [bs, Fz.evF_sub, Fz.evF_smul, Fz.evF_sum, Fz.evF_single]

end Ev1

end Frozen

/-! ### Theorem 1: the limit dP_0 vanishes -/

variable {x η dl}

theorem hdMomStar_dp_zero (hl : ∀ p, GenX.Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (ht : t.val = 0)
    (p q : Fin S) :
    hdMomStar H T x η dl ((numbering H S d T).idx (Tag.dp hd t p q)) = 0 := by
  have hcv := Fz.momStar_cvp_frozen (attn_regular hl x) (hW_attn (η := η) (dl := dl) x) (Tag.dp hd t p q)
  have h0 := cvp_zero_of_odd hcv
    (fun n => flipE (nMat (numbering H S d T) (4 * H)) n
      (freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx Tag.rd)))
    (fun n => flipE_measurePreserving _ _ _) fun n Ws => ?_
  · exact h0
  simp only [flipE_apply]
  set tg := freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx (Tag.rd : Tag H S d T)) with htg
  have hne : ∀ w : Fin (4 * H), wmat H S d T w ≠ tg := fun w => (fresh_ne_wmat Tag.rd w).symm
  have hrd : ∀ i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx Tag.rd)
      = - rwF x η dl Ws i ((numbering H S d T).idx Tag.rd) := by
    intro i
    rw [rwF_rd, rwF_rd]
    simp [blk_flipW, Finset.sum_neg_distrib, htg]
  have hemb : ∀ c i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx (Tag.emb c))
      = rwF x η dl Ws i ((numbering H S d T).idx (Tag.emb c)) := by
    intro c i
    have hne2 : freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx (Tag.emb c : Tag H S d T)) ≠ tg :=
      fresh_inj (by simp)
    rw [rwF_emb, rwF_emb]
    simp only [blk_flipW, if_neg hne2]
  have hbo : ∀ i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx (Tag.bo hd t p))
      = - rwF x η dl Ws i ((numbering H S d T).idx (Tag.bo hd t p)) := by
    intro i
    rw [rwF_bo, rwF_bo]
    simp only [evF_gy0 _ _ t ht, hrd, blk_flipW, if_neg (hne _)]
    rw [← neg_mul, ← Finset.sum_neg_distrib]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    ring
  have hfz : ∀ i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx (Tag.fz 2 hd t q))
      = rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz 2 hd t q)) := by
    intro i
    rw [rwF_fz, rwF_fz]
    simp only [evF_Hf0 _ _ t ht, hemb, blk_flipW, if_neg (hne _)]
  change (∑ i, evF x η dl (flipW tg Ws) ((sdF x η dl (msT H T x η dl) t).gA hd p) i
      * evF x η dl (flipW tg Ws) ((sdF x η dl (msT H T x η dl) t).Z 2 hd q) i) / n
    = -((∑ i, evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).gA hd p) i
      * evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).Z 2 hd q) i) / n)
  simp only [evF_gA0 _ _ t ht, evF_Z0 _ _ t ht, hbo, hfz]
  rw [← neg_div, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-! ### Theorem 2: the limit scores of block 1 vanish -/

lemma wmat_wi_ne (hd : Fin H) (k : Fin 4) (hk : k ≠ 0) (hd' : Fin H) :
    wmat H S d T (wi k hd') ≠ wmat H S d T (wi 0 hd) := by
  intro h
  have h1 := congrArg Fin.val h
  have h2 := hd.isLt
  have h3 : 1 ≤ k.val := by
    rcases Nat.eq_zero_or_pos k.val with h0 | h0
    · exact absurd (Fin.ext h0) hk
    · exact h0
  simp [wmat, wi] at h1
  nlinarith

theorem hdMomStar_sc_one_zero (hl : ∀ p, GenX.Lip (dl p)) (hd : Fin H) (t : Fin (T + 1)) (ht : t.val = 1)
    (p q : Fin S) :
    hdMomStar H T x η dl ((numbering H S d T).idx (Tag.sc hd t p q)) = 0 := by
  set t' : Fin (T + 1) := ⟨0, Nat.succ_pos T⟩ with ht'def
  have ht' : t'.val = 0 := rfl
  have hdp : ∀ hd' p' q', msT H T x η dl (Tag.dp hd' t' p' q') = 0 :=
    fun hd' p' q' => hdMomStar_dp_zero hl hd' t' ht' p' q'
  have hdS : ∀ hd' p' q', dSF (msT H T x η dl) t' hd' p' q' = 0 := by
    intro hd' p' q'
    simp [dSF, hdp]
  have hcv := Fz.momStar_cvp_frozen (attn_regular hl x) (hW_attn (η := η) (dl := dl) x) (Tag.sc hd t p q)
  set tg := wmat H S d T (wi (0 : Fin 3).castSucc hd) with htg
  have h0 := cvp_zero_of_odd hcv
    (fun n => flipE (nMat (numbering H S d T) (4 * H)) n tg)
    (fun n => flipE_measurePreserving _ _ _) fun n Ws => ?_
  · exact h0
  simp only [flipE_apply]
  have hne : ∀ (k : Fin 4) (hd' : Fin H), k ≠ 0 → wmat H S d T (wi k hd') ≠ tg :=
    fun k hd' hk => wmat_wi_ne hd k hk hd'
  have hembI : ∀ c i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx (Tag.emb c))
      = rwF x η dl Ws i ((numbering H S d T).idx (Tag.emb c)) := by
    intro c i
    have hf : freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx (Tag.emb c : Tag H S d T)) ≠ tg :=
      fresh_ne_wmat _ _
    rw [rwF_emb, rwF_emb]
    simp only [blk_flipW, if_neg hf]
  have hrdI : ∀ i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx Tag.rd)
      = rwF x η dl Ws i ((numbering H S d T).idx Tag.rd) := by
    intro i
    have hf : freshMat (numbering H S d T) (4 * H) ((numbering H S d T).idx (Tag.rd : Tag H S d T)) ≠ tg :=
      fresh_ne_wmat _ _
    rw [rwF_rd, rwF_rd]
    simp only [blk_flipW, if_neg hf]
  have hboI : ∀ hd' p'' j, rwF x η dl (flipW tg Ws) j ((numbering H S d T).idx (Tag.bo hd' t' p''))
      = rwF x η dl Ws j ((numbering H S d T).idx (Tag.bo hd' t' p'')) := by
    intro hd' p'' j
    rw [rwF_bo, rwF_bo]
    simp only [evF_gy0 _ _ t' ht', hrdI, blk_flipW, if_neg (hne 3 hd' (by decide))]
  have hbzI : ∀ (k' : Fin 3) hd' p' j, rwF x η dl (flipW tg Ws) j ((numbering H S d T).idx (Tag.bz k' hd' t' p'))
      = rwF x η dl Ws j ((numbering H S d T).idx (Tag.bz k' hd' t' p')) := by
    intro k' hd' p' j
    rw [rwF_bz, rwF_bz]
    fin_cases k'
    · simp only [Fin.zero_eta, evF_gQ0 _ _ t' ht', hdS, zero_mul, Finset.sum_const_zero]
    · simp only [Fin.mk_one, evF_gK0 _ _ t' ht', hdS, zero_mul, Finset.sum_const_zero]
    · simp only [Fin.reduceFinMk, evF_gV0 _ _ t' ht', hboI, blk_flipW]
      have : wmat H S d T (wi (Fin.castSucc (2 : Fin 3)) hd') ≠ tg := hne _ hd' (by decide)
      simp only [if_neg this]
  have hHf1 : ∀ q' i, evF x η dl (flipW tg Ws) ((sdF x η dl (msT H T x η dl) t).Hf q') i
      = evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).Hf q') i := by
    intro q' i
    simp only [evF_Hf1 _ _ t t' ht ht', hembI, hbzI]
  have hz0 : ∀ (W' : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) i,
      evF x η dl W' ((sdF x η dl (msT H T x η dl) t).Z 0 hd p) i
        = rwF x η dl W' i ((numbering H S d T).idx (Tag.fz 0 hd t p)) := by
    intro W' i
    simp only [evF_Z1 _ _ t t' ht ht', evF_gQ0 _ _ t' ht', hdS, zero_mul, Finset.sum_const_zero, mul_zero, sub_zero]
  have hz1 : ∀ (W' : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ) i,
      evF x η dl W' ((sdF x η dl (msT H T x η dl) t).Z 1 hd q) i
        = rwF x η dl W' i ((numbering H S d T).idx (Tag.fz 1 hd t q)) := by
    intro W' i
    simp only [evF_Z1 _ _ t t' ht ht', evF_gK0 _ _ t' ht', hdS, zero_mul, Finset.sum_const_zero, mul_zero, sub_zero]
  have hfz0 : ∀ i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx (Tag.fz 0 hd t p))
      = - rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz 0 hd t p)) := by
    intro i
    rw [rwF_fz, rwF_fz]
    simp only [hHf1, blk_flipW, ← htg, if_true]
    rw [← neg_mul, ← Finset.sum_neg_distrib]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  have hfz1 : ∀ i, rwF x η dl (flipW tg Ws) i ((numbering H S d T).idx (Tag.fz 1 hd t q))
      = rwF x η dl Ws i ((numbering H S d T).idx (Tag.fz 1 hd t q)) := by
    intro i
    rw [rwF_fz, rwF_fz]
    have : wmat H S d T (wi (Fin.castSucc (1 : Fin 3)) hd) ≠ tg := hne _ hd (by decide)
    simp only [hHf1, blk_flipW, if_neg this]
  change (∑ i, evF x η dl (flipW tg Ws) ((sdF x η dl (msT H T x η dl) t).Z 0 hd p) i
      * evF x η dl (flipW tg Ws) ((sdF x η dl (msT H T x η dl) t).Z 1 hd q) i) / n
    = -((∑ i, evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).Z 0 hd p) i
      * evF x η dl Ws ((sdF x η dl (msT H T x η dl) t).Z 1 hd q) i) / n)
  simp only [hz0, hz1, hfz0, hfz1]
  rw [← neg_div, ← Finset.sum_neg_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

end TensorEngine.Programs.Heads
