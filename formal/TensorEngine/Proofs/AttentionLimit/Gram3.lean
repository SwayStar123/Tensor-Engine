/- The limit Gram table of the step-2 attention setting, step-1 uses of W_O (any S; continues `Gram2`, no pivot
   hypothesis). A forward use fo_1p reads the Cholesky factor P on the step-0 forward uses (`L_fo1_fo0`) and, through
   the single direction of the step-0 transposed uses, -η (M c)_p on the readout (`Gt_rd_fo1`); a transposed use bo_1p
   reads -η dl_1p (c P) on the values through the directions of the step-0 forward uses, and dl_1p on the revealed
   coordinate of the step-0 transposed uses (`stage2`). Together with `Gram2.stage0` this is the whole table
   (`gramTable`). -/
import TensorEngine.Proofs.AttentionLimit.Gram2

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm2

open Heads.Fz Gm

variable {S : ℕ} (η : ℝ) (y : Fin S → ℝ)

local notation "ZZ" => RE.ZF (numbering S S 2) (attnSpec (T := 2) Ch.xI η (Ch.dlY y))
local notation "XX" => RE.Xc (N := numbering S S 2)
local notation "GamN" => GamA (numbering S S 2) (attnSpec (T := 2) Ch.xI η (Ch.dlY y))
local notation "LLN" => LA (numbering S S 2) (attnSpec (T := 2) Ch.xI η (Ch.dlY y))
local notation "MS" => mstar (numbering S S 2) (attnSpec (T := 2) Ch.xI η (Ch.dlY y))
set_option quotPrecheck false in
local notation "inpN" => (attnSpec (T := 2) Ch.xI η (Ch.dlY y)).inp

local macro "bsimp" : tactic =>
  `(tactic| simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right, RE.bil_smul_left,
    RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right, RE.bil_zero_left, RE.bil_zero_right, Ch.B_bs])

local macro "lsimp" : tactic =>
  `(tactic| simp only [lin_add, lin_sub, lin_smul, lin_sum, lin_bs])

/-- The covariance of a coordinate with a G-var that is a coordinate or a linear form. -/
lemma C_ev {c : Tag S S 2} {α : Tag S S 2 → ℝ} (hc : ∀ ζ, ZZ c ζ = ev (numbering S S 2) α ζ) (b : Tag S S 2) :
    ∫ ζ, XX b ζ * ZZ c ζ ∂(stdPi (nIns (numbering S S 2))) = α b :=
  Ct_ev (hR2 η y) (hW2 η y) hc b

/-! ### The forward uses of W_O at step 1 -/

lemma inp_fo1 (p : Fin S) : inpN (Tag.fo 1 p) MS
    = ∑ q, Step2G.P p q • (bs (Tag.fv q) - η • ∑ j, Step2G.P j q • bs (Tag.bo 0 j : Tag S S 2)) := by
  have h0 := stage0 η y
  show (sdF η (Ch.dlY y) (Ch.mm η y) 1).A p = _
  rw [sd1_A]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [Ch.pw1 h0, sd1_V]
  simp only [sd0_gV, Ch.mm_gh h0, Ch.sum_delta, Ch.pw0 h0]

lemma Gam_fo1_fo0 (p q : Fin S) : GamN (Tag.fo 1 p) (Tag.fo 0 q) = ∑ r, Step2G.P p r * Step2G.P q r := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    inp_fo1, inp_fo0]
  bsimp
  simp [Gt_fv, Gt_bo0_fv]
  exact Finset.sum_congr rfl fun r _ => mul_comm _ _

lemma fo0_mem_fo1 (p r : Fin S) : (Tag.fo 0 r : Tag S S 2) ∈ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p) :=
  (mem_sameBefore_fo _ _ _).2 ⟨0, r, rfl, Or.inl (by simp)⟩

/-- The step-1 forward uses read the Cholesky factor P on the step-0 forward uses. -/
lemma L_fo1_fo0 (p q : Fin S) : LLN (Tag.fo 1 p) (Tag.fo 0 q) = Step2G.P p q :=
  L_row (hR2 η y) (hW2 η y) (Tag.fo 0) (fo_inj 0) (mem_sb_fo0 η y) Step2G.P P_lower
    (fun q => (P_pos q).ne') (Tag.fo 1 p) (Step2G.P p) (Gam_fo1_fo0 η y p)
    (fun r s hsr _ => L_tri (hR2 η y) (hW2 η y) (Tag.fo 0) (fo_inj 0) (mem_sb_fo0 η y) Step2G.P P_lower
      P_pos (Gam_fo0 η y) r s hsr) q (fo0_mem_fo1 η y p q)

/-- The weight of a step-0 transposed use's direction on the readout. -/
def uTag : Tag S S 2 → ℝ
  | .bo t j => if t = 0 then uu η y j else 0
  | _ => 0

lemma sum_opp_fo1 (p : Fin S) (F : Tag S S 2 → ℝ) :
    ∑ b ∈ oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p), F b = ∑ j, F (Tag.bo 0 j) := by
  have h : oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p : Tag S S 2) = univ.map ⟨Tag.bo 0, bo_inj 0⟩ := by
    ext b
    simp only [mem_oppBefore_fo, Finset.mem_map, Finset.mem_univ, true_and, Function.Embedding.coeFn_mk]
    constructor
    · rintro ⟨t', j, rfl, h⟩
      exact ⟨j, by rw [show t' = 0 from Fin.ext (by simpa using h)]⟩
    · rintro ⟨j, rfl⟩
      exact ⟨0, j, rfl, by simp⟩
  rw [h, Finset.sum_map]
  rfl

/-- Σ_q P_pq Σ_i P_iq w_i = Σ_i M_ip w_i. -/
lemma PP_eq (p : Fin S) (w : Fin S → ℝ) :
    ∑ q, Step2G.P p q * ∑ i, Step2G.P i q * w i = ∑ i, Step2G.M i p * w i := by
  simp only [Step2G.M, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun q _ => by ring

lemma cx_fo1_bo0 (p j : Fin S) : cxA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p : Tag S S 2) (Tag.bo 0 j)
    = -η * (∑ i, Step2G.M i p * cc η y i) * uu η y j := by
  rw [cxA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])), inp_fo1]
  change lin (fun c => ∫ ζ, XX (Tag.bo 0 j) ζ * ZZ c ζ ∂(stdPi (nIns (numbering S S 2)))) _ = _
  lsimp
  simp only [C_ev η y (Z_bs η y (Z_fv η y _)), C_ev η y (Z_bo0_ev η y _), Pi.smul_apply, smul_eq_mul,
    sum_fam_apply _ (bo_inj 0), bs_apply, reduceCtorEq, if_false, zero_sub]
  rw [← PP_eq, Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_neg_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The coefficient vector of a step-1 forward use. -/
def betaF (p : Fin S) : Tag S S 2 → ℝ :=
  ∑ b ∈ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p), LLN (Tag.fo 1 p) b • bs b
    + LLN (Tag.fo 1 p) (Tag.fo 1 p) • bs (Tag.fo 1 p)
    + ∑ b ∈ oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p), cxA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p) b • (uTag η y b • bs Tag.rd)

/-- **The G-var of a step-1 forward use** as a linear form. -/
lemma Z_fo1_ev (p : Fin S) (ζ) : ZZ (Tag.fo 1 p) ζ = ev (numbering S S 2) (betaF η y p) ζ := by
  refine Z_ev (hR2 η y) (hW2 η y) _ (fun b => uTag η y b • bs Tag.rd) (fun b hb _ ζ => ?_) ζ
  obtain ⟨t', j, rfl, h⟩ := (mem_oppBefore_fo _ _ _).1 hb
  obtain rfl : t' = 0 := Fin.ext (by simpa using h)
  rw [DA_bo0, ev, lin_smul, lin_bs]
  simp [uTag]

lemma betaF_fo0 (p r : Fin S) : betaF η y p (Tag.fo 0 r) = Step2G.P p r := by
  rw [betaF, Pi.add_apply, Pi.add_apply, sum_bs_apply, if_pos (fo0_mem_fo1 η y p r), L_fo1_fo0, Pi.smul_apply,
    bs_apply, Finset.sum_apply]
  simp [bs_apply]

lemma betaF_rd (p : Fin S) : betaF η y p Tag.rd = -η * ∑ i, Step2G.M i p * cc η y i := by
  have hnot : (Tag.rd : Tag S S 2) ∉ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 1 p) := by
    simp [mem_sameBefore_fo]
  rw [betaF, Pi.add_apply, Pi.add_apply, sum_bs_apply, if_neg hnot, Pi.smul_apply, bs_apply, Finset.sum_apply,
    sum_opp_fo1]
  simp only [Pi.smul_apply, smul_eq_mul, bs_apply, if_true, reduceCtorEq, if_false, mul_zero, zero_add, mul_one,
    uTag, cx_fo1_bo0]
  have hsq := uOne_sq (cc η y) (kp η y) (kp_spec η y).1 (kp_spec η y).2
  have e : ∑ j, -η * (∑ i, Step2G.M i p * cc η y i) * uu η y j * uu η y j
      = -η * ∑ i, Step2G.M i p * (cc η y i * ∑ j, uu η y j ^ 2) := by
    rw [Finset.mul_sum, Finset.mul_sum]
    simp only [Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [e]
  simp only [hsq]

lemma Gt_rd_fo1 (p : Fin S) :
    Ch.GT η y Tag.rd (Tag.fo 1 p) = -η * ∑ p', Step2G.M p' p * Step2G.c0 y p' := by
  rw [GT_ev η y (Z_bs η y (Zph η y _ rfl)) (Z_fo1_ev η y p), lin_bs, betaF_rd]
  simp only [cc_eq]

lemma Gt_fo0_fo1 (p' p : Fin S) : Ch.GT η y (Tag.fo 0 p') (Tag.fo 1 p) = Step2G.M p' p := by
  rw [GT_ev η y (Z_fo0_ev η y p') (Z_fo1_ev η y p)]
  lsimp
  simp only [betaF_fo0, Step2G.M]

/-- **The stage-1 Gram entries.** -/
theorem stage1 : Ch.Stage1 η y where
  rf1 := Gt_rd_fo1 η y
  f0f1 := Gt_fo0_fo1 η y

/-! ### The transposed uses of W_O at step 1 -/

/-- dl_1p = dl_p(m(fm 1 p)), the loss derivative at step 1. -/
def dd1 (p : Fin S) : ℝ := Ch.dlY y p (Ch.mm η y (Tag.fm 1 p))

lemma dd1_eq (p : Fin S) : dd1 η y p = Step2G.c1 η y p := Ch.c1_eq (stage0 η y) (stage1 η y) p

lemma inp_bo1 (p : Fin S) : inpN (Tag.bo 1 p) MS
    = dd1 η y p • (bs Tag.rd - η • ∑ p', cc η y p' • bs (Tag.fo 0 p' : Tag S S 2)) := by
  show (sdF η (Ch.dlY y) _ 1).gy p = _
  rw [sd1_gy, sd1_v]
  simp only [sd0_Y]
  rfl

lemma cx_bo1 (p : Fin S) (f : Tag S S 2) : cxA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p) f
    = dd1 η y p * (bs Tag.rd f - η * ∑ p', cc η y p' * (∑ r, Step2G.P p' r • bs (Tag.fo 0 r)) f) := by
  rw [cxA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])), inp_bo1]
  change lin (fun c => ∫ ζ, XX f ζ * ZZ c ζ ∂(stdPi (nIns (numbering S S 2)))) _ = _
  lsimp
  simp only [C_ev η y (Z_bs η y (Zph η y Tag.rd rfl)), C_ev η y (Z_fo0_ev η y _)]

lemma cx_bo1_fo0 (p r : Fin S) : cxA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p : Tag S S 2) (Tag.fo 0 r)
    = -η * dd1 η y p * ∑ p', cc η y p' * Step2G.P p' r := by
  rw [cx_bo1, bs_apply, if_neg (by simp)]
  simp only [sum_fam_apply _ (fo_inj 0), zero_sub]
  ring

lemma cx_bo1_fo1 (p r : Fin S) : cxA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p : Tag S S 2) (Tag.fo 1 r) = 0 := by
  rw [cx_bo1, bs_apply, if_neg (by simp)]
  have h0 : ∀ p', (∑ r', Step2G.P p' r' • bs (Tag.fo 0 r' : Tag S S 2)) (Tag.fo 1 r) = 0 := fun p' =>
    sum_fam_apply_ne (fun r' => (Tag.fo 0 r' : Tag S S 2)) _ _ (fun q => by simp)
  simp only [h0, mul_zero, Finset.sum_const_zero, sub_zero]

/-- The directions read by a step-1 transposed use: the values (through the step-0 forward uses). -/
def dB : Tag S S 2 → Tag S S 2 → ℝ
  | .fo t r => if t = 0 then bs (Tag.fv r) else 0
  | _ => 0

/-- The coefficient vector of a step-1 transposed use. -/
def betaB (p : Fin S) : Tag S S 2 → ℝ :=
  ∑ b ∈ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p), LLN (Tag.bo 1 p) b • bs b
    + LLN (Tag.bo 1 p) (Tag.bo 1 p) • bs (Tag.bo 1 p)
    + ∑ b ∈ oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p), cxA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p) b • dB b

/-- **The G-var of a step-1 transposed use** as a linear form. -/
lemma Z_bo1_ev (p : Fin S) (ζ) : ZZ (Tag.bo 1 p) ζ = ev (numbering S S 2) (betaB η y p) ζ := by
  refine Z_ev (hR2 η y) (hW2 η y) _ dB (fun b hb hcx ζ => ?_) ζ
  obtain ⟨t', r, rfl, h⟩ := (mem_oppBefore_bo _ _ _).1 hb
  by_cases ht : t' = 0
  · subst ht
    rw [DA_fo0, dB, if_pos rfl, ev, lin_bs]
  · obtain rfl : t' = 1 := Fin.ext (by have := Fin.val_ne_of_ne ht; simp at h this ⊢; omega)
    exact absurd (cx_bo1_fo1 η y p r) hcx

lemma dB_fv (b : Tag S S 2) (q : Fin S) : dB b (Tag.fv q) = if b = Tag.fo 0 q then 1 else 0 := by
  cases b with
  | fo t r =>
    by_cases ht : t = 0
    · subst ht
      simp [dB, bs_apply, eq_comm]
    · simp [dB, ht]
  | _ => simp [dB]

lemma dB_bo0 (b : Tag S S 2) (j : Fin S) : dB b (Tag.bo 0 j) = 0 := by
  cases b with
  | fo t r =>
    by_cases ht : t = 0
    · subst ht
      simp [dB, bs_apply]
    · simp [dB, ht]
  | _ => simp [dB]

lemma bo0_mem_bo1 (p j : Fin S) : (Tag.bo 0 j : Tag S S 2) ∈ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p) :=
  (mem_sameBefore_bo _ _ _).2 ⟨0, j, rfl, Or.inl (by simp)⟩

lemma betaB_fv (p q : Fin S) : betaB η y p (Tag.fv q) = -η * dd1 η y p * ∑ p', cc η y p' * Step2G.P p' q := by
  have hnot : (Tag.fv q : Tag S S 2) ∉ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p) := by
    simp [mem_sameBefore_bo]
  have hmem : (Tag.fo 0 q : Tag S S 2) ∈ oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 1 p) :=
    (mem_oppBefore_bo _ _ _).2 ⟨0, q, rfl, by simp⟩
  rw [betaB, Pi.add_apply, Pi.add_apply, sum_bs_apply, if_neg hnot, Pi.smul_apply, bs_apply, if_neg (by simp),
    Finset.sum_apply]
  simp only [Pi.smul_apply, smul_eq_mul, dB_fv, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', if_pos hmem,
    zero_add, cx_bo1_fo0]

lemma betaB_bo0 (p j : Fin S) : betaB η y p (Tag.bo 0 j) = LLN (Tag.bo 1 p) (Tag.bo 0 j) := by
  rw [betaB, Pi.add_apply, Pi.add_apply, sum_bs_apply, if_pos (bo0_mem_bo1 η y p j), Pi.smul_apply, bs_apply,
    if_neg (by simp), Finset.sum_apply]
  simp [dB_bo0]

lemma Gam_bo1_bo0 (p q : Fin S) : GamN (Tag.bo 1 p) (Tag.bo 0 q) = dd1 η y p * cc η y q := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    inp_bo1, inp_bo0]
  bsimp
  simp [Gt_rd, (Ch.GT_symm _ _).trans (Gt_rd_fo0 η y _)]
  ring

lemma Gt_bo1_fv (p q : Fin S) :
    Ch.GT η y (Tag.bo 1 p) (Tag.fv q) = -η * Step2G.c1 η y p * Step2G.g y q := by
  rw [GT_ev η y (Z_bo1_ev η y p) (Z_bs η y (Z_fv η y q)), lin_comm, lin_bs, betaB_fv, dd1_eq]
  simp only [Step2G.g, cc_eq]
  congr 1
  exact Finset.sum_congr rfl fun i _ => mul_comm _ _

lemma Gt_bo1_bo0 (p p' : Fin S) :
    Ch.GT η y (Tag.bo 1 p) (Tag.bo 0 p') = Step2G.c0 y p' * Step2G.c1 η y p := by
  rw [GT_ev η y (Z_bo1_ev η y p) (Z_bo0_ev η y p'), lin_comm]
  lsimp
  simp only [betaB_bo0]
  have h := L_row_one (hR2 η y) (hW2 η y) (Tag.bo 0) (bo_inj 0) (mem_sb_bo0 η y) (cc η y) (kp η y)
    (kp_spec η y).1 (kp_spec η y).2 (Gam_bo0 η y) (Tag.bo 1 p) (dd1 η y p) (bo0_mem_bo1 η y p)
    (Gam_bo1_bo0 η y p) p'
  rw [← cc_eq, ← dd1_eq, ← h]
  simp only [Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **The stage-2 Gram entries.** -/
theorem stage2 : Ch.Stage2 η y where
  b1v := Gt_bo1_fv η y
  b1b0 := Gt_bo1_bo0 η y

/-- **The limit Gram table of the step-2 setting** (every entry the chain reads; no pivot hypothesis). -/
theorem gramTable : Ch.GramTable η y := Ch.gramTable_of η y (stage0 η y) (stage1 η y) (stage2 η y)

end TensorEngine.Programs.AttnNet.Gm2

end
