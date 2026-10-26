/- The limit Gram table of the attention program in the step-2 setting (any S; d = S orthonormal tokens, T = 2, squared
   loss), from the limit row map, with no pivot hypothesis. Stage 0 (`stage0`): W_Q, W_K, W_V are orthonormal families
   (`Z_fwd`), the step-0 forward uses of W_O have the Cholesky factor P of the causal uniform window (`Z_fo0`, their
   directions are the values: `DA_fo0`), and the step-0 transposed uses of W_O form a rank-one family c_p rd (`Z_bo0`,
   `DA_bo0`; c may vanish anywhere). The step-1 uses are in `Gram3`. -/
import TensorEngine.Proofs.AttentionLimit.Chain
import TensorEngine.Proofs.AttentionLimit.Chol
import TensorEngine.Proofs.AttentionLimit.LinForm
import TensorEngine.Proofs.AttentionLimit.Pos

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm2

open Heads.Fz Gm

variable {S : ℕ} (η : ℝ) (y : Fin S → ℝ)

abbrev hlY : ∀ p, GenX.Lip (Ch.dlY y p) := fun p => lip_sub (y p)

lemma hR2 : Regular (N := numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) := attn_regular (hlY y) Ch.xI

lemma hW2 : WellOrdered (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) := attn_wellOrdered Ch.xI

local notation "ZZ" => RE.ZF (numbering S S 2) (attnSpec (T := 2) Ch.xI η (Ch.dlY y))
local notation "XX" => RE.Xc (N := numbering S S 2)
local notation "GamN" => GamA (numbering S S 2) (attnSpec (T := 2) Ch.xI η (Ch.dlY y))
local notation "MS" => mstar (numbering S S 2) (attnSpec (T := 2) Ch.xI η (Ch.dlY y))
set_option quotPrecheck false in
local notation "inpN" => (attnSpec (T := 2) Ch.xI η (Ch.dlY y)).inp

lemma GT_ev {a b : Tag S S 2} {α β : Tag S S 2 → ℝ} (ha : ∀ ζ, ZZ a ζ = ev (numbering S S 2) α ζ) (hb : ∀ ζ, ZZ b ζ = ev (numbering S S 2) β ζ) :
    Ch.GT η y a b = lin β α :=
  Gt_ev (hR2 η y) (hW2 η y) ha hb

lemma Z_bs {a b : Tag S S 2} (h : ∀ ζ, ZZ a ζ = XX b ζ) (ζ) : ZZ a ζ = ev (numbering S S 2) (bs b) ζ := by
  rw [h, ev, lin_bs]

lemma cst_use (a : Tag S S 2) (h : attnUse a ≠ none) : (attnSpec Ch.xI η (Ch.dlY y)).cst a MS = 0 := by
  simp [attnSpec, attnCst, h]

/-- A placeholder's G-var is its own coordinate. -/
lemma Zph (a : Tag S S 2) (h : attnUse a = none) (ζ) : ZZ a ζ = XX a ζ :=
  Z_ph (hR2 η y) (hW2 η y) a h (by simp [attnSpec, attnCst, h]) (fun c => by cases a <;> simp_all [attnUse, attnInp, attnSpec]) ζ

lemma bs_bs (a b : Tag S S 2) : lin (bs b) (bs a) = if a = b then 1 else 0 := by
  rw [lin_bs]
  simp [bs, Pi.single_apply]

/-- The Gram of two G-vars that are coordinates. -/
lemma GT_XX {a b a' b' : Tag S S 2} (ha : ∀ ζ, ZZ a ζ = XX a' ζ) (hb : ∀ ζ, ZZ b ζ = XX b' ζ) :
    Ch.GT η y a b = if a' = b' then 1 else 0 := by
  rw [GT_ev η y (Z_bs η y ha) (Z_bs η y hb), bs_bs]

/-! ### Placeholders and the orthonormal families W_Q, W_K, W_V -/

lemma Gt_emb (c c' : Fin S) : Ch.GT η y (Tag.emb c) (Tag.emb c') = if c = c' then 1 else 0 := by
  rw [GT_XX η y (Zph η y _ rfl) (Zph η y _ rfl)]
  simp

lemma Gt_rd : Ch.GT η y Tag.rd Tag.rd = 1 := by
  rw [GT_XX η y (Zph η y _ rfl) (Zph η y _ rfl)]
  simp

/-- The identity factor. -/
def Id1 (p q : Fin S) : ℝ := if p = q then 1 else 0

lemma Z_fwd (a : Fin S → Tag S S 2) (ha : Function.Injective a)
    (hsb : ∀ p b, b ∈ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (a p) ↔ ∃ q, q < p ∧ b = a q)
    (hob : ∀ p, oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (a p) = ∅) (hu : ∀ p, attnUse (a p) ≠ none)
    (hin : ∀ p, inpN (a p) MS = hF Ch.xI p) (p : Fin S) (ζ) : ZZ (a p) ζ = XX (a p) ζ := by
  have hG : ∀ p q, GamN (a p) (a q) = ∑ r, Id1 p r * Id1 q r := fun p q => by
    rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (hu p)) (cst_use η y _ (hu q)), hin, hin]
    simp only [hF, RE.bil_sum_left, RE.bil_sum_right, RE.bil_smul_left, RE.bil_smul_right, Ch.B_bs, Gt_emb]
    simp [Id1, Ch.xI, eq_comm]
  rw [Z_tri (hR2 η y) (hW2 η y) a ha hsb Id1 (fun q r h => if_neg h.ne) (fun q => by simp [Id1]) hG hob p ζ]
  simp [Id1]

lemma Z_fq (p : Fin S) (ζ) : ZZ (Tag.fq p) ζ = XX (Tag.fq p) ζ :=
  Z_fwd η y Tag.fq (fun _ _ h => Tag.fq.inj h) (fun _ _ => mem_sameBefore_fq _ _ _)
    (fun _ => oppBefore_fwd _ _ _ _ (Or.inl rfl)) (fun _ => by simp [attnUse]) (fun _ => rfl) p ζ

lemma Z_fk (p : Fin S) (ζ) : ZZ (Tag.fk p) ζ = XX (Tag.fk p) ζ :=
  Z_fwd η y Tag.fk (fun _ _ h => Tag.fk.inj h) (fun _ _ => mem_sameBefore_fk _ _ _)
    (fun _ => oppBefore_fwd _ _ _ _ (Or.inr (Or.inl rfl))) (fun _ => by simp [attnUse]) (fun _ => rfl) p ζ

lemma Z_fv (p : Fin S) (ζ) : ZZ (Tag.fv p) ζ = XX (Tag.fv p) ζ :=
  Z_fwd η y Tag.fv (fun _ _ h => Tag.fv.inj h) (fun _ _ => mem_sameBefore_fv _ _ _)
    (fun _ => oppBefore_fwd _ _ _ _ (Or.inr (Or.inr rfl))) (fun _ => by simp [attnUse]) (fun _ => rfl) p ζ

lemma Gt_fv (p q : Fin S) : Ch.GT η y (Tag.fv p) (Tag.fv q) = if p = q then 1 else 0 := by
  rw [GT_XX η y (Z_fv η y p) (Z_fv η y q)]
  simp

local macro "bsimp" : tactic =>
  `(tactic| simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right, RE.bil_smul_left,
    RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right, RE.bil_zero_left, RE.bil_zero_right, Ch.B_bs])

local macro "lsimp" : tactic =>
  `(tactic| simp only [lin_add, lin_sub, lin_smul, lin_sum, lin_bs])

/-! ### The forward uses of W_O at step 0: Cholesky factor P -/

lemma P_lower (q r : Fin S) (h : q < r) : Step2G.P q r = 0 := by
  simp [Step2G.P, not_le.2 h]

lemma P_pos (q : Fin S) : 0 < Step2G.P q q := by
  simp only [Step2G.P, le_refl, if_true]
  positivity

lemma inp_fo0 (p : Fin S) : inpN (Tag.fo 0 p) MS = ∑ q, Step2G.P p q • bs (Tag.fv q : Tag S S 2) := by
  show (sdF η (Ch.dlY y) _ 0).A p = _
  rw [sd0_A]
  exact Finset.sum_congr rfl fun q _ => by
    rw [Ch.pw_eq_P _ 0 (fun p q => attnMomStar_sc_zero (hlY y) p q) p q]

lemma Gam_fo0 (p q : Fin S) : GamN (Tag.fo 0 p) (Tag.fo 0 q) = ∑ r, Step2G.P p r * Step2G.P q r := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    inp_fo0, inp_fo0]
  bsimp
  simp [Gt_fv]
  exact Finset.sum_congr rfl fun r _ => mul_comm _ _

lemma mem_sb_fo0 (p : Fin S) (b : Tag S S 2) :
    b ∈ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 0 p) ↔ ∃ q, q < p ∧ b = Tag.fo 0 q :=
  mem_sameBefore_fo0 _ _ _

lemma ob_fo0 (p : Fin S) : oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 0 p : Tag S S 2) = ∅ := by
  ext b
  simp only [mem_oppBefore_fo, Finset.notMem_empty, iff_false]
  rintro ⟨t', p', -, h⟩
  simp at h

lemma fo_inj (t : Fin (2 + 1)) : Function.Injective (Tag.fo (S := S) (d := S) t) := fun _ _ h => (Tag.fo.inj h).2

/-- The G-vars of the step-0 forward uses of W_O. -/
lemma Z_fo0 (p : Fin S) (ζ) : ZZ (Tag.fo 0 p) ζ = ∑ r, Step2G.P p r * XX (Tag.fo 0 r) ζ :=
  Z_tri (hR2 η y) (hW2 η y) (Tag.fo 0) (fo_inj 0) (mem_sb_fo0 η y) Step2G.P P_lower P_pos (Gam_fo0 η y)
    (ob_fo0 η y) p ζ

lemma Z_fo0_ev (p : Fin S) (ζ) : ZZ (Tag.fo 0 p) ζ = ev (numbering S S 2) (∑ r, Step2G.P p r • bs (Tag.fo 0 r)) ζ := by
  rw [Z_fo0, ev]
  lsimp

/-- A later use of the same matrix. -/
lemma usedLater_tag (a b : Tag S S 2) (hab : (numbering S S 2).idx a < (numbering S S 2).idx b) (w : Fin 4)
    (dir dir' : Bool) (ha : attnUse a = some (w, dir)) (hb : attnUse b = some (w, dir')) :
    usedLater (pMat (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y))) (nIns (numbering S S 2))
      ((numbering S S 2).idx a) :=
  usedLater_of (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) a b hab ⟨w, dir, dir', ha, hb⟩

/-- The directions of the step-0 forward uses of W_O are the values. -/
lemma DA_fo0 (p : Fin S) (ζ) : DA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fo 0 p) ζ = XX (Tag.fv p) ζ :=
  DA_tri (hR2 η y) (hW2 η y) (Tag.fo 0) (fo_inj 0) (mem_sb_fo0 η y) Step2G.P P_lower P_pos (Gam_fo0 η y)
    (fun _ => cst_use η y _ (by simp [attnUse]))
    (fun p => usedLater_tag η y _ (Tag.fo 1 p) (by rw [idx_lt_iff]; left; simp [Tag.rk]) 3 false false rfl rfl)
    (fun r ζ => XX (Tag.fv r) ζ)
    (fun p ζ => by
      rw [inp_fo0]
      change lin (fun c => ZZ c ζ) _ = _
      lsimp
      simp only [Z_fv]) p ζ

lemma Gt_rd_fo0 (p : Fin S) : Ch.GT η y Tag.rd (Tag.fo 0 p) = 0 := by
  rw [GT_ev η y (Z_bs η y (Zph η y _ rfl)) (Z_fo0_ev η y p), lin_bs]
  simp [Finset.sum_apply, bs]

/-! ### The transposed uses of W_O at step 0: a rank-one family -/

/-- c_p = dl_p(m(fm 0 p)), the loss derivative at step 0. -/
def cc (p : Fin S) : ℝ := Ch.dlY y p (Ch.mm η y (Tag.fm 0 p))

lemma inp_bo0 (p : Fin S) : inpN (Tag.bo 0 p) MS = cc η y p • bs (Tag.rd : Tag S S 2) := by
  show (sdF η (Ch.dlY y) _ 0).gy p = _
  rw [sd0_gy]
  rfl

lemma Gam_bo0 (p q : Fin S) : GamN (Tag.bo 0 p) (Tag.bo 0 q) = cc η y p * cc η y q := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    inp_bo0, inp_bo0]
  bsimp
  rw [Gt_rd, mul_one, mul_comm]

lemma cx_bo0 (p : Fin S) (b : Tag S S 2) (hb : b ∈ oppBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 0 p)) :
    cxA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 0 p) b = 0 := by
  obtain ⟨t', p', rfl, -⟩ := (mem_oppBefore_bo _ _ _).1 hb
  rw [cxA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])), inp_bo0]
  change lin (fun c => ∫ ζ, XX (Tag.fo t' p') ζ * ZZ c ζ ∂(stdPi (nIns (numbering S S 2)))) _ = _
  rw [lin_smul, lin_bs]
  simp_rw [Zph η y Tag.rd rfl]
  rw [RE.integral_Xc_mul, if_neg (by simp), mul_zero]

/-- The first index where c is nonzero (S if none). -/
def kp : ℕ := Classical.choose (exists_pivot (cc η y))

lemma kp_spec : (∀ r : Fin S, r.val < kp η y → cc η y r = 0) ∧ (∀ r : Fin S, r.val = kp η y → cc η y r ≠ 0) :=
  Classical.choose_spec (exists_pivot (cc η y))

/-- The unit coefficient of the single coordinate revealed by the step-0 transposed uses. -/
abbrev uu : Fin S → ℝ := uOne (cc η y) (kp η y)

lemma bo_inj (t : Fin (2 + 1)) : Function.Injective (Tag.bo (S := S) (d := S) t) := fun _ _ h => (Tag.bo.inj h).2

lemma mem_sb_bo0 (p : Fin S) (b : Tag S S 2) :
    b ∈ sameBefore (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 0 p) ↔ ∃ q, q < p ∧ b = Tag.bo 0 q :=
  mem_sameBefore_bo0 _ _ _

/-- **The G-vars of the step-0 transposed uses of W_O**: Z_p = c_p Σ_q u_q X_(bo 0 q). -/
lemma Z_bo0 (p : Fin S) (ζ) : ZZ (Tag.bo 0 p) ζ = cc η y p * ∑ q, uu η y q * XX (Tag.bo 0 q) ζ :=
  Z_one (hR2 η y) (hW2 η y) (Tag.bo 0) (bo_inj 0) (mem_sb_bo0 η y) (cc η y) (kp η y) (kp_spec η y).1
    (kp_spec η y).2 (Gam_bo0 η y) (cx_bo0 η y) p ζ

lemma Z_bo0_ev (p : Fin S) (ζ) : ZZ (Tag.bo 0 p) ζ = ev (numbering S S 2) (cc η y p • ∑ q, uu η y q • bs (Tag.bo 0 q)) ζ := by
  rw [Z_bo0, ev]
  lsimp

/-- **The directions of the step-0 transposed uses**: u_q rd. -/
lemma DA_bo0 (q : Fin S) (ζ) : DA (numbering S S 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.bo 0 q) ζ = uu η y q * XX Tag.rd ζ :=
  DA_one (hR2 η y) (hW2 η y) (Tag.bo 0) (bo_inj 0) (mem_sb_bo0 η y) (cc η y) (kp η y) (kp_spec η y).1
    (kp_spec η y).2 (Gam_bo0 η y) (fun _ => cst_use η y _ (by simp [attnUse]))
    (fun p => usedLater_tag η y _ (Tag.bo 1 p) (by rw [idx_lt_iff]; left; simp [Tag.rk]) 3 true true rfl rfl)
    (fun ζ => XX Tag.rd ζ)
    (fun p ζ => by
      rw [inp_bo0]
      change lin (fun c => ZZ c ζ) _ = _
      rw [lin_smul, lin_bs, Zph η y Tag.rd rfl]) q ζ

lemma Gt_bo0_fv (p q : Fin S) : Ch.GT η y (Tag.bo 0 p) (Tag.fv q) = 0 := by
  rw [GT_ev η y (Z_bo0_ev η y p) (Z_bs η y (Z_fv η y q)), lin_comm, lin_bs]
  simp [Finset.sum_apply, bs]

/-- **The stage-0 Gram table.** -/
theorem stage0 : Ch.Stage0 η y where
  emb := Gt_emb η y
  rd := Gt_rd η y
  qq := fun p p' => by
    rw [GT_XX η y (Z_fq η y p) (Z_fq η y p')]
    simp
  kk := fun p p' => by
    rw [GT_XX η y (Z_fk η y p) (Z_fk η y p')]
    simp
  vv := Gt_fv η y
  qk := fun p q => by
    rw [GT_XX η y (Z_fq η y p) (Z_fk η y q)]
    simp
  rf0 := Gt_rd_fo0 η y
  b0v := Gt_bo0_fv η y

lemma cc_eq (p : Fin S) : cc η y p = Step2G.c0 y p := Ch.c0_eq (stage0 η y) p

end TensorEngine.Programs.AttnNet.Gm2

end
