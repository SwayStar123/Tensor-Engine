/- The limit Gram table of the attention program in the step-2 setting (S = d = T = 2, orthonormal tokens, squared loss):
   the G-vars of the first blocks as explicit linear forms in the Gaussian coordinates, and the Gram entries required by the step-2 evaluator. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Gram
import TensorEngine.Proofs.AttentionLimit.Chain

set_option linter.deprecated false
set_option linter.unusedVariables false
set_option linter.unusedSectionVars false

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm2

open Heads.Fz

variable (η : ℝ) (y : Fin 2 → ℝ)

abbrev hlY : ∀ p, GenX.Lip (Ch.dlY y p) := fun p => lip_sub (y p)

local notation "ZZ" => Gm.ZA Ch.xI η (Ch.dlY y)
local notation "XX" => RE.Xc (N := numbering 2 2 2)
local notation "GamN" => Gm.GamA Ch.xI η (Ch.dlY y)
local notation "LLN" => Gm.LA Ch.xI η (Ch.dlY y)

private structure Stage0Facts : Prop where
  emb : ∀ c c', Ch.GT η y (Tag.emb c) (Tag.emb c') = if c = c' then 1 else 0
  rd : Ch.GT η y Tag.rd Tag.rd = 1
  qq : ∀ p p', Ch.GT η y (Tag.fq p) (Tag.fq p') = if p = p' then 1 else 0
  kk : ∀ p p', Ch.GT η y (Tag.fk p) (Tag.fk p') = if p = p' then 1 else 0
  vv : ∀ p p', Ch.GT η y (Tag.fv p) (Tag.fv p') = if p = p' then 1 else 0
  qk : ∀ p q, Ch.GT η y (Tag.fq p) (Tag.fk q) = 0
  rf0 : ∀ p, Ch.GT η y Tag.rd (Tag.fo 0 p) = 0
  b0v : ∀ p q, Ch.GT η y (Tag.bo 0 p) (Tag.fv q) = 0

private structure Stage1Facts : Prop where
  rf1 : ∀ p, Ch.GT η y Tag.rd (Tag.fo 1 p)
    = -η * ∑ p', Step2.M p p' * Ch.dlY y p' (Ch.mm η y (Tag.fm 0 p'))
  f0f1 : ∀ p' p, Ch.GT η y (Tag.fo 0 p') (Tag.fo 1 p) = Step2.M p' p

private structure Stage2Facts : Prop where
  b1v : ∀ p q, Ch.GT η y (Tag.bo 1 p) (Tag.fv q)
    = -η * Ch.dlY y p (Ch.mm η y (Tag.fm 1 p))
      * ∑ p', Ch.dlY y p' (Ch.mm η y (Tag.fm 0 p')) * Step2.P p' q
  b1b0 : ∀ p p', Ch.GT η y (Tag.bo 1 p) (Tag.bo 0 p')
    = Ch.dlY y p' (Ch.mm η y (Tag.fm 0 p')) * Ch.dlY y p (Ch.mm η y (Tag.fm 1 p))

/-! ### Placeholders -/

lemma SB_ph (a : Tag 2 2 2) (h : attnUse a = none) : sameBefore Ch.xI η (Ch.dlY y) a = ∅ := by
  ext b
  simp only [sameBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
  rintro ⟨hlt, hc⟩
  rcases (cls_idx_eq_iff Ch.xI η (Ch.dlY y) a b).1 hc with rfl | ⟨hne, _⟩
  · exact lt_irrefl _ hlt
  · exact hne h

lemma OB_ph (a : Tag 2 2 2) (h : attnUse a = none) : oppBefore Ch.xI η (Ch.dlY y) a = ∅ := by
  ext b
  simp only [oppBefore, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
  rintro ⟨hlt, hc⟩
  obtain ⟨w, dir, ha, _⟩ := (cls_idx_opp_iff Ch.xI η (Ch.dlY y) a b).1 hc
  rw [h] at ha
  cases ha

lemma Z_ph (a : Tag 2 2 2) (h : attnUse a = none) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ZZ a ζ = XX a ζ := by
  have hs := SB_ph η y a h
  have ho := OB_ph η y a h
  have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) a
  have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) a ζ
  rw [hs, Gm.GamA_ph Ch.xI η (Ch.dlY y) (hlY y) a h] at hd
  rw [hs, ho] at hz
  simp only [Finset.sum_empty, sub_zero, Real.sqrt_one] at hd
  simp only [Finset.sum_empty, zero_add, add_zero] at hz
  rw [hz, hd, one_mul]

/-- The Gram of two G-vars that are coordinates. -/
lemma GT_XX {a b a' b' : Tag 2 2 2} (ha : ∀ ζ, ZZ a ζ = XX a' ζ) (hb : ∀ ζ, ZZ b ζ = XX b' ζ) :
    Ch.GT η y a b = if a' = b' then 1 else 0 := by
  unfold Ch.GT RE.Gt
  have : ∀ ζ : Fin (nIns (numbering 2 2 2)) → ℝ,
      RE.ZF (numbering 2 2 2) (Ch.sp2 η y) a ζ * RE.ZF (numbering 2 2 2) (Ch.sp2 η y) b ζ
        = XX a' ζ * XX b' ζ := fun ζ => by
    rw [← ha ζ, ← hb ζ]
  simp_rw [this]
  exact RE.integral_Xc_mul a' b'

lemma Gt_emb (c c' : Fin 2) : Ch.GT η y (Tag.emb c) (Tag.emb c') = if c = c' then 1 else 0 := by
  rw [GT_XX η y (Z_ph η y _ rfl) (Z_ph η y _ rfl)]
  by_cases h : c = c' <;> simp [h]

lemma Gt_rd : Ch.GT η y Tag.rd Tag.rd = 1 := by
  rw [GT_XX η y (Z_ph η y _ rfl) (Z_ph η y _ rfl)]
  simp

/-! ### The classes of W_Q, W_K, W_V -/

lemma cst_use (a : Tag 2 2 2) (h : attnUse a ≠ none) :
    (attnSpec Ch.xI η (Ch.dlY y)).cst a (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) = 0 := by
  simp [attnSpec, attnCst, h]

lemma bil_hF (p p' : Fin 2) :
    RE.bil (numbering 2 2 2) (Ch.sp2 η y) (hF Ch.xI p) (hF Ch.xI p') = if p = p' then 1 else 0 := by
  have hb : ∀ a b : Tag 2 2 2,
      RE.bil (numbering 2 2 2) (Ch.sp2 η y) (bs a) (bs b) = Ch.GT η y a b := fun a b => RE.bil_single a b
  simp only [hF, Fin.sum_univ_two, RE.bil_add_left, RE.bil_add_right, RE.bil_smul_left, RE.bil_smul_right, hb,
    Gt_emb]
  fin_cases p <;> fin_cases p' <;> simp [Ch.xI]

/-- A class of two orthonormal uses with no opposite uses: both G-vars are coordinates. -/
lemma Z_orth_pair (a0 a1 : Tag 2 2 2)
    (hs0 : sameBefore Ch.xI η (Ch.dlY y) a0 = ∅) (hs1 : sameBefore Ch.xI η (Ch.dlY y) a1 = {a0})
    (ho0 : oppBefore Ch.xI η (Ch.dlY y) a0 = ∅) (ho1 : oppBefore Ch.xI η (Ch.dlY y) a1 = ∅)
    (g00 : GamN a0 a0 = 1) (g11 : GamN a1 a1 = 1) (g10 : GamN a1 a0 = 0) :
    (∀ ζ, ZZ a0 ζ = XX a0 ζ) ∧ (∀ ζ, ZZ a1 ζ = XX a1 ζ) := by
  constructor
  · intro ζ
    have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) a0
    have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) a0 ζ
    rw [hs0, g00] at hd
    rw [hs0, ho0] at hz
    simp only [Finset.sum_empty, sub_zero, Real.sqrt_one] at hd
    simp only [Finset.sum_empty, zero_add, add_zero] at hz
    rw [hz, hd, one_mul]
  · intro ζ
    have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) a1
    have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) a1 ζ
    have hoff := Gm.LA_off Ch.xI η (Ch.dlY y) (hlY y) a1 a0 (by rw [hs1]; simp)
    rw [hs0] at hoff
    rw [g10] at hoff
    simp only [Finset.sum_empty, sub_zero, zero_div] at hoff
    rw [hs1, g11] at hd
    rw [hs1, ho1] at hz
    simp only [Finset.sum_singleton, hoff, zero_pow (two_ne_zero), sub_zero, Real.sqrt_one] at hd
    simp only [Finset.sum_singleton, Finset.sum_empty, hoff, zero_mul, zero_add, add_zero] at hz
    rw [hz, hd, one_mul]

lemma Gam_hF (p p' : Fin 2) (a b : Tag 2 2 2) (ha : attnUse a ≠ none) (hb : attnUse b ≠ none)
    (hia : (attnSpec Ch.xI η (Ch.dlY y)).inp a (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
      = hF Ch.xI p)
    (hib : (attnSpec Ch.xI η (Ch.dlY y)).inp b (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
      = hF Ch.xI p') :
    GamN a b = if p = p' then 1 else 0 := by
  rw [Gm.GamA_eq Ch.xI η (Ch.dlY y) (hlY y) a b (cst_use η y a ha) (cst_use η y b hb), hia, hib]
  exact bil_hF η y p p'

lemma Z_fq : (∀ p ζ, ZZ (Tag.fq p) ζ = XX (Tag.fq p) ζ) := by
  have h := Z_orth_pair η y (Tag.fq 0) (Tag.fq 1) (sameBefore_fq0 _ _ _) (sameBefore_fq1 _ _ _)
    (oppBefore_fq _ _ _ 0) (oppBefore_fq _ _ _ 1)
    (by rw [Gam_hF η y 0 0 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
    (by rw [Gam_hF η y 1 1 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
    (by rw [Gam_hF η y 1 0 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
  intro p
  fin_cases p
  · exact h.1
  · exact h.2

lemma Z_fk : (∀ p ζ, ZZ (Tag.fk p) ζ = XX (Tag.fk p) ζ) := by
  have h := Z_orth_pair η y (Tag.fk 0) (Tag.fk 1) (sameBefore_fk0 _ _ _) (sameBefore_fk1 _ _ _)
    (oppBefore_fk _ _ _ 0) (oppBefore_fk _ _ _ 1)
    (by rw [Gam_hF η y 0 0 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
    (by rw [Gam_hF η y 1 1 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
    (by rw [Gam_hF η y 1 0 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
  intro p
  fin_cases p
  · exact h.1
  · exact h.2

lemma Z_fv : (∀ p ζ, ZZ (Tag.fv p) ζ = XX (Tag.fv p) ζ) := by
  have h := Z_orth_pair η y (Tag.fv 0) (Tag.fv 1) (sameBefore_fv0 _ _ _) (sameBefore_fv1 _ _ _)
    (oppBefore_fv _ _ _ 0) (oppBefore_fv _ _ _ 1)
    (by rw [Gam_hF η y 0 0 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
    (by rw [Gam_hF η y 1 1 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
    (by rw [Gam_hF η y 1 0 _ _ (by simp [attnUse]) (by simp [attnUse]) rfl rfl]; simp)
  intro p
  fin_cases p
  · exact h.1
  · exact h.2


/-! ### Linear forms in the coordinates -/

/-- The linear form with coefficient vector α in the coordinates. -/
def ev (α : Tag 2 2 2 → ℝ) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) : ℝ := ∑ c, α c * XX c ζ

lemma ev_single (b : Tag 2 2 2) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ev (Pi.single b (1 : ℝ)) ζ = XX b ζ := by
  simp [ev, Pi.single_apply]

lemma ev_add (α β : Tag 2 2 2 → ℝ) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ev (α + β) ζ = ev α ζ + ev β ζ := by
  simp [ev, add_mul, Finset.sum_add_distrib]

lemma ev_smul (r : ℝ) (α : Tag 2 2 2 → ℝ) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ev (r • α) ζ = r * ev α ζ := by
  simp [ev, Finset.mul_sum, mul_assoc]

/-- The Gram of two G-vars that are explicit linear forms. -/
lemma Gt_ev {a b : Tag 2 2 2} {α β : Tag 2 2 2 → ℝ} (ha : ∀ ζ, ZZ a ζ = ev α ζ) (hb : ∀ ζ, ZZ b ζ = ev β ζ) :
    Ch.GT η y a b = ∑ c, α c * β c :=
  RE.Gt_lin (N := numbering 2 2 2) (sp := Ch.sp2 η y) (attn_regular (hlY y) Ch.xI) (attn_wellOrdered Ch.xI) ha hb

local macro "bsimp" : tactic =>
  `(tactic| simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right, RE.bil_smul_left,
    RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right, RE.bil_zero_left, RE.bil_zero_right, Ch.B_bs])

lemma Gt_fv (p q : Fin 2) : Ch.GT η y (Tag.fv p : Tag 2 2 2) (Tag.fv q : Tag 2 2 2) = if p = q then 1 else 0 := by
  rw [GT_XX η y (Z_fv η y p) (Z_fv η y q)]
  by_cases h : p = q <;> simp [h]

/-! ### The forward uses of the first block -/

lemma mstar_sc0 (p q : Fin 2) :
    mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.sc 0 p q : Tag 2 2 2) = 0 :=
  attnMomStar_sc_zero (hlY y) p q

lemma inp_fo0 (p : Fin 2) :
    (attnSpec Ch.xI η (Ch.dlY y)).inp (Tag.fo 0 p : Tag 2 2 2) (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
      = ∑ q, Step2.P p q • bs (Tag.fv q : Tag 2 2 2) := by
  show (sdF η (Ch.dlY y) _ 0).A p = _
  rw [sd0_A]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [Ch.pw_eq_P _ 0 (fun p q => mstar_sc0 η y p q) p q]

lemma Gam_fo0 (p p' : Fin 2) : GamN (Tag.fo 0 p : Tag 2 2 2) (Tag.fo 0 p') = Step2.M p p' := by
  rw [Gm.GamA_eq Ch.xI η (Ch.dlY y) (hlY y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    inp_fo0, inp_fo0]
  bsimp
  simp only [Gt_fv, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true, Step2.M]
  refine Finset.sum_congr rfl fun q _ => ?_
  exact mul_comm _ _

lemma Z_fo00 (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) : ZZ (Tag.fo 0 0 : Tag 2 2 2) ζ = XX (Tag.fo 0 0 : Tag 2 2 2) ζ := by
  have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 0 : Tag 2 2 2)
  have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 0 : Tag 2 2 2) ζ
  rw [sameBefore_fo00, Gam_fo0] at hd
  rw [sameBefore_fo00, oppBefore_fo00] at hz
  simp only [Finset.sum_empty, sub_zero, Step2.M_vals.1, Real.sqrt_one] at hd
  simp only [Finset.sum_empty, zero_add, add_zero] at hz
  rw [hz, hd, one_mul]

lemma L_fo00 : LLN (Tag.fo 0 0 : Tag 2 2 2) (Tag.fo 0 0 : Tag 2 2 2) = 1 := by
  have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 0 : Tag 2 2 2)
  rw [sameBefore_fo00, Gam_fo0] at hd
  simpa only [Finset.sum_empty, sub_zero, Step2.M_vals.1, Real.sqrt_one] using hd

lemma L_fo01_fo00 : LLN (Tag.fo 0 1 : Tag 2 2 2) (Tag.fo 0 0 : Tag 2 2 2) = 1 / 2 := by
  have hoff := Gm.LA_off Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 1 : Tag 2 2 2) (Tag.fo 0 0 : Tag 2 2 2)
    (by rw [sameBefore_fo01]; simp)
  rw [sameBefore_fo00, Gam_fo0, L_fo00] at hoff
  simpa [Step2.M_vals.2.2.1] using hoff

lemma L_fo01_fo01 : LLN (Tag.fo 0 1 : Tag 2 2 2) (Tag.fo 0 1 : Tag 2 2 2) = 1 / 2 := by
  have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 1 : Tag 2 2 2)
  rw [sameBefore_fo01, Gam_fo0] at hd
  simp only [Finset.sum_singleton, L_fo01_fo00, Step2.M_vals.2.2.2] at hd
  rw [hd]
  have : (1 / 2 : ℝ) - (1 / 2) ^ 2 = (1 / 2) ^ 2 := by norm_num
  rw [this, Real.sqrt_sq (by norm_num)]

lemma Z_fo01 (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ZZ (Tag.fo 0 1 : Tag 2 2 2) ζ = (1 / 2) * XX (Tag.fo 0 0 : Tag 2 2 2) ζ + (1 / 2) * XX (Tag.fo 0 1 : Tag 2 2 2) ζ := by
  have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 1 : Tag 2 2 2) ζ
  rw [sameBefore_fo01, oppBefore_fo01] at hz
  simp only [Finset.sum_empty, Finset.sum_singleton, add_zero] at hz
  rw [hz, L_fo01_fo00, L_fo01_fo01]

lemma Gt_rd_fo0 (p : Fin 2) : Ch.GT η y Tag.rd (Tag.fo 0 p : Tag 2 2 2) = 0 := by
  have h0 : ∀ ζ, ZZ (Tag.rd : Tag 2 2 2) ζ = ev (Pi.single Tag.rd 1) ζ := fun ζ => by
    rw [Z_ph η y _ rfl, ev_single]
  fin_cases p
  · show Ch.GT η y Tag.rd (Tag.fo 0 0 : Tag 2 2 2) = 0
    have h1 : ∀ ζ, ZZ (Tag.fo 0 0 : Tag 2 2 2) ζ = ev (Pi.single (Tag.fo 0 0 : Tag 2 2 2) 1) ζ := fun ζ => by
      rw [Z_fo00, ev_single]
    rw [Gt_ev η y h0 h1]
    simp [Pi.single_apply]
  · show Ch.GT η y Tag.rd (Tag.fo 0 1 : Tag 2 2 2) = 0
    have h1 : ∀ ζ, ZZ (Tag.fo 0 1 : Tag 2 2 2) ζ
        = ev ((1 / 2 : ℝ) • Pi.single (Tag.fo 0 0 : Tag 2 2 2) 1 + (1 / 2 : ℝ) • Pi.single (Tag.fo 0 1 : Tag 2 2 2) 1) ζ := fun ζ => by
      rw [Z_fo01, ev_add, ev_smul, ev_smul, ev_single, ev_single]
    rw [Gt_ev η y h0 h1]
    simp [Pi.single_apply]

/-! ### The transposed uses of the first block -/

lemma inp_bo0 (p : Fin 2) :
    (attnSpec Ch.xI η (Ch.dlY y)).inp (Tag.bo 0 p : Tag 2 2 2) (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
      = Ch.dlY y p (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fm 0 p : Tag 2 2 2))
        • bs (Tag.rd : Tag 2 2 2) := by
  show (sdF η (Ch.dlY y) _ 0).gy p = _
  rw [sd0_gy]

/-- A transposed use of block 0 has no Ż: its input is a multiple of `rd`, uncorrelated with the forward coordinates. -/
lemma cx_bo0 (p : Fin 2) (b : Tag 2 2 2) (hb : b ≠ Tag.rd) :
    Gm.cxA Ch.xI η (Ch.dlY y) (Tag.bo 0 p : Tag 2 2 2) b = 0 := by
  rw [Gm.cxA_eq Ch.xI η (Ch.dlY y) (hlY y) _ _ (cst_use η y _ (by simp [attnUse])), inp_bo0]
  have hint : ∫ ζ, XX b ζ * ZZ (Tag.rd : Tag 2 2 2) ζ ∂(stdPi (nIns (numbering 2 2 2))) = 0 := by
    have : ∀ ζ : Fin (nIns (numbering 2 2 2)) → ℝ, XX b ζ * ZZ (Tag.rd : Tag 2 2 2) ζ
        = XX b ζ * XX (Tag.rd : Tag 2 2 2) ζ := fun ζ => by rw [Z_ph η y _ rfl]
    simp_rw [this]
    rw [RE.integral_Xc_mul, if_neg hb]
  simp only [Pi.smul_apply, bs, Pi.single_apply, smul_eq_mul, mul_ite, mul_one, mul_zero, ite_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, if_true]
  rw [hint, mul_zero]

lemma Z_bo0_form (p : Fin 2) :
    ∃ u v : ℝ, ∀ ζ, ZZ (Tag.bo 0 p : Tag 2 2 2) ζ
      = u * XX (Tag.bo 0 0 : Tag 2 2 2) ζ + v * XX (Tag.bo 0 1 : Tag 2 2 2) ζ := by
  have hne : ∀ b, b ∈ ({Tag.fo 0 0, Tag.fo 0 1} : Finset (Tag 2 2 2)) → b ≠ Tag.rd := by
    intro b hb
    simp only [Finset.mem_insert, Finset.mem_singleton] at hb
    rcases hb with rfl | rfl <;> simp
  fin_cases p
  · refine ⟨LLN (Tag.bo 0 0 : Tag 2 2 2) (Tag.bo 0 0 : Tag 2 2 2), 0, fun ζ => ?_⟩
    have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 0 : Tag 2 2 2) ζ
    rw [sameBefore_bo00, oppBefore_bo00, Finset.sum_empty, zero_add] at hz
    rw [Finset.sum_eq_zero (fun b hb => by rw [cx_bo0 η y 0 b (hne b hb), zero_mul]), add_zero] at hz
    show ZZ (Tag.bo 0 0 : Tag 2 2 2) ζ = _
    rw [hz]
    ring
  · refine ⟨LLN (Tag.bo 0 1 : Tag 2 2 2) (Tag.bo 0 0 : Tag 2 2 2), LLN (Tag.bo 0 1 : Tag 2 2 2) (Tag.bo 0 1 : Tag 2 2 2), fun ζ => ?_⟩
    have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 1 : Tag 2 2 2) ζ
    rw [sameBefore_bo01, oppBefore_bo01, Finset.sum_singleton] at hz
    rw [Finset.sum_eq_zero (fun b hb => by rw [cx_bo0 η y 1 b (hne b hb), zero_mul]), add_zero] at hz
    show ZZ (Tag.bo 0 1 : Tag 2 2 2) ζ = _
    rw [hz]

lemma Gt_bo0_fv (p q : Fin 2) : Ch.GT η y (Tag.bo 0 p : Tag 2 2 2) (Tag.fv q) = 0 := by
  obtain ⟨u, v, h⟩ := Z_bo0_form η y p
  have h0 : ∀ ζ, ZZ (Tag.bo 0 p : Tag 2 2 2) ζ
      = ev (u • Pi.single (Tag.bo 0 0 : Tag 2 2 2) 1 + v • Pi.single (Tag.bo 0 1 : Tag 2 2 2) 1) ζ := fun ζ => by
    rw [h, ev_add, ev_smul, ev_smul, ev_single, ev_single]
  have h1 : ∀ ζ, ZZ (Tag.fv q : Tag 2 2 2) ζ = ev (Pi.single (Tag.fv q) 1) ζ := fun ζ => by
    rw [Z_fv, ev_single]
  rw [Gt_ev η y h0 h1]
  simp [Pi.single_apply]

/-- **The stage-0 Gram table.** -/
theorem stage0Facts : Stage0Facts η y where
  emb := Gt_emb η y
  rd := Gt_rd η y
  qq := fun p p' => by
    rw [GT_XX η y (Z_fq η y p) (Z_fq η y p')]
    by_cases h : p = p' <;> simp [h]
  kk := fun p p' => by
    rw [GT_XX η y (Z_fk η y p) (Z_fk η y p')]
    by_cases h : p = p' <;> simp [h]
  vv := Gt_fv η y
  qk := fun p q => by
    rw [GT_XX η y (Z_fq η y p) (Z_fk η y q)]
    simp
  rf0 := Gt_rd_fo0 η y
  b0v := Gt_bo0_fv η y

private lemma mm_fm0_tbl (h : Stage0Facts η y) (p : Fin 2) : Ch.mm η y (Tag.fm 0 p) = 0 := by
  rw [Ch.mm_eq_bil, Ch.pa_fm, Ch.pb_fm, sd0_v, sd0_Y, Ch.B_bs]
  exact h.rf0 p

private lemma mm_sc1_tbl (h : Stage0Facts η y) (p q : Fin 2) : Ch.mm η y (Tag.sc 1 p q) = 0 := by
  have mm_dp0 : ∀ p q, Ch.mm η y (Tag.dp 0 p q) = 0 := fun p q => by
    rw [Ch.mm_eq_bil, Ch.pa_dp, Ch.pb_dp, sd0_gA, sd0_V, Ch.B_bs]
    exact h.b0v p q
  have dS0 : ∀ p q, dSF (Ch.mm η y) 0 p q = 0 := fun p q => by
    simp [dSF, mm_dp0]
  have Q1 : ∀ p, (sdF η (Ch.dlY y) (Ch.mm η y) 1).Q p = bs (Tag.fq p) := fun p => by
    rw [sd1_Q]
    simp only [sd0_gQ, dS0, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]
  have K1 : ∀ p, (sdF η (Ch.dlY y) (Ch.mm η y) 1).K p = bs (Tag.fk p) := fun p => by
    rw [sd1_K]
    simp only [sd0_gK, dS0, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]
  rw [Ch.mm_eq_bil, Ch.pa_sc, Ch.pb_sc, Q1, K1, Ch.B_bs]
  exact h.qk p q

private lemma mm_gh_tbl (h : Stage0Facts η y) (p q : Fin 2) :
    Ch.mm η y (Tag.gh p q) = if p = q then 1 else 0 := by
  rw [Ch.mm_eq_bil, Ch.pa_gh, Ch.pb_gh]
  simp only [hF, RE.bil_sum_left, RE.bil_sum_right, RE.bil_smul_left, RE.bil_smul_right, Ch.B_bs, h.emb]
  fin_cases p <;> fin_cases q <;> simp [Ch.xI]

private lemma mm_fm1_tbl (h0 : Stage0Facts η y) (h1 : Stage1Facts η y) (p : Fin 2) :
    Ch.mm η y (Tag.fm 1 p) = Step2.f1 η y p := by
  have mm_sc0 : ∀ p q, Ch.mm η y (Tag.sc 0 p q) = 0 := fun p q => by
    rw [Ch.mm_eq_bil, Ch.pa_sc, Ch.pb_sc, sd0_Q, sd0_K, Ch.B_bs]
    exact h0.qk p q
  have pw0 : ∀ p q, pw (Ch.mm η y) 0 p q = Step2.P p q := Ch.pw_eq_P _ 0 mm_sc0
  have pw1 : ∀ p q, pw (Ch.mm η y) 1 p q = Step2.P p q :=
    Ch.pw_eq_P _ 1 (mm_sc1_tbl η y h0)
  have aa10 : ∀ p' p, Ch.mm η y (Tag.aa 1 0 p' p) = Step2.M p' p := fun p' p => by
    rw [Ch.mm_eq_bil, Ch.pa_aa10, Ch.pb_aa10, sd0_A, sd1_A]
    simp only [sd1_V, sd0_gV, mm_gh_tbl η y h0, pw0, pw1, Ch.sum_delta]
    simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right,
      RE.bil_smul_left, RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right,
      RE.bil_zero_left, RE.bil_zero_right, Ch.B_bs]
    simp only [h0.vv, Ch.GT_symm, h0.b0v, Step2.M, Fin.sum_univ_two]
    simp
    ring
  rw [Ch.mm_eq_bil, Ch.pa_fm, Ch.pb_fm, sd1_v, sd1_Y]
  simp only [sd0_Y, sd0_gy, mm_fm0_tbl η y h0, aa10]
  simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right,
    RE.bil_smul_left, RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right,
    RE.bil_zero_left, RE.bil_zero_right, Ch.B_bs]
  have rf0' : ∀ p, Ch.GT η y (Tag.fo 0 p) Tag.rd = 0 := fun p =>
    (Ch.GT_symm _ _).trans (h0.rf0 p)
  simp only [h0.rd, h1.rf1, h1.f0f1, rf0', mm_fm0_tbl η y h0, Step2.f1,
    Step2.c0, Fin.sum_univ_two]
  simp [Ch.dlY]
  rw [Ch.M_comm p 0, Ch.M_comm p 1]
  ring

/-! ### The loss derivative at step 0 and the explicit transposed uses of block 0 -/

/-- c_p = dl_p(m(fm 0 p)), the loss derivative at step 0. -/
def cc (p : Fin 2) : ℝ := Ch.dlY y p (Ch.mm η y (Tag.fm 0 p : Tag 2 2 2))

lemma cc_eq (p : Fin 2) : cc η y p = - y p := by
  unfold cc
  rw [mm_fm0_tbl η y (stage0Facts η y) p]
  simp [Ch.dlY]

lemma Gam_bo0 (p p' : Fin 2) : GamN (Tag.bo 0 p : Tag 2 2 2) (Tag.bo 0 p' : Tag 2 2 2) = cc η y p * cc η y p' := by
  rw [Gm.GamA_eq Ch.xI η (Ch.dlY y) (hlY y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    inp_bo0, inp_bo0]
  bsimp
  rw [Gt_rd]
  simp [cc, Ch.mm] <;> ring

lemma lam_zero (a : Tag 2 2 2) (h : LLN a a = 0) :
    GenX.pg (RE.thF (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)) (nIns (numbering 2 2 2))) 3
      ((numbering 2 2 2).idx a) ((numbering 2 2 2).idx a) = 0 := by
  have := GenX.pg_star_lam (pMat (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
    (pTr (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (fun _ => 1)
    (phiF (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (pPsi (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
    (RE.jointPL_phiF (Gm.hR_A (T := 2) Ch.xI η (Ch.dlY y) (hlY y)))
    (K := nIns (numbering 2 2 2)) (u := nIns (numbering 2 2 2)) ((numbering 2 2 2).lt_card a)
  rw [this]
  split_ifs
  · have h' : GenX.pg (RE.thF (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)) (nIns (numbering 2 2 2))) 0
        ((numbering 2 2 2).idx a) ((numbering 2 2 2).idx a) = 0 := h
    rw [h', _root_.inv_zero]
  · rfl

lemma lam_of (a : Tag 2 2 2)
    (hl : usedLater (pMat (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (nIns (numbering 2 2 2))
      ((numbering 2 2 2).idx a)) :
    GenX.pg (RE.thF (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)) (nIns (numbering 2 2 2))) 3
      ((numbering 2 2 2).idx a) ((numbering 2 2 2).idx a) = (LLN a a)⁻¹ := by
  have := GenX.pg_star_lam (pMat (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
    (pTr (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (fun _ => 1)
    (phiF (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (pPsi (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
    (RE.jointPL_phiF (Gm.hR_A (T := 2) Ch.xI η (Ch.dlY y) (hlY y)))
    (K := nIns (numbering 2 2 2)) (u := nIns (numbering 2 2 2)) ((numbering 2 2 2).lt_card a)
  rw [this, if_pos hl]

/-- The sign of c_0. -/
def sg0 : ℝ := cc η y 0 / |cc η y 0|

lemma sg0_sq (hc : cc η y 0 ≠ 0) : sg0 η y * sg0 η y = 1 := by
  unfold sg0
  have : |cc η y 0| ≠ 0 := abs_ne_zero.2 hc
  field_simp
  linarith [abs_mul_abs_self (cc η y 0)]

lemma L_bo00 (hc : cc η y 0 ≠ 0) : LLN (Tag.bo 0 0 : Tag 2 2 2) (Tag.bo 0 0 : Tag 2 2 2) = |cc η y 0| := by
  have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 0 : Tag 2 2 2)
  rw [sameBefore_bo00, Gam_bo0] at hd
  simp only [Finset.sum_empty, sub_zero] at hd
  rw [hd, Real.sqrt_mul_self_eq_abs]

lemma L_bo01_bo00 (hc : cc η y 0 ≠ 0) :
    LLN (Tag.bo 0 1 : Tag 2 2 2) (Tag.bo 0 0 : Tag 2 2 2) = cc η y 1 * sg0 η y := by
  have hoff := Gm.LA_off Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 1 : Tag 2 2 2) (Tag.bo 0 0)
    (by rw [sameBefore_bo01]; simp)
  rw [sameBefore_bo00, Gam_bo0, L_bo00 η y hc] at hoff
  simp only [Finset.sum_empty, sub_zero] at hoff
  rw [hoff]
  unfold sg0
  ring

lemma L_bo01_bo01 (hc : cc η y 0 ≠ 0) : LLN (Tag.bo 0 1 : Tag 2 2 2) (Tag.bo 0 1 : Tag 2 2 2) = 0 := by
  have hd := Gm.LA_diag Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 1 : Tag 2 2 2)
  rw [sameBefore_bo01, Gam_bo0] at hd
  simp only [Finset.sum_singleton, L_bo01_bo00 η y hc] at hd
  rw [hd]
  have : cc η y 1 * cc η y 1 - (cc η y 1 * sg0 η y) ^ 2 = 0 := by
    have := sg0_sq η y hc
    nlinarith [this]
  rw [this, Real.sqrt_zero]

/-- **The transposed uses of block 0**: both are multiples of one Gaussian coordinate. -/
lemma Z_bo0 (hc : cc η y 0 ≠ 0) (p : Fin 2) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ZZ (Tag.bo 0 p : Tag 2 2 2) ζ = (cc η y p * sg0 η y) * XX (Tag.bo 0 0 : Tag 2 2 2) ζ := by
  have hne : ∀ b, b ∈ ({Tag.fo 0 0, Tag.fo 0 1} : Finset (Tag 2 2 2)) → b ≠ Tag.rd := by
    intro b hb
    simp only [Finset.mem_insert, Finset.mem_singleton] at hb
    rcases hb with rfl | rfl <;> simp
  fin_cases p
  · have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 0 : Tag 2 2 2) ζ
    rw [sameBefore_bo00, oppBefore_bo00, Finset.sum_empty, zero_add] at hz
    rw [Finset.sum_eq_zero (fun b hb => by rw [cx_bo0 η y 0 b (hne b hb), zero_mul]), add_zero] at hz
    show ZZ (Tag.bo 0 0 : Tag 2 2 2) ζ = _
    rw [hz, L_bo00 η y hc]
    have h1 : cc η y 0 * sg0 η y = |cc η y 0| := by
      have : |cc η y 0| ≠ 0 := abs_ne_zero.2 hc
      unfold sg0
      field_simp
      linarith [abs_mul_abs_self (cc η y 0)]
    show |cc η y 0| * XX (Tag.bo 0 0 : Tag 2 2 2) ζ = cc η y 0 * sg0 η y * XX (Tag.bo 0 0 : Tag 2 2 2) ζ
    rw [h1]
  · have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 1 : Tag 2 2 2) ζ
    rw [sameBefore_bo01, oppBefore_bo01, Finset.sum_singleton] at hz
    rw [Finset.sum_eq_zero (fun b hb => by rw [cx_bo0 η y 1 b (hne b hb), zero_mul]), add_zero] at hz
    show ZZ (Tag.bo 0 1 : Tag 2 2 2) ζ = _
    rw [hz, L_bo01_bo00 η y hc, L_bo01_bo01 η y hc]
    simp

/-! ### The forward uses of block 1 -/

lemma inp_fo1 (p : Fin 2) :
    (attnSpec Ch.xI η (Ch.dlY y)).inp (Tag.fo 1 p : Tag 2 2 2) (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
      = (∑ q, Step2.P p q • bs (Tag.fv q : Tag 2 2 2))
        - η • ∑ p'', Step2.M p p'' • bs (Tag.bo 0 p'' : Tag 2 2 2) := by
  have h0 := stage0Facts η y
  show (sdF η (Ch.dlY y) _ 1).A p = _
  rw [sd1_A]
  have hp1 : ∀ q, pw (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) 1 p q = Step2.P p q :=
    fun q => Ch.pw_eq_P _ 1 (fun p q => mm_sc1_tbl η y h0 p q) p q
  have hp0 : ∀ p' q, pw (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) 0 p' q = Step2.P p' q :=
    fun p' q => Ch.pw_eq_P _ 0 (fun p q => mstar_sc0 η y p q) p' q
  simp only [hp1, sd1_V, sd0_gV, hp0]
  have hgh : ∀ p' q : Fin 2, mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.gh p' q : Tag 2 2 2)
      = if p' = q then 1 else 0 := fun p' q => mm_gh_tbl η y h0 p' q
  simp only [hgh]
  ext c
  simp [bs, Pi.single_apply, Fin.sum_univ_two, Step2.M, Finset.sum_apply]
  by_cases h1 : c = Tag.fv 0 <;> by_cases h2 : c = Tag.fv 1 <;> by_cases h3 : c = Tag.bo 0 0 <;>
    by_cases h4 : c = Tag.bo 0 1 <;> simp_all <;> ring

/-! ### Linear functionals of a coefficient vector -/

/-- Σ_c α_c F_c. -/
def lin (F : Tag 2 2 2 → ℝ) (α : Tag 2 2 2 → ℝ) : ℝ := ∑ c, α c * F c

lemma lin_bs (F : Tag 2 2 2 → ℝ) (b : Tag 2 2 2) : lin F (bs b) = F b := by
  simp [lin, bs, Pi.single_apply]

lemma lin_add (F α β : Tag 2 2 2 → ℝ) : lin F (α + β) = lin F α + lin F β := by
  simp [lin, add_mul, Finset.sum_add_distrib]

lemma lin_sub (F α β : Tag 2 2 2 → ℝ) : lin F (α - β) = lin F α - lin F β := by
  simp [lin, sub_mul, Finset.sum_sub_distrib]

lemma lin_smul (F : Tag 2 2 2 → ℝ) (r : ℝ) (α : Tag 2 2 2 → ℝ) : lin F (r • α) = r * lin F α := by
  simp [lin, Finset.mul_sum, mul_assoc]

lemma lin_sum {ι : Type*} (F : Tag 2 2 2 → ℝ) (s : Finset ι) (α : ι → Tag 2 2 2 → ℝ) :
    lin F (∑ i ∈ s, α i) = ∑ i ∈ s, lin F (α i) := by
  simp only [lin, Finset.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm

local macro "lsimp" : tactic =>
  `(tactic| simp only [lin_add, lin_sub, lin_smul, lin_sum, lin_bs])

/-! ### The forward uses of block 1: Gram with block 0 and Cholesky entries -/

lemma Gt_fv_bo0 (q p : Fin 2) : Ch.GT η y (Tag.fv q : Tag 2 2 2) (Tag.bo 0 p : Tag 2 2 2) = 0 := by
  rw [Ch.GT_symm]
  exact Gt_bo0_fv η y p q

lemma Gam_fo1_fo0 (p p' : Fin 2) :
    GamN (Tag.fo 1 p : Tag 2 2 2) (Tag.fo 0 p' : Tag 2 2 2) = Step2.M p p' := by
  rw [Gm.GamA_eq Ch.xI η (Ch.dlY y) (hlY y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    inp_fo1, inp_fo0]
  bsimp
  simp only [Gt_fv, Gt_bo0_fv, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true,
    Finset.sum_const_zero, sub_zero, Step2.M]
  refine Finset.sum_congr rfl fun q _ => ?_
  exact mul_comm _ _

lemma P_vals : Step2.P 0 0 = 1 ∧ Step2.P 0 1 = 0 ∧ Step2.P 1 0 = 1 / 2 ∧ Step2.P 1 1 = 1 / 2 := by
  simp [Step2.P]

lemma mem_fo1 (p : Fin 2) :
    (Tag.fo 0 0 : Tag 2 2 2) ∈ sameBefore Ch.xI η (Ch.dlY y) (Tag.fo 1 p) ∧
    (Tag.fo 0 1 : Tag 2 2 2) ∈ sameBefore Ch.xI η (Ch.dlY y) (Tag.fo 1 p) := by
  fin_cases p
  · rw [show (⟨0, _⟩ : Fin 2) = 0 from rfl, sameBefore_fo10]
    simp
  · rw [show (⟨1, _⟩ : Fin 2) = 1 from rfl, sameBefore_fo11]
    simp

lemma L_f1_f00 (p : Fin 2) : LLN (Tag.fo 1 p : Tag 2 2 2) (Tag.fo 0 0 : Tag 2 2 2) = Step2.P p 0 := by
  have hoff := Gm.LA_off Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 1 p : Tag 2 2 2) (Tag.fo 0 0) (mem_fo1 η y p).1
  rw [sameBefore_fo00, Gam_fo1_fo0, L_fo00] at hoff
  simp only [Finset.sum_empty, sub_zero, div_one] at hoff
  rw [hoff]
  fin_cases p <;> simp [Step2.M, Step2.P, Fin.sum_univ_two]

lemma L_f1_f01 (p : Fin 2) : LLN (Tag.fo 1 p : Tag 2 2 2) (Tag.fo 0 1 : Tag 2 2 2) = Step2.P p 1 := by
  have hoff := Gm.LA_off Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 1 p : Tag 2 2 2) (Tag.fo 0 1) (mem_fo1 η y p).2
  rw [sameBefore_fo01, Finset.sum_singleton, Gam_fo1_fo0, L_fo01_fo01, L_fo01_fo00, L_f1_f00] at hoff
  rw [hoff]
  fin_cases p <;> simp [Step2.M, Step2.P, Fin.sum_univ_two] <;> norm_num

/-! ### Directions of the transposed uses of block 0, and the Ż of the forward uses of block 1 -/

lemma usedLater_bo00 :
    usedLater (pMat (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (nIns (numbering 2 2 2))
      ((numbering 2 2 2).idx (Tag.bo 0 0 : Tag 2 2 2)) :=
  usedLater_of Ch.xI η (Ch.dlY y) (Tag.bo 0 0 : Tag 2 2 2) (Tag.bo 0 1) (by rw [idx_lt_iff]; decide)
    ⟨3, true, true, rfl, rfl⟩

lemma DA_b00 (hc : cc η y 0 ≠ 0) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    Gm.DA Ch.xI η (Ch.dlY y) (Tag.bo 0 0 : Tag 2 2 2) ζ = sg0 η y * XX (Tag.rd : Tag 2 2 2) ζ := by
  have h := Gm.DA_eq Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 0 : Tag 2 2 2) ζ
  rw [lam_of η y _ (usedLater_bo00 η y), L_bo00 η y hc, sameBefore_bo00,
    cst_use η y _ (by simp [attnUse]), inp_bo0] at h
  have hs : ∑ c, (Ch.dlY y 0 (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)) (Tag.fm 0 0 : Tag 2 2 2))
      • bs (Tag.rd : Tag 2 2 2)) c * Gm.ZA Ch.xI η (Ch.dlY y) c ζ = cc η y 0 * XX (Tag.rd : Tag 2 2 2) ζ := by
    show lin (fun c => Gm.ZA Ch.xI η (Ch.dlY y) c ζ) (cc η y 0 • bs (Tag.rd : Tag 2 2 2)) = _
    rw [lin_smul, lin_bs, Z_ph η y _ rfl]
  rw [hs] at h
  simp only [Finset.sum_empty, sub_zero, zero_add] at h
  rw [h]
  unfold sg0
  ring

lemma DA_b01 (hc : cc η y 0 ≠ 0) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    Gm.DA Ch.xI η (Ch.dlY y) (Tag.bo 0 1 : Tag 2 2 2) ζ = 0 := by
  have h := Gm.DA_eq Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 0 1 : Tag 2 2 2) ζ
  rw [lam_zero η y _ (L_bo01_bo01 η y hc), zero_mul] at h
  exact h

lemma int_X_Z_fv (b : Tag 2 2 2) (hb : ∀ q, b ≠ Tag.fv q) (q : Fin 2) :
    ∫ ζ, XX b ζ * ZZ (Tag.fv q : Tag 2 2 2) ζ ∂(stdPi (nIns (numbering 2 2 2))) = 0 := by
  have : ∀ ζ : Fin (nIns (numbering 2 2 2)) → ℝ, XX b ζ * ZZ (Tag.fv q : Tag 2 2 2) ζ
      = XX b ζ * XX (Tag.fv q : Tag 2 2 2) ζ := fun ζ => by rw [Z_fv]
  simp_rw [this]
  rw [RE.integral_Xc_mul, if_neg (hb q)]

lemma int_X_Z_bo0 (hc : cc η y 0 ≠ 0) (p : Fin 2) :
    ∫ ζ, XX (Tag.bo 0 0 : Tag 2 2 2) ζ * ZZ (Tag.bo 0 p : Tag 2 2 2) ζ ∂(stdPi (nIns (numbering 2 2 2)))
      = cc η y p * sg0 η y := by
  have : ∀ ζ : Fin (nIns (numbering 2 2 2)) → ℝ, XX (Tag.bo 0 0 : Tag 2 2 2) ζ * ZZ (Tag.bo 0 p : Tag 2 2 2) ζ
      = (cc η y p * sg0 η y) * (XX (Tag.bo 0 0 : Tag 2 2 2) ζ * XX (Tag.bo 0 0 : Tag 2 2 2) ζ) := fun ζ => by
    rw [Z_bo0 η y hc]
    ring
  simp_rw [this]
  rw [MeasureTheory.integral_const_mul, RE.integral_Xc_mul, if_pos rfl, mul_one]

lemma cx_fo1_b00 (hc : cc η y 0 ≠ 0) (p : Fin 2) :
    Gm.cxA Ch.xI η (Ch.dlY y) (Tag.fo 1 p : Tag 2 2 2) (Tag.bo 0 0 : Tag 2 2 2)
      = -η * ∑ q, Step2.M p q * (cc η y q * sg0 η y) := by
  rw [Gm.cxA_eq Ch.xI η (Ch.dlY y) (hlY y) _ _ (cst_use η y _ (by simp [attnUse])), inp_fo1]
  change lin (fun c => ∫ ζ, XX (Tag.bo 0 0 : Tag 2 2 2) ζ * ZZ c ζ ∂(stdPi (nIns (numbering 2 2 2)))) _ = _
  lsimp
  simp only [int_X_Z_fv η y (Tag.bo 0 0) (fun q => by simp), int_X_Z_bo0 η y hc]
  simp only [mul_zero, Finset.sum_const_zero, zero_sub]
  rw [← neg_mul]

lemma Theta_fo1 (hc : cc η y 0 ≠ 0) (p : Fin 2) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ∑ b ∈ ({Tag.bo 0 0, Tag.bo 0 1} : Finset (Tag 2 2 2)),
        Gm.cxA Ch.xI η (Ch.dlY y) (Tag.fo 1 p : Tag 2 2 2) b * Gm.DA Ch.xI η (Ch.dlY y) b ζ
      = (-η * ∑ q, Step2.M p q * cc η y q) * XX (Tag.rd : Tag 2 2 2) ζ := by
  rw [Finset.sum_pair (by decide), DA_b01 η y hc, mul_zero, add_zero, cx_fo1_b00 η y hc, DA_b00 η y hc]
  have h1 : ∑ q, Step2.M p q * (cc η y q * sg0 η y) = (∑ q, Step2.M p q * cc η y q) * sg0 η y := by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [h1]
  have h2 := sg0_sq η y hc
  have e : -η * ((∑ q, Step2.M p q * cc η y q) * sg0 η y) * (sg0 η y * XX (Tag.rd : Tag 2 2 2) ζ)
      = (-η * ∑ q, Step2.M p q * cc η y q) * (sg0 η y * sg0 η y) * XX (Tag.rd : Tag 2 2 2) ζ := by ring
  rw [e, h2, mul_one]

lemma Z_fo10 (hc : cc η y 0 ≠ 0) :
    ∃ u v : ℝ, ∀ ζ, ZZ (Tag.fo 1 0 : Tag 2 2 2) ζ
      = Step2.P 0 0 * XX (Tag.fo 0 0 : Tag 2 2 2) ζ + Step2.P 0 1 * XX (Tag.fo 0 1 : Tag 2 2 2) ζ
        + u * XX (Tag.fo 1 0 : Tag 2 2 2) ζ + v * XX (Tag.fo 1 1 : Tag 2 2 2) ζ
        + (-η * ∑ q, Step2.M 0 q * cc η y q) * XX (Tag.rd : Tag 2 2 2) ζ := by
  refine ⟨LLN (Tag.fo 1 0 : Tag 2 2 2) (Tag.fo 1 0 : Tag 2 2 2), 0, fun ζ => ?_⟩
  have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 1 0 : Tag 2 2 2) ζ
  rw [sameBefore_fo10, oppBefore_fo10, Finset.sum_pair (by decide), Theta_fo1 η y hc 0 ζ] at hz
  rw [hz, L_f1_f00, L_f1_f01]
  ring

lemma Z_fo11 (hc : cc η y 0 ≠ 0) :
    ∃ u v : ℝ, ∀ ζ, ZZ (Tag.fo 1 1 : Tag 2 2 2) ζ
      = Step2.P 1 0 * XX (Tag.fo 0 0 : Tag 2 2 2) ζ + Step2.P 1 1 * XX (Tag.fo 0 1 : Tag 2 2 2) ζ
        + u * XX (Tag.fo 1 0 : Tag 2 2 2) ζ + v * XX (Tag.fo 1 1 : Tag 2 2 2) ζ
        + (-η * ∑ q, Step2.M 1 q * cc η y q) * XX (Tag.rd : Tag 2 2 2) ζ := by
  refine ⟨LLN (Tag.fo 1 1 : Tag 2 2 2) (Tag.fo 1 0 : Tag 2 2 2), LLN (Tag.fo 1 1 : Tag 2 2 2) (Tag.fo 1 1 : Tag 2 2 2), fun ζ => ?_⟩
  have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 1 1 : Tag 2 2 2) ζ
  rw [sameBefore_fo11, oppBefore_fo11, Finset.sum_insert (by simp), Finset.sum_pair (by decide),
    Theta_fo1 η y hc 1 ζ] at hz
  rw [hz, L_f1_f00, L_f1_f01]
  ring

lemma Z_fo1 (hc : cc η y 0 ≠ 0) (p : Fin 2) :
    ∃ u v : ℝ, ∀ ζ, ZZ (Tag.fo 1 p : Tag 2 2 2) ζ
      = Step2.P p 0 * XX (Tag.fo 0 0 : Tag 2 2 2) ζ + Step2.P p 1 * XX (Tag.fo 0 1 : Tag 2 2 2) ζ
        + u * XX (Tag.fo 1 0 : Tag 2 2 2) ζ + v * XX (Tag.fo 1 1 : Tag 2 2 2) ζ
        + (-η * ∑ q, Step2.M p q * cc η y q) * XX (Tag.rd : Tag 2 2 2) ζ := by
  fin_cases p
  · exact Z_fo10 η y hc
  · exact Z_fo11 η y hc

lemma dot_two (a b : Tag 2 2 2) (r s : ℝ) (β : Tag 2 2 2 → ℝ) (hab : a ≠ b) :
    ∑ c, ((r • Pi.single a (1 : ℝ) + s • Pi.single b (1 : ℝ) : Tag 2 2 2 → ℝ) c) * β c = r * β a + s * β b := by
  simp [Pi.single_apply, add_mul, Finset.sum_add_distrib, hab]

/-- The coefficient vector of `fo 1 p`. -/
def betaF (p : Fin 2) (u v : ℝ) : Tag 2 2 2 → ℝ :=
  Step2.P p 0 • Pi.single (Tag.fo 0 0 : Tag 2 2 2) 1 + Step2.P p 1 • Pi.single (Tag.fo 0 1 : Tag 2 2 2) 1
    + u • Pi.single (Tag.fo 1 0 : Tag 2 2 2) 1 + v • Pi.single (Tag.fo 1 1 : Tag 2 2 2) 1
    + (-η * ∑ q, Step2.M p q * cc η y q) • Pi.single (Tag.rd : Tag 2 2 2) 1

lemma Z_fo1_ev (hc : cc η y 0 ≠ 0) (p : Fin 2) :
    ∃ u v : ℝ, ∀ ζ, ZZ (Tag.fo 1 p : Tag 2 2 2) ζ = ev (betaF η y p u v) ζ := by
  obtain ⟨u, v, h⟩ := Z_fo1 η y hc p
  refine ⟨u, v, fun ζ => ?_⟩
  rw [h]
  unfold betaF
  rw [ev_add, ev_add, ev_add, ev_add, ev_smul, ev_smul, ev_smul, ev_smul, ev_smul, ev_single, ev_single, ev_single,
    ev_single, ev_single]

/-- **The stage-1 Gram entries of the forward uses.** -/
theorem stage1Facts (hc : cc η y 0 ≠ 0) : Stage1Facts η y where
  rf1 := fun p => by
    obtain ⟨u, v, h⟩ := Z_fo1_ev η y hc p
    have h0 : ∀ ζ, ZZ (Tag.rd : Tag 2 2 2) ζ = ev (Pi.single Tag.rd 1) ζ := fun ζ => by
      rw [Z_ph η y _ rfl, ev_single]
    rw [Gt_ev η y h0 h]
    simp [betaF, Pi.single_apply, cc]
  f0f1 := fun p' p => by
    obtain ⟨u, v, h⟩ := Z_fo1_ev η y hc p
    fin_cases p'
    · show Ch.GT η y (Tag.fo 0 0 : Tag 2 2 2) (Tag.fo 1 p) = Step2.M 0 p
      have h1 : ∀ ζ, ZZ (Tag.fo 0 0 : Tag 2 2 2) ζ = ev (Pi.single (Tag.fo 0 0) 1) ζ := fun ζ => by
        rw [Z_fo00, ev_single]
      rw [Gt_ev η y h1 h]
      simp [betaF, Pi.single_apply]
      fin_cases p <;> simp [Step2.M, Step2.P, Fin.sum_univ_two]
    · show Ch.GT η y (Tag.fo 0 1 : Tag 2 2 2) (Tag.fo 1 p) = Step2.M 1 p
      have h1 : ∀ ζ, ZZ (Tag.fo 0 1 : Tag 2 2 2) ζ
          = ev ((1 / 2 : ℝ) • Pi.single (Tag.fo 0 0) 1 + (1 / 2 : ℝ) • Pi.single (Tag.fo 0 1) 1) ζ := fun ζ => by
        rw [Z_fo01, ev_add, ev_smul, ev_smul, ev_single, ev_single]
      rw [Gt_ev η y h1 h, dot_two (Tag.fo 0 0) (Tag.fo 0 1) _ _ _ (by decide)]
      simp [betaF, Pi.single_apply]
      fin_cases p <;> simp [Step2.M, Step2.P, Fin.sum_univ_two] <;> norm_num

/-! ### The transposed uses of block 1 -/

/-- dl_1p = dl_p(m(fm 1 p)), the loss derivative at step 1. -/
def dd1 (p : Fin 2) : ℝ := Ch.dlY y p (Ch.mm η y (Tag.fm 1 p : Tag 2 2 2))

lemma Ct_ev {c : Tag 2 2 2} {α : Tag 2 2 2 → ℝ} (hc : ∀ ζ, ZZ c ζ = ev α ζ) (b : Tag 2 2 2) :
    ∫ ζ, XX b ζ * ZZ c ζ ∂(stdPi (nIns (numbering 2 2 2))) = α b :=
  RE.Ct_lin (N := numbering 2 2 2) (sp := Ch.sp2 η y) (attn_regular (hlY y) Ch.xI) (attn_wellOrdered Ch.xI) hc

lemma Z_fo0_ev (p : Fin 2) :
    ∀ ζ, ZZ (Tag.fo 0 p : Tag 2 2 2) ζ
      = ev (Step2.P p 0 • Pi.single (Tag.fo 0 0 : Tag 2 2 2) (1 : ℝ) + Step2.P p 1 • Pi.single (Tag.fo 0 1 : Tag 2 2 2) (1 : ℝ)) ζ := by
  intro ζ
  rw [ev_add, ev_smul, ev_smul, ev_single, ev_single]
  fin_cases p
  · show ZZ (Tag.fo 0 0 : Tag 2 2 2) ζ = Step2.P 0 0 * XX (Tag.fo 0 0 : Tag 2 2 2) ζ
      + Step2.P 0 1 * XX (Tag.fo 0 1 : Tag 2 2 2) ζ
    rw [Z_fo00, P_vals.1, P_vals.2.1]
    ring
  · show ZZ (Tag.fo 0 1 : Tag 2 2 2) ζ = Step2.P 1 0 * XX (Tag.fo 0 0 : Tag 2 2 2) ζ
      + Step2.P 1 1 * XX (Tag.fo 0 1 : Tag 2 2 2) ζ
    rw [Z_fo01, P_vals.2.2.1, P_vals.2.2.2]

lemma inp_bo1 (p : Fin 2) :
    (attnSpec Ch.xI η (Ch.dlY y)).inp (Tag.bo 1 p : Tag 2 2 2) (mstar (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y)))
      = dd1 η y p • (bs (Tag.rd : Tag 2 2 2) - η • ∑ p', cc η y p' • bs (Tag.fo 0 p' : Tag 2 2 2)) := by
  show (sdF η (Ch.dlY y) _ 1).gy p = _
  rw [sd1_gy, sd1_v]
  simp only [sd0_Y]
  rfl

lemma usedLater_fo00 :
    usedLater (pMat (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (nIns (numbering 2 2 2))
      ((numbering 2 2 2).idx (Tag.fo 0 0 : Tag 2 2 2)) :=
  usedLater_of Ch.xI η (Ch.dlY y) (Tag.fo 0 0 : Tag 2 2 2) (Tag.fo 0 1) (by rw [idx_lt_iff]; decide)
    ⟨3, false, false, rfl, rfl⟩

lemma usedLater_fo01 :
    usedLater (pMat (numbering 2 2 2) (attnSpec Ch.xI η (Ch.dlY y))) (nIns (numbering 2 2 2))
      ((numbering 2 2 2).idx (Tag.fo 0 1 : Tag 2 2 2)) :=
  usedLater_of Ch.xI η (Ch.dlY y) (Tag.fo 0 1 : Tag 2 2 2) (Tag.fo 1 0) (by rw [idx_lt_iff]; decide)
    ⟨3, false, false, rfl, rfl⟩

lemma DA_f00 (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    Gm.DA Ch.xI η (Ch.dlY y) (Tag.fo 0 0 : Tag 2 2 2) ζ = XX (Tag.fv 0 : Tag 2 2 2) ζ := by
  have h := Gm.DA_eq Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 0 : Tag 2 2 2) ζ
  rw [lam_of η y _ (usedLater_fo00 η y), L_fo00, sameBefore_fo00, cst_use η y _ (by simp [attnUse]), inp_fo0] at h
  have hs : ∑ c, (∑ q, Step2.P 0 q • bs (Tag.fv q : Tag 2 2 2)) c * Gm.ZA Ch.xI η (Ch.dlY y) c ζ
      = XX (Tag.fv 0 : Tag 2 2 2) ζ := by
    show lin (fun c => Gm.ZA Ch.xI η (Ch.dlY y) c ζ) (∑ q, Step2.P 0 q • bs (Tag.fv q : Tag 2 2 2)) = _
    simp only [lin_sum, lin_add, lin_smul, lin_bs, Fin.sum_univ_two, P_vals.1, P_vals.2.1, Z_fv]
    ring
  rw [hs] at h
  simp only [Finset.sum_empty, sub_zero, zero_add, inv_one, one_mul] at h
  exact h

lemma DA_f01 (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    Gm.DA Ch.xI η (Ch.dlY y) (Tag.fo 0 1 : Tag 2 2 2) ζ = XX (Tag.fv 1 : Tag 2 2 2) ζ := by
  have h := Gm.DA_eq Ch.xI η (Ch.dlY y) (hlY y) (Tag.fo 0 1 : Tag 2 2 2) ζ
  rw [lam_of η y _ (usedLater_fo01 η y), L_fo01_fo01, sameBefore_fo01, cst_use η y _ (by simp [attnUse]),
    inp_fo0, Finset.sum_singleton, L_fo01_fo00, DA_f00] at h
  have hs : ∑ c, (∑ q, Step2.P 1 q • bs (Tag.fv q : Tag 2 2 2)) c * Gm.ZA Ch.xI η (Ch.dlY y) c ζ
      = (1 / 2) * XX (Tag.fv 0 : Tag 2 2 2) ζ + (1 / 2) * XX (Tag.fv 1 : Tag 2 2 2) ζ := by
    show lin (fun c => Gm.ZA Ch.xI η (Ch.dlY y) c ζ) (∑ q, Step2.P 1 q • bs (Tag.fv q : Tag 2 2 2)) = _
    simp only [lin_sum, lin_add, lin_smul, lin_bs, Fin.sum_univ_two, P_vals.2.2.1, P_vals.2.2.2, Z_fv]
  rw [hs] at h
  rw [h]
  ring

/-- c_0 is not needed here: the Ż of a transposed use of block 1 is read off the forward uses of block 0. -/
lemma cx_bo1_f (p : Fin 2) (f : Tag 2 2 2) (hf : f ≠ Tag.rd) :
    Gm.cxA Ch.xI η (Ch.dlY y) (Tag.bo 1 p : Tag 2 2 2) f
      = - η * dd1 η y p * ∑ p', cc η y p' * ((if f = Tag.fo 0 0 then Step2.P p' 0 else 0)
          + (if f = Tag.fo 0 1 then Step2.P p' 1 else 0)) := by
  rw [Gm.cxA_eq Ch.xI η (Ch.dlY y) (hlY y) _ _ (cst_use η y _ (by simp [attnUse])), inp_bo1]
  change lin (fun c => ∫ ζ, XX f ζ * ZZ c ζ ∂(stdPi (nIns (numbering 2 2 2)))) _ = _
  lsimp
  have hrd : ∫ ζ, XX f ζ * ZZ (Tag.rd : Tag 2 2 2) ζ ∂(stdPi (nIns (numbering 2 2 2))) = 0 := by
    have : ∀ ζ : Fin (nIns (numbering 2 2 2)) → ℝ, XX f ζ * ZZ (Tag.rd : Tag 2 2 2) ζ
        = XX f ζ * XX (Tag.rd : Tag 2 2 2) ζ := fun ζ => by rw [Z_ph η y _ rfl]
    simp_rw [this]
    rw [RE.integral_Xc_mul, if_neg hf]
  have hfo : ∀ p' : Fin 2, ∫ ζ, XX f ζ * ZZ (Tag.fo 0 p' : Tag 2 2 2) ζ ∂(stdPi (nIns (numbering 2 2 2)))
      = (if f = Tag.fo 0 0 then Step2.P p' 0 else 0) + (if f = Tag.fo 0 1 then Step2.P p' 1 else 0) := by
    intro p'
    rw [Ct_ev η y (Z_fo0_ev η y p') f]
    simp [Pi.single_apply]
  simp only [hrd, hfo]
  ring

lemma L_b1_b00 (hc : cc η y 0 ≠ 0) (p : Fin 2)
    (hm : (Tag.bo 0 0 : Tag 2 2 2) ∈ sameBefore Ch.xI η (Ch.dlY y) (Tag.bo 1 p)) :
    LLN (Tag.bo 1 p : Tag 2 2 2) (Tag.bo 0 0 : Tag 2 2 2) = dd1 η y p * sg0 η y := by
  have hoff := Gm.LA_off Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 1 p : Tag 2 2 2) (Tag.bo 0 0) hm
  have hg : GamN (Tag.bo 1 p : Tag 2 2 2) (Tag.bo 0 0 : Tag 2 2 2) = dd1 η y p * cc η y 0 := by
    rw [Gm.GamA_eq Ch.xI η (Ch.dlY y) (hlY y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
      inp_bo1, inp_bo0]
    bsimp
    rw [Gt_rd]
    have hsym : ∀ p' : Fin 2, Ch.GT η y (Tag.fo 0 p' : Tag 2 2 2) Tag.rd = 0 := fun p' => by
      rw [Ch.GT_symm]
      exact Gt_rd_fo0 η y p'
    simp only [hsym, mul_zero, Finset.sum_const_zero, sub_zero, mul_one, smul_eq_mul]
    simp only [cc]
    ring
  rw [sameBefore_bo00, hg, L_bo00 η y hc] at hoff
  simp only [Finset.sum_empty, sub_zero] at hoff
  rw [hoff]
  unfold sg0
  ring

/-- The Ż coefficients of `bo 1 p` on the earlier forward uses. -/
lemma cx_bo1_vals (p : Fin 2) :
    Gm.cxA Ch.xI η (Ch.dlY y) (Tag.bo 1 p : Tag 2 2 2) (Tag.fo 0 0 : Tag 2 2 2)
        = -η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 0 ∧
    Gm.cxA Ch.xI η (Ch.dlY y) (Tag.bo 1 p : Tag 2 2 2) (Tag.fo 0 1 : Tag 2 2 2)
        = -η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 1 ∧
    Gm.cxA Ch.xI η (Ch.dlY y) (Tag.bo 1 p : Tag 2 2 2) (Tag.fo 1 0 : Tag 2 2 2) = 0 ∧
    Gm.cxA Ch.xI η (Ch.dlY y) (Tag.bo 1 p : Tag 2 2 2) (Tag.fo 1 1 : Tag 2 2 2) = 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [cx_bo1_f η y p _ (by simp)]
    simp
  · rw [cx_bo1_f η y p _ (by simp)]
    simp
  · rw [cx_bo1_f η y p _ (by simp)]
    simp
  · rw [cx_bo1_f η y p _ (by simp)]
    simp

lemma Theta_bo1 (hc : cc η y 0 ≠ 0) (p : Fin 2) (ζ : Fin (nIns (numbering 2 2 2)) → ℝ) :
    ∑ b ∈ ({Tag.fo 0 0, Tag.fo 0 1, Tag.fo 1 0, Tag.fo 1 1} : Finset (Tag 2 2 2)),
        Gm.cxA Ch.xI η (Ch.dlY y) (Tag.bo 1 p : Tag 2 2 2) b * Gm.DA Ch.xI η (Ch.dlY y) b ζ
      = (-η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 0) * XX (Tag.fv 0 : Tag 2 2 2) ζ
        + (-η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 1) * XX (Tag.fv 1 : Tag 2 2 2) ζ := by
  obtain ⟨h0, h1, h2, h3⟩ := cx_bo1_vals η y p
  rw [Finset.sum_insert (by simp), Finset.sum_insert (by simp), Finset.sum_pair (by simp), h0, h1, h2, h3,
    DA_f00, DA_f01]
  ring

lemma Z_bo10 (hc : cc η y 0 ≠ 0) :
    ∃ u v w : ℝ, ∀ ζ, ZZ (Tag.bo 1 0 : Tag 2 2 2) ζ
      = (dd1 η y 0 * sg0 η y) * XX (Tag.bo 0 0 : Tag 2 2 2) ζ + u * XX (Tag.bo 0 1 : Tag 2 2 2) ζ
        + v * XX (Tag.bo 1 0 : Tag 2 2 2) ζ + w * XX (Tag.bo 1 1 : Tag 2 2 2) ζ
        + (-η * dd1 η y 0 * ∑ p', cc η y p' * Step2.P p' 0) * XX (Tag.fv 0 : Tag 2 2 2) ζ
        + (-η * dd1 η y 0 * ∑ p', cc η y p' * Step2.P p' 1) * XX (Tag.fv 1 : Tag 2 2 2) ζ := by
  have hm : (Tag.bo 0 0 : Tag 2 2 2) ∈ sameBefore Ch.xI η (Ch.dlY y) (Tag.bo 1 0) := by
    rw [sameBefore_bo10]; simp
  refine ⟨LLN (Tag.bo 1 0 : Tag 2 2 2) (Tag.bo 0 1 : Tag 2 2 2), LLN (Tag.bo 1 0 : Tag 2 2 2) (Tag.bo 1 0 : Tag 2 2 2), 0,
    fun ζ => ?_⟩
  have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 1 0 : Tag 2 2 2) ζ
  rw [sameBefore_bo10, oppBefore_bo10, Finset.sum_pair (by decide), Theta_bo1 η y hc 0 ζ] at hz
  rw [hz, L_b1_b00 η y hc 0 hm]
  ring

lemma Z_bo11 (hc : cc η y 0 ≠ 0) :
    ∃ u v w : ℝ, ∀ ζ, ZZ (Tag.bo 1 1 : Tag 2 2 2) ζ
      = (dd1 η y 1 * sg0 η y) * XX (Tag.bo 0 0 : Tag 2 2 2) ζ + u * XX (Tag.bo 0 1 : Tag 2 2 2) ζ
        + v * XX (Tag.bo 1 0 : Tag 2 2 2) ζ + w * XX (Tag.bo 1 1 : Tag 2 2 2) ζ
        + (-η * dd1 η y 1 * ∑ p', cc η y p' * Step2.P p' 0) * XX (Tag.fv 0 : Tag 2 2 2) ζ
        + (-η * dd1 η y 1 * ∑ p', cc η y p' * Step2.P p' 1) * XX (Tag.fv 1 : Tag 2 2 2) ζ := by
  have hm : (Tag.bo 0 0 : Tag 2 2 2) ∈ sameBefore Ch.xI η (Ch.dlY y) (Tag.bo 1 1) := by
    rw [sameBefore_bo11]; simp
  refine ⟨LLN (Tag.bo 1 1 : Tag 2 2 2) (Tag.bo 0 1 : Tag 2 2 2), LLN (Tag.bo 1 1 : Tag 2 2 2) (Tag.bo 1 0 : Tag 2 2 2),
    LLN (Tag.bo 1 1 : Tag 2 2 2) (Tag.bo 1 1 : Tag 2 2 2), fun ζ => ?_⟩
  have hz := Gm.ZA_decomp Ch.xI η (Ch.dlY y) (hlY y) (Tag.bo 1 1 : Tag 2 2 2) ζ
  rw [sameBefore_bo11, oppBefore_bo11, Finset.sum_insert (by simp), Finset.sum_pair (by decide),
    Theta_bo1 η y hc 1 ζ] at hz
  rw [hz, L_b1_b00 η y hc 1 hm]
  ring

lemma Z_bo1_form (hc : cc η y 0 ≠ 0) (p : Fin 2) :
    ∃ u v w : ℝ, ∀ ζ, ZZ (Tag.bo 1 p : Tag 2 2 2) ζ
      = (dd1 η y p * sg0 η y) * XX (Tag.bo 0 0 : Tag 2 2 2) ζ + u * XX (Tag.bo 0 1 : Tag 2 2 2) ζ
        + v * XX (Tag.bo 1 0 : Tag 2 2 2) ζ + w * XX (Tag.bo 1 1 : Tag 2 2 2) ζ
        + (-η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 0) * XX (Tag.fv 0 : Tag 2 2 2) ζ
        + (-η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 1) * XX (Tag.fv 1 : Tag 2 2 2) ζ := by
  fin_cases p
  · exact Z_bo10 η y hc
  · exact Z_bo11 η y hc

/-- The coefficient vector of `bo 1 p`. -/
def betaB (p : Fin 2) (u v w : ℝ) : Tag 2 2 2 → ℝ :=
  (dd1 η y p * sg0 η y) • Pi.single (Tag.bo 0 0 : Tag 2 2 2) 1 + u • Pi.single (Tag.bo 0 1 : Tag 2 2 2) 1
    + v • Pi.single (Tag.bo 1 0 : Tag 2 2 2) 1 + w • Pi.single (Tag.bo 1 1 : Tag 2 2 2) 1
    + (-η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 0) • Pi.single (Tag.fv 0 : Tag 2 2 2) 1
    + (-η * dd1 η y p * ∑ p', cc η y p' * Step2.P p' 1) • Pi.single (Tag.fv 1 : Tag 2 2 2) 1

lemma Z_bo1_ev (hc : cc η y 0 ≠ 0) (p : Fin 2) :
    ∃ u v w : ℝ, ∀ ζ, ZZ (Tag.bo 1 p : Tag 2 2 2) ζ = ev (betaB η y p u v w) ζ := by
  obtain ⟨u, v, w, h⟩ := Z_bo1_form η y hc p
  refine ⟨u, v, w, fun ζ => ?_⟩
  rw [h]
  unfold betaB
  rw [ev_add, ev_add, ev_add, ev_add, ev_add, ev_smul, ev_smul, ev_smul, ev_smul, ev_smul, ev_smul,
    ev_single, ev_single, ev_single, ev_single, ev_single, ev_single]

/-- **The stage-2 Gram entries of the transposed uses.** -/
theorem stage2Facts (hc : cc η y 0 ≠ 0) : Stage2Facts η y where
  b1v := fun p q => by
    obtain ⟨u, v, w, h⟩ := Z_bo1_ev η y hc p
    have h1 : ∀ ζ, ZZ (Tag.fv q : Tag 2 2 2) ζ = ev (Pi.single (Tag.fv q) 1) ζ := fun ζ => by
      rw [Z_fv, ev_single]
    rw [Gt_ev η y h h1]
    fin_cases q
    · simp [betaB, Pi.single_apply, cc, dd1]
    · simp [betaB, Pi.single_apply, cc, dd1]
  b1b0 := fun p p' => by
    obtain ⟨u, v, w, h⟩ := Z_bo1_ev η y hc p
    have h1 : ∀ ζ, ZZ (Tag.bo 0 p' : Tag 2 2 2) ζ
        = ev ((cc η y p' * sg0 η y) • Pi.single (Tag.bo 0 0 : Tag 2 2 2) 1) ζ := fun ζ => by
      rw [Z_bo0 η y hc, ev_smul, ev_single]
    rw [Gt_ev η y h h1]
    have h2 := sg0_sq η y hc
    simp [betaB, Pi.single_apply]
    show dd1 η y p * sg0 η y * (cc η y p' * sg0 η y) = cc η y p' * dd1 η y p
    have e : dd1 η y p * sg0 η y * (cc η y p' * sg0 η y) = cc η y p' * dd1 η y p * (sg0 η y * sg0 η y) := by ring
    rw [e, h2, mul_one]

/-- The executed table equals the corresponding entries of the limit Gram. -/
theorem gramEntry_sound (eta : Real) (target : Fin 2 -> Real) (h : target 0 ≠ 0) (e : Ch.GramQuery) :
    Ch.GT eta target (Ch.queryTags e).1 (Ch.queryTags e).2 = Ch.gramEntry eta target e := by
  have hc : cc eta target 0 ≠ 0 := by simpa [cc_eq] using neg_ne_zero.mpr h
  have h0 := stage0Facts eta target
  have h1 := stage1Facts eta target hc
  have h2 := stage2Facts eta target hc
  have hp : ∀ p q, Ch.pEntry p q = Step2.P p q := by
    intro p q
    fin_cases p <;> fin_cases q <;> norm_num [Ch.pEntry, Step2.P]
  have hm : ∀ p p', Ch.mEntry p p' = Step2.M p p' := by
    intro p p'
    simp only [Ch.mEntry, hp]
    rfl
  have hf : ∀ p, Ch.f1Entry eta target p = Step2.f1 eta target p := by
    intro p
    simp only [Ch.f1Entry, hm]
    simp [Step2.f1, Step2.c0]
  cases e <;> simp only [Ch.queryTags, Ch.gramEntry]
  · exact h0.emb _ _
  · exact h0.rd
  · exact h0.qq _ _
  · exact h0.kk _ _
  · exact h0.vv _ _
  · exact h0.qk _ _
  · exact h0.rf0 _
  · exact h0.b0v _ _
  · simpa [hm, mm_fm0_tbl eta target h0] using h1.rf1 _
  · simpa [hm] using h1.f0f1 _ _
  · simpa [hp, hf, mm_fm0_tbl eta target h0, mm_fm1_tbl eta target h0 h1] using h2.b1v _ _
  · simpa [hf, mm_fm0_tbl eta target h0, mm_fm1_tbl eta target h0 h1] using h2.b1b0 _ _


end TensorEngine.Programs.AttnNet.Gm2

end
