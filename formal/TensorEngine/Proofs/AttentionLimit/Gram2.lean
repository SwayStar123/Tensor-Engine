/- The limit Gram table of the attention program in the step-2 setting (S = d = T = 2, orthonormal tokens, squared loss):
   the G-vars of the first blocks as explicit linear forms in the Gaussian coordinates, and the entries `Ch.Tbl0/1/2`. -/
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
theorem tbl0 : Ch.Tbl0 η y where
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

end TensorEngine.Programs.AttnNet.Gm2

end
