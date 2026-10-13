/- The moment chain of the step-2 score of the attention limit, from the limit Gram table.

   Setting: S = d = T = 2, orthonormal tokens (x = identity), squared loss dl p f = f − y p. `mm` is the vector of limit
   moments `attnMomStar` by tag, `GT a b = E[Z_a Z_b]` the limit Gram table of the G-vars (`RE.Gt`). `mstar_eq_bil`
   says every moment is the bilinear form (`RE.bil`) of its two linear forms against `GT`. The structure `Tbl` lists the
   nine families of Gram entries the chain reads (the other entries of the table never occur: the forms of these moments
   only involve the tags below); they are proved from the row map in `Gram.lean`. This file derives, tag by tag in the
   order of the program, the limit moments of the first two blocks and the step-2 score. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.RowEval
import TensorEngine.Proofs.AttentionLimit.Step2
import TensorEngine.Proofs.AttentionLimit.Limit
import TensorEngine.Proofs.AttentionLimit.FormsOrder2
import TensorEngine.Proofs.AttentionLimit.Step2Forms

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Ch

open Heads.Fz

variable (η : ℝ) (y : Fin 2 → ℝ)

/-- Orthonormal frozen tokens H_p = u_p. -/
abbrev xI : Fin 2 → Fin 2 → ℝ := fun p c => if p = c then 1 else 0

/-- The squared loss's derivative. -/
abbrev dlY (y : Fin 2 → ℝ) : Fin 2 → ℝ → ℝ := fun p f => f - y p

/-- The attention program of the step-2 setting. -/
abbrev sp2 : Spec (Tag 2 2 2) 4 := attnSpec xI η (dlY y)

/-- The limit moments by tag. -/
abbrev mm : Tag 2 2 2 → ℝ := mstar (numbering 2 2 2) (sp2 η y)

/-- The limit Gram table of the G-vars. -/
abbrev GT : Tag 2 2 2 → Tag 2 2 2 → ℝ := RE.Gt (numbering 2 2 2) (sp2 η y)

/-- Gram entries read by the moments of block 0 and the scores of step 1 (stage 0). -/
structure Tbl0 : Prop where
  emb : ∀ c c', GT η y (Tag.emb c) (Tag.emb c') = if c = c' then 1 else 0
  rd : GT η y Tag.rd Tag.rd = 1
  qq : ∀ p p', GT η y (Tag.fq p) (Tag.fq p') = if p = p' then 1 else 0
  kk : ∀ p p', GT η y (Tag.fk p) (Tag.fk p') = if p = p' then 1 else 0
  vv : ∀ p p', GT η y (Tag.fv p) (Tag.fv p') = if p = p' then 1 else 0
  qk : ∀ p q, GT η y (Tag.fq p) (Tag.fk q) = 0
  rf0 : ∀ p, GT η y Tag.rd (Tag.fo 0 p) = 0
  b0v : ∀ p q, GT η y (Tag.bo 0 p) (Tag.fv q) = 0

/-- `Step2.P` is the causal uniform window, `Step2.M p p' = Σ_q P_pq P_p'q`; c_p = dl_p(m(fm 0 p)) is the loss derivative
    at step 0 and dl_1p = dl_p(m(fm 1 p)) the loss derivative at step 1 (both read off `mm`). Entries of the first
    forward uses of the second block. -/
structure Tbl1 : Prop where
  rf1 : ∀ p, GT η y Tag.rd (Tag.fo 1 p)
    = -η * ∑ p', Step2.M p p' * dlY y p' (mm η y (Tag.fm 0 p'))
  f0f1 : ∀ p' p, GT η y (Tag.fo 0 p') (Tag.fo 1 p) = Step2.M p' p

/-- Entries of the transposed uses of the second block. -/
structure Tbl2 : Prop where
  b1v : ∀ p q, GT η y (Tag.bo 1 p) (Tag.fv q)
    = -η * dlY y p (mm η y (Tag.fm 1 p)) * ∑ p', dlY y p' (mm η y (Tag.fm 0 p')) * Step2.P p' q
  b1b0 : ∀ p p', GT η y (Tag.bo 1 p) (Tag.bo 0 p')
    = dlY y p' (mm η y (Tag.fm 0 p')) * dlY y p (mm η y (Tag.fm 1 p))

variable {η y}

/-- Every moment is the bilinear form of its two forms against the Gram table (the specialisation of
    `RE.mstar_eq_bil` to the step-2 setting). -/
theorem mm_eq_bil (a : Tag 2 2 2) :
    mm η y a = RE.bil (numbering 2 2 2) (sp2 η y) ((sp2 η y).pa a (mm η y)) ((sp2 η y).pb a (mm η y)) :=
  RE.mstar_eq_bil (attn_regular (fun p => lip_sub (y p)) xI) (attn_wellOrdered xI) a


/-! ### Plumbing: the forms of each tag, the Gram table, the weights -/

lemma Gt_symm {Tag : Type} [Fintype Tag] (N : Numbering Tag) {W : ℕ} (sp : Spec Tag W) (a b : Tag) :
    RE.Gt N sp a b = RE.Gt N sp b a := by
  unfold RE.Gt
  congr 1
  funext ζ
  exact mul_comm _ _

lemma GT_symm (a b : Tag 2 2 2) : GT η y a b = GT η y b a := Gt_symm _ _ a b

lemma B_bs (a b : Tag 2 2 2) :
    RE.bil (numbering 2 2 2) (sp2 η y) (bs a) (bs b) = GT η y a b := RE.bil_single a b

/-- Push the bilinear form through sums, scalars and differences down to the basis forms. -/
local macro "bsimp" : tactic =>
  `(tactic| simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right, RE.bil_smul_left,
    RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right, RE.bil_zero_left, RE.bil_zero_right, B_bs])

section Forms

variable (m : Tag 2 2 2 → ℝ)

lemma pa_gh (p q : Fin 2) : (sp2 η y).pa (Tag.gh p q) m = hF xI p := rfl
lemma pb_gh (p q : Fin 2) : (sp2 η y).pb (Tag.gh p q) m = hF xI q := rfl
lemma pa_sc (t : Fin (2 + 1)) (p q : Fin 2) : (sp2 η y).pa (Tag.sc t p q) m = (sdF η (dlY y) m t).Q p := rfl
lemma pb_sc (t : Fin (2 + 1)) (p q : Fin 2) : (sp2 η y).pb (Tag.sc t p q) m = (sdF η (dlY y) m t).K q := rfl
lemma pa_fm (t : Fin (2 + 1)) (p : Fin 2) : (sp2 η y).pa (Tag.fm t p) m = (sdF η (dlY y) m t).v := rfl
lemma pb_fm (t : Fin (2 + 1)) (p : Fin 2) : (sp2 η y).pb (Tag.fm t p) m = (sdF η (dlY y) m t).Y p := rfl
lemma pa_dp (t : Fin (2 + 1)) (p q : Fin 2) : (sp2 η y).pa (Tag.dp t p q) m = (sdF η (dlY y) m t).gA p := rfl
lemma pb_dp (t : Fin (2 + 1)) (p q : Fin 2) : (sp2 η y).pb (Tag.dp t p q) m = (sdF η (dlY y) m t).V q := rfl

lemma pa_aa10 (p' p : Fin 2) : (sp2 η y).pa (Tag.aa 1 0 p' p) m = (sdF η (dlY y) m 0).A p' := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 0).A p' else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

lemma pb_aa10 (p' p : Fin 2) : (sp2 η y).pb (Tag.aa 1 0 p' p) m = (sdF η (dlY y) m 1).A p := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 1).A p else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

lemma pa_yy10 (p' p : Fin 2) : (sp2 η y).pa (Tag.yy 1 0 p' p) m = (sdF η (dlY y) m 0).gy p' := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 0).gy p' else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

lemma pb_yy10 (p' p : Fin 2) : (sp2 η y).pb (Tag.yy 1 0 p' p) m = (sdF η (dlY y) m 1).gy p := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 1).gy p else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

end Forms

/-- With vanishing scores the causal weights are those of the uniform window. -/
lemma pw_eq_P (m : Tag 2 2 2 → ℝ) (t : Fin (2 + 1)) (hz : ∀ p q, m (Tag.sc t p q) = 0) (p q : Fin 2) :
    pw m t p q = Step2.P p q := by
  unfold pw
  have : (fun j => m (Tag.sc t p j)) = fun _ => (0 : ℝ) := funext (hz p)
  rw [this, causalSoftmaxRow_const]
  fin_cases p <;> fin_cases q <;> norm_num [Step2.P]

lemma sum_delta (f : Fin 2 → LF 2 2 2) (p : Fin 2) :
    ∑ p', (if p' = p then (1 : ℝ) else 0) • f p' = f p := by
  fin_cases p <;> simp

lemma sum_fin_two_val {M : Type*} [AddCommMonoid M] (f : Fin (2 : Fin (2 + 1)).val → M) :
    ∑ r, f r = f ⟨0, by decide⟩ + f ⟨1, by decide⟩ := Fin.sum_univ_two f

lemma M_comm (p p' : Fin 2) : Step2.M p p' = Step2.M p' p := by
  unfold Step2.M
  exact Finset.sum_congr rfl fun q _ => mul_comm _ _

/-- The query and key of block 2 (two earlier blocks). -/
lemma sd2_Q (m : Tag 2 2 2 → ℝ) (p : Fin 2) :
    (sdF η (dlY y) m 2).Q p = bs (Tag.fq p)
      - η • (∑ p', m (Tag.gh p' p) • (sdF η (dlY y) m 0).gQ p'
        + ∑ p', m (Tag.gh p' p) • (sdF η (dlY y) m 1).gQ p') := by
  rw [sdF_Q]
  unfold qF
  rw [sum_fin_two_val]
  rfl

lemma sd2_K (m : Tag 2 2 2 → ℝ) (p : Fin 2) :
    (sdF η (dlY y) m 2).K p = bs (Tag.fk p)
      - η • (∑ p', m (Tag.gh p' p) • (sdF η (dlY y) m 0).gK p'
        + ∑ p', m (Tag.gh p' p) • (sdF η (dlY y) m 1).gK p') := by
  rw [sdF_K]
  unfold kF
  rw [sum_fin_two_val]
  rfl

/-! ### The chain -/

variable (h0 : Tbl0 η y)
include h0

lemma vb0 (p q : Fin 2) : GT η y (Tag.fv q) (Tag.bo 0 p) = 0 := (GT_symm _ _).trans (h0.b0v p q)
lemma rf0' (p : Fin 2) : GT η y (Tag.fo 0 p) Tag.rd = 0 := (GT_symm _ _).trans (h0.rf0 p)
lemma kq (p q : Fin 2) : GT η y (Tag.fk q) (Tag.fq p) = 0 := (GT_symm _ _).trans (h0.qk p q)

theorem mm_gh (p q : Fin 2) : mm η y (Tag.gh p q) = if p = q then 1 else 0 := by
  rw [mm_eq_bil, pa_gh, pb_gh]
  simp only [hF, RE.bil_sum_left, RE.bil_sum_right, RE.bil_smul_left, RE.bil_smul_right, B_bs, h0.emb]
  fin_cases p <;> fin_cases q <;> simp [xI]

theorem mm_sc0 (p q : Fin 2) : mm η y (Tag.sc 0 p q) = 0 := by
  rw [mm_eq_bil, pa_sc, pb_sc, sd0_Q, sd0_K, B_bs]
  exact h0.qk p q

theorem mm_fm0 (p : Fin 2) : mm η y (Tag.fm 0 p) = 0 := by
  rw [mm_eq_bil, pa_fm, pb_fm, sd0_v, sd0_Y, B_bs]
  exact h0.rf0 p

lemma c0_eq (p : Fin 2) : dlY y p (mm η y (Tag.fm 0 p)) = Step2.c0 y p := by
  rw [mm_fm0 h0]
  simp [Step2.c0]

theorem mm_dp0 (p q : Fin 2) : mm η y (Tag.dp 0 p q) = 0 := by
  rw [mm_eq_bil, pa_dp, pb_dp, sd0_gA, sd0_V, B_bs]
  exact h0.b0v p q

lemma dS0 (p q : Fin 2) : dSF (mm η y) 0 p q = 0 := by
  simp [dSF, mm_dp0 h0]

lemma Q1 (p : Fin 2) : (sdF η (dlY y) (mm η y) 1).Q p = bs (Tag.fq p) := by
  rw [sd1_Q]
  simp only [sd0_gQ, dS0 h0, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]

lemma K1 (p : Fin 2) : (sdF η (dlY y) (mm η y) 1).K p = bs (Tag.fk p) := by
  rw [sd1_K]
  simp only [sd0_gK, dS0 h0, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]

theorem mm_sc1 (p q : Fin 2) : mm η y (Tag.sc 1 p q) = 0 := by
  rw [mm_eq_bil, pa_sc, pb_sc, Q1 h0, K1 h0, B_bs]
  exact h0.qk p q

lemma pw0 (p q : Fin 2) : pw (mm η y) 0 p q = Step2.P p q := pw_eq_P _ 0 (mm_sc0 h0) p q
lemma pw1 (p q : Fin 2) : pw (mm η y) 1 p q = Step2.P p q := pw_eq_P _ 1 (mm_sc1 h0) p q

theorem mm_aa10 (p' p : Fin 2) : mm η y (Tag.aa 1 0 p' p) = Step2.M p' p := by
  rw [mm_eq_bil, pa_aa10, pb_aa10, sd0_A, sd1_A]
  simp only [sd1_V, sd0_gV, mm_gh h0, pw0 h0, pw1 h0, sum_delta]
  bsimp
  simp only [h0.vv, vb0 h0, Step2.M, Fin.sum_univ_two]
  simp
  ring

variable (h1 : Tbl1 η y)
include h1

lemma rf1' (p : Fin 2) : GT η y Tag.rd (Tag.fo 1 p) = -η * ∑ p', Step2.M p' p * Step2.c0 y p' := by
  rw [h1.rf1]
  congr 1
  exact Finset.sum_congr rfl fun p' _ => by rw [M_comm p p', c0_eq h0]

theorem mm_fm1 (p : Fin 2) : mm η y (Tag.fm 1 p) = Step2.f1 η y p := by
  rw [mm_eq_bil, pa_fm, pb_fm, sd1_v, sd1_Y]
  simp only [sd0_Y, sd0_gy, c0_eq h0, mm_aa10 h0]
  bsimp
  simp only [h0.rd, rf1' h0 h1 p, h1.f0f1, rf0' h0, Step2.f1, Fin.sum_univ_two]
  ring

lemma c1_eq (p : Fin 2) : dlY y p (mm η y (Tag.fm 1 p)) = Step2.c1 η y p := by
  rw [mm_fm1 h0 h1]
  rfl

theorem mm_yy10 (p' p : Fin 2) :
    mm η y (Tag.yy 1 0 p' p) = dlY y p' (mm η y (Tag.fm 0 p')) * dlY y p (mm η y (Tag.fm 1 p)) := by
  rw [mm_eq_bil, pa_yy10, pb_yy10, sd0_gy, sd1_gy, sd1_v]
  simp only [sd0_Y]
  bsimp
  simp [h0.rd, h0.rf0]
  ring

variable (h2 : Tbl2 η y)
include h2

theorem mm_dp1 (p q : Fin 2) : mm η y (Tag.dp 1 p q) = Step2.dP1 η y p q := by
  rw [mm_eq_bil, pa_dp, pb_dp, sd1_gA, sd1_V]
  simp only [sd0_A, sd0_gV, mm_gh h0, mm_yy10 h0 h1, c0_eq h0, c1_eq h0 h1, pw0 h0, sum_delta]
  bsimp
  simp only [h2.b1v, h2.b1b0, h0.vv, vb0 h0, c0_eq h0, c1_eq h0 h1]
  simp only [Fin.sum_univ_two, Step2.dP1, Step2.g]
  fin_cases q <;> simp <;> ring

lemma dS1_eq (p q : Fin 2) : dSF (mm η y) 1 p q = Step2.dS1 η y p q := by
  simp only [dSF, pw1 h0, mm_dp1 h0 h1 h2]
  rfl

lemma Q2 (p : Fin 2) :
    (sdF η (dlY y) (mm η y) 2).Q p = bs (Tag.fq p) - η • ∑ q, Step2.dS1 η y p q • bs (Tag.fk q) := by
  rw [sd2_Q]
  simp only [mm_gh h0, sd0_gQ, sd1_gQ, dS0 h0, dS1_eq h0 h1 h2, K1 h0, zero_smul, Finset.sum_const_zero,
    smul_zero, zero_add, sum_delta]

lemma K2 (q : Fin 2) :
    (sdF η (dlY y) (mm η y) 2).K q = bs (Tag.fk q) - η • ∑ p, Step2.dS1 η y p q • bs (Tag.fq p) := by
  rw [sd2_K]
  simp only [mm_gh h0, sd0_gK, sd1_gK, dS0 h0, dS1_eq h0 h1 h2, Q1 h0, zero_smul, Finset.sum_const_zero,
    smul_zero, zero_add, sum_delta]

/-- **The step-2 score of the limit** is the closed form of `Step2`. -/
theorem mm_sc2 (p q : Fin 2) : mm η y (Tag.sc 2 p q) = Step2.score2 η y p q := by
  rw [mm_eq_bil, pa_sc, pb_sc, Q2 h0 h1 h2, K2 h0 h1 h2]
  bsimp
  simp only [h0.qk, h0.qq, h0.kk, kq h0]
  fin_cases p <;> fin_cases q <;> simp [Step2.score2] <;> ring

end TensorEngine.Programs.AttnNet.Ch

end
