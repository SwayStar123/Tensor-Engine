/- The moment chain for the step-2 attention limit, driven by an executable Gram table. -/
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

inductive GramQuery where
  | emb (c c' : Fin 2)
  | rd
  | qq (p p' : Fin 2)
  | kk (p p' : Fin 2)
  | vv (p p' : Fin 2)
  | qk (p q : Fin 2)
  | rf0 (p : Fin 2)
  | b0v (p q : Fin 2)
  | rf1 (p : Fin 2)
  | f0f1 (p' p : Fin 2)
  | b1v (p q : Fin 2)
  | b1b0 (p p' : Fin 2)
  deriving DecidableEq, Repr

def pEntry {R : Type} [Field R] (p q : Fin 2) : R :=
  if q.val <= p.val then 1 / (p.val + 1) else 0

def mEntry {R : Type} [Field R] (p p' : Fin 2) : R := ∑ q, pEntry p q * pEntry p' q

def f1Entry {R : Type} [Field R] (eta : R) (target : Fin 2 -> R) (p : Fin 2) : R :=
  -3 * eta * ∑ q, (-target q) * mEntry q p

lemma pEntry_eq_P (p q : Fin 2) : pEntry p q = Step2.P p q := by
  fin_cases p <;> fin_cases q <;> norm_num [pEntry, Step2.P]

lemma mEntry_eq_M (p p' : Fin 2) : mEntry p p' = Step2.M p p' := by
  simp only [mEntry, pEntry_eq_P]
  rfl

lemma f1Entry_eq_f1 (p : Fin 2) : f1Entry η y p = Step2.f1 η y p := by
  simp only [f1Entry, mEntry_eq_M]
  simp [Step2.f1, Step2.c0]

/-- The executable table of Gram entries used by the step-2 chain. -/
def gramEntry {R : Type} [Field R] (eta : R) (target : Fin 2 -> R) : GramQuery -> R
  | .emb c c' | .qq c c' | .kk c c' | .vv c c' => if c = c' then 1 else 0
  | .rd => 1
  | .qk _ _ | .rf0 _ | .b0v _ _ => 0
  | .rf1 p => -eta * ∑ p', mEntry p p' * (-target p')
  | .f0f1 p' p => mEntry p' p
  | .b1v p q => -eta * (f1Entry eta target p - target p)
      * ∑ p', (-target p') * pEntry p' q
  | .b1b0 p p' => (-target p') * (f1Entry eta target p - target p)

def queryTags : GramQuery -> Tag 2 2 2 × Tag 2 2 2
  | .emb c c' => (.emb c, .emb c')
  | .rd => (.rd, .rd)
  | .qq p p' => (.fq p, .fq p')
  | .kk p p' => (.fk p, .fk p')
  | .vv p p' => (.fv p, .fv p')
  | .qk p q => (.fq p, .fk q)
  | .rf0 p => (.rd, .fo 0 p)
  | .b0v p q => (.bo 0 p, .fv q)
  | .rf1 p => (.rd, .fo 1 p)
  | .f0f1 p' p => (.fo 0 p', .fo 1 p)
  | .b1v p q => (.bo 1 p, .fv q)
  | .b1b0 p p' => (.bo 1 p, .bo 0 p')

/-- The limit Gram agrees with the executable table on every entry read by the chain. -/
def GramTable : Prop := ∀ e, GT η y (queryTags e).1 (queryTags e).2 = gramEntry η y e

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

variable (h : GramTable η y)
include h

lemma gt_emb (c c' : Fin 2) : GT η y (Tag.emb c) (Tag.emb c') = if c = c' then 1 else 0 := by
  simpa [GramTable, queryTags, gramEntry] using h (.emb c c')
lemma gt_rd : GT η y Tag.rd Tag.rd = 1 := by simpa [GramTable, queryTags, gramEntry] using h .rd
lemma gt_qq (p p' : Fin 2) : GT η y (Tag.fq p) (Tag.fq p') = if p = p' then 1 else 0 := by
  simpa [GramTable, queryTags, gramEntry] using h (.qq p p')
lemma gt_kk (p p' : Fin 2) : GT η y (Tag.fk p) (Tag.fk p') = if p = p' then 1 else 0 := by
  simpa [GramTable, queryTags, gramEntry] using h (.kk p p')
lemma gt_vv (p p' : Fin 2) : GT η y (Tag.fv p) (Tag.fv p') = if p = p' then 1 else 0 := by
  simpa [GramTable, queryTags, gramEntry] using h (.vv p p')
lemma gt_qk (p q : Fin 2) : GT η y (Tag.fq p) (Tag.fk q) = 0 := by
  simpa [GramTable, queryTags, gramEntry] using h (.qk p q)
lemma gt_rf0 (p : Fin 2) : GT η y Tag.rd (Tag.fo 0 p) = 0 := by
  simpa [GramTable, queryTags, gramEntry] using h (.rf0 p)
lemma gt_b0v (p q : Fin 2) : GT η y (Tag.bo 0 p) (Tag.fv q) = 0 := by
  simpa [GramTable, queryTags, gramEntry] using h (.b0v p q)
lemma gt_rf1 (p : Fin 2) : GT η y Tag.rd (Tag.fo 1 p) = -η * ∑ p', mEntry p p' * (-y p') := by
  simpa [GramTable, queryTags, gramEntry] using h (.rf1 p)
lemma gt_f0f1 (p' p : Fin 2) : GT η y (Tag.fo 0 p') (Tag.fo 1 p) = mEntry p' p := by
  simpa [GramTable, queryTags, gramEntry] using h (.f0f1 p' p)
lemma gt_b1v (p q : Fin 2) : GT η y (Tag.bo 1 p) (Tag.fv q) =
    -η * Step2.c1 η y p * ∑ p', Step2.c0 y p' * pEntry p' q := by
  simpa [GramTable, queryTags, gramEntry, f1Entry_eq_f1, Step2.c0, Step2.c1] using h (.b1v p q)
lemma gt_b1b0 (p p' : Fin 2) : GT η y (Tag.bo 1 p) (Tag.bo 0 p') =
    Step2.c0 y p' * Step2.c1 η y p := by
  simpa [GramTable, queryTags, gramEntry, f1Entry_eq_f1, Step2.c0, Step2.c1] using h (.b1b0 p p')

lemma vb0 (p q : Fin 2) : GT η y (Tag.fv q) (Tag.bo 0 p) = 0 := (GT_symm _ _).trans (gt_b0v h p q)
lemma rf0' (p : Fin 2) : GT η y (Tag.fo 0 p) Tag.rd = 0 := (GT_symm _ _).trans (gt_rf0 h p)
lemma kq (p q : Fin 2) : GT η y (Tag.fk q) (Tag.fq p) = 0 := (GT_symm _ _).trans (gt_qk h p q)

theorem mm_gh (p q : Fin 2) : mm η y (Tag.gh p q) = if p = q then 1 else 0 := by
  rw [mm_eq_bil, pa_gh, pb_gh]
  simp only [hF, RE.bil_sum_left, RE.bil_sum_right, RE.bil_smul_left, RE.bil_smul_right, B_bs, gt_emb h]
  fin_cases p <;> fin_cases q <;> simp [xI]

theorem mm_sc0 (p q : Fin 2) : mm η y (Tag.sc 0 p q) = 0 := by
  rw [mm_eq_bil, pa_sc, pb_sc, sd0_Q, sd0_K, B_bs]
  exact gt_qk h p q

theorem mm_fm0 (p : Fin 2) : mm η y (Tag.fm 0 p) = 0 := by
  rw [mm_eq_bil, pa_fm, pb_fm, sd0_v, sd0_Y, B_bs]
  exact gt_rf0 h p

lemma c0_eq (p : Fin 2) : dlY y p (mm η y (Tag.fm 0 p)) = Step2.c0 y p := by
  rw [mm_fm0 h]
  simp [Step2.c0]

theorem mm_dp0 (p q : Fin 2) : mm η y (Tag.dp 0 p q) = 0 := by
  rw [mm_eq_bil, pa_dp, pb_dp, sd0_gA, sd0_V, B_bs]
  exact gt_b0v h p q

lemma dS0 (p q : Fin 2) : dSF (mm η y) 0 p q = 0 := by
  simp [dSF, mm_dp0 h]

lemma Q1 (p : Fin 2) : (sdF η (dlY y) (mm η y) 1).Q p = bs (Tag.fq p) := by
  rw [sd1_Q]
  simp only [sd0_gQ, dS0 h, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]

lemma K1 (p : Fin 2) : (sdF η (dlY y) (mm η y) 1).K p = bs (Tag.fk p) := by
  rw [sd1_K]
  simp only [sd0_gK, dS0 h, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]

theorem mm_sc1 (p q : Fin 2) : mm η y (Tag.sc 1 p q) = 0 := by
  rw [mm_eq_bil, pa_sc, pb_sc, Q1 h, K1 h, B_bs]
  exact gt_qk h p q

lemma pw0 (p q : Fin 2) : pw (mm η y) 0 p q = Step2.P p q := pw_eq_P _ 0 (mm_sc0 h) p q
lemma pw1 (p q : Fin 2) : pw (mm η y) 1 p q = Step2.P p q := pw_eq_P _ 1 (mm_sc1 h) p q

theorem mm_aa10 (p' p : Fin 2) : mm η y (Tag.aa 1 0 p' p) = Step2.M p' p := by
  rw [mm_eq_bil, pa_aa10, pb_aa10, sd0_A, sd1_A]
  simp only [sd1_V, sd0_gV, mm_gh h, pw0 h, pw1 h, sum_delta]
  bsimp
  simp only [gt_vv h, vb0 h, Step2.M, Fin.sum_univ_two]
  simp
  ring


lemma rf1' (p : Fin 2) : GT η y Tag.rd (Tag.fo 1 p) = -η * ∑ p', Step2.M p' p * Step2.c0 y p' := by
  rw [gt_rf1 h]
  simp only [mEntry_eq_M]
  congr 1
  exact Finset.sum_congr rfl fun p' _ => by
    rw [M_comm p p']
    rfl

theorem mm_fm1 (p : Fin 2) : mm η y (Tag.fm 1 p) = Step2.f1 η y p := by
  rw [mm_eq_bil, pa_fm, pb_fm, sd1_v, sd1_Y]
  simp only [sd0_Y, sd0_gy, c0_eq h, mm_aa10 h]
  bsimp
  simp only [gt_rd h, rf1' h p, gt_f0f1 h, mEntry_eq_M, rf0' h, Step2.f1, Fin.sum_univ_two]
  ring

lemma c1_eq (p : Fin 2) : dlY y p (mm η y (Tag.fm 1 p)) = Step2.c1 η y p := by
  rw [mm_fm1 h]
  rfl

theorem mm_yy10 (p' p : Fin 2) :
    mm η y (Tag.yy 1 0 p' p) = dlY y p' (mm η y (Tag.fm 0 p')) * dlY y p (mm η y (Tag.fm 1 p)) := by
  rw [mm_eq_bil, pa_yy10, pb_yy10, sd0_gy, sd1_gy, sd1_v]
  simp only [sd0_Y]
  bsimp
  simp [gt_rd h, gt_rf0 h]
  ring


theorem mm_dp1 (p q : Fin 2) : mm η y (Tag.dp 1 p q) = Step2.dP1 η y p q := by
  rw [mm_eq_bil, pa_dp, pb_dp, sd1_gA, sd1_V]
  simp only [sd0_A, sd0_gV, mm_gh h, mm_yy10 h, c0_eq h, c1_eq h, pw0 h, sum_delta]
  bsimp
  simp only [gt_b1v h, gt_b1b0 h, gt_vv h, vb0 h, pEntry_eq_P]
  simp only [Fin.sum_univ_two, Step2.dP1, Step2.g]
  fin_cases q <;> simp <;> ring

lemma dS1_eq (p q : Fin 2) : dSF (mm η y) 1 p q = Step2.dS1 η y p q := by
  simp only [dSF, pw1 h, mm_dp1 h]
  rfl

lemma Q2 (p : Fin 2) :
    (sdF η (dlY y) (mm η y) 2).Q p = bs (Tag.fq p) - η • ∑ q, Step2.dS1 η y p q • bs (Tag.fk q) := by
  rw [sd2_Q]
  simp only [mm_gh h, sd0_gQ, sd1_gQ, dS0 h, dS1_eq h, K1 h, zero_smul, Finset.sum_const_zero,
    smul_zero, zero_add, sum_delta]

lemma K2 (q : Fin 2) :
    (sdF η (dlY y) (mm η y) 2).K q = bs (Tag.fk q) - η • ∑ p, Step2.dS1 η y p q • bs (Tag.fq p) := by
  rw [sd2_K]
  simp only [mm_gh h, sd0_gK, sd1_gK, dS0 h, dS1_eq h, Q1 h, zero_smul, Finset.sum_const_zero,
    smul_zero, zero_add, sum_delta]

/-- **The step-2 score of the limit** is the closed form of `Step2`. -/
theorem mm_sc2 (p q : Fin 2) : mm η y (Tag.sc 2 p q) = Step2.score2 η y p q := by
  rw [mm_eq_bil, pa_sc, pb_sc, Q2 h, K2 h]
  bsimp
  simp only [gt_qk h, gt_qq h, gt_kk h, kq h]
  fin_cases p <;> fin_cases q <;> simp [Step2.score2] <;> ring

end TensorEngine.Programs.AttnNet.Ch

end
