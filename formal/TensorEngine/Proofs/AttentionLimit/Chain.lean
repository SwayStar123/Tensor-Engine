/- The moment chain of the step-2 attention limit (any S, any frozen token matrix x with token Gram G = x xᵀ, T = 2,
   squared loss), driven by the Gram entries it reads (`GramTable`, in three stages): every moment is the bilinear
   form of its two forms against the limit Gram table (`RE.mstar_eq_bil`), evaluated in program order down to the
   step-2 score `Step2G.score2` at G. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.FormsPl
import TensorEngine.Proofs.AttentionLimit.RowEval
import TensorEngine.Proofs.AttentionLimit.Step2Forms
import TensorEngine.Proofs.AttentionLimit.Step2G

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Ch

open Heads.Fz
open Step2G (P c0 g δ MG gG)

/-- Orthonormal frozen tokens H_p = u_p. -/
abbrev xI {S : ℕ} : Fin S → Fin S → ℝ := fun p c => if p = c then 1 else 0

lemma Gx_xI {S : ℕ} : Gx (xI : Fin S → Fin S → ℝ) = δ := by
  funext p p'
  simp [Gx, xI, δ]

lemma Gx_xRep : Gx Step2G.xRep = Step2G.GRep := by
  funext p q
  fin_cases p <;> fin_cases q <;> simp [Gx, Fin.sum_univ_two, Step2G.xRep, Step2G.GRep]

/-- The squared loss's derivative. -/
abbrev dlY {S : ℕ} (y : Fin S → ℝ) : Fin S → ℝ → ℝ := fun p f => f - y p

variable {S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ)

/-- The attention program of the step-2 setting. -/
abbrev sp2 : Spec (Tag S d 2) 4 := attnSpec x η (dlY y)

/-- The limit moments by tag. -/
abbrev mm : Tag S d 2 → ℝ := mstar (numbering S d 2) (sp2 x η y)

/-- The limit Gram table of the G-vars. -/
abbrev GT : Tag S d 2 → Tag S d 2 → ℝ := RE.Gt (numbering S d 2) (sp2 x η y)

/-- The Gram entries the chain reads. -/
inductive GramQuery (S d : ℕ) where
  | emb (c c' : Fin d)
  | rd
  | qq (p p' : Fin S)
  | kk (p p' : Fin S)
  | vv (p p' : Fin S)
  | qk (p q : Fin S)
  | rf0 (p : Fin S)
  | b0v (p q : Fin S)
  | rf1 (p : Fin S)
  | f0f1 (p' p : Fin S)
  | b1v (p q : Fin S)
  | b1b0 (p p' : Fin S)
  deriving DecidableEq, Repr

/-- The table of Gram entries read by the chain, at the token Gram G. -/
def gramEntry (G : Fin S → Fin S → ℝ) : GramQuery S d → ℝ
  | .emb c c' => if c = c' then 1 else 0
  | .qq p p' | .kk p p' | .vv p p' => G p p'
  | .rd => 1
  | .qk _ _ | .rf0 _ | .b0v _ _ => 0
  | .rf1 p => -η * ∑ p', MG G p' p * c0 y p'
  | .f0f1 p' p => MG G p' p
  | .b1v p q => -η * Step2G.c1 G η y p * gG G y q
  | .b1b0 p p' => c0 y p' * Step2G.c1 G η y p

def queryTags : GramQuery S d → Tag S d 2 × Tag S d 2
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

/-- The limit Gram agrees with the table at the token Gram on every entry read by the chain. -/
def GramTable : Prop := ∀ e, GT x η y (queryTags e).1 (queryTags e).2 = gramEntry η y (Gx x) e

/-- The step-0 entries of the table: the frozen inputs and the first uses of W_O. -/
structure Stage0 : Prop where
  emb : ∀ c c' : Fin d, GT x η y (Tag.emb c) (Tag.emb c') = if c = c' then 1 else 0
  rd : GT x η y Tag.rd Tag.rd = 1
  qq : ∀ p p' : Fin S, GT x η y (Tag.fq p) (Tag.fq p') = Gx x p p'
  kk : ∀ p p' : Fin S, GT x η y (Tag.fk p) (Tag.fk p') = Gx x p p'
  vv : ∀ p p' : Fin S, GT x η y (Tag.fv p) (Tag.fv p') = Gx x p p'
  qk : ∀ p q : Fin S, GT x η y (Tag.fq p) (Tag.fk q) = 0
  rf0 : ∀ p : Fin S, GT x η y Tag.rd (Tag.fo 0 p) = 0
  b0v : ∀ p q : Fin S, GT x η y (Tag.bo 0 p) (Tag.fv q) = 0

/-- The step-1 forward uses of W_O. -/
structure Stage1 : Prop where
  rf1 : ∀ p : Fin S, GT x η y Tag.rd (Tag.fo 1 p) = -η * ∑ p', MG (Gx x) p' p * c0 y p'
  f0f1 : ∀ p' p : Fin S, GT x η y (Tag.fo 0 p') (Tag.fo 1 p) = MG (Gx x) p' p

/-- The step-1 transposed uses of W_O. -/
structure Stage2 : Prop where
  b1v : ∀ p q : Fin S, GT x η y (Tag.bo 1 p) (Tag.fv q) = -η * Step2G.c1 (Gx x) η y p * gG (Gx x) y q
  b1b0 : ∀ p p' : Fin S, GT x η y (Tag.bo 1 p) (Tag.bo 0 p') = c0 y p' * Step2G.c1 (Gx x) η y p

/-- The three stages are the table. -/
theorem gramTable_of (h0 : Stage0 x η y) (h1 : Stage1 x η y) (h2 : Stage2 x η y) : GramTable x η y := by
  intro e
  cases e with
  | emb c c' => exact h0.emb c c'
  | rd => exact h0.rd
  | qq p p' => exact h0.qq p p'
  | kk p p' => exact h0.kk p p'
  | vv p p' => exact h0.vv p p'
  | qk p q => exact h0.qk p q
  | rf0 p => exact h0.rf0 p
  | b0v p q => exact h0.b0v p q
  | rf1 p => exact h1.rf1 p
  | f0f1 p' p => exact h1.f0f1 p' p
  | b1v p q => exact h2.b1v p q
  | b1b0 p p' => exact h2.b1b0 p p'

variable {x η y}

/-- Every moment is the bilinear form of its two forms against the Gram table. -/
theorem mm_eq_bil (a : Tag S d 2) :
    mm x η y a = RE.bil (numbering S d 2) (sp2 x η y) ((sp2 x η y).pa a (mm x η y)) ((sp2 x η y).pb a (mm x η y)) :=
  RE.mstar_eq_bil (attn_regular (fun p => Programs.GenX.lip_sub (y p)) x) (attn_wellOrdered x) a

/-! ### Plumbing: the forms of each tag, the Gram table, the weights -/

lemma Gt_symm {Tag : Type} [Fintype Tag] (N : Numbering Tag) {W : ℕ} (sp : Spec Tag W) (a b : Tag) :
    RE.Gt N sp a b = RE.Gt N sp b a := by
  unfold RE.Gt
  congr 1
  funext ζ
  exact mul_comm _ _

lemma GT_symm (a b : Tag S d 2) : GT x η y a b = GT x η y b a := Gt_symm _ _ a b

lemma B_bs (a b : Tag S d 2) :
    RE.bil (numbering S d 2) (sp2 x η y) (bs a) (bs b) = GT x η y a b := RE.bil_single a b

/-- Push the bilinear form through sums, scalars and differences down to the basis forms. -/
local macro "bsimp" : tactic =>
  `(tactic| simp only [RE.bil_add_left, RE.bil_add_right, RE.bil_sub_left, RE.bil_sub_right, RE.bil_smul_left,
    RE.bil_smul_right, RE.bil_sum_left, RE.bil_sum_right, RE.bil_zero_left, RE.bil_zero_right, B_bs])

section Forms

variable (m : Tag S d 2 → ℝ)

lemma pa_gh (p q : Fin S) : (sp2 x η y).pa (Tag.gh p q) m = hF x p := rfl
lemma pb_gh (p q : Fin S) : (sp2 x η y).pb (Tag.gh p q) m = hF x q := rfl
lemma pa_sc (t : Fin (2 + 1)) (p q : Fin S) : (sp2 x η y).pa (Tag.sc t p q) m = (sdF η (dlY y) m t).Q p := rfl
lemma pb_sc (t : Fin (2 + 1)) (p q : Fin S) : (sp2 x η y).pb (Tag.sc t p q) m = (sdF η (dlY y) m t).K q := rfl
lemma pa_fm (t : Fin (2 + 1)) (p : Fin S) : (sp2 x η y).pa (Tag.fm t p) m = (sdF η (dlY y) m t).v := rfl
lemma pb_fm (t : Fin (2 + 1)) (p : Fin S) : (sp2 x η y).pb (Tag.fm t p) m = (sdF η (dlY y) m t).Y p := rfl
lemma pa_dp (t : Fin (2 + 1)) (p q : Fin S) : (sp2 x η y).pa (Tag.dp t p q) m = (sdF η (dlY y) m t).gA p := rfl
lemma pb_dp (t : Fin (2 + 1)) (p q : Fin S) : (sp2 x η y).pb (Tag.dp t p q) m = (sdF η (dlY y) m t).V q := rfl

lemma pa_aa10 (p' p : Fin S) : (sp2 x η y).pa (Tag.aa 1 0 p' p) m = (sdF η (dlY y) m 0).A p' := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 0).A p' else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

lemma pb_aa10 (p' p : Fin S) : (sp2 x η y).pb (Tag.aa 1 0 p' p) m = (sdF η (dlY y) m 1).A p := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 1).A p else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

lemma pa_yy10 (p' p : Fin S) : (sp2 x η y).pa (Tag.yy 1 0 p' p) m = (sdF η (dlY y) m 0).gy p' := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 0).gy p' else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

lemma pb_yy10 (p' p : Fin S) : (sp2 x η y).pb (Tag.yy 1 0 p' p) m = (sdF η (dlY y) m 1).gy p := by
  show (if (0 : Fin (2 + 1)).val < (1 : Fin (2 + 1)).val then (sdF η (dlY y) m 1).gy p else 0) = _
  exact ite_eq_left_iff.2 fun h => (h (by decide)).elim

end Forms

/-- With vanishing scores the causal weights are those of the uniform window. -/
lemma pw_eq_P (m : Tag S d 2 → ℝ) (t : Fin (2 + 1)) (hz : ∀ p q, m (Tag.sc t p q) = 0) (p q : Fin S) :
    pw m t p q = P p q := by
  unfold pw
  have : (fun j => m (Tag.sc t p j)) = fun _ => (0 : ℝ) := funext (hz p)
  rw [this, causalSoftmaxRow_const]
  rfl

/-! ### The chain -/

variable (h0 : Stage0 x η y)
include h0

lemma vb0 (p q : Fin S) : GT x η y (Tag.fv q) (Tag.bo 0 p) = 0 := (GT_symm _ _).trans (h0.b0v p q)
lemma rf0' (p : Fin S) : GT x η y (Tag.fo 0 p) Tag.rd = 0 := (GT_symm _ _).trans (h0.rf0 p)
lemma kq (p q : Fin S) : GT x η y (Tag.fk q) (Tag.fq p) = 0 := (GT_symm _ _).trans (h0.qk p q)

theorem mm_gh (p q : Fin S) : mm x η y (Tag.gh p q) = Gx x p q := by
  rw [mm_eq_bil, pa_gh, pb_gh]
  simp only [hF, RE.bil_sum_left, RE.bil_sum_right, RE.bil_smul_left, RE.bil_smul_right, B_bs, h0.emb, mul_ite,
    mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true, Gx]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem mm_sc0 (p q : Fin S) : mm x η y (Tag.sc 0 p q) = 0 := by
  rw [mm_eq_bil, pa_sc, pb_sc, sd0_Q, sd0_K, B_bs]
  exact h0.qk p q

theorem mm_fm0 (p : Fin S) : mm x η y (Tag.fm 0 p) = 0 := by
  rw [mm_eq_bil, pa_fm, pb_fm, sd0_v, sd0_Y, B_bs]
  exact h0.rf0 p

lemma c0_eq (p : Fin S) : dlY y p (mm x η y (Tag.fm 0 p)) = Step2G.c0 y p := by
  rw [mm_fm0 h0]
  simp [Step2G.c0]

theorem mm_dp0 (p q : Fin S) : mm x η y (Tag.dp 0 p q) = 0 := by
  rw [mm_eq_bil, pa_dp, pb_dp, sd0_gA, sd0_V, B_bs]
  exact h0.b0v p q

lemma dS0 (p q : Fin S) : dSF (mm x η y) 0 p q = 0 := by
  simp [dSF, mm_dp0 h0]

lemma Q1 (p : Fin S) : (sdF η (dlY y) (mm x η y) 1).Q p = bs (Tag.fq p) := by
  rw [sd1_Q]
  simp only [sd0_gQ, dS0 h0, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]

lemma K1 (p : Fin S) : (sdF η (dlY y) (mm x η y) 1).K p = bs (Tag.fk p) := by
  rw [sd1_K]
  simp only [sd0_gK, dS0 h0, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]

theorem mm_sc1 (p q : Fin S) : mm x η y (Tag.sc 1 p q) = 0 := by
  rw [mm_eq_bil, pa_sc, pb_sc, Q1 h0, K1 h0, B_bs]
  exact h0.qk p q

lemma pw0 (p q : Fin S) : pw (mm x η y) 0 p q = P p q := pw_eq_P _ 0 (mm_sc0 h0) p q
lemma pw1 (p q : Fin S) : pw (mm x η y) 1 p q = P p q := pw_eq_P _ 1 (mm_sc1 h0) p q

theorem mm_aa10 (p' p : Fin S) : mm x η y (Tag.aa 1 0 p' p) = MG (Gx x) p' p := by
  rw [mm_eq_bil, pa_aa10, pb_aa10, sd0_A, sd1_A]
  simp only [sd1_V, sd0_gV, mm_gh h0, pw0 h0, pw1 h0]
  bsimp
  simp [h0.vv, vb0 h0, MG, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

variable (h1 : Stage1 x η y)
include h1

theorem mm_fm1 (p : Fin S) : mm x η y (Tag.fm 1 p) = Step2G.f1 (Gx x) η y p := by
  rw [mm_eq_bil, pa_fm, pb_fm, sd1_v, sd1_Y]
  simp only [sd0_Y, sd0_gy, c0_eq h0, mm_aa10 h0]
  bsimp
  simp only [h0.rd, h1.rf1 p, h1.f0f1, rf0' h0, Step2G.f1]
  simp only [mul_zero, mul_one, Finset.sum_const_zero, sub_zero, Finset.mul_sum]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

lemma c1_eq (p : Fin S) : dlY y p (mm x η y (Tag.fm 1 p)) = Step2G.c1 (Gx x) η y p := by
  rw [mm_fm1 h0 h1]
  rfl

theorem mm_yy10 (p' p : Fin S) : mm x η y (Tag.yy 1 0 p' p) = c0 y p' * Step2G.c1 (Gx x) η y p := by
  rw [mm_eq_bil, pa_yy10, pb_yy10, sd0_gy, sd1_gy, sd1_v]
  simp only [sd0_Y, c0_eq h0, c1_eq h0 h1]
  bsimp
  simp [h0.rd, h0.rf0]
  ring

variable (h2 : Stage2 x η y)
include h2

theorem mm_dp1 (p q : Fin S) : mm x η y (Tag.dp 1 p q) = Step2G.dP1 (Gx x) η y p q := by
  rw [mm_eq_bil, pa_dp, pb_dp, sd1_gA, sd1_V]
  simp only [sd0_A, sd0_gV, mm_gh h0, mm_yy10 h0 h1, pw0 h0]
  bsimp
  simp only [h2.b1v, h2.b1b0, h0.vv, vb0 h0, Step2G.dP1, mul_zero, Finset.sum_const_zero, sub_zero]
  have hA : ∑ a, c0 y a * Step2G.c1 (Gx x) η y p * ∑ b, P a b * Gx x b q
      = Step2G.c1 (Gx x) η y p * gG (Gx x) y q := by
    simp only [gG, g, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun _ _ => by rw [Gx_comm x b q]; ring
  have hB : ∑ a, Gx x a q * ∑ b, P b a * (c0 y b * Step2G.c1 (Gx x) η y p)
      = Step2G.c1 (Gx x) η y p * gG (Gx x) y q := by
    simp only [gG, g, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun _ _ => by rw [Gx_comm x a q]; ring
  rw [hA, hB]
  ring

lemma dS1_eq (p q : Fin S) : dSF (mm x η y) 1 p q = Step2G.dS1 (Gx x) η y p q := by
  simp only [dSF, pw1 h0, mm_dp1 h0 h1 h2]
  rfl

lemma Q2 (p : Fin S) : (sdF η (dlY y) (mm x η y) 2).Q p
    = bs (Tag.fq p) - η • ∑ p', Gx x p' p • ∑ q, Step2G.dS1 (Gx x) η y p' q • bs (Tag.fk q) := by
  rw [sd2_Q]
  simp only [mm_gh h0, sd0_gQ, sd1_gQ, dS0 h0, dS1_eq h0 h1 h2, K1 h0, zero_smul, Finset.sum_const_zero,
    smul_zero, zero_add]

lemma K2 (q : Fin S) : (sdF η (dlY y) (mm x η y) 2).K q
    = bs (Tag.fk q) - η • ∑ q', Gx x q' q • ∑ p, Step2G.dS1 (Gx x) η y p q' • bs (Tag.fq p) := by
  rw [sd2_K]
  simp only [mm_gh h0, sd0_gK, sd1_gK, dS0 h0, dS1_eq h0 h1 h2, Q1 h0, zero_smul, Finset.sum_const_zero,
    smul_zero, zero_add]

/-- **The step-2 score of the limit** is the closed form of `Step2G` at the token Gram. -/
theorem mm_sc2 (p q : Fin S) : mm x η y (Tag.sc 2 p q) = Step2G.score2 (Gx x) η y p q := by
  rw [mm_eq_bil, pa_sc, pb_sc, Q2 h0 h1 h2, K2 h0 h1 h2]
  bsimp
  simp [h0.qk, h0.qq, h0.kk, kq h0, Step2G.score2]
  have h1' : ∑ a, Gx x a p * ∑ b, Step2G.dS1 (Gx x) η y a b * Gx x b q
      = ∑ r, ∑ s, Gx x p r * Step2G.dS1 (Gx x) η y r s * Gx x s q := by
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun _ _ => by rw [Gx_comm x a p]; ring
  have h2' : ∑ a, Gx x a q * ∑ b, Step2G.dS1 (Gx x) η y b a * Gx x p b
      = ∑ r, ∑ s, Gx x p r * Step2G.dS1 (Gx x) η y r s * Gx x s q := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun a _ => by rw [Gx_comm x a q]; ring
  rw [h1', h2']
  ring

end TensorEngine.Programs.AttnNet.Ch

end
