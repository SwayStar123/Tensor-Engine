import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Programs
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Ledger

/-! The bridges of the two-step programs: the main part of every split of `Programs`, at the real values of its
prelude, computes the Lean integrand of its moment (`Tilt`, `Ledger`, `Window.Spec`) times the Gaussian density φ
(φ(x)φ(y) on the plane, y the main part's parameter after the prelude's outputs), the density the checker integrates
against. -/

open ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check TensorEngine.LearningRateTransfer.Instance.Window

/-- The real values of the prelude's outputs at parameters ρ (the prelude reads no variable: it runs at 0). -/
def Split.vals (sp : Split) (ρ : ℕ → ℝ) : List ℝ := sp.preOuts.map fun k => denote sp.pre k ρ 0

/-- The main part's output slots compute the integrands gs times φ, at the prelude's values at ρ. -/
def Split.Computes (sp : Split) (ρ : ℕ → ℝ) (gs : List (ℝ → ℝ)) : Prop :=
  Window.Check.Computes sp.main sp.outs (params (sp.vals ρ)) gs

/-- The plane form: at the prelude's values then y, the output slots compute g(x, y) φ(x) φ(y). -/
def Split.Computes2 (sp : Split) (ρ : ℕ → ℝ) (gs : List (ℝ × ℝ → ℝ)) : Prop :=
  List.Forall₂ (fun k (g : ℝ × ℝ → ℝ) => ∀ x y,
    denote sp.main k (params (sp.vals ρ ++ [y])) x = g (x, y) * (gaussianPDFReal 0 1 x * gaussianPDFReal 0 1 y))
    sp.outs gs

/-- Unfolds a split's real semantics at its output slots and the integrands, then normalises both sides. -/
macro "bridge" sp:ident : tactic => `(tactic| (
  simp only [List.forall₂_cons, List.forall₂_nil_left_iff, and_true, $sp:ident, Split.vals]
  dsimp only [denote, Ops.run, Ops.step, Ops.slot, Slots.push, Slots.get, SlotTree.get, valOps, Nat.reduceAdd,
    Nat.reduceSub, Nat.reduceMul, Nat.reduceDiv, Nat.reduceBEq, Bool.cond_true, Bool.cond_false, Option.bind_some,
    Option.elim_some, List.length_cons, List.length_nil, List.map, List.cons_append,
    List.nil_append, params]
  simp only [List.getD_cons_zero, List.getD_cons_succ, cInt, qInt, dInt, innerV, outerInt, rhoInt, s11Int, tauInt, epsInt, tiltW, tiltD, tiltB, tiltXi,
    tiltZeta, mixC, mixC2, rawV0, rowMu, rowJ, rowV, rowA, colK0Int, colKhInt, colMBInt, colMNInt, colGInt, colMean, colScale, colU1,
    rawOmega, finInt, mixG, mixM, mixGj, mixR, Fin.sum_univ_three, mixK, mixW,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, d,
    gaussianPDFReal, NNReal.coe_one, sub_zero, mul_one, div_eq_mul_inv, ← inv_pow]
  push_cast
  and_intros
  all_goals ring_nf))

set_option maxRecDepth 10000

theorem computes_q (ρ : ℕ → ℝ) : qSplit.Computes ρ [fun x => Real.tanh x ^ 2] :=
  forall₂_of_forall fun x => by bridge qSplit

theorem computes_beta (ρ : ℕ → ℝ) : betaSplit.Computes ρ [fun x => d (Real.sqrt (ρ 0) * x) ^ 2] :=
  forall₂_of_forall fun x => by bridge betaSplit

theorem computes_chi (ρ : ℕ → ℝ) : chiSplit.Computes ρ [fun x => Real.tanh (Real.sqrt (ρ 0) * x) ^ 2] :=
  forall₂_of_forall fun x => by bridge chiSplit

theorem computes_inner (ρ : ℕ → ℝ) :
    innerSplit.Computes ρ [cInt (ρ 0) (ρ 1), qInt (ρ 0) (ρ 1), dInt (ρ 0) (ρ 1)] :=
  forall₂_of_forall fun x => by bridge innerSplit

set_option maxHeartbeats 0 in
theorem computes_row (ρ : ℕ → ℝ) :
    rowSplit.Computes ρ [outerInt (ρ 0) (ρ 1) (ρ 2) (ρ 4) (rawV0 (ρ 1) (ρ 2) (ρ 3)),
      rhoInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4), s11Int (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4),
      tauInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4), epsInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4)] :=
  forall₂_of_forall fun x => by bridge rowSplit

set_option maxHeartbeats 0 in
theorem computes_col (ρ : ℕ → ℝ) :
    colSplit.Computes2 ρ
      [fun w => colK0Int (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
        fun w => colKhInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
        fun w => colMBInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
        fun w => colMNInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
        fun w => colGInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2] :=
  forall₂_of_forall fun x => forall₂_of_forall fun y => by bridge colSplit

set_option maxHeartbeats 0 in
theorem computes_fin (ρ : ℕ → ℝ) :
    finSplit.Computes2 ρ [fun w => finInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 5) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) (ρ 11)
      (ρ 12) (ρ 13) w.1 w.2] :=
  forall₂_of_forall fun x => forall₂_of_forall fun y => by bridge finSplit

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
