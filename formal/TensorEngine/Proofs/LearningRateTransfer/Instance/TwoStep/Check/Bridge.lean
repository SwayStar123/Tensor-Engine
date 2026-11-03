import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Programs
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Sound
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Ledger

/-! The bridges of the two-step programs: the main part of every split of `Programs`, at the real values of its
prelude, computes the Lean integrand of its moment (`Tilt`, `Ledger`, `Window.Spec`) times the Gaussian density φ
(φ(x)φ(y) on the plane, y the main part's parameter after the prelude's outputs), the density the checker integrates
against. -/

open ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.TwoStep.Check

open TensorEngine.LearningRateTransfer.Instance.Window.Check TensorEngine.LearningRateTransfer.Instance.Window

/-- φ(x)φ(y) as the plane programs compute it (`program._pdf2`). -/
lemma pdf_mul_pdf (x y : ℝ) : gaussianPDFReal 0 1 x * gaussianPDFReal 0 1 y =
    (2 * Real.pi)⁻¹ * Real.exp (-((x ^ 2 + y ^ 2) * (1 / 2))) := by
  simp only [gaussianPDFReal, NNReal.coe_one, sub_zero, mul_one]
  rw [mul_mul_mul_comm, ← mul_inv, Real.mul_self_sqrt (by positivity), ← Real.exp_add]
  ring_nf

/-- Unfolds a split's real semantics at its output slots and the integrands, evaluates the numerals, writes divisions
as inverses (one instance of each), and closes each output's equation up to associativity and commutativity, or
by `ring_nf` where it needs distributivity (the first row's merged terms). -/
macro "bridgeSplit" sp:ident : tactic => `(tactic| (
  simp only [List.forall₂_cons, List.forall₂_nil_left_iff, and_true, $sp:ident, Split.args, pdf_mul_pdf]
  dsimp only [denote, Ops.run, Ops.step, Ops.slot, Slots.push, Slots.get, SlotTree.get, valOps, Nat.reduceAdd,
    Nat.reduceSub, Nat.reduceMul, Nat.reduceDiv, Nat.reduceBEq, Bool.cond_true, Bool.cond_false, Option.bind_some,
    Option.elim_some, List.length_cons, List.length_nil, List.map, List.cons_append, List.nil_append,
    List.append_nil, params]
  simp only [List.getD_cons_zero, List.getD_cons_succ, cInt, qInt, dInt, innerV, outerInt, rhoInt, s11Int, tauInt,
    epsInt, tiltW, tiltD, tiltB, tiltXi, tiltZeta, mixC, mixC2, rawV0, rowMu, rowJ, rowV, rowA, colK0Int, colKhInt,
    colMBInt, colMNInt, colGInt, colMean, colScale, colU1, rawOmega, finInt, mixG, mixM, mixGj, mixR,
    Fin.sum_univ_three, mixK, mixW, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons, d, gaussianPDFReal, NNReal.coe_one, sub_zero, mul_one]
  push_cast
  and_intros
  all_goals norm_num only
  all_goals simp only [div_eq_mul_inv, mul_inv, neg_mul, mul_neg]
  all_goals simp only [inv_eq_one_div]
  all_goals simp only [one_div]
  all_goals first | ac_rfl | ring_nf))

set_option maxRecDepth 10000

theorem computes_q (ρ : ℕ → ℝ) :
    Computes qSplit.main qSplit.outs (qSplit.args ρ []) [fun x => Real.tanh x ^ 2] :=
  forall₂_of_forall fun x => by bridgeSplit qSplit

theorem computes_beta (ρ : ℕ → ℝ) :
    Computes betaSplit.main betaSplit.outs (betaSplit.args ρ []) [fun x => d (Real.sqrt (ρ 0) * x) ^ 2] :=
  forall₂_of_forall fun x => by bridgeSplit betaSplit

theorem computes_chi (ρ : ℕ → ℝ) :
    Computes chiSplit.main chiSplit.outs (chiSplit.args ρ []) [fun x => Real.tanh (Real.sqrt (ρ 0) * x) ^ 2] :=
  forall₂_of_forall fun x => by bridgeSplit chiSplit

theorem computes_inner (ρ : ℕ → ℝ) : Computes innerSplit.main innerSplit.outs (innerSplit.args ρ [])
    [cInt (ρ 0) (ρ 1), qInt (ρ 0) (ρ 1), dInt (ρ 0) (ρ 1)] :=
  forall₂_of_forall fun x => by bridgeSplit innerSplit

set_option maxHeartbeats 1600000 in
theorem computes_row (ρ : ℕ → ℝ) : Computes rowSplit.main rowSplit.outs (rowSplit.args ρ [])
    [outerInt (ρ 0) (ρ 1) (ρ 2) (ρ 4) (rawV0 (ρ 1) (ρ 2) (ρ 3)), rhoInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4),
      s11Int (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4), tauInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4),
      epsInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4)] :=
  forall₂_of_forall fun x => by bridgeSplit rowSplit

theorem computes_col (ρ : ℕ → ℝ) : Computes2 colSplit.main colSplit.outs (fun y => colSplit.args ρ [y])
    [fun w => colK0Int (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
      fun w => colKhInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
      fun w => colMBInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
      fun w => colMNInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2,
      fun w => colGInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) w.1 w.2] :=
  forall₂_of_forall fun x => forall₂_of_forall fun y => by bridgeSplit colSplit

theorem computes_fin (ρ : ℕ → ℝ) : Computes2 finSplit.main finSplit.outs (fun y => finSplit.args ρ [y])
    [fun w => finInt (ρ 0) (ρ 1) (ρ 2) (ρ 3) (ρ 4) (ρ 5) (ρ 6) (ρ 7) (ρ 8) (ρ 9) (ρ 10) (ρ 11) (ρ 12) (ρ 13) w.1 w.2] :=
  forall₂_of_forall fun x => forall₂_of_forall fun y => by bridgeSplit finSplit

end TensorEngine.LearningRateTransfer.Instance.TwoStep.Check
