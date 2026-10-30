/- A zero input makes the syntactic `KinksOK` of the relu batch program fail: its first layer is identically 0, so the
   step relu'(h1) of a later sub-step has an atom of mass 1. This is about the proof device only: the atom sits under
   the coefficient wt(b) ⟨x_b, x_s⟩ = 0 in h1_s; the limit is expected to hold there (not proved). -/
import TensorEngine.Proofs.BatchLimit.Idx
import TensorEngine.Proofs.BatchLimit.ReluDefs
import TensorEngine.Proofs.Programs.NonSmooth.TrainEval

open MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open TensorEngine.Programs.GenX.NonSmooth

namespace Cfg

variable {c : Cfg}

/-- A sub-step of the first step on a zero input has h1 ≡ 0. -/
lemma eval_h1E_zero_input {a b : ℕ} (hb : c.cut b = 0) (h0 : ∀ j : Fin c.d, c.X (c.ex b) j = 0)
    (x : Fin (a + a) → ℝ) : (c.h1E a b).eval x = 0 := by
  have hr : ∀ r : Fin (c.cut b), False := fun r => by
    have := r.isLt
    omega
  rw [h1E]
  simp only [eval_sub2E, eval_smulE, eval_sumE, h0]
  rw [Finset.sum_eq_zero fun r _ => (hr r).elim]
  simp

/-- **A zero training or evaluation input makes `KinksOK` false.** With T ≥ 1 and X b = 0, the step node relu'(h1_b)
    of the instruction relu(h1_P) has an atom of mass 1. So a nonzero-input hypothesis is necessary for `KinksOK`
    (a proof-device condition); whether the limit needs it is not decided here. -/
theorem not_kinksOK_of_zero_input (hT : 0 < c.T) {b : ℕ} (hb : b < c.P) (h0 : ∀ j : Fin c.d, c.X b j = 0) :
    ¬ KinksOK c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE c.K := by
  intro hKO
  have hP := c.P_pos
  have hnb : c.P < c.nb := by
    unfold nb N
    nlinarith
  have hcut : c.cut c.P = c.P := by
    unfold cut
    rw [Nat.div_self hP, Nat.mul_one]
  have hex : c.ex b = b := Nat.mod_eq_of_lt hb
  have hN := hKO.1 (c.fIdx c.P) (c.fIdx_lt_K hnb)
  have h1 : c.o ≤ c.fIdx c.P ∧ c.posOf (c.fIdx c.P) = c.N := ⟨c.o_le_fIdx _, c.posOf_fIdx _⟩
  simp only [tPhiE, ite_eq_left h1, c.stepOf_fIdx] at hN
  have hN' := hN 0
  rw [h1E] at hN'
  have hb' : b < c.cut c.P := by omega
  have hset := (hN' 1 0 ⟨b, hb'⟩ 0 0 1).2
  have hb0 : c.cut b = 0 := by
    unfold cut
    rw [Nat.div_eq_of_lt hb, Nat.mul_zero]
  have hall : {ξ : Fin (c.fIdx c.P) → ℝ | (c.h1E (c.fIdx c.P) b).eval (limPt c.tMat c.tTr (fun _ => 1) c.tPhiE c.tPsiE
      c.K (c.fIdx c.P) ξ) = 0} = Set.univ := by
    ext ξ
    simp only [Set.mem_ofPred_eq, Set.mem_univ, iff_true]
    exact eval_h1E_zero_input hb0 (fun j => by rw [hex]; exact h0 j) _
  rw [hall, measure_univ] at hset
  exact one_ne_zero hset
