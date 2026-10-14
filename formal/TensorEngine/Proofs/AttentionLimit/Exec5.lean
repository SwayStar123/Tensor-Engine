/- The T-step program is T executed SGD steps (part 4): one executed step preserves the invariant, so for every
   t ≤ T the executed forward and backward passes are the program's forms and moments (`exec_*`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.Exec4

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} {x : Fin S → Fin d → ℝ} {η : ℝ} {dl : Fin S → ℝ → ℝ} {n : ℕ}
  {Ws : Idx (nMat (numbering S d T) 4) n → ℝ}

lemma n_ne_zero (i : Fin n) : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Nat.pos_iff_ne_zero.1 i.pos)

/-- The successor of a step below T. -/
abbrev sc1 (t : Fin (T + 1)) (ht : t.val < T) : Fin (T + 1) := ⟨t.val + 1, by omega⟩

lemma stp_succ_cast (t : Fin (T + 1)) (ht : t.val < T) (r : Fin t.val) :
    stp (sc1 t ht) (Fin.castSucc r) = stp t r := Fin.ext rfl

lemma stp_succ_last (t : Fin (T + 1)) (ht : t.val < T) : stp (sc1 t ht) (Fin.last t.val) = t := Fin.ext rfl

lemma mul_mul_inv_n (hn : (n : ℝ) ≠ 0) (a : ℝ) : (n : ℝ) * (a * (1 / (n : ℝ))) = a := by
  calc (n : ℝ) * (a * (1 / (n : ℝ))) = a * ((n : ℝ) * (1 / (n : ℝ))) := by ring
    _ = a := by rw [mul_one_div_cancel hn, mul_one]

/-- The arithmetic of one SGD update (learning rate η n, true gradient = 1/n times the scaled signal). -/
lemma step_arith {k : ℕ} (η : ℝ) (hn : (n : ℝ) ≠ 0) (w A r : ℝ) (b u : Fin k → ℝ) :
    (w - η * A) - η * n * ∑ p, ((1 / (n : ℝ) * b p) * u p * r) = w - η * (A + ∑ p, b p * u p * r) := by
  have h : (n : ℝ) * ∑ p, ((1 / (n : ℝ) * b p) * u p * r) = ∑ p, b p * u p * r := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun p _ => ?_
    calc (n : ℝ) * ((1 / (n : ℝ) * b p) * u p * r) = ((n : ℝ) * (1 / (n : ℝ))) * b p * u p * r := by ring
      _ = b p * u p * r := by rw [mul_one_div_cancel hn, one_mul]
  linear_combination (-η) * h

/-- One executed SGD step preserves the invariant. -/
theorem inv_succ (t : Fin (T + 1)) (ht : t.val < T) (hI : Inv x η dl Ws t) : Inv x η dl Ws (sc1 t ht) := by
  refine ⟨fun i => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_⟩
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) (Htok x η dl Ws)).v i = _
    rw [evA_v, Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    have h1 := hI.1 i
    rw [evA_v] at h1
    simp only [nStep]
    rw [h1]
    have e : (n : ℝ) * gv dl (exSt x η dl Ws t.val) (Htok x η dl Ws) i
        = ∑ p', dl p' (mtA x η dl Ws (Tag.fm t p')) * evA x η dl Ws ((sdA x η dl Ws t).Y p') i := by
      unfold gv
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [fwd_F hI, fwd_Y hI]
      exact mul_mul_inv_n hn _
    linear_combination (-η) * e
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) (Htok x η dl Ws)).WQ i j = _
    rw [Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    simp only [nStep]
    rw [hI.2.1 i j]
    have e : gWQ dl (exSt x η dl Ws t.val) (Htok x η dl Ws) i j
        = ∑ p, ((1 / (n : ℝ) * evA x η dl Ws ((sdA x η dl Ws t).gQ p) i) * Htok x η dl Ws p j * (1 / Real.sqrt n)) := by
      unfold gWQ
      exact Finset.sum_congr rfl fun p _ => by rw [bwd_Q hI]
    rw [e]
    exact step_arith η hn _ _ _ _ _
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) (Htok x η dl Ws)).WK i j = _
    rw [Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    simp only [nStep]
    rw [hI.2.2.1 i j]
    have e : gWK dl (exSt x η dl Ws t.val) (Htok x η dl Ws) i j
        = ∑ p, ((1 / (n : ℝ) * evA x η dl Ws ((sdA x η dl Ws t).gK p) i) * Htok x η dl Ws p j * (1 / Real.sqrt n)) := by
      unfold gWK
      exact Finset.sum_congr rfl fun p _ => by rw [bwd_K hI]
    rw [e]
    exact step_arith η hn _ _ _ _ _
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) (Htok x η dl Ws)).WV i j = _
    rw [Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    simp only [nStep]
    rw [hI.2.2.2.1 i j]
    have e : gWV dl (exSt x η dl Ws t.val) (Htok x η dl Ws) i j
        = ∑ p, ((1 / (n : ℝ) * evA x η dl Ws ((sdA x η dl Ws t).gV p) i) * Htok x η dl Ws p j * (1 / Real.sqrt n)) := by
      unfold gWV
      exact Finset.sum_congr rfl fun p _ => by rw [bwd_V hI]
    rw [e]
    exact step_arith η hn _ _ _ _ _
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) (Htok x η dl Ws)).WO i j = _
    rw [Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    simp only [nStep]
    rw [hI.2.2.2.2 i j]
    have e : gWO dl (exSt x η dl Ws t.val) (Htok x η dl Ws) i j
        = ∑ p, ((1 / (n : ℝ) * evA x η dl Ws ((sdA x η dl Ws t).gy p) i)
            * evA x η dl Ws ((sdA x η dl Ws t).A p) j * (1 / Real.sqrt n)) := by
      unfold gWO
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [bwd_Y hI, fwd_A hI]
    rw [e]
    exact step_arith η hn _ _ _ _ _

/-- The invariant holds at every step t ≤ T. -/
theorem inv_all (t : Fin (T + 1)) : Inv x η dl Ws t := by
  induction' hk : t.val with k ih generalizing t
  · exact inv_zero x η dl Ws t hk
  · have hkT : k < T := by have := t.isLt; omega
    have h0 := ih ⟨k, by omega⟩ rfl
    have h1 := inv_succ ⟨k, by omega⟩ hkT h0
    have : sc1 ⟨k, by omega⟩ hkT = t := Fin.ext hk.symm
    rwa [this] at h1

/-! ### Consequences: the executed network is the program -/

/-- The executed output at position p after t steps is the program moment f_tp. -/
theorem exec_out (t : Fin (T + 1)) (p : Fin S) :
    nF (exSt x η dl Ws t.val) (Htok x η dl Ws) p = mtA x η dl Ws (Tag.fm t p) :=
  fwd_F (inv_all t) p

/-- The executed scores. -/
theorem exec_score (t : Fin (T + 1)) (p q : Fin S) :
    nSc (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = mtA x η dl Ws (Tag.sc t p q) :=
  fwd_Sc (inv_all t) p q

/-- The executed attention weights are the softmax of the score moments. -/
theorem exec_attn (t : Fin (T + 1)) (p q : Fin S) :
    nP (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = pw (mtA x η dl Ws) t p q :=
  fwd_P (inv_all t) p q

end TensorEngine.Programs.AttnNet
