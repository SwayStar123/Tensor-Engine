import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionLimit.Exec4

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

open GenX

variable {S d T : ℕ} {x : Fin S → Fin d → ℝ} {upd : Training} {dl : Fin S → ℝ → ℝ} {n : ℕ}
  {Ws : Idx (nMat (numbering S d T) 4) n → ℝ}

/-- The successor of a step below T. -/
abbrev sc1 (t : Fin (T + 1)) (ht : t.val < T) : Fin (T + 1) := ⟨t.val + 1, by omega⟩

set_option maxHeartbeats 800000 in
/-- Extend the invariant using the gradient histories of the executed network. -/
theorem inv_succWith (t : Fin (T + 1)) (ht : t.val < T)
    (hI : ∀ r : Fin (t.val + 1), InvWith x upd dl Ws (stp (sc1 t ht) r)) :
    InvWith x upd dl Ws (sc1 t ht) := by
  let rt := stp (sc1 t ht)
  let W := fun r : Fin (t.val + 1) => exStWith x upd dl Ws (rt r).val
  have hv (r : Fin (t.val + 1)) (i : Fin n) :
      n * gv dl (W r) (HtokWith x upd dl Ws) i =
        ∑ p, dl p (mtAWith x upd dl Ws (Tag.fm (rt r) p)) *
          evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).Y p) i := by
    unfold gv
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by
      rw [fwd_F (hI r), fwd_Y (hI r)]
      exact mul_mul_inv_n (n_ne_zero i) _
  have hQ (r : Fin (t.val + 1)) (i j : Fin n) :
      n * Real.sqrt n * gWQ dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n) =
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gQ p) i *
          HtokWith x upd dl Ws p j * (1 / Real.sqrt n) := by
    unfold gWQ
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun p _ => by
      rw [bwd_Q (hI r)]
      have hn := n_ne_zero i
      have hs := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
      field_simp
      ring
  have hK (r : Fin (t.val + 1)) (i j : Fin n) :
      n * Real.sqrt n * gWK dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n) =
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gK p) i *
          HtokWith x upd dl Ws p j * (1 / Real.sqrt n) := by
    unfold gWK
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun p _ => by
      rw [bwd_K (hI r)]
      have hn := n_ne_zero i
      have hs := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
      field_simp
      ring
  have hV (r : Fin (t.val + 1)) (i j : Fin n) :
      n * Real.sqrt n * gWV dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n) =
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gV p) i *
          HtokWith x upd dl Ws p j * (1 / Real.sqrt n) := by
    unfold gWV
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun p _ => by
      rw [bwd_V (hI r)]
      have hn := n_ne_zero i
      have hs := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
      field_simp
      ring
  have hO (r : Fin (t.val + 1)) (i j : Fin n) :
      n * Real.sqrt n * gWO dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n) =
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gy p) i *
          evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).A p) j * (1 / Real.sqrt n) := by
    unfold gWO
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun p _ => by
      rw [bwd_Y (hI r), fwd_A (hI r)]
      have hn := n_ne_zero i
      have hs := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
      field_simp
      ring

  have hh : InvWith x upd dl Ws t := hI (Fin.last t.val)
  refine ⟨fun i => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_⟩
  · show (exStWith x upd dl Ws (t.val + 1)).v i = _
    rw [exStWith, evA_v]
    change upd.readout.ent t.val ((exStWith x upd dl Ws t.val).v i)
      (fun r => n * gv dl (W r) (HtokWith x upd dl Ws) i) = _
    simp only [hv]
    rw [hh.1, evA_v]
    exact upd.readout.unroll t.val _ (fun r =>
        ∑ p, dl p (mtAWith x upd dl Ws (Tag.fm (rt r) p)) *
          evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).Y p) i)
  · show (exStWith x upd dl Ws (t.val + 1)).WQ i j = _
    rw [exStWith]
    simp only [trainStep, LinearFilter.mat_apply]
    change upd.matrix.ent t.val ((exStWith x upd dl Ws t.val).WQ i j)
      (fun r => n * Real.sqrt n * gWQ dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n)) = _
    simp only [hQ]
    rw [hh.2.1]
    exact upd.matrix.unroll t.val _ (fun r =>
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gQ p) i *
          HtokWith x upd dl Ws p j * (1 / Real.sqrt n))
  · show (exStWith x upd dl Ws (t.val + 1)).WK i j = _
    rw [exStWith]
    simp only [trainStep, LinearFilter.mat_apply]
    change upd.matrix.ent t.val ((exStWith x upd dl Ws t.val).WK i j)
      (fun r => n * Real.sqrt n * gWK dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n)) = _
    simp only [hK]
    rw [hh.2.2.1]
    exact upd.matrix.unroll t.val _ (fun r =>
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gK p) i *
          HtokWith x upd dl Ws p j * (1 / Real.sqrt n))
  · show (exStWith x upd dl Ws (t.val + 1)).WV i j = _
    rw [exStWith]
    simp only [trainStep, LinearFilter.mat_apply]
    change upd.matrix.ent t.val ((exStWith x upd dl Ws t.val).WV i j)
      (fun r => n * Real.sqrt n * gWV dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n)) = _
    simp only [hV]
    rw [hh.2.2.2.1]
    exact upd.matrix.unroll t.val _ (fun r =>
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gV p) i *
          HtokWith x upd dl Ws p j * (1 / Real.sqrt n))
  · show (exStWith x upd dl Ws (t.val + 1)).WO i j = _
    rw [exStWith]
    simp only [trainStep, LinearFilter.mat_apply]
    change upd.matrix.ent t.val ((exStWith x upd dl Ws t.val).WO i j)
      (fun r => n * Real.sqrt n * gWO dl (W r) (HtokWith x upd dl Ws) i j * (1 / Real.sqrt n)) = _
    simp only [hO]
    rw [hh.2.2.2.2]
    exact upd.matrix.unroll t.val _ (fun r =>
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gy p) i *
          evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).A p) j * (1 / Real.sqrt n))

theorem inv_allWith (t : Fin (T + 1)) : InvWith x upd dl Ws t := by
  induction ht : t.val using Nat.strong_induction_on generalizing t with
  | h k ih =>
    cases k with
    | zero => exact inv_zeroWith x upd dl Ws t ht
    | succ k =>
      have hkT : k < T := by have := t.isLt; omega
      let tk : Fin (T + 1) := ⟨k, by omega⟩
      have e : t = sc1 tk hkT := Fin.ext ht
      rw [e]
      exact inv_succWith tk hkT fun r => ih r.val r.isLt _ rfl

/-! ### Consequences: the executed network is the program -/

/-- The executed output at position p after t steps is the program moment f_tp. -/
theorem exec_outWith (t : Fin (T + 1)) (p : Fin S) :
    nF (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p = mtAWith x upd dl Ws (Tag.fm t p) :=
  fwd_F (inv_allWith t) p

/-- The executed scores. -/
theorem exec_scoreWith (t : Fin (T + 1)) (p q : Fin S) :
    nSc (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q = mtAWith x upd dl Ws (Tag.sc t p q) :=
  fwd_Sc (inv_allWith t) p q

/-- The executed attention weights are the softmax of the score moments. -/
theorem exec_attnWith (t : Fin (T + 1)) (p q : Fin S) :
    nP (exStWith x upd dl Ws t.val) (HtokWith x upd dl Ws) p q = pw (mtAWith x upd dl Ws) t p q :=
  fwd_P (inv_allWith t) p q


variable {η : ℝ}

theorem inv_all (t : Fin (T + 1)) : Inv x η dl Ws t := inv_allWith t

/-- The executed output at position p after t steps is the program moment f_tp. -/
theorem exec_out (t : Fin (T + 1)) (p : Fin S) :
    nF (exSt x η dl Ws t.val) (Htok x η dl Ws) p = mtA x η dl Ws (Tag.fm t p) :=
  exec_outWith t p

/-- The executed scores. -/
theorem exec_score (t : Fin (T + 1)) (p q : Fin S) :
    nSc (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = mtA x η dl Ws (Tag.sc t p q) :=
  exec_scoreWith t p q

/-- The executed attention weights are the softmax of the score moments. -/
theorem exec_attn (t : Fin (T + 1)) (p q : Fin S) :
    nP (exSt x η dl Ws t.val) (Htok x η dl Ws) p q = pw (mtA x η dl Ws) t p q :=
  exec_attnWith t p q


end TensorEngine.Programs.AttnNet
