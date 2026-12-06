import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AttentionHeads.Exec3
import TensorEngine.Proofs.AttentionLimit.Outer

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open Programs.AttnNet (nMat n_ne_zero mul_mul_inv_n)

variable {H S d T : ℕ} {x : Fin S → Fin d → ℝ} {upd : Training} {dl : Fin S → ℝ → ℝ} {n : ℕ}
  {Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ}

/-- The successor of a step below T. -/
abbrev sc1 (t : Fin (T + 1)) (ht : t.val < T) : Fin (T + 1) := ⟨t.val + 1, by omega⟩

set_option maxHeartbeats 800000 in
/-- Extend the invariant using the gradient histories of the executed network. -/
theorem inv_succWith (t : Fin (T + 1)) (ht : t.val < T)
    (hI : ∀ r : Fin (t.val + 1), InvWith x upd dl Ws (stp (sc1 t ht) r)) :
    InvWith x upd dl Ws (sc1 t ht) := by
  let rt := stp (sc1 t ht)
  let W := fun r : Fin (t.val + 1) => exStWith x upd dl Ws (rt r).val
  have he (r : Fin (t.val + 1)) (i : Fin n) (c : Fin d) :
      n * gE dl (W r) x i c =
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gH p) i * x p c := by
    unfold gE
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by
      rw [bwd_H (hI r)]
      have := n_ne_zero i
      field_simp
      ring
  have hv (r : Fin (t.val + 1)) (i : Fin n) :
      n * gv dl (W r) x i =
        ∑ p, dl p (mtAWith x upd dl Ws (Tag.fm (rt r) p)) *
          evAWith x upd dl Ws (ytot (sdAWith x upd dl Ws (rt r)) p) i := by
    unfold gv
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by
      rw [fwd_F (hI r), fwd_Y (hI r)]
      exact mul_mul_inv_n (n_ne_zero i) _
  have hz (r : Fin (t.val + 1)) (k : Fin 3) (hd : Fin H) (i j : Fin n) :
      n * Real.sqrt n * gWZ dl k hd (W r) x i j * (1 / Real.sqrt n) =
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gZ k hd p) i *
          HtkWith x upd dl Ws (rt r) p j * (1 / Real.sqrt n) := by
    unfold gWZ
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun p _ => by
      rw [bwd_Z (hI r), fwd_H (hI r)]
      have hn := n_ne_zero i
      have hs := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
      field_simp
      ring
  have ho (r : Fin (t.val + 1)) (hd : Fin H) (i j : Fin n) :
      n * Real.sqrt n * gWO dl hd (W r) x i j * (1 / Real.sqrt n) =
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gy p) i *
          evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).A hd p) j * (1 / Real.sqrt n) := by
    unfold gWO
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun p _ => by
      rw [bwd_Y (hI r), fwd_A (hI r)]
      have hn := n_ne_zero i
      have hs := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 i.pos)
      field_simp
      ring
  have hh : InvWith x upd dl Ws t := hI (Fin.last t.val)
  refine ⟨fun i c => ?_, fun i => ?_, fun k hd i j => ?_, fun hd i j => ?_⟩
  · show (exStWith x upd dl Ws (t.val + 1)).E i c = _
    rw [exStWith]
    change upd.embedding.ent t.val ((exStWith x upd dl Ws t.val).E i c) (fun r => n * gE dl (W r) x i c) = _
    simp only [he]
    rw [hh.1]
    exact upd.embedding.unroll t.val _ (fun r =>
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gH p) i * x p c)
  · show (exStWith x upd dl Ws (t.val + 1)).v i = _
    rw [exStWith, evA_v]
    change upd.readout.ent t.val ((exStWith x upd dl Ws t.val).v i) (fun r => n * gv dl (W r) x i) = _
    simp only [hv]
    rw [hh.2.1, evA_v]
    exact upd.readout.unroll t.val _ (fun r =>
        ∑ p, dl p (mtAWith x upd dl Ws (Tag.fm (rt r) p)) *
          evAWith x upd dl Ws (ytot (sdAWith x upd dl Ws (rt r)) p) i)
  · show (exStWith x upd dl Ws (t.val + 1)).WZ k hd i j = _
    rw [exStWith]
    simp only [trainStep, LinearFilter.mat_apply]
    change upd.matrix.ent t.val ((exStWith x upd dl Ws t.val).WZ k hd i j)
      (fun r => n * Real.sqrt n * gWZ dl k hd (W r) x i j * (1 / Real.sqrt n)) = _
    simp only [hz]
    rw [hh.2.2.1]
    exact upd.matrix.unroll t.val _ (fun r =>
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gZ k hd p) i *
          HtkWith x upd dl Ws (rt r) p j * (1 / Real.sqrt n))
  · show (exStWith x upd dl Ws (t.val + 1)).WO hd i j = _
    rw [exStWith]
    simp only [trainStep, LinearFilter.mat_apply]
    change upd.matrix.ent t.val ((exStWith x upd dl Ws t.val).WO hd i j)
      (fun r => n * Real.sqrt n * gWO dl hd (W r) x i j * (1 / Real.sqrt n)) = _
    simp only [ho]
    rw [hh.2.2.2]
    exact upd.matrix.unroll t.val _ (fun r =>
        ∑ p, evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).gy p) i *
          evAWith x upd dl Ws ((sdAWith x upd dl Ws (rt r)).A hd p) j * (1 / Real.sqrt n))

/-- The outer-product invariant holds at every step. -/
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
    nF (exStWith x upd dl Ws t.val) x p = mtAWith x upd dl Ws (Tag.fm t p) :=
  fwd_F (inv_allWith t) p

/-- The executed scores of head hd. -/
theorem exec_scoreWith (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    nSc hd (exStWith x upd dl Ws t.val) x p q = mtAWith x upd dl Ws (Tag.sc hd t p q) :=
  fwd_Sc (inv_allWith t) hd p q

/-- The executed attention weights are the softmax of the score moments. -/
theorem exec_attnWith (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    nP hd (exStWith x upd dl Ws t.val) x p q = pw (mtAWith x upd dl Ws) t hd p q :=
  fwd_P (inv_allWith t) hd p q

/-- The executed gradient at the attention probabilities of head hd is the moment dP. -/
theorem exec_dPWith (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    bPm dl hd (exStWith x upd dl Ws t.val) x p q = mtAWith x upd dl Ws (Tag.dp hd t p q) :=
  bwd_Pm (inv_allWith t) hd p q

/-- The Gram moment of the trained embedding outputs at two steps r < t. -/
theorem exec_ghWith (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    (∑ i, nH (exStWith x upd dl Ws r.val) x p' i * nH (exStWith x upd dl Ws t.val) x p i) / n
      = mtAWith x upd dl Ws (Tag.gh t r p' p) := by
  rw [m_ghWith x upd dl Ws t r hr p' p]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [fwd_H (inv_allWith r), fwd_H (inv_allWith t)]


variable {η : ℝ}

theorem inv_all (t : Fin (T + 1)) : Inv x η dl Ws t := inv_allWith t

theorem exec_out (t : Fin (T + 1)) (p : Fin S) :
    nF (exSt x η dl Ws t.val) x p = mtA x η dl Ws (Tag.fm t p) := exec_outWith t p

theorem exec_score (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    nSc hd (exSt x η dl Ws t.val) x p q = mtA x η dl Ws (Tag.sc hd t p q) :=
  exec_scoreWith hd t p q

theorem exec_attn (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    nP hd (exSt x η dl Ws t.val) x p q = pw (mtA x η dl Ws) t hd p q :=
  exec_attnWith hd t p q

theorem exec_dP (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    bPm dl hd (exSt x η dl Ws t.val) x p q = mtA x η dl Ws (Tag.dp hd t p q) :=
  exec_dPWith hd t p q

theorem exec_gh (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    (∑ i, nH (exSt x η dl Ws r.val) x p' i * nH (exSt x η dl Ws t.val) x p i) / n
      = mtA x η dl Ws (Tag.gh t r p' p) := exec_ghWith t r hr p' p

end TensorEngine.Programs.Heads
