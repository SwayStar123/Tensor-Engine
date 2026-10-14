/- The T-step multi-head program is T executed SGD steps (part 3): one executed step (all weights, the embedding
   included) preserves the invariant, so for every t ≤ T the executed forward and backward passes are the program's
   forms and moments (`exec_*`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionHeads.Exec3
import TensorEngine.Proofs.AttentionLimit.Exec5

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads

open GenX
open Programs.AttnNet (nMat n_ne_zero step_arith mul_mul_inv_n)

variable {H S d T : ℕ} {x : Fin S → Fin d → ℝ} {η : ℝ} {dl : Fin S → ℝ → ℝ} {n : ℕ}
  {Ws : Idx (nMat (numbering H S d T) (4 * H)) n → ℝ}

/-- The successor of a step below T. -/
abbrev sc1 (t : Fin (T + 1)) (ht : t.val < T) : Fin (T + 1) := ⟨t.val + 1, by omega⟩

lemma stp_succ_cast (t : Fin (T + 1)) (ht : t.val < T) (r : Fin t.val) :
    stp (sc1 t ht) (Fin.castSucc r) = stp t r := Fin.ext rfl

lemma stp_succ_last (t : Fin (T + 1)) (ht : t.val < T) : stp (sc1 t ht) (Fin.last t.val) = t := Fin.ext rfl

/-- One executed SGD step preserves the invariant. -/
theorem inv_succ (t : Fin (T + 1)) (ht : t.val < T) (hI : Inv x η dl Ws t) : Inv x η dl Ws (sc1 t ht) := by
  refine ⟨fun i c => ?_, fun i => ?_, fun k hd i j => ?_, fun hd i j => ?_⟩
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) x).E i c = _
    rw [Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    simp only [nStep]
    rw [hI.1 i c]
    have e : gE dl (exSt x η dl Ws t.val) x i c
        = ∑ p, ((1 / (n : ℝ) * evA x η dl Ws ((sdA x η dl Ws t).gH p) i) * x p c) := by
      unfold gE
      exact Finset.sum_congr rfl fun p _ => by rw [bwd_H hI]
    rw [e]
    have := step_arith η hn (rwA x η dl Ws i ((numbering H S d T).idx (Tag.emb c)))
      (∑ r : Fin t.val, ∑ p' : Fin S, evA x η dl Ws ((sdA x η dl Ws (stp t r)).gH p') i * x p' c) 1
      (fun p => evA x η dl Ws ((sdA x η dl Ws t).gH p) i) (fun p => x p c)
    simp only [mul_one] at this
    exact this
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) x).v i = _
    rw [evA_v, Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    have h1 := hI.2.1 i
    rw [evA_v] at h1
    simp only [nStep]
    rw [h1]
    have e : (n : ℝ) * gv dl (exSt x η dl Ws t.val) x i
        = ∑ p', dl p' (mtA x η dl Ws (Tag.fm t p')) * evA x η dl Ws (ytot (sdA x η dl Ws t) p') i := by
      unfold gv
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [fwd_F hI, fwd_Y hI]
      exact mul_mul_inv_n hn _
    linear_combination (-η) * e
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) x).WZ k hd i j = _
    rw [Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    simp only [nStep]
    rw [hI.2.2.1 k hd i j]
    have e : gWZ dl k hd (exSt x η dl Ws t.val) x i j
        = ∑ p, ((1 / (n : ℝ) * evA x η dl Ws ((sdA x η dl Ws t).gZ k hd p) i) * Htk x η dl Ws t p j
            * (1 / Real.sqrt n)) := by
      unfold gWZ
      exact Finset.sum_congr rfl fun p _ => by rw [bwd_Z hI, fwd_H hI]
    rw [e]
    exact step_arith η hn _ _ _ _ _
  · have hn := n_ne_zero i
    show (nStep dl η (exSt x η dl Ws t.val) x).WO hd i j = _
    rw [Fin.sum_univ_castSucc]
    simp only [stp_succ_cast, stp_succ_last, Fin.val_last]
    simp only [nStep]
    rw [hI.2.2.2 hd i j]
    have e : gWO dl hd (exSt x η dl Ws t.val) x i j
        = ∑ p, ((1 / (n : ℝ) * evA x η dl Ws ((sdA x η dl Ws t).gy p) i)
            * evA x η dl Ws ((sdA x η dl Ws t).A hd p) j * (1 / Real.sqrt n)) := by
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
    nF (exSt x η dl Ws t.val) x p = mtA x η dl Ws (Tag.fm t p) :=
  fwd_F (inv_all t) p

/-- The executed scores of head hd. -/
theorem exec_score (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    nSc hd (exSt x η dl Ws t.val) x p q = mtA x η dl Ws (Tag.sc hd t p q) :=
  fwd_Sc (inv_all t) hd p q

/-- The executed attention weights are the softmax of the score moments. -/
theorem exec_attn (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    nP hd (exSt x η dl Ws t.val) x p q = pw (mtA x η dl Ws) t hd p q :=
  fwd_P (inv_all t) hd p q

/-- The executed gradient at the attention probabilities of head hd is the moment dP. -/
theorem exec_dP (hd : Fin H) (t : Fin (T + 1)) (p q : Fin S) :
    bPm dl hd (exSt x η dl Ws t.val) x p q = mtA x η dl Ws (Tag.dp hd t p q) :=
  bwd_Pm (inv_all t) hd p q

/-- The Gram moment of the trained embedding outputs at two steps r < t. -/
theorem exec_gh (t r : Fin (T + 1)) (hr : r.val < t.val) (p' p : Fin S) :
    (∑ i, nH (exSt x η dl Ws r.val) x p' i * nH (exSt x η dl Ws t.val) x p i) / n
      = mtA x η dl Ws (Tag.gh t r p' p) := by
  rw [m_gh x η dl Ws t r hr p' p]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [fwd_H (inv_all r), fwd_H (inv_all t)]

end TensorEngine.Programs.Heads
