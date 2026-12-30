/- Causality of the batch program's first-layer and readout rows (`AdamBatch/Defs.lean`): every row function at step
   t reads only the G-vars and events of earlier stages. The events and the program's inputs read what the net's do
   (`NetBridge.lean`: `idealZ_congr`, `phiRow_congr`, `psiRow_congr`).

   Reading bounds (ω = d + 1, `sI t = ω + 3 t B` the first instruction of step t): hh_t, h1_(t,b) read u below `sI t`
   and z below 3 t B; v_t reads u below `sI t` and z below 3 t B; h2_(t,b) reads u below `fI t b + 1` and z below
   `eF t b + 1`. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Layout

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} (c : Cfg d)

/-! ### Unfolding equations -/

lemma hh_zero (u z : ℕ → ℝ) (j : Fin d) : hh c u z 0 j = u j := by rw [hh]

lemma hh_succ (u z : ℕ → ℝ) (t : ℕ) (j : Fin d) :
    hh c u z (t + 1) j = hh c u z t j - c.η * adS c (fun r : Fin (t + 1) =>
      (∑ b ∈ range c.B, d1 c u z r b * c.dact (h1of c (hh c u z r) b) * c.xs b j) / c.B) := by
  rw [hh]

lemma idealZ_unfold (Fs Gs : OuterFns c.B) (u m : ℕ → ℝ) (e : ℕ) :
    idealZ c Fs Gs u m e = evIdeal c Fs Gs u m (fun e' => if e' < e then idealZ c Fs Gs u m e' else 0) e := by
  rw [idealZ]
  simp only [dite_eq_ite]

/-! ### Row functions -/

section Row

variable {c}

lemma d1_congr (u u' z z' : ℕ → ℝ) (s b : ℕ) (hu : u (bI c.B d s b) = u' (bI c.B d s b))
    (hz : z (eB c.B s b) = z' (eB c.B s b)) : d1 c u z s b = d1 c u' z' s b := by
  unfold d1
  rw [hu, hz]

lemma hh_congr (u u' z z' : ℕ → ℝ) :
    ∀ t, (∀ i < sI c.B d t, u i = u' i) → (∀ e < 3 * (t * c.B), z e = z' e) → ∀ j, hh c u z t j = hh c u' z' t j := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz j
  cases t with
  | zero => rw [hh_zero, hh_zero]; exact hu j (by unfold sI; omega)
  | succ t =>
      have hr : ∀ r : Fin (t + 1), ∀ j, hh c u z r j = hh c u' z' r j := fun r =>
        ih r r.isLt (fun i hi => hu i (lt_of_lt_of_le hi (sI_mono (by have := r.isLt; omega))))
          (fun e he => hz e (lt_of_lt_of_le he (by have := slot_mono (B := c.B) (s := r) (t := t + 1) (by have := r.isLt; omega); omega)))
      rw [hh_succ, hh_succ, ih t (Nat.lt_succ_self t) (fun i hi => hu i (lt_of_lt_of_le hi (sI_mono (by omega))))
        (fun e he => hz e (lt_of_lt_of_le he (by have := slot_mono (B := c.B) (s := t) (t := t + 1) (by omega); omega))) j]
      congr 3
      funext r
      congr 1
      refine sum_congr rfl fun b hb => ?_
      have hbB : b < c.B := mem_range.1 hb
      have hrt := r.isLt
      have hlt := slot_lt (B := c.B) (r := r) (t := t + 1) (b := b) hrt hbB
      rw [d1_congr u u' z z' r b (hu _ (by unfold bI sI; omega)) (hz _ (by unfold eB; omega))]
      have : h1of c (hh c u z r) b = h1of c (hh c u' z' r) b := by
        unfold h1of
        exact sum_congr rfl fun j' _ => by rw [hr r j']
      rw [this]

lemma h1_congr (u u' z z' : ℕ → ℝ) (t b : ℕ) (hu : ∀ i < sI c.B d t, u i = u' i)
    (hz : ∀ e < 3 * (t * c.B), z e = z' e) : h1 c u z t b = h1 c u' z' t b := by
  unfold h1 h1of
  exact sum_congr rfl fun j _ => by rw [hh_congr u u' z z' t hu hz j]

lemma h2_congr (u u' z z' : ℕ → ℝ) (t b : ℕ) (hu : ∀ i < fI c.B d t b + 1, u i = u' i)
    (hz : ∀ e < eF c.B t b + 1, z e = z' e) : h2 c u z t b = h2 c u' z' t b := by
  unfold h2
  rw [hu _ (by omega), hz _ (by omega)]

lemma gV_congr (u u' z z' : ℕ → ℝ) (r : ℕ) (hu : ∀ i < sI c.B d (r + 1), u i = u' i)
    (hz : ∀ e < 3 * ((r + 1) * c.B), z e = z' e) : gV c u z r = gV c u' z' r := by
  unfold gV
  congr 1
  refine sum_congr rfl fun b hb => ?_
  have hbB : b < c.B := mem_range.1 hb
  have hlt := slot_lt (B := c.B) (r := r) (t := r + 1) (b := b) (by omega) hbB
  rw [hz _ (by unfold eO; omega), h2_congr u u' z z' r b (fun i hi => hu i (by unfold fI sI at *; omega))
    (fun e he => hz e (by unfold eF at *; omega))]

lemma vv_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < sI c.B d t, u i = u' i)
    (hz : ∀ e < 3 * (t * c.B), z e = z' e) : vv c u z t = vv c u' z' t := by
  unfold vv
  rw [hu d (by unfold sI; omega)]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  congr 1
  funext r
  have h1 := s.isLt
  have h2 := r.isLt
  have hm := slot_succ_le (B := c.B) (s := r) (t := t) (by omega)
  exact gV_congr u u' z z' r (fun i hi => hu i (lt_of_lt_of_le hi (by unfold sI; omega)))
    (fun e he => hz e (by omega))

end Row

end TensorEngine.Programs.AdamBatch
