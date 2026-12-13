/- Causality of the batch program (`AdamBatch/Defs.lean`): every row function at step t reads only the G-vars and
   events of earlier stages, the events read only earlier events, and so every input of the executed / ideal
   program is a function of the G-vars before it.

   Reading bounds (ω = d + 1, `sI t = ω + 3 t B` the first instruction of step t): hh_t, h1_(t,b), x1_(t,b) read u
   below `sI t` and z below 3 t B; v_t reads u below `sI t` and z below 3 t B; h2_(t,b), δh2_(t,b) read u below
   `fI t b + 1` and z below `eO t b + 1`. Event e reads the columns below ω + e and the events below e.
   Instruction k reads the columns below k and the events e with e + ω < k. -/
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

lemma x1_congr (u u' z z' : ℕ → ℝ) (t b : ℕ) (hu : ∀ i < sI c.B d t, u i = u' i)
    (hz : ∀ e < 3 * (t * c.B), z e = z' e) : x1 c u z t b = x1 c u' z' t b := by
  unfold x1
  rw [h1_congr u u' z z' t b hu hz]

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

lemma dd_congr (u u' z z' : ℕ → ℝ) (t b : ℕ) (hu : ∀ i < fI c.B d t b + 1, u i = u' i)
    (hz : ∀ e < eO c.B t b + 1, z e = z' e) : dd c u z t b = dd c u' z' t b := by
  unfold dd
  have hs : sI c.B d t ≤ fI c.B d t b := sI_le_fI t b
  rw [hz _ (by omega), vv_congr u u' z z' t (fun i hi => hu i (by omega))
      (fun e he => hz e (by unfold eO; omega)),
    h2_congr u u' z z' t b hu (fun e he => hz e (by unfold eF eO at *; omega))]

lemma phiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i)
    (hz : ∀ e, e + (d + 1) < k → z e = z' e) : phiRow c k u z = phiRow c k u' z' := by
  unfold phiRow
  have hdec := slot_decomp c.B ((k - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((k - (d + 1)) / 3)
  by_cases h0 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 0
  · rw [if_pos h0, if_pos h0]
    refine x1_congr u u' z z' _ _ (fun i hi => hu i (by unfold sI at hi; omega)) (fun e he => hz e (by omega))
  rw [if_neg h0, if_neg h0]
  by_cases h2 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 2
  · rw [if_pos h2, if_pos h2]
    refine dd_congr u u' z z' _ _ (fun i hi => hu i (by unfold fI at hi; omega))
      (fun e he => hz e (by unfold eO at he; omega))
  rw [if_neg h2, if_neg h2]

lemma psiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i)
    (hz : ∀ e, e + (d + 1) < k → z e = z' e) : psiRow c k u z = psiRow c k u' z' := by
  unfold psiRow
  have hdec := slot_decomp c.B ((k - (d + 1)) / 3)
  have hle := tOf_mul_le c.B ((k - (d + 1)) / 3)
  by_cases h1 : d + 1 ≤ k ∧ (k - (d + 1)) % 3 = 1
  · rw [if_pos h1, if_pos h1,
      vv_congr u u' z z' _ (fun i hi => hu i (by unfold sI at hi; omega)) (fun e he => hz e (by omega)),
      h2_congr u u' z z' _ _ (fun i hi => hu i (by unfold fI at hi; omega))
        (fun e he => hz e (by unfold eF at he; omega))]
  rw [if_neg h1, if_neg h1]

end Row

/-! ### Events -/

section Ideal

variable {c} (Fs Gs : OuterFns c.B)

lemma evIdeal_congr (u u' m m' z z' : ℕ → ℝ) (e : ℕ) (hu : ∀ b < d + 1 + e, u b = u' b)
    (hm : ∀ b < d + 1 + e + 1, m b = m' b) (hz : ∀ e' < e, z e' = z' e') :
    evIdeal c Fs Gs u m z e = evIdeal c Fs Gs u' m' z' e := by
  have hdec := slot_decomp c.B (e / 3)
  have hle := tOf_mul_le c.B (e / 3)
  have hbB := bOf_lt c.Bpos (e / 3)
  set t := tOf c.B (e / 3) with ht
  set b := bOf c.B (e / 3) with hb
  unfold evIdeal
  rw [← ht, ← hb]
  by_cases h0 : e % 3 = 0
  · rw [if_pos h0, if_pos h0]
    congr 1
    funext r
    have hrt := r.isLt
    have hr1 := tOf_lt (B := c.B) (p := r) hrt
    have hr2 := bOf_lt c.Bpos (r : ℕ)
    have hr3 := slot_decomp c.B r
    unfold histD
    exact dd_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold fI at hi; unfold tOf bOf at *; omega))
      (fun e' he' => hz e' (by unfold eO at he'; unfold tOf bOf at *; omega))
  rw [if_neg h0, if_neg h0]
  by_cases h1 : e % 3 = 1
  · rw [if_pos h1, if_pos h1, hm _ (by unfold oI; omega)]
  rw [if_neg h1, if_neg h1]
  congr 1
  funext r
  have hrt := r.isLt
  have hr1 := tOf_lt (B := c.B) (p := r) hrt
  have hr2 := bOf_lt c.Bpos (r : ℕ)
  have hr3 := slot_decomp c.B r
  unfold histX
  refine x1_congr _ _ _ _ _ _ (fun i hi => hu i (by unfold sI at hi; unfold tOf bOf at *; omega))
    (fun e' he' => hz e' (by unfold tOf at *; omega))

/-- Event e of an ideal row reads the row below ω + e and the moments below ω + e + 1 only. -/
lemma idealZ_congr (u u' m m' : ℕ → ℝ) :
    ∀ e, (∀ b < d + 1 + e, u b = u' b) → (∀ b < d + 1 + e + 1, m b = m' b) →
      idealZ c Fs Gs u m e = idealZ c Fs Gs u' m' e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro hu hm
  rw [idealZ_unfold, idealZ_unfold]
  refine evIdeal_congr Fs Gs _ _ _ _ _ _ e hu hm fun e' he => ?_
  rw [if_pos he, if_pos he, ih e' he (fun b hb => hu b (by omega)) (fun b hb => hm b (by omega))]

lemma idealZ_eq (u m : ℕ → ℝ) (e : ℕ) :
    idealZ c Fs Gs u m e = evIdeal c Fs Gs u m (idealZ c Fs Gs u m) e := by
  rw [idealZ_unfold]
  exact evIdeal_congr Fs Gs _ _ _ _ _ _ e (fun _ _ => rfl) (fun _ _ => rfl) fun e' he => by rw [if_pos he]

variable {Fs Gs} in
/-- The output event of slot (t, b) is the stored moment f_(t,b). -/
lemma idealZ_eO (u m : ℕ → ℝ) {t b : ℕ} (hb : b < c.B) :
    idealZ c Fs Gs u m (eO c.B t b) = m (oI c.B d t b) := by
  rw [idealZ_eq]
  unfold evIdeal
  rw [if_neg (by unfold eO; omega), if_pos (by unfold eO; omega),
    show eO c.B t b / 3 = t * c.B + b by unfold eO; omega, tOf_slot hb, bOf_slot hb]

end Ideal

end TensorEngine.Programs.AdamBatch
