/- Causality of the Adam MLP program (`Adam/Defs.lean`): every row function at step t reads only the G-vars and
   events of earlier stages, the events read only earlier events, and so every input of the executed / ideal
   program is a function of the G-vars before it.

   Reading bounds: x1_t reads u below `fI t` and z below 3t; h2_t, v_t, f_t below `oI t` and 3t + 1; δh2_t below
   `oI t` and 3t + 2. Event e reads the columns below e + 2 and the events below e. Instruction k reads the columns
   below k and the events e with e + 2 < k. -/
import TensorEngine.Proofs.Programs.Adam.Defs

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

variable (c : Cfg) [Plan c]

/-! ### Unfolding equations -/

lemma h1_zero (u z : ℕ → ℝ) : h1 c u z 0 = u 0 := by rw [h1]

lemma h1_succ (u z : ℕ → ℝ) (t : ℕ) :
    h1 c u z (t + 1) = uCarry c 1 (h1 c u z t) - c.η * uDir c t (fun r : Fin (t + 1) => d1 c u z r * c.dact (h1 c u z r)) := by
  rw [h1]

lemma execZ_unfold {n : ℕ} (A : Fin n → ℕ → ℝ) (e : ℕ) :
    execZ c A e = evExec c A (fun i e' => if e' < e then execZ c A e' i else 0) e := by
  simpa only [execZ, ite_apply, Pi.zero_apply] using GenX.events_unfold (fun A z => evExec c A (fun i b => z b i)) A e

/-! ### Row functions -/

section Row

variable {c}

lemma h1_congr (u u' z z' : ℕ → ℝ) :
    ∀ t, (∀ i < fI t, u i = u' i) → (∀ e < 3 * t, z e = z' e) → h1 c u z t = h1 c u' z' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz
  cases t with
  | zero => rw [h1_zero, h1_zero]; exact hu 0 (by unfold fI; omega)
  | succ t =>
      have hr : ∀ r : Fin (t + 1), h1 c u z r = h1 c u' z' r := fun r =>
        ih r r.isLt (fun i hi => hu i (by unfold fI at hi ⊢; omega))
          (fun e he => hz e (by have := r.isLt; omega))
      rw [h1_succ, h1_succ, ih t (Nat.lt_succ_self t) (fun i hi => hu i (by unfold fI at hi ⊢; omega))
        (fun e he => hz e (by omega))]
      congr 3
      funext r
      have := r.isLt
      unfold d1
      rw [hr r, hu _ (by unfold bI fI; omega), hz _ (by omega)]

lemma x1_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < fI t, u i = u' i) (hz : ∀ e < 3 * t, z e = z' e) :
    x1 c u z t = x1 c u' z' t := by
  unfold x1
  rw [h1_congr u u' z z' t hu hz]

lemma h2_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i) (hz : ∀ e < 3 * t + 1, z e = z' e) :
    h2 c u z t = h2 c u' z' t := by
  unfold h2
  rw [hu _ (by unfold fI oI; omega), hz _ (by omega)]

lemma vv_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < fI t, u i = u' i) (hz : ∀ e < 3 * t, z e = z' e) :
    vv c u z t = vv c u' z' t := by
  unfold vv
  rw [hu 1 (by unfold fI; omega)]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  apply congrArg (vCarry c (t - 1 - s))
  apply congrArg (vDir c s)
  funext r
  have h1 := s.isLt
  have h2 := r.isLt
  unfold gV
  rw [hz _ (by omega), h2_congr u u' z z' r (fun i hi => hu i (by unfold oI fI at *; omega))
    (fun e he => hz e (by omega))]

lemma dd_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i) (hz : ∀ e < 3 * t + 2, z e = z' e) :
    dd c u z t = dd c u' z' t := by
  unfold dd
  rw [hz _ (by omega), vv_congr u u' z z' t (fun i hi => hu i (by unfold oI fI at *; omega))
      (fun e he => hz e (by omega)),
    h2_congr u u' z z' t hu (fun e he => hz e (by omega))]

lemma phiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i) (hz : ∀ e, e + 2 < k → z e = z' e) :
    phiRow c k u z = phiRow c k u' z' := by
  unfold phiRow
  by_cases h0 : 2 ≤ k ∧ (k - 2) % 3 = 0
  · rw [if_pos h0, if_pos h0]
    exact x1_congr u u' z z' _ (fun i hi => hu i (by unfold fI at hi; omega)) (fun e he => hz e (by omega))
  rw [if_neg h0, if_neg h0]
  by_cases h2 : 2 ≤ k ∧ (k - 2) % 3 = 2
  · rw [if_pos h2, if_pos h2]
    exact dd_congr u u' z z' _ (fun i hi => hu i (by unfold oI at hi; omega)) (fun e he => hz e (by omega))
  rw [if_neg h2, if_neg h2]

lemma psiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i) (hz : ∀ e, e + 2 < k → z e = z' e) :
    psiRow c k u z = psiRow c k u' z' := by
  unfold psiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 3 = 1
  · rw [if_pos h1, if_pos h1,
      vv_congr u u' z z' _ (fun i hi => hu i (by unfold fI at hi; omega)) (fun e he => hz e (by omega)),
      h2_congr u u' z z' _ (fun i hi => hu i (by unfold oI at hi; omega)) (fun e he => hz e (by omega))]
  rw [if_neg h1, if_neg h1]

end Row

/-! ### Events -/

section Events

variable {c} {n : ℕ}

lemma qW_congr (A A' Z Z' : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ) (hA : ∀ l, ∀ b < 3 * s + 3, A l b = A' l b)
    (hZ : ∀ l, ∀ e < 3 * s + 2, Z l e = Z' l e) : qW c A Z i j s = qW c A' Z' i j s := by
  unfold qW
  congr 1
  funext r
  have := r.isLt
  rw [dd_congr _ _ _ _ _ (fun b hb => hA i b (by unfold oI at hb; omega)) (fun e he => hZ i e (by omega)),
    x1_congr _ _ _ _ _ (fun b hb => hA j b (by unfold fI at hb; omega)) (fun e he => hZ j e (by omega))]

lemma evExec_congr (A A' Z Z' : Fin n → ℕ → ℝ) (e : ℕ) (hA : ∀ l, ∀ b < e + 2, A l b = A' l b)
    (hZ : ∀ l, ∀ e' < e, Z l e' = Z' l e') : evExec c A Z e = evExec c A' Z' e := by
  funext i
  have hq : ∀ l m : Fin n, ∀ s : Fin (e / 3), qW c A Z l m s = qW c A' Z' l m s := fun l m s => by
    have := s.isLt
    have := Nat.div_mul_le_self e 3
    exact qW_congr A A' Z Z' l m s (fun l b hb => hA l b (by omega)) (fun l e' he => hZ l e' (by omega))
  unfold evExec
  have := Nat.div_mul_le_self e 3
  have := Nat.mod_add_div e 3
  by_cases h0 : e % 3 = 0
  · rw [if_pos h0, if_pos h0]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [hq]
    rw [x1_congr _ _ _ _ _ (fun b hb => hA j b (by unfold fI at hb; omega)) (fun e' he => hZ j e' (by omega))]
  rw [if_neg h0, if_neg h0]
  by_cases h1 : e % 3 = 1
  · rw [if_pos h1, if_pos h1]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [vv_congr _ _ _ _ _ (fun b hb => hA l b (by unfold fI at hb; omega)) (fun e' he => hZ l e' (by omega)),
      h2_congr _ _ _ _ _ (fun b hb => hA l b (by unfold oI at hb; omega)) (fun e' he => hZ l e' (by omega))]
  rw [if_neg h1, if_neg h1]
  congr 1
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [hq]
  rw [dd_congr _ _ _ _ _ (fun b hb => hA l b (by unfold oI at hb; omega)) (fun e' he => hZ l e' (by omega))]

/-- Event e of the executed program reads the columns below e + 2 only. -/
lemma execZ_congr (A A' : Fin n → ℕ → ℝ) :
    ∀ e, (∀ l, ∀ b < e + 2, A l b = A' l b) → execZ c A e = execZ c A' e := by
  intro e hA
  exact GenX.events_congr (ev := (fun A z => evExec c A (fun i b => z b i)))
    (R := fun e => ∀ l b, b < e + 2 → A l b = A' l b)
    (fun h hA l b hb => hA l b (by omega))
    (fun e z z' hA hZ => evExec_congr _ _ _ _ e hA fun l b hb => congrFun (hZ b hb) l) e hA

/-- The executed events in terms of the full event array. -/
lemma execZ_eq (A : Fin n → ℕ → ℝ) (e : ℕ) :
    execZ c A e = evExec c A (fun i e' => execZ c A e' i) e := by
  exact GenX.events_eq (ev := (fun A z => evExec c A (fun i b => z b i))) (p := A) e
    (fun z z' hZ => evExec_congr _ _ _ _ e (fun _ _ _ => rfl) fun l b hb => congrFun (hZ b hb) l)

end Events

section Ideal

variable {c} (Fs Gs : OuterFns)

lemma evIdeal_congr (u u' m m' z z' : ℕ → ℝ) (e : ℕ) (hu : ∀ b < e + 2, u b = u' b)
    (hm : ∀ b < e + 3, m b = m' b) (hz : ∀ e' < e, z e' = z' e') :
    evIdeal c Fs Gs u m z e = evIdeal c Fs Gs u' m' z' e := by
  unfold evIdeal
  have := Nat.div_mul_le_self e 3
  have := Nat.mod_add_div e 3
  by_cases h0 : e % 3 = 0
  · rw [if_pos h0, if_pos h0]
    congr 1
    funext r
    have := r.isLt
    exact dd_congr _ _ _ _ _ (fun b hb => hu b (by unfold oI at hb; omega)) (fun e' he => hz e' (by omega))
  rw [if_neg h0, if_neg h0]
  by_cases h1 : e % 3 = 1
  · rw [if_pos h1, if_pos h1, hm _ (by unfold oI; omega)]
  rw [if_neg h1, if_neg h1]
  congr 1
  funext r
  have := r.isLt
  exact x1_congr _ _ _ _ _ (fun b hb => hu b (by unfold fI at hb; omega)) (fun e' he => hz e' (by omega))

/-- Event e of an ideal row reads the row below e + 2 and the moments below e + 3 only. -/
lemma idealZ_congr (u u' m m' : ℕ → ℝ) :
    ∀ e, (∀ b < e + 2, u b = u' b) → (∀ b < e + 3, m b = m' b) →
      idealZ c Fs Gs u m e = idealZ c Fs Gs u' m' e := by
  intro j hu hm
  exact GenX.events_congr (ev := (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Fs Gs p.1 p.2)) (p := (u, m)) (q := (u', m'))
    (R := fun j => (∀ b < j + 2, u b = u' b) ∧ (∀ b, b < j + 3 → m b = m' b))
    (fun h ⟨hu, hm⟩ => ⟨fun b hb => hu b (by omega), fun b hb => hm b (by omega)⟩)
    (fun j z z' ⟨hu, hm⟩ hZ => evIdeal_congr Fs Gs _ _ _ _ _ _ j hu hm hZ) j ⟨hu, hm⟩

lemma idealZ_eq (u m : ℕ → ℝ) (e : ℕ) :
    idealZ c Fs Gs u m e = evIdeal c Fs Gs u m (idealZ c Fs Gs u m) e := by
  exact GenX.events_eq (ev := (fun (p : (ℕ → ℝ) × (ℕ → ℝ)) => evIdeal c Fs Gs p.1 p.2)) (p := (u, m)) e
    (fun z z' hZ => evIdeal_congr Fs Gs _ _ _ _ _ _ e (fun _ _ => rfl) (fun _ _ => rfl) hZ)

end Ideal

end TensorEngine.Programs.AdamMlp
