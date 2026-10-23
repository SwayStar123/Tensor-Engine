import TensorEngine.Proofs.NormAdam.Construction

open Finset
noncomputable section
namespace TensorEngine.Programs.NormAdamExec
open GenX
variable (c : Cfg)

lemma h1_zero (u z : ℕ → ℝ) : h1 c u z 0 = u 0 := by rw [h1]
lemma h1_succ (u z : ℕ → ℝ) (t : ℕ) :
    h1 c u z (t + 1) = h1 c u z t - c.η * adS c (fun r : Fin (t + 1) =>
      c.dact (h1 c u z r) * dA c u z r) := by
  rw [h1]
  unfold dA aa dx
  rfl
lemma execZ_unfold {n : ℕ} (A : Fin n → ℕ → ℝ) (e : ℕ) :
    execZ c A e = evExec c A (fun i e' => if e' < e then execZ c A e' i else 0) e := by
  rw [execZ]
  simp only [dite_eq_ite]

section Row
variable {c}
lemma h1_congr (u u' z z' : ℕ → ℝ) : ∀ t, (∀ i < muI t, u i = u' i) →
    (∀ e < 5 * t, z e = z' e) → h1 c u z t = h1 c u' z' t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro hu hz
    cases t with
    | zero => rw [h1_zero, h1_zero]; exact hu 0 (by unfold muI; omega)
    | succ t =>
      have hr : ∀ r : Fin (t + 1), h1 c u z r = h1 c u' z' r := fun r =>
        ih r r.isLt (fun i hi => hu i (by unfold muI at hi ⊢; omega))
          (fun e he => hz e (by have := r.isLt; omega))
      rw [h1_succ, h1_succ, ih t (Nat.lt_succ_self t) (fun i hi => hu i (by unfold muI at hi ⊢; omega))
        (fun e he => hz e (by omega))]
      congr 3
      funext r
      have := r.isLt
      unfold dA dx aa
      rw [hr r, hu _ (by unfold bI muI; omega)]
      have hz0 := hz (5 * (r : ℕ)) (by omega)
      have hz3 := hz (5 * (r : ℕ) + 3) (by omega)
      have hz4 := hz (5 * (r : ℕ) + 4) (by omega)
      simp only [hz0, hz3, hz4]
lemma aa_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < muI t, u i = u' i)
    (hz : ∀ e < 5 * t, z e = z' e) : aa c u z t = aa c u' z' t := by
  unfold aa; rw [h1_congr u u' z z' t hu hz]
lemma x1_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < fI t, u i = u' i)
    (hz : ∀ e < 5 * t + 1, z e = z' e) : x1 c u z t = x1 c u' z' t := by
  unfold x1; rw [aa_congr u u' z z' t (fun i hi => hu i (by unfold muI fI at *; omega)) (fun e he => hz e (by omega)), hz _ (by omega)]
lemma h2_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i)
    (hz : ∀ e < 5 * t + 2, z e = z' e) : h2 c u z t = h2 c u' z' t := by
  unfold h2; rw [hu _ (by unfold fI oI; omega), hz _ (by omega)]
lemma vv_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < fI t, u i = u' i)
    (hz : ∀ e < 5 * t + 2, z e = z' e) : vv c u z t = vv c u' z' t := by
  unfold vv; rw [hu 1 (by unfold fI; omega)]
  congr 2
  refine Finset.sum_congr rfl fun s _ => ?_
  congr 1; funext r
  have hs := s.isLt; have hr := r.isLt
  unfold gV
  rw [hz _ (by omega), h2_congr u u' z z' r (fun i hi => hu i (by unfold oI fI at *; omega))
    (fun e he => hz e (by omega))]
lemma dd_congr (u u' z z' : ℕ → ℝ) (t : ℕ) (hu : ∀ i < oI t, u i = u' i)
    (hz : ∀ e < 5 * t + 3, z e = z' e) : dd c u z t = dd c u' z' t := by
  unfold dd
  rw [hz _ (by omega), vv_congr u u' z z' t (fun i hi => hu i (by unfold oI fI at *; omega))
      (fun e he => hz e (by omega)), h2_congr u u' z z' t hu (fun e he => hz e (by omega))]
lemma phiRow_congr (k : ℕ) (u u' z z' : ℕ → ℝ) (hu : ∀ i < k, u i = u' i)
    (hz : ∀ e, e + 2 < k → z e = z' e) : phiRow c k u z = phiRow c k u' z' := by
  unfold phiRow
  by_cases h1 : 2 ≤ k ∧ (k - 2) % 5 = 1
  · rw [ite_eq_left h1, ite_eq_left h1]
    exact x1_congr u u' z z' _ (fun i hi => hu i (by unfold fI at hi; omega)) (fun e he => hz e (by omega))
  rw [ite_eq_right h1, ite_eq_right h1]
  by_cases h3 : 2 ≤ k ∧ (k - 2) % 5 = 3
  · rw [ite_eq_left h3, ite_eq_left h3]
    exact dd_congr u u' z z' _ (fun i hi => hu i (by unfold oI at hi; omega)) (fun e he => hz e (by omega))
  rw [ite_eq_right h3, ite_eq_right h3]
end Row

section Events
variable {c} {n : ℕ}
lemma qW_congr (A A' Z Z' : Fin n → ℕ → ℝ) (i j : Fin n) (s : ℕ)
    (hA : ∀ l, ∀ b < 5 * s + 5, A l b = A' l b) (hZ : ∀ l, ∀ e < 5 * s + 4, Z l e = Z' l e) :
    qW c A Z i j s = qW c A' Z' i j s := by
  unfold qW; congr 1; funext r
  have := r.isLt
  rw [dd_congr _ _ _ _ _ (fun b hb => hA i b (by unfold oI at hb; omega)) (fun e he => hZ i e (by omega)),
    x1_congr _ _ _ _ _ (fun b hb => hA j b (by unfold fI at hb; omega)) (fun e he => hZ j e (by omega))]
lemma evExec_congr (A A' Z Z' : Fin n → ℕ → ℝ) (e : ℕ)
    (hA : ∀ l, ∀ b < e + 2, A l b = A' l b) (hZ : ∀ l, ∀ e' < e, Z l e' = Z' l e') :
    evExec c A Z e = evExec c A' Z' e := by
  funext i
  have hq : ∀ l m : Fin n, ∀ s : Fin (e / 5), qW c A Z l m s = qW c A' Z' l m s := fun l m s => by
    have := s.isLt; have := Nat.div_mul_le_self e 5
    exact qW_congr A A' Z Z' l m s (fun l b hb => hA l b (by omega)) (fun l e' he => hZ l e' (by omega))
  unfold evExec
  have hd := Nat.div_mul_le_self e 5
  have hm := Nat.mod_add_div e 5
  by_cases h0 : e % 5 = 0
  · rw [ite_eq_left h0, ite_eq_left h0]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [aa_congr _ _ _ _ _ (fun b hb => hA j b (by unfold muI at hb; omega)) (fun e' he => hZ j e' (by omega))]
  rw [ite_eq_right h0, ite_eq_right h0]
  by_cases h1 : e % 5 = 1
  · rw [ite_eq_left h1, ite_eq_left h1]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [hq]
    rw [x1_congr _ _ _ _ _ (fun b hb => hA j b (by unfold fI at hb; omega)) (fun e' he => hZ j e' (by omega))]
  rw [ite_eq_right h1, ite_eq_right h1]
  by_cases h2 : e % 5 = 2
  · rw [ite_eq_left h2, ite_eq_left h2]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [vv_congr _ _ _ _ _ (fun b hb => hA l b (by unfold fI at hb; omega)) (fun e' he => hZ l e' (by omega)),
      h2_congr _ _ _ _ _ (fun b hb => hA l b (by unfold oI at hb; omega)) (fun e' he => hZ l e' (by omega))]
  rw [ite_eq_right h2, ite_eq_right h2]
  by_cases h3 : e % 5 = 3
  · rw [ite_eq_left h3, ite_eq_left h3]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    simp only [hq]
    rw [dd_congr _ _ _ _ _ (fun b hb => hA l b (by unfold oI at hb; omega)) (fun e' he => hZ l e' (by omega))]
  rw [ite_eq_right h3, ite_eq_right h3]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold dx
  rw [hA j _ (by unfold bI; omega), hZ j _ (by omega), aa_congr _ _ _ _ _
    (fun b hb => hA j b (by unfold muI at hb; omega)) (fun e' he => hZ j e' (by omega))]
lemma execZ_congr (A A' : Fin n → ℕ → ℝ) : ∀ e,
    (∀ l, ∀ b < e + 2, A l b = A' l b) → execZ c A e = execZ c A' e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
    intro hA
    rw [execZ_unfold, execZ_unfold]
    refine evExec_congr _ _ _ _ e hA fun l e' he => ?_
    rw [ite_eq_left he, ite_eq_left he, ih e' he fun l b hb => hA l b (by omega)]
lemma execZ_eq (A : Fin n → ℕ → ℝ) (e : ℕ) :
    execZ c A e = evExec c A (fun i e' => execZ c A e' i) e := by
  rw [execZ_unfold]
  exact evExec_congr _ _ _ _ e (fun _ _ _ => rfl) fun l e' he => by rw [ite_eq_left he]
end Events
end TensorEngine.Programs.NormAdamExec
