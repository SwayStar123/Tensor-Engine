import TensorEngine.Proofs.Programs.UpdateMap
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fin.Tuple.Basic

open Finset

noncomputable section

namespace TensorEngine.Programs

/-- The increment after t steps, including decay of earlier increments. -/
def historyAccum (c : ℝ) (U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ)
    (t : ℕ) (g : Fin t → ℝ) : ℝ :=
  ∑ s : Fin t, c ^ (t - 1 - (s : ℕ)) * U s (fun r => g ⟨r, by omega⟩)

theorem historyAccum_zero (c : ℝ) (U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ) (g : Fin 0 → ℝ) :
    historyAccum c U 0 g = 0 := by simp [historyAccum]

theorem historyAccum_one (U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ) (t : ℕ) (g : Fin t → ℝ) :
    historyAccum 1 U t g = ∑ s : Fin t, U s (fun r => g ⟨r, by omega⟩) := by
  simp only [historyAccum, one_pow, one_mul]

theorem historyAccum_succ (c : ℝ) (U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ) (t : ℕ) (g : Fin (t + 1) → ℝ) :
    historyAccum c U (t + 1) g = c * historyAccum c U t (fun r => g r.castSucc) + U t g := by
  unfold historyAccum
  rw [Fin.sum_univ_castSucc, mul_sum]
  simp only [Fin.val_castSucc, Fin.val_last, Nat.add_sub_cancel, Nat.sub_self, pow_zero, one_mul]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  have := s.isLt
  have hp : (fun r : Fin (s + 1) => g (⟨r, by omega⟩ : Fin t).castSucc) =
      fun r : Fin (s + 1) => g ⟨r, by omega⟩ := funext fun r => congrArg g (Fin.ext rfl)
  rw [show t - (s : ℕ) = t - 1 - (s : ℕ) + 1 by omega, pow_succ, hp]
  ring

theorem norm_historyPrefix_le {t : ℕ} (s : Fin t) (p q : Fin t → ℝ) :
    ‖(fun r : Fin (s + 1) => p ⟨r, by omega⟩) - (fun r : Fin (s + 1) => q ⟨r, by omega⟩)‖ ≤ ‖p - q‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun r => ?_
  rw [Pi.sub_apply, ← Pi.sub_apply p q]
  exact norm_le_pi_norm (p - q) _

/-- Bounded Lipschitz increments remain bounded Lipschitz after finitely many steps. -/
theorem BddLip.accumulate {U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ} (h : BddLip U) (c : ℝ) (t : ℕ) :
    ∃ B L : ℝ, 0 ≤ B ∧ 0 ≤ L ∧ (∀ p, |historyAccum c U t p| ≤ B) ∧
      ∀ p q, |historyAccum c U t p - historyAccum c U t q| ≤ L * ‖p - q‖ := by
  choose B L hB hL using h
  let w (s : Fin t) : ℝ := c ^ (t - 1 - (s : ℕ))
  refine ⟨∑ s : Fin t, |w s| * |B s|, ∑ s : Fin t, |w s| * |L s|,
    sum_nonneg (fun _ _ => by positivity), sum_nonneg (fun _ _ => by positivity), ?_, ?_⟩
  · intro p
    unfold historyAccum
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left ((hB s _).trans (le_abs_self _)) (abs_nonneg _)
  · intro p q
    unfold historyAccum
    rw [← sum_sub_distrib, sum_mul]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => ?_)
    rw [← mul_sub, abs_mul, mul_assoc]
    refine mul_le_mul_of_nonneg_left ((hL s _ _).trans ?_) (abs_nonneg _)
    exact (mul_le_mul_of_nonneg_right (le_abs_self _) (norm_nonneg _)).trans
      (mul_le_mul_of_nonneg_left (norm_historyPrefix_le s p q) (abs_nonneg _))

/-- Summing selected contributions per step is at most P-Lipschitz. -/
theorem norm_historySum_le {t P K : ℕ} (a : Fin t → Fin P → Fin K) (g g' : Fin K → ℝ) :
    ‖(fun r => ∑ p, g (a r p)) - (fun r => ∑ p, g' (a r p))‖ ≤ P * ‖g - g'‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun r => ?_
  rw [Pi.sub_apply, ← sum_sub_distrib, Real.norm_eq_abs]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ p : Fin P, |g (a r p) - g' (a r p)|
      ≤ ∑ _p : Fin P, ‖g - g'‖ := sum_le_sum fun p _ => by
        rw [← Real.norm_eq_abs, ← Pi.sub_apply]
        exact norm_le_pi_norm (g - g') _
    _ = P * ‖g - g'‖ := by simp

/-- Bounded Lipschitz accumulation also applies to sums of gradient factors. -/
theorem BddLip.accumulate_sum {U : (s : ℕ) → (Fin (s + 1) → ℝ) → ℝ} (h : BddLip U) (c : ℝ)
    {t P K : ℕ} (a : Fin t → Fin P → Fin K) :
    ∃ B L : ℝ, 0 ≤ B ∧ 0 ≤ L ∧ (∀ g : Fin K → ℝ, |historyAccum c U t (fun r => ∑ p, g (a r p))| ≤ B) ∧
      ∀ g g' : Fin K → ℝ, |historyAccum c U t (fun r => ∑ p, g (a r p)) -
        historyAccum c U t (fun r => ∑ p, g' (a r p))| ≤ L * ‖g - g'‖ := by
  obtain ⟨B, L, hB0, hL0, hB, hL⟩ := h.accumulate c t
  refine ⟨B, L * P, hB0, by positivity, fun _ => hB _, fun g g' => ?_⟩
  rw [mul_assoc]
  exact (hL _ _).trans (mul_le_mul_of_nonneg_left (norm_historySum_le a g g') hL0)

/-- Feed a parameter group's projection of the coherent history to its update. -/
def historyStep {S A : Type*} (get : S → A) (step : (t : ℕ) → A → (Fin (t + 1) → A) → A)
    (t : ℕ) (state : S) (grad : Fin (t + 1) → S) : A :=
  step t (get state) (fun r => get (grad r))

theorem historyStep_apply {S A : Type*} (get : S → A) (step : (t : ℕ) → A → (Fin (t + 1) → A) → A)
    (t : ℕ) (s : S) (G : Fin (t + 1) → S) :
    historyStep get step t s G = step t (get s) (fun r => get (G r)) := rfl

/-- Close a history update around its gradient oracle. -/
def runWithHistory {S G : Type*} (step : (t : ℕ) → S → (Fin (t + 1) → G) → S) (grad : S → G)
    (init : S) : (t : ℕ) → S × (Fin t → G)
  | 0 => (init, Fin.elim0)
  | t + 1 =>
    let (prev, hist) := runWithHistory step grad init t
    let hist' := Fin.snoc hist (grad prev)
    (step t prev hist', hist')

/-- A trace with the same history updates is the closed-loop run. -/
theorem runWithHistory_eq {S G : Type*} {step : (t : ℕ) → S → (Fin (t + 1) → G) → S} {grad : S → G}
    (s : ℕ → S) {t : ℕ} (h : ∀ r < t, s (r + 1) = step r (s r) (fun u => grad (s u))) :
    runWithHistory step grad (s 0) t = (s t, fun r : Fin t => grad (s r)) := by
  induction t with
  | zero =>
    simp only [runWithHistory]
    congr 1
    funext r
    exact Fin.elim0 r
  | succ t ih =>
    rw [runWithHistory, ih (fun r hr => h r (hr.trans (Nat.lt_succ_self _)))]
    have hs : Fin.snoc (fun r : Fin t => grad (s r)) (grad (s t)) = fun r : Fin (t + 1) => grad (s r) := by
      funext r
      refine Fin.lastCases ?_ (fun u => ?_) r
      · rw [Fin.snoc_last, Fin.val_last]
      · rw [Fin.snoc_castSucc, Fin.val_castSucc]
    simp only [hs, h t (Nat.lt_succ_self _)]

/-- Unlike the closed loop, an open-loop matrix run reads an already supplied gradient stream. -/
def MatMap.run (F : MatMap) {n : ℕ} (W : Fin n → Fin n → ℝ) (G : ℕ → Fin n → Fin n → ℝ) :
    ℕ → Fin n → Fin n → ℝ
  | 0 => W
  | t + 1 => F n t (F.run W G t) (fun r => G r)

theorem MatMap.EntryForm.run_eq {F : MatMap} (a : F.EntryForm) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (G : ℕ → Fin n → Fin n → ℝ) (t : ℕ) (i j : Fin n) :
    F.run W G t i j = a.c ^ t * W i j + historyAccum a.c a.U t (fun r => G r i j) / Real.sqrt n := by
  induction t with
  | zero => simp [MatMap.run, historyAccum_zero]
  | succ t ih =>
    rw [MatMap.run, a.eq]
    change a.c * F.run W G t i j + _ = _
    rw [ih, historyAccum_succ, pow_succ]
    simp only [Fin.val_castSucc]
    ring

end TensorEngine.Programs
