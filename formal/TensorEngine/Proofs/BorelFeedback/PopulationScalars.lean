-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Program

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

variable {M L : ℕ}

/-- Observe a coordinate preserved by each instruction of a finite fold. -/
private lemma fin_fold_preserves {α β : Type*} (get : α → β) (n : ℕ) :
    ∀ (f : α → Fin n → α), (∀ x i, get (f x i) = get x) →
      ∀ x, get (Fin.foldl n f x) = get x := by
  induction n with
  | zero =>
    intro _ _ _
    rfl
  | succ n ih =>
    intro f hf x
    rw [Fin.foldl_succ]
    exact (ih (fun y i => f y i.succ) (fun y i => hf y i.succ) (f x 0)).trans (hf x 0)

/-- A population scalar block only writes the coordinates scheduled in that block. -/
lemma popScalars_off_time (P : Program M L) {k : ℕ} (μ : Measure (Row k)) (t : Row L)
    (i : Fin L) (hi : P.time i ≠ k) : P.popScalars μ t i = t i := by
  unfold Program.popScalars
  apply fin_fold_preserves (fun x : Row L => x i)
  intro x j
  split_ifs with hj
  · by_cases hij : i = j
    · exact False.elim (hi (hij ▸ hj))
    · simp [Function.update_of_ne hij]
  · rfl

lemma population_scalar_future_zero (P : Program M L) (i : Fin L) (k : ℕ) (hi : k < P.time i) :
    (P.pop k).θ i = 0 := by
  induction k with
  | zero =>
    simp only [Program.pop]
    rw [popScalars_off_time _ _ _ _ hi.ne']
    rfl
  | succ k ih =>
    simp only [Program.pop]
    rw [popScalars_off_time _ _ _ _ hi.ne']
    exact ih ((Nat.lt_succ_self k).trans hi)

lemma population_scalar_preserved (P : Program M L) (i : Fin L) {j k : ℕ}
    (hij : P.time i ≤ j) (hjk : j ≤ k) : (P.pop k).θ i = (P.pop j).θ i := by
  induction k with
  | zero =>
    have hj : j = 0 := Nat.eq_zero_of_le_zero hjk
    subst j
    rfl
  | succ k ih =>
    by_cases hj : j = k+1
    · subst j
      rfl
    · have hle : j ≤ k := by omega
      simp only [Program.pop]
      rw [popScalars_off_time _ _ _ _ (by omega)]
      exact ih hle

/-- Pad the causally available parameters with zero, as in the population state. -/
def clipScalars (P : Program M L) (k : ℕ) (t : Row L) : Row L :=
  fun i => if P.time i ≤ k then t i else 0

lemma continuous_clipScalars (P : Program M L) (k : ℕ) : Continuous (clipScalars P k) := by
  refine continuous_pi fun i => ?_
  by_cases hi : P.time i ≤ k
  · simpa [clipScalars, hi] using (continuous_apply i : Continuous fun t : Row L => t i)
  · simpa [clipScalars, hi] using (continuous_const (y := (0:ℝ)) : Continuous fun _ : Row L => (0:ℝ))

lemma clipScalars_pop (P : Program M L) {j k : ℕ} (hjk : j ≤ k) :
    clipScalars P j (P.pop k).θ = (P.pop j).θ := by
  funext i
  unfold clipScalars
  split_ifs with hi
  · exact population_scalar_preserved P i hi hjk
  · exact (population_scalar_future_zero P i j (lt_of_not_ge hi)).symm

/-- Each executed input is frozen once and stored unchanged in all later population states. -/
lemma population_frozen_before (P : Program M L) {a k : ℕ} (ha : a < k) :
    (P.pop k).frozen a = P.freeze a := by
  induction k with
  | zero => exact (Nat.not_lt_zero _ ha).elim
  | succ k ih =>
    rcases Nat.lt_succ_iff_lt_or_eq.1 ha with h | rfl
    · simpa only [Program.pop, dite_eq_right (Nat.ne_of_lt h)] using ih h
    · simp [Program.pop] <;> rfl

end TensorEngine.BorelFeedback
