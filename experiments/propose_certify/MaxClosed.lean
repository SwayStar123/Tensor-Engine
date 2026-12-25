/- Prototype for the verified core (not yet in `formal/`): rows with at most one positive coefficient per row are
   closed under the pointwise max of two feasible points. On such rows the feasible set, if bounded above, has a
   greatest point, so every lexicographic order and every monotone criterion returns it
   (`docs/research/certified_autop.md`, T1). Mathlib-free, over the core's own `Form` / `Row` (`Core/Lp.lean`).
   Check: `cd formal/core && lake env lean ../../experiments/propose_certify/MaxClosed.lean`. -/
import TensorEngine.Core.Lp

namespace TensorEngine.Solver

/-- No entry has a positive coefficient. -/
def nonpositive (f : Form) : Bool := f.all fun e => decide (e.2 ≤ 0)

/-- At most one entry has a positive coefficient (two entries of one variable count twice: conservative). -/
def singlePositive : Form → Bool
  | [] => true
  | e :: f => if e.2 ≤ 0 then singlePositive f else nonpositive f

/-- The rows the scan accepts. -/
def maxClosed (rows : List Row) : Bool := rows.all fun r => singlePositive r.form

/-- The pointwise max of two points. -/
def pmax (x y : Nat → Rat) : Nat → Rat := fun i => max (x i) (y i)

theorem eval_cons (e : Nat × Rat) (f : Form) (x : Nat → Rat) : eval (e :: f) x = e.2 * x e.1 + eval f x := by
  simp [eval]

theorem mul_antitone (c a b : Rat) (hc : c ≤ 0) (h : a ≤ b) : c * b ≤ c * a := by
  have key := Rat.mul_le_mul_of_nonneg_left (c := -c) h (by grind)
  rw [Rat.neg_mul, Rat.neg_mul] at key
  grind

theorem eval_pmax_nonpositive_left (f : Form) (h : nonpositive f = true) (x y : Nat → Rat) :
    eval f (pmax x y) ≤ eval f x := by
  induction f with
  | nil => simp [eval]
  | cons e f ih =>
    simp only [nonpositive, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [eval_cons, eval_cons]
    have h1 := mul_antitone e.2 (x e.1) (pmax x y e.1) h.1 (by simp only [pmax]; grind)
    have h2 := ih (by simpa [nonpositive] using h.2)
    grind

theorem eval_pmax_nonpositive_right (f : Form) (h : nonpositive f = true) (x y : Nat → Rat) :
    eval f (pmax x y) ≤ eval f y := by
  induction f with
  | nil => simp [eval]
  | cons e f ih =>
    simp only [nonpositive, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at h
    rw [eval_cons, eval_cons]
    have h1 := mul_antitone e.2 (y e.1) (pmax x y e.1) h.1 (by simp only [pmax]; grind)
    have h2 := ih (by simpa [nonpositive] using h.2)
    grind

/-- A form with at most one positive coefficient is no larger at the pointwise max than at one of the two points. -/
theorem eval_pmax_le (f : Form) (h : singlePositive f = true) (x y : Nat → Rat) :
    eval f (pmax x y) ≤ eval f x ∨ eval f (pmax x y) ≤ eval f y := by
  induction f with
  | nil => simp [eval]
  | cons e f ih =>
    rw [eval_cons, eval_cons, eval_cons]
    by_cases hc : e.2 ≤ 0
    · simp only [singlePositive, hc, ite_true] at h
      have hx := mul_antitone e.2 (x e.1) (pmax x y e.1) hc (by simp only [pmax]; grind)
      have hy := mul_antitone e.2 (y e.1) (pmax x y e.1) hc (by simp only [pmax]; grind)
      rcases ih h with h2 | h2
      · left; grind
      · right; grind
    · simp only [singlePositive, hc, ite_false] at h
      have hx := eval_pmax_nonpositive_left f h x y
      have hy := eval_pmax_nonpositive_right f h x y
      rcases Rat.le_total (a := y e.1) (b := x e.1) with hxy | hxy
      · left
        have : pmax x y e.1 = x e.1 := by simp only [pmax]; grind
        rw [this]; grind
      · right
        have : pmax x y e.1 = y e.1 := by simp only [pmax]; grind
        rw [this]; grind

/-- Soundness of the scan: on accepted rows, the pointwise max of two feasible points is feasible. -/
theorem maxClosed_sound (rows : List Row) (h : maxClosed rows = true) (x y : Nat → Rat)
    (hx : ∀ r ∈ rows, eval r.form x ≤ r.bound) (hy : ∀ r ∈ rows, eval r.form y ≤ r.bound) :
    ∀ r ∈ rows, eval r.form (pmax x y) ≤ r.bound := by
  intro r hr
  have hs : singlePositive r.form = true := by
    simp only [maxClosed, List.all_eq_true] at h
    exact h r hr
  rcases eval_pmax_le r.form hs x y with h2 | h2
  · exact Rat.le_trans h2 (hx r hr)
  · exact Rat.le_trans h2 (hy r hr)

#print axioms maxClosed_sound

end TensorEngine.Solver
