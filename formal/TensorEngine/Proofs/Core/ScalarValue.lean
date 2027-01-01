/- Exact values of the piecewise-rational activations, and sign sets avoiding intervals. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import TensorEngine.Core.Scalar

namespace TensorEngine.Core.Scalar

/-- torch's documented piecewise definitions (`ReLU`, `ReLU6`, `Hardsigmoid`, `Hardswish`). -/
def pieces (fn : String) (x y : ℚ) : Prop :=
  (fn = "relu" ∧ ((x ≤ 0 ∧ y = 0) ∨ (0 ≤ x ∧ y = x))) ∨
  (fn = "relu6" ∧ ((x ≤ 0 ∧ y = 0) ∨ (0 ≤ x ∧ x ≤ 6 ∧ y = x) ∨ (6 ≤ x ∧ y = 6))) ∨
  (fn = "hardsigmoid" ∧ ((x ≤ -3 ∧ y = 0) ∨ (-3 ≤ x ∧ x ≤ 3 ∧ y = x / 6 + 1 / 2) ∨ (3 ≤ x ∧ y = 1))) ∨
  (fn = "hardswish" ∧ ((x ≤ -3 ∧ y = 0) ∨ (-3 ≤ x ∧ x ≤ 3 ∧ y = x * (x + 3) / 6) ∨ (3 ≤ x ∧ y = x)))

private theorem relu6_cases (x : ℚ) :
    (x ≤ 0 ∧ relu6 x = 0) ∨ (0 ≤ x ∧ x ≤ 6 ∧ relu6 x = x) ∨ (6 ≤ x ∧ relu6 x = 6) := by
  unfold relu6
  rcases le_total x 0 with h | h
  · left; exact ⟨h, by rw [max_eq_right h]; norm_num⟩
  · rcases le_total x 6 with h' | h'
    · right; left; exact ⟨h, h', by rw [max_eq_left h, min_eq_left h']⟩
    · right; right; exact ⟨h', by rw [max_eq_left h, min_eq_right h']⟩

/-- Every returned value is the kernel's at its point, for any kernel obeying the piecewise laws. -/
theorem value_sound {fn : String} {x y : ℚ} (f : ℚ → ℚ) (law : ∀ x y, pieces fn x y → f x = y)
    (ok : value fn x = some y) : f x = y := by
  apply law
  unfold value at ok
  split at ok <;> (try contradiction) <;> simp only [Option.some.injEq] at ok <;> subst ok
  · left; refine ⟨rfl, ?_⟩
    rcases le_total x 0 with h | h
    · exact Or.inl ⟨h, max_eq_right h⟩
    · exact Or.inr ⟨h, max_eq_left h⟩
  · right; left; exact ⟨rfl, relu6_cases x⟩
  · right; right; left; refine ⟨rfl, ?_⟩
    rcases relu6_cases (x + 3) with ⟨h, e⟩ | ⟨h, h', e⟩ | ⟨h, e⟩ <;> rw [e]
    · exact Or.inl ⟨by linarith, by norm_num⟩
    · exact Or.inr (Or.inl ⟨by linarith, by linarith, by ring⟩)
    · exact Or.inr (Or.inr ⟨by linarith, by norm_num⟩)
  · right; right; right; refine ⟨rfl, ?_⟩
    rcases relu6_cases (x + 3) with ⟨h, e⟩ | ⟨h, h', e⟩ | ⟨h, e⟩ <;> rw [e]
    · exact Or.inl ⟨by linarith, by ring⟩
    · exact Or.inr (Or.inl ⟨by linarith, by linarith, by ring⟩)
    · exact Or.inr (Or.inr ⟨by linarith, by ring⟩)

/-- The signs' meaning for a real constant. -/
def Signs.Holds (s : Signs) (x : ℝ) : Prop := (s.pos → 0 < x) ∧ (s.nonneg → 0 ≤ x) ∧ (s.nonzero → x ≠ 0)

def Closed.Mem (I : Closed) (x : ℝ) : Prop := (∀ a, I.lo = some a → (a : ℝ) ≤ x) ∧ (∀ b, I.hi = some b → x ≤ b)

private theorem any_le {o : Option ℚ} {p : ℚ → Bool} (h : o.any p = true) : ∃ b, o = some b ∧ p b = true := by
  cases o with
  | none => simp at h
  | some b => exact ⟨b, rfl, h⟩

/-- A real constant with certified signs lies outside every interval they avoid. -/
theorem avoids_sound {s : Signs} {I : Closed} {x : ℝ} (ok : s.avoids I = true) (hs : s.Holds x) : ¬ I.Mem x := by
  rintro ⟨hlo, hhi⟩
  obtain ⟨hp, hn, hz⟩ := hs
  unfold Signs.avoids at ok
  split_ifs at ok with h1 h2 h3
  · obtain ⟨b, hb, hb0⟩ := any_le ok
    have hb0 : (b : ℝ) ≤ 0 := by exact_mod_cast of_decide_eq_true hb0
    have hx : 0 < x := by
      rcases Bool.or_eq_true _ _ ▸ h1 with h | h
      · exact hp h
      · simp only [Bool.and_eq_true] at h
        exact lt_of_le_of_ne (hn h.1) (Ne.symm (hz h.2))
    linarith [hhi b hb]
  · obtain ⟨b, hb, hb0⟩ := any_le ok
    have hb0 : (b : ℝ) < 0 := by exact_mod_cast of_decide_eq_true hb0
    linarith [hhi b hb, hn h2]
  · simp only [Bool.and_eq_true, beq_iff_eq] at ok
    exact hz h3 (le_antisymm (by simpa using hhi 0 ok.2) (by simpa using hlo 0 ok.1))

end TensorEngine.Core.Scalar
