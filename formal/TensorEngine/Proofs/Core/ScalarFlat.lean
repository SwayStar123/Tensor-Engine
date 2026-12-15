/- Exact values on constant pieces, including their endpoints. -/
import Mathlib.Tactic.NormNum
import TensorEngine.Core.Scalar

namespace TensorEngine.Core.Scalar

def plateau (fn : String) (x y : ℚ) : Prop :=
  (fn = "relu" ∧ x ≤ 0 ∧ y = 0) ∨
  (fn = "relu6" ∧ ((x ≤ 0 ∧ y = 0) ∨ (6 ≤ x ∧ y = 6))) ∨
  (fn = "hardsigmoid" ∧ ((x ≤ -3 ∧ y = 0) ∨ (3 ≤ x ∧ y = 1))) ∨
  (fn = "hardswish" ∧ x ≤ -3 ∧ y = 0)

theorem flat_sound (fn : String) (x y : ℚ) (ok : flat fn x = some y) : plateau fn x y := by
  unfold flat at ok
  split at ok <;> try contradiction
  all_goals split_ifs at ok <;> simp_all [plateau]

/-- Python supplies one exact point and each converted evaluation point, in order.
    Every returned entry equals the kernel at its corresponding point under its plateau laws. -/
theorem uniform_sound {fn : String} {xs ys : List ℚ} (f : ℚ → ℚ)
    (law : ∀ x y, plateau fn x y → f x = y) (ok : uniformValues fn xs = some ys) :
    xs.map f = ys := by
  unfold uniformValues at ok
  induction xs generalizing ys with
  | nil => simpa using ok
  | cons a xs ih =>
    cases h : flat fn a with
    | none => simp [List.mapM_cons, h] at ok
    | some b =>
      cases rest : xs.mapM (flat fn) with
      | none => simp [List.mapM_cons, h, rest] at ok
      | some zs =>
        simp [List.mapM_cons, h, rest] at ok
        rw [← ok, List.map_cons, law a b (flat_sound _ _ _ h), ih rest]

end TensorEngine.Core.Scalar
