/- Fixed offsets and multipliers in the entry projection. The argument x is the
   entry at this same output coordinate; coefficients may depend on the layout. -/
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

def AffineEntry (f : ℝ → ℝ) : Prop := ∃ a b : ℝ, ∀ x, f x = a * x + b

noncomputable def applyBinary (fn : String) (x y : ℝ) : ℝ :=
  if fn == "add" then x + y else if fn == "sub" then x - y else if fn == "mul" then x * y else x / y

/-- On exact values, the operand not held fixed must be at the same coordinate
    and cannot be a divisor. Division is only used on a defined kernel path. -/
theorem affine_sound (labels : Array (List Nat)) (st : Array Entry) (i j : Nat)
    (fn : String) (binary : fn ≠ "identity") (v : Nat → ℝ → ℝ)
    (fixed : ∀ k, st[k]?.getD .other = .fixed → ∃ c, ∀ x, v k x = c)
    (affine : ∀ k, labels[k]? = labels[st.size]? → (st[k]?.getD .other).inPlace → AffineEntry (v k))
    (ok : (entry labels st ⟨.co fn, [i,j]⟩).inPlace) :
    AffineEntry (fun x => applyBinary fn (v i x) (v j x)) := by
  have eqFixed : ∀ t : Entry, (t == .fixed) → t = .fixed := by
    intro t
    cases t <;> intro h <;> try rfl
    all_goals change false = true at h
    all_goals cases h
  simp only [entry, List.getD_cons_zero, List.getD_cons_succ] at ok
  split at ok
  · contradiction
  split at ok
  · simp [binary] at *
  split at ok
  · rename_i h
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    obtain ⟨names, sides⟩ := h
    simp at names
    rcases sides with ⟨r,l,p⟩ | ⟨⟨ne,l⟩,r,p⟩
    · obtain ⟨c,hc⟩ := fixed j (eqFixed _ r)
      obtain ⟨a,b,ha⟩ := affine i (by simpa using l) p
      rcases names with rfl | rfl | rfl | rfl
      · exact ⟨a,b+c,fun x => by simp [applyBinary, ha, hc, add_assoc]⟩
      · exact ⟨a,b-c,fun x => by simp [applyBinary, ha, hc, sub_eq_add_neg, add_assoc]⟩
      · exact ⟨a*c,b*c,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
      · exact ⟨a/c,b/c,fun x => by
          simp [applyBinary, ha, hc, div_eq_mul_inv]
          ring⟩
    · obtain ⟨c,hc⟩ := fixed i (eqFixed _ l)
      obtain ⟨a,b,ha⟩ := affine j (by simpa using r) p
      rcases names with rfl | rfl | rfl | rfl
      · exact ⟨a,c+b,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
      · exact ⟨-a,c-b,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
      · exact ⟨c*a,c*b,fun x => by
          simp [applyBinary, ha, hc]
          ring⟩
      · contradiction
  · contradiction

end TensorEngine.Core.Scalar
