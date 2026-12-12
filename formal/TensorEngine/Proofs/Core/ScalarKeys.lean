/- A mask only removes pairs. For a finite score row, or a sink, a maximum
   supplies an exact unit exponential even if every other term underflows. -/
import Mathlib.Basic.Real.Basic
import TensorEngine.Core.ScalarKeys

namespace TensorEngine.Core.Scalar

def sees (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q k : Nat) : Guard → Prop
  | .causal => k ≤ q
  | .window n _ => k ≤ q ∧ q < k + size n
  | .blocks r => k < q / size r
  | .selected _ none => chosen q k
  | .selected _ (some r) => chosen q (k / size r)
  | .unknown => True

theorem row_witness {own : Bool} (g : Guard) (size : Nat → Nat) (chosen : Nat → Nat → Prop)
    (q keys : Nat) (pos : 0 < keys) (aligned : own → q < keys)
    (counts : ∀ n, g = .window n true → 0 < size n) (ok : g.nonempty own) :
    ∃ k < keys, sees size chosen q k g := by
  cases g with
  | causal => exact ⟨0, pos, Nat.zero_le _⟩
  | window n p =>
    obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp ok
    subst p
    have := counts n rfl
    exact ⟨q, aligned a, le_rfl, by omega⟩
  | _ => simp [Guard.nonempty] at ok

theorem window_cap (size : Nat → Nat) (chosen : Nat → Nat → Prop) (q k n : Nat)
    (p : Bool) (shown : sees size chosen q k (.window n p)) :
    q - k < size n ∧ q - (q - k) = k := by
  simp only [sees] at shown
  omega

private theorem sum_nn (xs : List ℝ) (nn : ∀ x ∈ xs, 0 ≤ x) : 0 ≤ xs.sum := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [List.sum_cons]
    exact add_nonneg (nn a (by simp)) (ih fun x h => nn x (List.mem_cons_of_mem a h))

theorem softmax_safe {masked empty sink : Bool} (weights : List ℝ)
    (nn : ∀ x ∈ weights, 0 ≤ x)
    (unit : (sink ∨ ¬masked ∨ ¬empty) → (1 : ℝ) ∈ weights)
    (safe : (rowFact sink masked empty).safe) : 0 < weights.sum := by
  have one := unit (by simpa [rowFact, rowSafe, or_assoc] using safe)
  clear safe unit
  induction weights with
  | nil => simp at one
  | cons a xs ih =>
    have tail := fun x hx => nn x (List.mem_cons_of_mem a hx)
    rw [List.sum_cons]
    rcases List.mem_cons.mp one with rfl | l
    · exact add_pos_of_pos_of_nonneg zero_lt_one (sum_nn xs tail)
    · exact add_pos_of_nonneg_of_pos (nn a (by simp)) (ih tail l)

theorem hidden_weight (denom : ℝ) : (0 : ℝ) / denom = 0 := zero_div _

end TensorEngine.Core.Scalar
