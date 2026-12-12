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

/-- The measured exponential may underflow arbitrarily far, but stays
    nonnegative and is exactly one at zero. The shift is taken over finite logits. -/
theorem softmax_safe {masked empty sink : Bool} (xs : List ℝ)
    (visible : (sink ∨ ¬masked ∨ ¬empty) → xs ≠ [])
    (exp : ℝ → ℝ) (nn : ∀ t, 0 ≤ exp t) (unit : exp 0 = 1)
    (safe : (rowFact sink masked empty).safe) :
    ∃ m ∈ xs, (∀ x ∈ xs, x ≤ m) ∧ 0 < (xs.map (fun x => exp (x - m))).sum := by
  have ne := visible (by simpa [rowFact, rowSafe, or_assoc] using safe)
  let m := xs.max ne
  refine ⟨m, List.max_mem ne, ?_, ?_⟩
  · intro x hx
    exact List.le_max_of_mem hx
  have one : (1 : ℝ) ∈ xs.map (fun x => exp (x - m)) :=
    List.mem_map.mpr ⟨m, List.max_mem ne, by simp [unit]⟩
  have nonneg : ∀ t ∈ xs.map (fun x => exp (x - m)), 0 ≤ t := by
    intro t ht
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp ht
    exact nn _
  generalize xs.map (fun x => exp (x - m)) = weights at one nonneg ⊢
  induction weights with
  | nil => simp at one
  | cons a rest ih =>
    have tail := fun x hx => nonneg x (List.mem_cons_of_mem a hx)
    rw [List.sum_cons]
    rcases List.mem_cons.mp one with rfl | l
    · exact add_pos_of_pos_of_nonneg zero_lt_one (sum_nn rest tail)
    · exact add_pos_of_nonneg_of_pos (nonneg a (by simp)) (ih l tail)

theorem released_sound {xs : List Held} (h : resolve xs = .released) :
    ∀ x ∈ xs, x.action = .released := by
  dsimp only [resolve] at h
  split at h
  · contradiction
  · split at h
    · rename_i eq
      intro x hx
      by_contra bad
      have mem : x ∈ xs.filter (fun t => t.action != .released) := List.mem_filter.mpr ⟨hx, by
        cases e : x.action <;> first | rfl | exact False.elim (bad e)⟩
      rw [eq] at mem
      contradiction
    · contradiction
    · contradiction

end TensorEngine.Core.Scalar
