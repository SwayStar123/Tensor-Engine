/- A mask only removes pairs. For a finite score row, or a sink, a maximum
   supplies an exact unit exponential even if every other term underflows. -/
import Mathlib.Algebra.Order.BigOperators.Group.List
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
    · exact add_pos_of_pos_of_nonneg zero_lt_one (List.sum_nonneg tail)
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

/-- If any surviving restriction might contain -infinity, an unresolved
    answer has to point to a masked input, not a zero-weight one. -/
def Representative (xs : List Held) (i : Nat) : Prop :=
  ∃ x ∈ xs, x.index = i ∧ (∀ y ∈ xs, y.masked → x.masked)

theorem representative {xs : List Held} {x} (hx : x ∈ xs) :
    Representative xs (((xs.find? (·.masked)).getD x).index) := by
  cases h : xs.find? (·.masked) with
  | none =>
    exact ⟨x, hx, rfl, fun y hy p => (List.find?_eq_none.mp h y hy p).elim⟩
  | some y =>
    exact ⟨y, List.mem_of_find?_eq_some h, rfl, fun _ _ _ => List.find?_some h⟩

def Resolves (xs : List Held) (answer : Result) : Prop :=
  let left := xs.filter (fun x => x.action != .released)
  match answer with
  | .released => ∀ x ∈ xs, x.action = .released
  | .pass i e => ∃ x, left = [x] ∧ x.index = i ∧
      ((x.action = .kept ∧ x.empty = e) ∨ (x.action = .narrowed ∧ e = true))
  | .lost i => Representative left i ∧ ∃ x ∈ left, x.action = .lost
  | .mixed i n => Representative left i ∧ left.length = n ∧ 2 ≤ n

theorem resolve_sound (xs : List Held) : Resolves xs (resolve xs) := by
  have release := @released_sound xs
  generalize eq : resolve xs = r
  cases r with
  | released => exact release eq
  | _ =>
    dsimp only [resolve] at eq
    dsimp only [Resolves]
    split at eq
    all_goals try contradiction
    all_goals try
      rename_i a ha
      obtain ⟨m, lost⟩ := List.mem_filter.mp (List.mem_of_head? ha)
      cases eq
      exact ⟨representative m, a, m, by cases e : a.action <;> simp [e] at lost <;> first | rfl | contradiction⟩
    all_goals
      rename_i no
      split at eq <;> try contradiction
    all_goals
      rename_i rest
      cases eq
      first
      | exact ⟨representative (by rw [rest]; simp), by simp [rest], by omega⟩
      | rw [rest] at no ⊢
        rename_i a
        refine ⟨a,rfl,rfl,?_⟩
        have m : a ∈ xs.filter (fun x => x.action != .released) := by rw [rest]; simp
        have live := (List.mem_filter.mp m).2
        cases e : a.action <;> simp [e] at live no ⊢ <;> try contradiction
        · intro wrong
          change false = true at wrong
          contradiction
        · exact Or.inr rfl

end TensorEngine.Core.Scalar
