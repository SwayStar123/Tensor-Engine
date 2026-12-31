/- Soundness of the core's `injective selection` decision (`Core/Selection.lean`): a term it decides only moves its one
   input's entries, each move one edge of an injective action, and so composes to an injective position map; a slice's
   read is injective in its coordinate (`slice_index_injective`). -/
import TensorEngine.Core.Selection
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Selection

open Term

/-- A term `once` decides only moves its input 0's entries, by one-edge moves of injective actions. -/
theorem once_sound {t : Term.Term} (h : once t = true) :
    ∀ n ∈ t.nodes.toList, (∃ ls, n = .input 0 ls) ∨
      ∃ ls a b c, n = .move ls [(a, b, c)] ∧ injectiveAction c = true := by
  intro n hn
  have hm := List.all_eq_true.mp h n hn
  unfold movesOnce at hm
  split at hm
  · exact .inl ⟨_, rfl⟩
  · exact .inr ⟨_, _, _, _, rfl, hm⟩
  · simp at hm

/-- Applying the position maps `f a` of a term's moves one after another is injective where every move's is: what
    `once` decides, for any denotation of the actions that sends an injective action to an injective map. -/
theorem once_injective {α : Type} (f : Action → α → α) (as : List Action)
    (hf : ∀ a, injectiveAction a = true → Function.Injective (f a)) (h : as.all injectiveAction = true) :
    Function.Injective (as.foldr (fun a g => f a ∘ g) id) := by
  induction as with
  | nil => exact Function.injective_id
  | cons a as ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    exact (hf a h.1).comp (ih h.2)

private theorem natOf?_inj {a b : Int} {i : Nat} (ha : natOf? a = some i) (hb : natOf? b = some i) : a = b := by
  unfold natOf? at ha hb
  split at ha <;> split at hb <;> simp only [Option.some.injEq, reduceCtorEq] at ha hb
  rename_i h1 h2
  rw [← Int.toNat_of_nonneg h1, ← Int.toNat_of_nonneg h2, ha, hb]

/-- A slice of nonzero step reads distinct operand positions at distinct coordinates (`Action.index`). -/
theorem slice_index_injective {ext : Nat → Nat} {flip : Bool} {axes : List Nat} {o : Nat}
    {start stop step : Option Int} (h : injectiveAction (.slice o start stop step) = true) {x y : Nat}
    {r : List Nat} (hx : Action.index ext flip axes (.slice o start stop step) [x] = some r)
    (hy : Action.index ext flip axes (.slice o start stop step) [y] = some r) : x = y := by
  have hs : step.getD 1 ≠ 0 := by
    cases step <;> simp_all [injectiveAction]
  simp only [Action.index, List.headD_cons] at hx hy
  obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp hx
  obtain ⟨j, hj, e⟩ := Option.map_eq_some_iff.mp hy
  obtain rfl : j = i := by simpa using e
  have hxy : (x : Int) * step.getD 1 = (y : Int) * step.getD 1 := by
    have := natOf?_inj hi hj
    omega
  exact_mod_cast Int.eq_of_mul_eq_mul_right hs hxy

end TensorEngine.Core.Selection
