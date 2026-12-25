/- `MaxPlus.solve` (`Core/MaxPlus.lean`) returns values meeting every seed and edge row (`solve_holds`), below every
   other such values at every node (`solve_least`): the certificate's backward gradients (`Core/StepCoef.lean`, `sweep`)
   are the least the rebuilt rows allow. -/
import TensorEngine.Core.MaxPlus
import Mathlib.Algebra.Order.Ring.Rat

namespace TensorEngine.Core.MaxPlus

/-- `v` is at most `w` at every node. -/
def Below (v w : Values) : Prop := ∀ i, ole (v.at i) (w.at i) = true

theorem ole_trans {a b c : Option Rat} (h1 : ole a b = true) (h2 : ole b c = true) : ole a c = true := by
  cases a <;> cases b <;> cases c <;> simp_all [ole]
  exact le_trans h1 h2

theorem omax_le {a b c : Option Rat} (ha : ole a c = true) (hb : ole b c = true) : ole (omax a b) c = true := by
  unfold omax
  split <;> assumption

theorem sends_mono (e : Edge) {v w : Values} (h : Below v w) : ole (e.sends v) (e.sends w) = true := by
  have h := h e.src
  unfold Edge.sends
  cases hv : v.at e.src <;> cases hw : w.at e.src <;> simp_all [ole]

theorem at_set (v : Values) (j i : Nat) (x : Option Rat) :
    Values.at (v.set j x) i = if j = i ∧ j < v.length then x else v.at i := by
  unfold Values.at
  rw [List.getElem?_set]
  by_cases hji : j = i
  · by_cases hl : j < v.length
    · simp [hji, hji ▸ hl]
    · subst hji
      simp [hl]
  · simp [hji]

/-- The rows of `es` at `w`. -/
def Rows (es : List Edge) (w : Values) : Prop := ∀ e ∈ es, ole (e.sends w) (w.at e.dst) = true

theorem relax_below : ∀ (es : List Edge) (v w : Values), Below v w → Rows es w → Below (relax es v) w
  | [], _, _, h, _ => h
  | e :: es, v, w, h, hr => by
    have hrest : Rows es w := fun e' he' => hr e' (List.mem_cons_of_mem _ he')
    refine relax_below es (v.set e.dst (omax (v.at e.dst) (e.sends v))) w (fun i => ?_) hrest
    rw [at_set]
    split
    · next hi =>
      rw [← hi.1]
      exact omax_le (h e.dst) (ole_trans (sends_mono e h) (hr e List.mem_cons_self))
    · exact h i

theorem iterate_below (es : List Edge) (w : Values) (hr : Rows es w) :
    ∀ (n : Nat) (v : Values), Below v w → Below (iterate es n v) w
  | 0, _, h => h
  | n + 1, v, h => by
    unfold iterate
    simp only
    split
    · exact h
    · exact iterate_below es w hr n _ (relax_below es v w h hr)

theorem holds_rows {es : List Edge} {seeds w : Values} (h : holds es seeds w = true) : Below seeds w ∧ Rows es w := by
  unfold holds at h
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  refine ⟨fun i => ?_, h.2⟩
  by_cases hi : i < seeds.length
  · exact h.1 i hi
  · simp [Values.at, List.getElem?_eq_none (Nat.le_of_not_lt hi), ole]

/-- A solution meets every seed and every edge's row. -/
theorem solve_holds {es : List Edge} {seeds v : Values} (h : solve es seeds = some v) : holds es seeds v = true := by
  unfold solve at h
  simp only at h
  split at h
  · next hh => exact Option.some.inj h ▸ hh
  · exact absurd h (by simp)

/-- A solution is the least: at most any values meeting the seeds and the rows, at every node. -/
theorem solve_least {es : List Edge} {seeds v w : Values} (h : solve es seeds = some v)
    (hw : holds es seeds w = true) : Below v w := by
  unfold solve at h
  simp only at h
  split at h
  · rw [← Option.some.inj h]
    exact iterate_below es w (holds_rows hw).2 _ _ (holds_rows hw).1
  · exact absurd h (by simp)

end TensorEngine.Core.MaxPlus
