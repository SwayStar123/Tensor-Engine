/- Soundness of the box's raised lower corner (`Core/Box.lean`) in the scale meaning of `Proofs/Core/Meaning.lean`: a
   state `x + d`, its init part `x` of exactly order `a` and its change `d` at least order `b`, is at least of order
   `corner true a (some b) = a ∨ b` where, on the rays on which the change is not above the init order, it does not
   cancel the init part (the box's edge premise, `NORMALISER_NO_CANCELLATION` or N1). Not proved: the gate.
   `onset.rows_recur` (Python, planted) decides where `d`'s lower bound is read, which `UPDATE_INPUT_ALIGNMENT` and
   `ROW_MEMORY` state; the engine reads it off the sweep's attained change, stating `attained change not cancelled`
   where its unattained part is not shown below it. Without the gate or an attained change the corner is the init order.
   -/
import TensorEngine.Core.Box
import TensorEngine.Proofs.Core.Meaning

namespace TensorEngine.Core.Box

open Filter Asymptotics TensorEngine.Core.Scale

theorem corner_init {gate : Bool} {a : Scale} {b : Option Scale} (h : gate = false ∨ b = none) :
    corner gate a b = a := by
  rcases h with rfl | rfl
  · rfl
  · cases gate <;> rfl

theorem corner_sound {A : Finset String} {a b : Scale} {x d : (String → ℝ) → ℝ} (ha : a.wf = true)
    (hb : b.wf = true) (hx : AtLeast A x a) (hx' : AtMost A x a) (hd : AtLeast A d b)
    (kept : ∀ r : String → ℝ, (∀ i, 0 ≤ r i) → sval A r b ≤ sval A r a →
      along r x =O[atTop] along r (x + d)) :
    AtLeast A (x + d) (corner true a (some b)) := by
  intro r hr
  have sum : along r (x + d) = along r x + along r d := rfl
  show (fun t : ℝ => t ^ sval A r (Scale.max a b)) =O[atTop] along r (x + d)
  rw [sval_max ha hb]
  rcases lt_or_ge (sval A r a) (sval A r b) with h | h
  · rw [max_eq_right h.le, sum, add_comm]
    exact (hd r hr).trans ((hx' r hr).trans_isLittleO
      ((rpow_isLittleO_of_lt h).trans_isBigO (hd r hr))).right_isBigO_add'
  · rw [max_eq_left h]
    exact (hx r hr).trans (kept r hr h)

end TensorEngine.Core.Box
