/- Soundness of the box's raised lower corner (`Core/Box.lean`) in the scale meaning of `Proofs/Core/Meaning.lean`: a
   state `x + d`, its init part `x` attained at order `a` and its change `d` attained at order `b`, is of exactly order
   `corner true a (some b) = a ∨ b` where, on the rays on which the two tie, the change does not cancel the init part
   (`NORMALISER_NO_CANCELLATION`). Without the gate or an attained change the corner is the init order, the box the
   engine read before. -/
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
    (hb : b.wf = true) (hx : AtLeast A x a) (hx' : AtMost A x a) (hd : AtLeast A d b) (hd' : AtMost A d b)
    (tie : ∀ r : String → ℝ, (∀ i, 0 ≤ r i) → sval A r a = sval A r b → along r x =O[atTop] along r (x + d)) :
    AtLeast A (x + d) (corner true a (some b)) ∧ AtMost A (x + d) (corner true a (some b)) := by
  refine ⟨fun r hr => ?_, AtMost.add ha hb hx' hd'⟩
  have sum : along r (x + d) = along r x + along r d := rfl
  show (fun t : ℝ => t ^ sval A r (Scale.max a b)) =O[atTop] along r (x + d)
  rw [sval_max ha hb]
  rcases lt_trichotomy (sval A r a) (sval A r b) with h | h | h
  · rw [max_eq_right h.le, sum, add_comm]
    exact (hd r hr).trans ((hx' r hr).trans_isLittleO
      ((rpow_isLittleO_of_lt h).trans_isBigO (hd r hr))).right_isBigO_add'
  · rw [h, max_self, ← h]
    exact (hx r hr).trans (tie r hr h)
  · rw [max_eq_left h.le, sum]
    exact (hx r hr).trans ((hd' r hr).trans_isLittleO
      ((rpow_isLittleO_of_lt h).trans_isBigO (hx r hr))).right_isBigO_add'

end TensorEngine.Core.Box
