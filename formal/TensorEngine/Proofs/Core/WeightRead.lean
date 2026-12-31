/- Soundness of the core's reading that a use's executed step reads its weight only through its decay
   (`Optim.readsWeight` false, which the spectral bands need): its parameter is frozen, or its descriptor is bound (the
   executed run is the model's `step`, `OptimBind`'s differential) without decay added to the gradient, and that step
   moves every weight from its decayed value by one direction of the gradient and state alone. The tie between that
   model and the executed optimizer is `OptimBind`'s one-point witness (one seeded four-step run, floats): a residual,
   not a theorem. -/
import TensorEngine.Core.OptimBind

namespace TensorEngine.Core.Optim

open TensorEngine.Rules Cert

theorem readsWeight_sound {c : Cert} {g : GOp} {p : String} (hp : g.param = some p)
    (h : readsWeight c g = false) : g.trainable = false ∨ (unboundXf c p = none ∧ coupled c p = false) := by
  unfold readsWeight at h
  rw [hp] at h
  cases ht : g.trainable <;> cases hu : unboundXf c p <;> cases hc : coupled c p <;> simp_all

/-- Without decay added to the gradient, the model step's direction and next state are its gradient's and state's
    alone (of the model; the executed step is tied to it by the witness only). -/
theorem step_weight_free (d : Structure.Desc) (k : Coefs) (t : Nat) (s : State) (g : Array Float)
    (h : k.l2 = false ∨ (k.wd != 0) = false) :
    ∀ x, step d k t s x g = (direction k t s g d).map fun (u, s') =>
      (map2 (fun x u => x - k.lr * u) (if k.wd != 0 then x.map (· * (1 - k.lr * k.wd)) else x) u, s') := by
  intro x
  rcases h with h | h <;> cases hr : direction k t s g d <;> simp [step, h, hr]

end TensorEngine.Core.Optim
