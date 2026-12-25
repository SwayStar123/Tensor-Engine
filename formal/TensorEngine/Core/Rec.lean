/- A recurrence over any state: the unrolling a `recur` node's value will be built from (`Degree.Recur.states`,
   `Degree.Recur.value` in `docs/research/multistate_rec.lean` on
   `origin/cl-design-multistate-rec`). `σ` holds every carry, `ι` the streams at one step.
   Mirrors `defn/run.py::_rec`: the next state and the output are both read from the state before the step.
   Forward only: the wire refuses a reversed recurrence (`defn/reads.py:326`); one is `states` on
   `fun k => x (n - 1 - k)`.

   Verifies nothing by itself and deletes no Python. Lean core only.
   Soundness: `Proofs/Core/Rec.lean`. -/

namespace TensorEngine.Core.Rec

/-- The state before step `t`. -/
def states {σ ι : Type} (init : σ) (step : Nat → σ → ι → σ) (x : Nat → ι) : Nat → σ
  | 0 => init
  | t + 1 => step t (states init step x t) (x t)

/-- The output at step `t`. -/
def output {σ ι ο : Type} (init : σ) (step : Nat → σ → ι → σ) (out : Nat → σ → ι → ο) (x : Nat → ι) (t : Nat) : ο :=
  out t (states init step x t) (x t)

@[simp] theorem states_zero {σ ι : Type} (init : σ) (step : Nat → σ → ι → σ) (x : Nat → ι) :
    states init step x 0 = init := rfl

@[simp] theorem states_succ {σ ι : Type} (init : σ) (step : Nat → σ → ι → σ) (x : Nat → ι) (t : Nat) :
    states init step x (t + 1) = step t (states init step x t) (x t) := rfl

end TensorEngine.Core.Rec
