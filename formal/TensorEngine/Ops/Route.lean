/- Executable top-k routing, mirroring `tensor_engine.torch_ops.route`.

   The stable sort breaks equal routing keys by the original `finRange` order, hence by lower index.
-/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- The selected expert indices, in descending routing-key order. -/
def routeIndices [Zero α] [Add α] [LT α] [DecidableLT α] {N : Nat} (scores : Fin N → α) (k : Nat)
    (bias : Option (Fin N → α) := none) : List (Fin N) :=
  let key i := scores i + match bias with | some b => b i | none => 0
  ((List.finRange N).mergeSort fun i j => decide (¬ key i < key j)).take k

/-- The score used as a routed weight, optionally normalised over selected experts. -/
def routeWeight [Zero α] [Add α] [Div α] [LT α] [DecidableLT α] {N : Nat}
    (scores : Fin N → α) (k : Nat) (normalize : Bool)
    (bias : Option (Fin N → α) := none) (i : Fin N) : α :=
  if normalize then scores i / (routeIndices scores k bias).foldl (fun a e => a + scores e) 0
  else scores i

/-- Top-k routing for one position; bias affects selection but not routed weights. -/
def route [Zero α] [Add α] [Mul α] [Div α] [LT α] [DecidableLT α] {N D : Nat}
    (scores : Fin N → α) (values : Fin N → Fin D → α) (k : Nat)
    (normalize : Bool) (scale : α) (bias : Option (Fin N → α) := none) : Fin D → α :=
  fun c => scale * (routeIndices scores k bias).foldl
    (fun a e => a + routeWeight scores k normalize bias e * values e c) 0

end TensorEngine.Ops
