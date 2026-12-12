/- Token separability (`separable.separable`): downstream of a start tensor (a matrix use's output), every op reads each
   input the start reaches at its output's own token, so each token's value of every tensor reads the start only at that
   token. Decided here from the traced graph (each op's output and inputs, and per input whether the op reads it at its
   own token, from its primitive's index map: trusted as the traced graph and `Primitive.index_map`), never from the
   engine's rules. Soundness: `Proofs/Core/Separable.lean`. Lean core only. -/

namespace TensorEngine.Core.Separable

/-- One op of the traced graph: its output and its inputs, each with whether the op reads it at the output's own
    token (`own`: its index map the identity on the position and key axes and no batch or position statistic,
    `couples_slots`; the batch axis is implicit in every layout, so the batch identity rests on that statistic). -/
structure Op where
  out : Nat
  ins : List (Nat × Bool)

/-- One pass over the ops: each output with an input in `r` joins it. -/
def pass (ops : List Op) (r : List Nat) : List Nat :=
  ops.foldl (fun r o => if o.ins.any (fun i => r.contains i.1) && !r.contains o.out then o.out :: r else r) r

/-- The tensors reached from `r`: passes until one adds nothing (at most `k`). -/
def reach (ops : List Op) : Nat → List Nat → List Nat
  | 0, r => r
  | k + 1, r => let r' := pass ops r; if r'.length == r.length then r else reach ops k r'

/-- `r` holds the start, is closed under the ops, and every op reads each input in it at its own token. -/
def certifies (ops : List Op) (start : Nat) (r : List Nat) : Bool :=
  r.contains start && ops.all fun o =>
    (!o.ins.any (fun i => r.contains i.1) || r.contains o.out) && o.ins.all fun i => !r.contains i.1 || i.2

/-- Separable from `start`: the reached set certifies it (every pass but the last adds an output, so `ops.length + 1`
    passes reach the fixed point). -/
def separable (ops : List Op) (start : Nat) : Bool :=
  certifies ops start (reach ops (ops.length + 1) [start])

end TensorEngine.Core.Separable
