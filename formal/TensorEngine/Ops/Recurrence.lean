/- Executable recurrence ops, mirroring `tensor_engine/primitives/delta_rule.py`. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- One delta-rule state update. Decay and beta are explicit; callers use one when the corresponding optional
    torch input is absent. The operation order is the order used by torch. -/
def deltaRuleStep [Zero α] [Add α] [Sub α] [Mul α] {dk dv : Nat} (erase : Bool)
    (k : Fin dk → α) (v : Fin dv → α) (decay : Fin dk → α) (beta : α)
    (state : Fin dk → Fin dv → α) : Fin dk → Fin dv → α :=
  let decayed := fun i j => decay i * state i j
  let write := fun i => beta * k i
  let erased := fun i j =>
    if erase then decayed i j - write i * sumFin dk (fun c => k c * decayed c j) else decayed i j
  fun i j => erased i j + write i * v j

/-- The gated delta-rule scan for one batch element and one head. -/
def deltaRuleScan [Zero α] [Add α] [Sub α] [Mul α] {T dk dv : Nat} (erase : Bool)
    (q k : Fin T → Fin dk → α) (v : Fin T → Fin dv → α) (decay : Fin T → Fin dk → α)
    (beta : Fin T → α) : Fin T → Fin dv → α :=
  let initial : Fin dk → Fin dv → α := fun _ _ => 0
  let stateAt := fun t => ((List.finRange T).take (t.val + 1)).foldl
    (fun state p => deltaRuleStep erase (k p) (v p) (decay p) (beta p) state) initial
  fun t j => sumFin dk (fun i => q t i * stateAt t i j)

end TensorEngine.Ops
