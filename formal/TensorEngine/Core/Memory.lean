/- The effective count of a chain (verified core): a recurrence along an axis whose transition is a product of factors,
   each of norm at most 1 (`unit`), at most 1 - c N^g for a fixed c > 0 (`gap g`), or not known to be at most 1
   (`open`). Its accumulated response is at most the forcings' bound times min(count, 1 / g over the gapped factors)
   (the chain bound's marginal and contractive regimes); an open factor is refused (expansive).
   Soundness: `Proofs/Core/Memory.lean`. -/
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.Memory

open TensorEngine.Rules TensorEngine.Core.Protocol TensorEngine.Core.ScaleCodec

inductive Factor where
  | unit
  | gap (g : Exp)
  | open
deriving Repr, DecidableEq

/-- A gapped factor's horizon 1 / g. -/
def Factor.horizon : Factor → Option Exp
  | .gap g => some (Exp.neg g)
  | _ => none

/-- min(count, the gapped factors' horizons), one group of a scale. -/
def memory (count : Exp) (fs : List Factor) : Except String Scale :=
  if fs.contains .open then .error "a transition factor not known to contract (expansive)"
  else .ok [count :: fs.filterMap Factor.horizon]

private def factor : Parser Factor := do
  match ← token with
  | "unit" => pure .unit
  | "gap" => pure (.gap (← mono))
  | "open" => pure .open
  | t => throw s!"unknown factor '{t}'"

/-- `chain.memory <count mono> <factors>` answers a scale. -/
def run : Parser String := do
  let count ← mono
  let fs ← boundedList factor
  if !(← get).isEmpty then throw "trailing input"
  StateT.lift ((memory count fs).map showScale)

end TensorEngine.Core.Memory
