/- The effective count of a chain (verified core): a recurrence along an axis whose transition is a product of factors,
   each of norm at most 1 (`unit`), at most 1 - c N^g for a fixed c > 0 and g ≤ 0 (`gap g`), with a premised
   horizon: its own chain's unit response at most C N^h, h ≥ 0 (`horizon h`: an averaged step ratio, the
   rank-one erasure's premised through `EFFECTIVE_MEMORY`), or not known to be at most 1 (`open`). Its accumulated response is at most the
   forcings' bound times min(count, 1 / g, N^h) (the chain bound's marginal and contractive regimes); a shrinking count,
   an open factor, a growing gap or a shrinking horizon is refused. Soundness: `Proofs/Core/Memory.lean`. -/
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.Memory

open TensorEngine.Rules TensorEngine.Core.Protocol TensorEngine.Core.ScaleCodec

inductive Factor where
  | unit
  | gap (g : Exp)
  | horizon (h : Exp)
  | open
deriving Repr, DecidableEq

/-- A factor's horizon: 1 / g for a gap, h for a premised horizon. -/
def Factor.horizonOf : Factor → Option Exp
  | .gap g => some (Exp.neg g)
  | .horizon h => some h
  | _ => none

/-- Whether a factor is read: not open, no gap growing and no horizon shrinking along an axis. -/
def Factor.read : Factor → Bool
  | .unit => true
  | .gap g => g.all fun p => decide (p.2 ≤ 0)
  | .horizon h => h.all fun p => decide (0 ≤ p.2)
  | .open => false

/-- min(count, the factors' horizons), one group of a scale; a count, at least one position, never shrinks. -/
def memory (count : Exp) (fs : List Factor) : Except String Scale :=
  if count.all (fun p => decide (0 ≤ p.2)) && fs.all Factor.read then .ok [count :: fs.filterMap Factor.horizonOf]
  else .error "a shrinking count, a transition factor not known to contract, a growing gap or a shrinking horizon"

private def factor : Parser Factor := do
  match ← token with
  | "unit" => pure .unit
  | "gap" => pure (.gap (← mono))
  | "horizon" => pure (.horizon (← mono))
  | "open" => pure .open
  | t => throw s!"unknown factor '{t}'"

/-- `chain.memory <count mono> <factors>` answers a scale. -/
def run : Parser String := do
  let count ← mono
  let fs ← boundedList factor
  if !(← get).isEmpty then throw "trailing input"
  StateT.lift ((memory count fs).map showScale)

end TensorEngine.Core.Memory
