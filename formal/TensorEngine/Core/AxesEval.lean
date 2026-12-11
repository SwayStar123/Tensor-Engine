/- A chain of index instructions (a node's `ix` body) as stages, and the coordinate each output coordinate reads.
   Proofs: `Proofs/Core/AxesEval.lean`. -/
import TensorEngine.Core.Ix

namespace TensorEngine.Core.Ix

open TensorEngine.Core.Ext

/-- An instruction with its operands' extents. -/
abbrev Stage := Ix × List (List Ext)

/-- The stages of a chain: the first instruction takes all the operands, each later one the previous output; with the
    chain's output extents. -/
def chainStages : List Ix → List (List Ext) → Option (List Stage × List Ext)
  | [], [xs] => some ([], xs)
  | [], _ => none
  | i :: is, ins => (Ix.outExts i ins).bind fun ys =>
    (chainStages is [ys]).map fun (st, out) => ((i, ins) :: st, out)

/-- Where an output coordinate of the chain reads: `(operand, coordinate)`, `none` for a fill. -/
def evalStages (ρ : String → Int) (ids : List Nat) : List Stage → List Nat → Option (Nat × List Nat)
  | [], c => some (0, c)
  | (i, ins) :: rest, c => (evalStages ρ ids rest c).bind fun (_, c') => Ix.eval ρ ids i (ins.map (dom ρ)) c'

end TensorEngine.Core.Ix
