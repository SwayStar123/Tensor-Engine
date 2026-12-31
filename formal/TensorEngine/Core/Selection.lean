/- Whether an op's selection names each input entry at most once, from its bound valued term (`vt`): the term only moves
   its one input's entries (`defn.structure.position_moves`), each move one edge of an action that reads each operand
   position at most once: digits (`radix`), one entry (`pick`, also a dropped singleton) or a slice of nonzero step.
   A pick list, an affine window (the term does not say whether its padding rereads a border entry), a roll, a
   broadcast or a part is not decided here: its `injective selection` stays the engine's premise.
   `Proofs/Core/Selection.lean` composes the moves. Lean core only. -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Selection

open Term

/-- An action reading each operand position at most once. -/
def injectiveAction : Action → Bool
  | .radix .. | .pick _ => true
  | .slice _ _ _ step => step != some 0
  | _ => false

/-- Node `n` only moves input 0's entries, reading each at most once: the input, or a one-edge move of an
    `injectiveAction`. -/
def movesOnce : Node → Bool
  | .input 0 _ => true
  | .move _ [(_, _, a)] => injectiveAction a
  | _ => false

/-- Every node of the term only moves input 0's entries, reading each at most once. -/
def once (t : Term.Term) : Bool := t.nodes.toList.all movesOnce

end TensorEngine.Core.Selection
