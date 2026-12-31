/- Whether an op's selection names each input entry at most once, from its bound valued term (`vt`): the term only moves
   its one input's entries (`defn.structure.selects`), each move one edge reading each operand position at most once:
   digits (`radix`), one entry (`pick`, also a dropped singleton), a slice of nonzero step, or a crop (a zero-filled
   unit-stride shift, `Val.flip`). A pick list, a padding that rereads a border entry, a strided or windowed affine
   move, a roll, a broadcast or a part is not decided here: its `injective selection` stays the engine's premise.
   `Proofs/Core/Selection.lean` composes the moves. Lean core only. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Selection

open Term

/-- An action reading each operand position at most once, whatever its value data. -/
def injectiveAction : Action → Bool
  | .radix .. | .pick _ => true
  | .slice _ _ _ step => step != some 0
  | _ => false

/-- Node `n` (number `j` of `t`) only moves input 0's entries, reading each at most once: the input, a one-edge move
    of an `injectiveAction`, or a crop. -/
def movesOnce (t : Valued) (j : Nat) : Node → Bool
  | .input 0 _ => true
  | .move _ [(_, _, .affine _ none [f])] =>
    (t.vals[j]? matches some (.flip _)) && f.stride == .lit 1 && f.kernel == .lit 1
  | .move _ [(_, _, a)] => injectiveAction a
  | _ => false

/-- Every node of the term only moves input 0's entries, reading each at most once. -/
def once (t : Valued) : Bool := t.term.nodes.toList.zipIdx.all fun (n, j) => movesOnce t j n

end TensorEngine.Core.Selection
