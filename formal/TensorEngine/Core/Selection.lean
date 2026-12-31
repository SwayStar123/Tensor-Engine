/- Whether an op's selection names each input entry at most once, from its bound valued term (`vt`): the term only moves
   its one input's entries (`defn.structure.selects`), each move one edge of digits (`radix`), one entry (`pick`, also
   a dropped singleton), a slice of nonzero step, or a crop (a zero-filled unit-stride shift, `Val.flip`). Anything
   else (a pick list, a rereading padding, a strided or windowed affine move, a roll, a broadcast, a part) leaves
   `injective selection` the engine's premise. What is proved and trusted: `Proofs/Core/Selection.lean`. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Selection

open Term

/-- An action reading each operand position at most once, whatever its value data. -/
def injectiveAction : Action → Bool
  | .radix .. | .pick _ => true
  | .slice _ _ _ step => step != some 0
  | _ => false

/-- Node `n` (number `j` of `t`) only moves input 0's entries, reading each at most once: the input, a one-edge move
    of an `injectiveAction` (a pick's axis absent from the move's labels, a radix's outputs among them), or a crop. -/
def movesOnce (t : Valued) (j : Nat) : Node → Bool
  | .input 0 _ => true
  | .move _ [(_, _, .affine _ none [f])] =>
    (t.vals[j]? matches some (.flip _)) && f.stride == .lit 1 && f.kernel == .lit 1
  | .move ls [(_, axes, .pick _)] => axes.all (!ls.contains ·)
  | .move ls [(_, _, .radix _ outs)] => outs.all ls.contains
  | .move _ [(_, _, a)] => injectiveAction a
  | _ => false

/-- Every node of the term only moves input 0's entries, reading each at most once. -/
def once (t : Valued) : Bool := t.term.nodes.toList.zipIdx.all fun (n, j) => movesOnce t j n

end TensorEngine.Core.Selection
