/- Which inputs' feature coordinates a primitive's output carries (`Primitive.carried`): each output feature label is,
   on some value path from the root, one of the input's feature labels. A path keeps a label through a coordinatewise
   function, a contraction or reduction over other labels, a selection, a stop, a fold's step and a recurrence's output,
   state and operands; a move keeps the labels it leaves and maps the ones it writes to the axes it reads. A shape
   read keeps none. Soundness: `Proofs/Core/Carried.lean`. -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Term.Carried

/-- The labels a move instruction writes, each read from its source axes. -/
def written : Action → List Nat
  | .affine w tap _ => w :: tap.toList
  | .roll out .. | .slice out .. | .gather out .. | .part out .. => [out]
  | .radix _ outs => outs
  | _ => []

/-- A recurrence's slot stands for its next state or for the operand read at the step. -/
def slotEdges (t : Term) (n l : Nat) : List (Nat × Nat) :=
  t.nodes.toList.flatMap fun nd => match nd with
    | .recur _ args s at_ nx _ =>
      (if s == n then [(nx, l)] else []) ++ ((args.zip at_).filter (·.2 == n)).map fun (a, _) => (a, l)
    | _ => []

/-- The (operand, label) pairs on which node `n`'s label `l` is kept. -/
def next (t : Term) (n l : Nat) : List (Nat × Nat) :=
  match node t n with
  | .ein _ args | .co _ _ args => (args.filter fun a => (node t a).labels.contains l).map (·, l)
  | .red _ over a _ => if over.contains l then [] else [(a, l)]
  | .sel _ _ a | .stop _ a | .fold _ a _ => [(a, l)]
  | .recur _ _ _ _ _ out => [(out, l)]
  | .slot _ => slotEdges t n l
  | .move _ es => es.flatMap fun (a, axes, ix) =>
      if (node t a).labels.contains l && !axes.contains l then [(a, l)]
      else if (written ix).contains l then axes.map (a, ·) else []
  | _ => []

/-- Node `n`'s label `l` is a feature label of input `i`. -/
def hit (t : Term) (i n l : Nat) : Bool :=
  match node t n with
  | .input j ls => i == j && ls.contains l && (labelOf t l).sort == .feature
  | _ => false

/-- A search of the (node, label) pairs kept from `todo`, `seen` already searched; `fuel` bounds it. -/
def search (t : Term) (i : Nat) : Nat → List (Nat × Nat) → List (Nat × Nat) → Bool
  | 0, _, _ | _ + 1, [], _ => false
  | fuel + 1, (n, l) :: todo, seen =>
    if seen.contains (n, l) then search t i fuel todo seen
    else hit t i n l || search t i fuel (next t n l ++ todo) ((n, l) :: seen)

/-- The output has a feature label, and each is one of input `i`'s on some value path. -/
def carried (t : Term) (y : Dims) (i : Nat) : Bool :=
  let pairs := (t.nodes.size + 1) * (t.labels.size + 1)
  !y.isEmpty && y.all fun (_, l) => search t i (pairs * (pairs + t.nodes.size * t.labels.size + 1)) [(t.root, l)] []

end TensorEngine.Core.Term.Carried
