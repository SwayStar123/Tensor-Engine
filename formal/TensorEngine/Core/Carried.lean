/- `Primitive.carried`: each output feature label is, along arcs of the read model (`Term.arcs`) and recurrence
   bindings, read from one of the input's feature labels at its own coordinate. Proofs: `Proofs/Core/Carried.lean`. -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Term.Carried

/-- An arc's action on operand label `m` reads it from the node's coordinate `l`: a copy of `l`, or a move whose index
    map reads `l` (`Action.source`; a regroup's or window's written labels). -/
def keeps (act : Action) (l m : Nat) : Bool :=
  match act with
  | .copy => m == l
  | .radix _ outs => outs.contains l
  | .affine w tap _ => w == l || tap == some l
  | .roll .. | .slice .. | .gather .. | .part .. => act.source m == l
  | _ => false

/-- A recurrence's slot stands for its next state or for the operand read at the step. -/
def slotEdges (t : Term) (n l : Nat) : List (Nat × Nat) :=
  t.nodes.toList.flatMap fun nd => match nd with
    | .recur _ args s at_ nx _ =>
      (if s == n then [(nx, l)] else []) ++ ((args.zip at_).filter (·.2 == n)).map fun (a, _) => (a, l)
    | _ => []

/-- The (operand, label) pairs node `n`'s label `l` is read from: its arcs' kept labels, a recurrence's output, a
    slot's binding. A shape read reads no value. -/
def next (t : Term) (n l : Nat) : List (Nat × Nat) :=
  match node t n with
  | .shape .. => []
  | .recur _ _ _ _ _ out => [(out, l)]
  | .slot _ => slotEdges t n l
  | nd => (arcs t nd).flatMap fun e =>
      ((node t e.arg).labels.filter fun m => keeps (e.action m) l m).map (e.arg, ·)

/-- Node `n`'s label `l` is a feature label of input `i`. -/
def hit (t : Term) (i n l : Nat) : Bool :=
  match node t n with
  | .input j ls => i == j && ls.contains l && (labelOf t l).sort == .feature
  | _ => false

/-- A search of the (node, label) pairs read from `todo`, `seen` already searched; none where `fuel` runs out. -/
def search (t : Term) (i : Nat) : Nat → List (Nat × Nat) → List (Nat × Nat) → Option Bool
  | _, [], _ => some false
  | 0, _ :: _, _ => none
  | fuel + 1, (n, l) :: todo, seen =>
    if seen.contains (n, l) then search t i fuel todo seen
    else if hit t i n l then some true
    else search t i fuel (next t n l ++ todo) ((n, l) :: seen)

/-- Each of the at most `p` (node, label) pairs is expanded once, pushing one entry per kept operand label of an arc
    (or a binding): the pops are bounded where operands repeat at most `nodes` times; past it the answer is none. -/
def fuel (t : Term) : Nat :=
  let p := t.nodes.size * (t.labels.size + 1)
  1 + p + p * (t.nodes.size * (t.labels.size + 1) + t.nodes.size)

/-- Input `i` is carried (none: undecided within the search's fuel). An output without feature labels carries none. -/
def carried (t : Term) (y : Dims) (i : Nat) : Option Bool :=
  y.foldl (fun acc (_, l) => do
    let ok ← acc
    if !ok then return false
    search t i (fuel t) [(t.root, l)] []) (some !y.isEmpty)

end TensorEngine.Core.Term.Carried
