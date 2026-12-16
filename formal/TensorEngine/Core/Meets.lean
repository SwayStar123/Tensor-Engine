/- Where a term's inputs meet (`tensor_engine/defn/meets.py`): every pair of inputs flowing into two operands of a
   coordinatewise function, an `ein` or an opaque node, whether every such meeting is a sum, and the sum a recurrence or
   a two-operand `ein` takes over a label (whether it is an average, `defn.meets` decides). Inputs flow through value
   operands, a slot from its argument (a state from its next state) and a recurrence from its output (`Flows`).
   Soundness: `Proofs/Core/Meets.lean`. -/
import TensorEngine.Core.Term

namespace TensorEngine.Core.Term.Meets

/-- What a slot holds: a recurrence's argument, or its next state for its state. -/
def sources (t : Term) (s : Nat) : List Nat :=
  t.nodes.toList.flatMap fun nd => match nd with
    | .recur _ args st at_ nx _ =>
      (if st == s then [nx] else []) ++ (at_.zip args).filterMap fun (x, a) => if x == s then some a else none
    | _ => []

/-- The nodes a node's value reads. -/
def feeds (t : Term) (n : Nat) : List Nat :=
  match node t n with
  | .slot _ => sources t n
  | .recur _ _ _ _ _ out => [out]
  | .shape .. => []
  | nd => nd.operands

/-- Every input index of the term. -/
def inputs (t : Term) : List Nat :=
  t.nodes.toList.filterMap fun nd => match nd with | .input i _ => some i | _ => none

/-- An input's value reaches a node. -/
inductive Flows (t : Term) (i : Nat) : Nat → Prop
  | leaf {n ls} : node t n = .input i ls → Flows t i n
  | feed {n a} : a ∈ feeds t n → Flows t i a → Flows t i n

def own (t : Term) (n : Nat) : List Nat :=
  match node t n with | .input i _ => [i] | _ => []

def step (t : Term) (r : Array (List Nat)) : Array (List Nat) :=
  Array.ofFn (n := t.nodes.size) fun n => (own t n ++ (feeds t n).flatMap (r.getD · [])).eraseDups

def iterate (t : Term) : Nat → Array (List Nat) → Array (List Nat)
  | 0, r => r
  | k + 1, r => iterate t k (step t r)

/-- An assignment holding each node's own input and what it reads. -/
def closed (t : Term) (r : Array (List Nat)) : Bool :=
  (List.range t.nodes.size).all fun n =>
    (own t n).all (fun i => (r.getD n []).contains i) &&
    (feeds t n).all fun a => (r.getD a []).all fun i => (r.getD n []).contains i

/-- The inputs flowing into each node: the flow iterated to a closed assignment, else every input everywhere. -/
def inflow (t : Term) : Array (List Nat) :=
  let r := iterate t (t.nodes.size + 1) (Array.replicate t.nodes.size [])
  if closed t r then r else Array.replicate t.nodes.size (inputs t)

def inflowAt (t : Term) (r : Array (List Nat)) (n : Nat) : List Nat :=
  if n < t.nodes.size then r.getD n [] else []

/-- A slot that is a recurrence's state. -/
def isState (t : Term) (s : Nat) : Bool :=
  t.nodes.toList.any fun nd => match nd with | .recur _ _ st .. => st == s | _ => false

/-- The node reads a recurrence's state (within its body; past its fuel, read so). -/
def stateful (t : Term) : Nat → Nat → Bool
  | 0, _ => true
  | fuel + 1, n => match node t n with
    | .slot _ => isState t n
    | .recur .. | .input .. => false
    | nd => nd.operands.any fun a => a < n && stateful t fuel a

/-- A `sel` at or below `n` selects along `l`. -/
def selected (t : Term) (n l : Nat) : Bool := (selsBelow t t.nodes.size n).contains l

/-- The labels an `ein` sums: its operands' less its own. -/
def summed (t : Term) (ls args : List Nat) : List Nat :=
  (args.flatMap fun a => (node t a).labels).eraseDups.filter fun l => !ls.contains l

inductive How where
  | sum | product
  deriving DecidableEq, Repr

structure Meeting where
  i : Nat
  j : Nat
  how : How

/-- The meetings at node `n`: each input of one operand with each other input of another. -/
def meetingsAt (t : Term) (r : Array (List Nat)) (n : Nat) : List Meeting :=
  let at_ := fun (args : List Nat) (how : How) =>
    let pos := args.zipIdx
    pos.flatMap fun (a, x) => pos.flatMap fun (b, y) =>
      if x < y then
        (inflowAt t r a).flatMap fun i => (inflowAt t r b).filterMap fun j =>
          if i == j then none else some ⟨min i j, max i j, how⟩
      else []
  match node t n with
  | .co _ fn args => at_ args (if fn == "add" || fn == "sub" then .sum else .product)
  | .ein _ args | .opaque _ args => at_ args .product
  | _ => []

def meetings (t : Term) (r : Array (List Nat)) : List Meeting :=
  (List.range t.nodes.size).flatMap (meetingsAt t r)

def pairs (ms : List Meeting) : List (Nat × Nat) :=
  (ms.map fun m => (m.i, m.j)).eraseDups

/-- Some meeting, and every one a sum. -/
def onlySums (ms : List Meeting) : Bool :=
  !ms.isEmpty && ms.all (·.how == .sum)

/-- What a recurrence's next state adds that does not read the state, through its sums. -/
def summands (t : Term) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, n =>
    if !stateful t t.nodes.size n then [n] else match node t n with
    | .co _ "add" args | .co _ "sub" args => (args.filter (· < n)).flatMap (summands t fuel)
    | _ => []

/-- A sum over a label: its node, the label, its terms and those carrying a feature label the others lack. -/
structure Total where
  node : Nat
  label : Nat
  terms : List Nat
  vectors : List Nat

/-- The labels input `i`'s leaves carry. -/
def leafLabels (t : Term) (i : Nat) : List Nat :=
  t.nodes.toList.flatMap fun nd => match nd with | .input j ls => if i == j then ls else [] | _ => []

/-- The terms whose leaves carry a feature label some other term's lack. -/
def vectors (t : Term) (terms : List Nat) : List Nat :=
  terms.filter fun i => (leafLabels t i).any fun l => (labelOf t l).sort == .feature &&
    terms.any fun k => !(leafLabels t k).contains l

/-- Through scalings (a product with one input-free operand) to a recurrence or a two-operand `ein`. -/
def root (t : Term) (r : Array (List Nat)) : Nat → Nat → Nat
  | 0, n => n
  | fuel + 1, n => match node t n with
    | .co _ "mul" args =>
      match args.filter fun a => !(inflowAt t r a).isEmpty with
      | [a] => if a < n then root t r fuel a else n
      | _ => n
    | _ => n

/-- The sum at the root (through scalings): a recurrence's over its position, of what its next state adds; a two-operand
    `ein`'s over a summed label not a feature's, or selected along; its terms every input flowing into it. -/
def total (t : Term) (r : Array (List Nat)) : Option Total :=
  let n := root t r t.nodes.size t.root
  match node t n with
  | .recur ls _ _ _ nx _ =>
    let terms := ((summands t t.nodes.size nx).flatMap (inflowAt t r)).eraseDups
    match ls.find? fun l => (labelOf t l).sort == .position with
    | some p => if terms.length ≥ 2 then some ⟨n, p, terms, vectors t terms⟩ else none
    | none => none
  | .ein ls [a, b] =>
    let terms := ([a, b].flatMap (inflowAt t r)).eraseDups
    if terms.length < 2 then none else
      let over := (summed t ls [a, b]).find? fun l =>
        (labelOf t l).sort != .feature || selected t a l || selected t b l
      over.map fun l => ⟨n, l, terms, vectors t terms⟩
  | _ => none

/-- The reply: pairs, whether only sums, the root's sum (`_`: none). -/
def analyse (t : Term) : List (Nat × Nat) × Bool × Option Total :=
  let r := inflow t
  let ms := meetings t r
  (pairs ms, onlySums ms, total t r)

end TensorEngine.Core.Term.Meets
