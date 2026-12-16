/- Where a term's inputs meet (`tensor_engine/defn/meets.py`, `Primitive.dependence`): the pairs a coordinatewise
   function or a product combines (a contraction over a feature label both vary along is the contraction's, which
   provenance reads), whether every meeting is a sum, and the average whose terms are products of inputs along a summed
   label (a key, selected members, a recurrence's memory).

   An input flows into a node through its value operands, a recurrence's slot from its argument (the state from the
   next state) and the recurrence from its output (`Flows`). `reach` iterates the flow to a closed assignment, else
   every input everywhere. An input varies along a label at a node (`carries`) where its leaf has the label and every
   node on a path keeps it, not through a recurrence's state, nor as a factor of the state (a decay transports the
   state's terms, it adds none). Soundness: `Proofs/Core/Meets.lean`. -/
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

/-- The inputs reaching each node: the flow iterated to a closed assignment, else every input everywhere. -/
def reach (t : Term) : Array (List Nat) :=
  let r := iterate t (t.nodes.size + 1) (Array.replicate t.nodes.size [])
  if closed t r then r else Array.replicate t.nodes.size (inputs t)

def reachOf (t : Term) (r : Array (List Nat)) (n : Nat) : List Nat :=
  if n < t.nodes.size then r.getD n [] else []

/-- A slot that is a recurrence's state. -/
def isState (t : Term) (s : Nat) : Bool :=
  t.nodes.toList.any fun nd => match nd with | .recur _ _ st .. => st == s | _ => false

/-- The node reads a recurrence's state (within its body). -/
def stateful (t : Term) : Nat → Nat → Bool
  | 0, _ => true
  | fuel + 1, n => match node t n with
    | .slot _ => isState t n
    | .recur .. | .input .. => false
    | nd => nd.operands.any fun a => a < n && stateful t fuel a

/-- Input `i` varies along label `l` at node `n`. -/
def carries (t : Term) (i l : Nat) : Nat → Nat → Bool
  | 0, _ => false
  | fuel + 1, n => (node t n).labels.contains l && match node t n with
    | .input j ls => i == j && ls.contains l
    | .slot _ => !isState t n && (sources t n).any fun a => carries t i l fuel a
    | .recur _ _ _ _ _ out => out < n && carries t i l fuel out
    | .shape .. => false
    | nd =>
      let args := nd.operands.filter (· < n)
      let moved := match nd with
        | .co _ "mul" _ => args.any (stateful t fuel) | _ => false
      args.any fun a => (!moved || stateful t fuel a) && carries t i l fuel a

/-- A `sel` at or below `n` selects along `l`. -/
def selected (t : Term) (n l : Nat) : Bool := (selsBelow t t.nodes.size n).contains l

/-- The labels an `ein` sums: its operands' less its own. -/
def summed (t : Term) (ls args : List Nat) : List Nat :=
  (args.flatMap fun a => (node t a).labels).eraseDups.filter fun l => !ls.contains l

/-- Input `i` of operand `a` and input `j` of operand `b` meet at an `ein` only through a contraction over a feature
    label both vary along, not along a selection. -/
def contraction (t : Term) (ls args : List Nat) (a b i j : Nat) : Bool :=
  (summed t ls args).any fun l => (labelOf t l).sort == .feature &&
    carries t i l t.nodes.size a && carries t j l t.nodes.size b && !selected t a l && !selected t b l

/-- The one node every input flowing into `n` passes through (`none`: no input). -/
def dom (t : Term) : Nat → Nat → Option Nat
  | 0, n => some n
  | fuel + 1, n => match node t n with
    | .input .. | .slot _ => some n
    | _ =>
      let ds := (((feeds t n).filter (· < n)).filterMap (dom t fuel ·)).eraseDups
      if ds.length > 1 || (feeds t n).any (· ≥ n) then some n else ds.head?

inductive How where
  | sum | product | contraction
  deriving DecidableEq, Repr

/-- A meeting: the pair, how, and whether its operands read one node (a function of an earlier meeting). -/
structure Meeting where
  i : Nat
  j : Nat
  how : How
  through : Bool

/-- The meetings at node `n`: each input of one operand with each other input of another. -/
def meetingsAt (t : Term) (r : Array (List Nat)) (n : Nat) : List Meeting :=
  let at_ := fun (ls args : List Nat) (sum ein : Bool) =>
    let pos := args.zipIdx
    pos.flatMap fun (a, x) => pos.flatMap fun (b, y) =>
      if x < y then
        let through := dom t t.nodes.size a == dom t t.nodes.size b
        (reachOf t r a).flatMap fun i => (reachOf t r b).filterMap fun j =>
          if i == j then none else
          some ⟨min i j, max i j, if sum then .sum else if ein && contraction t ls args a b i j then .contraction
            else .product, through⟩
      else []
  match node t n with
  | .co ls fn args => at_ ls args (fn == "add" || fn == "sub") false
  | .ein ls args => at_ ls args false true
  | _ => []

def meetings (t : Term) (r : Array (List Nat)) : List Meeting :=
  (List.range t.nodes.size).flatMap (meetingsAt t r)

/-- The pairs met other than only by contractions. -/
def pairs (ms : List Meeting) : List (Nat × Nat) :=
  (ms.filterMap fun m => if m.how != .contraction then some (m.i, m.j) else none).eraseDups

/-- Every meeting of a declared pair is a sum, or a function of one node. -/
def onlySums (ms : List Meeting) (ps : List (Nat × Nat)) : Bool :=
  !ps.isEmpty && ms.all fun m => !ps.contains (m.i, m.j) || m.how == .sum || m.through

/-- What a recurrence's next state adds that does not read the state, through its sums. -/
def summands (t : Term) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, n =>
    if !stateful t t.nodes.size n then [n] else match node t n with
    | .co _ "add" args | .co _ "sub" args => (args.filter (· < n)).flatMap (summands t fuel)
    | _ => []

/-- An average: the node, the summed label, its terms and those carrying a feature label the others lack. -/
structure Average where
  node : Nat
  label : Nat
  terms : List Nat
  vectors : List Nat

/-- The terms carrying a feature label some other term does not. -/
def vectors (t : Term) (terms sites : List Nat) : List Nat :=
  let varies := fun i l => sites.any fun s => carries t i l t.nodes.size s
  let labels := (List.range t.labels.size).filter fun l => (labelOf t l).sort == .feature
  terms.filter fun i => labels.any fun l => varies i l && terms.any fun k => !varies k l

/-- Through scalings (a product with one input-free operand) to a recurrence or a two-operand `ein`. -/
def root (t : Term) (r : Array (List Nat)) : Nat → Nat → Nat
  | 0, n => n
  | fuel + 1, n => match node t n with
    | .co _ "mul" args =>
      match args.filter fun a => !(reachOf t r a).isEmpty with
      | [a] => if a < n then root t r fuel a else n
      | _ => n
    | _ => n

def average (t : Term) (r : Array (List Nat)) : Option Average :=
  let n := root t r t.nodes.size t.root
  match node t n with
  | .recur ls _ _ _ nx _ =>
    let sites := summands t t.nodes.size nx
    let terms := (sites.flatMap (reachOf t r)).eraseDups
    match ls.find? fun l => (labelOf t l).sort == .position with
    | some p => if terms.length ≥ 2 then some ⟨n, p, terms, vectors t terms sites⟩ else none
    | none => none
  | .ein ls [a, b] =>
    (summed t ls [a, b]).findSome? fun l =>
      let terms := ([a, b].flatMap fun x => (reachOf t r x).filter fun i => carries t i l t.nodes.size x).eraseDups
      let members := selected t a l || selected t b l
      if terms.length ≥ 2 && ((labelOf t l).sort != .feature || members) then
        some ⟨n, l, terms, vectors t terms [a, b]⟩ else none
  | _ => none

/-- The reply: pairs, whether only sums, the average (`_`: none). -/
def analyse (t : Term) : List (Nat × Nat) × Bool × Option Average :=
  let r := reach t
  let ms := meetings t r
  let ps := pairs ms
  (ps, onlySums ms ps, average t r)

end TensorEngine.Core.Term.Meets
