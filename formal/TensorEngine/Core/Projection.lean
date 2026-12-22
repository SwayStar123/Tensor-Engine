/- The coordinate images consumed by lineage. Projection nodes are in operand-first order.
   An unrecognised index map may read any coordinates, not necessarily its own. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.Projection

inductive Edge
  | input
  | point
  | half (axis : Nat)
  | other
  deriving DecidableEq

structure Node where
  edge : Edge
  args : List Nat

/-- Absent, within the requested pair, or unrestricted. -/
inductive Sight
  | absent | pair | wide
  deriving DecidableEq

def atNode (a : Array Sight) (j : Nat) := a[j]?.getD .wide

def see (axis : Nat) (a : Array Sight) (n : Node) : Sight :=
  if n.edge = .input then .pair
  else if n.args.all (fun j => decide (atNode a j = .absent)) then .absent
  else if (n.edge = .point ∨ n.edge = .half axis) ∧
    n.args.all (fun j => decide (atNode a j ≠ .wide)) then .pair
  else .wide

def sweep (axis : Nat) (ns : List Node) : Array Sight :=
  ns.foldl (fun a n => a.push (see axis a n)) #[]

def paired (axis : Nat) (ns : List Node) (root : Nat) : Bool :=
  decide (atNode (sweep axis ns) root = .pair)

/-- Half-open offsets in the common grid of a concatenation. -/
def spans : Nat → List Nat → List (Nat × Nat)
  | _, [] => []
  | start, n :: ns => (start,start+n) :: spans (start+n) ns

def place (total : Nat) (parts : List (Nat × Nat)) (growth : Nat) : Option (List (Nat × Nat)) :=
  let sizes := parts.map Prod.snd
  if sizes.sum = total ∧ (parts.all fun p => p.1 == growth && 0 < p.2) then some (spans 0 sizes)
  else none

open Protocol in
def node : Parser Node := do
  let e ← match ← token with
    | "i" => pure Edge.input
    | "c" => pure Edge.point
    | "h" => do pure (Edge.half (← nat))
    | _ => pure Edge.other
  return ⟨e, ← ids⟩

open Protocol in
def run : Parser String := do
  match ← token with
  | "pair" =>
    let axis ← nat
    let ns ← repeatP node (← nat)
    return toString (paired axis ns (← nat))
  | "place" =>
    let total ← nat
    let g ← nat
    let parts ← repeatP (do pure (← nat, ← nat)) (← nat)
    match place total parts g with
    | none => return "_"
    | some xs => return " ".intercalate (xs.map fun p => s!"{p.1} {p.2}")
  | _ => throw "unknown projection"

end TensorEngine.Core.Projection
