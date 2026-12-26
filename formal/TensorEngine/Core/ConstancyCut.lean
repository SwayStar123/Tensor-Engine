/- The parameter uses cut by a tensor that cannot vary (`tensor_engine/constancy.py` sends the graph's tensors as
   `Core/Constancy.lean`'s nodes): the uses every path from which to a loss input passes a constant tensor. A path
   follows an op's input to its output, and a block's update to its stream start (cycles allowed). Soundness:
   `Proofs/Core/ConstancyCut.lean` (`cutUses_iff`, `hit_sound`). Trusted: each op's output, inputs, whether it uses a
   parameter and its stream start are the graph's, and the loss inputs are all of them. -/
import TensorEngine.Core.Constancy

namespace TensorEngine.Core.Constancy.Cut

/-- A graph op over tensor ids: its output, inputs, whether it uses a parameter, and the stream start its output
    updates (an update op's). -/
structure Op where
  out : Nat
  ins : List Nat
  param : Bool
  update : Option Nat

/-- A destination and the tensors with an edge into it. -/
abbrev Wire := Nat × List Nat

def wires (ops : List Op) : List Wire :=
  ops.map (fun o => (o.out, o.ins)) ++ ops.filterMap fun o => o.update.map fun s => (s, [o.out])

/-- The parameter uses, by output. -/
def sites (ops : List Op) : List Nat := (ops.filter (·.param)).map (·.out)

/-- Whether node `k` of `n` with infos `infos` cannot vary (`Info.constant`); false off the nodes. -/
def maskOf (infos : List Info) (n k : Nat) : Bool := decide (k < n) && (get infos k).constant

def mask (ns : List Node) : Nat → Bool := maskOf (analyse ns) ns.length

def keep (b : Nat → Bool) (xs : List Nat) : List Nat := xs.filter fun x => !b x

/-- Grows `seen` by the unmarked tensors of a pending wire into it, removing the wire, until none applies. -/
def work (b : Nat → Bool) : Nat → List Wire → List Nat → List Nat
  | 0, _, seen => seen
  | n + 1, todo, seen =>
    match todo.find? (fun e => decide (e.1 ∈ seen)) with
    | none => seen
    | some e => work b n (todo.erase e) (keep b e.2 ++ seen)

/-- The tensors with a path to a root through unmarked tensors only, ends included. -/
def live (G : List Wire) (R : List Nat) (b : Nat → Bool) : List Nat := work b G.length G (keep b R)

/-- The parameter uses with no unmarked path to a loss input `R`; none where the nodes are not well formed. -/
def cutUses (ns : List Node) (ops : List Op) (R : List Nat) : Option (List Nat) :=
  if wellFormed ns then
    let infos := analyse ns       -- once, not per query
    let reached := live (wires ops) R (maskOf infos ns.length)
    some ((sites ops).filter fun u => decide (u ∉ reached))
  else none

end TensorEngine.Core.Constancy.Cut
