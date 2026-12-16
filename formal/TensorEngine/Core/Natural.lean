/- Naturality of a primitive's term along one dim (`Primitive.equivariant_at`, `permutes`): permuting the slices of
   every axis of that dim, the inputs', parameter's and output's alike, commutes with the op. Decided from the term
   (`defn.term`, sent by `defn.natural`): the labels on a boundary axis of the dim are permuted, each instruction must
   treat every permuted label alike. Trusted: per instruction, that it commutes with permuting the labels its check
   allows (a coordinatewise map, a product summed over labels and a reduction over a whole label are natural in every
   label; a leaf in the labels it is constant along; an index map in the labels it does not act on, a broadcast or a
   singleton drop in all; a top-k in all but the label it selects along; a recurrence in all but its position, given
   its body's nodes are natural), and the boundary flags as the graph's dims. Soundness: `Proofs/Core/Natural.lean`.
   Lean core only. -/

namespace TensorEngine.Core.Natural

/-- An index map's kind (`term.Ix`). -/
inductive Ix where
  | bc | drop | aff | mod | gat | cat | radix
  deriving DecidableEq, Repr

/-- A term node with its labels (`term.Term`, packed labels unpacked into their factors). -/
inductive Node where
  /-- An op input: per axis its label and whether the graph's dim there is the permuted one. -/
  | input (axes : List (Nat × Bool))
  /-- The parameter: per label its stored axis's dim the permuted one (`some true`), another (`some false`), or none
      (a broadcast: the parameter is constant along it). -/
  | param (axes : List (Nat × Option Bool))
  /-- A leaf not read from the op's operands (a constant, buffer, multiplier, draw or index predicate): per label
      whether its value is constant along it. -/
  | table (axes : List (Nat × Bool))
  | ein (ls : List Nat)
  | co (ls : List Nat)
  | stop (ls : List Nat)
  | fold (ls : List Nat)
  | slot (ls : List Nat)
  /-- A reduction over `over`: in contiguous groups of one of them (`grouped`), or tie-broken in axis order
      (`first`). -/
  | red (ls over : List Nat) (grouped first : Bool)
  | sel (ls : List Nat) (along : Nat)
  /-- An index map acting on the labels `acts`. -/
  | move (ls : List Nat) (ix : Ix) (acts : List Nat)
  | recur (ls : List Nat) (position : Nat)
  deriving Repr

def Node.labels : Node → List Nat
  | .input a | .table a => a.map (·.1)
  | .param a => a.map (·.1)
  | .ein ls | .co ls | .stop ls | .fold ls | .slot ls | .red ls .. | .sel ls _ | .move ls .. | .recur ls _ => ls

/-- The permuted labels: those on a boundary axis of the permuted dim. -/
def touched (nodes : List Node) (out : List (Nat × Bool)) (l : Nat) : Bool :=
  out.contains (l, true) || nodes.any fun
    | .input a => a.contains (l, true)
    | .param a => a.contains (l, some true)
    | _ => false

/-- Whether a node commutes with permuting the labels `T`. -/
def ok (T : Nat → Bool) : Node → Bool
  | .input a => a.all fun (l, d) => T l == d
  | .param a => a.all fun (l, d) => d.all (T l == ·)
  | .table a => a.all fun (l, c) => !T l || c
  | .ein _ | .co _ | .stop _ | .fold _ | .slot _ => true
  | .red _ over grouped first => over.all (!T ·) || (!grouped && !first)
  | .sel _ along => !T along
  | .move _ ix acts => ix == .bc || ix == .drop || acts.all (!T ·)
  | .recur _ position => !T position

/-- The term commutes with permuting the dim: every node natural in the touched labels, which lie on the output's
    axes of the dim only. -/
def natural (nodes : List Node) (out : List (Nat × Bool)) : Bool :=
  let T := touched nodes out
  nodes.all (ok T) && out.all fun (l, d) => T l == d

end TensorEngine.Core.Natural
