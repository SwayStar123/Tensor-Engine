/- Slots read by an exponential normaliser, and slots read outside it. A singleton
   without a sink is constant on its domain, even under a mixture. -/
import TensorEngine.Core.ScalarKeys

namespace TensorEngine.Core.Scalar

def sourceSlots (n : Node) : List Nat :=
  match n.op with
  | .input k _ | .param k _ => [k]
  | _ => []

def rowReads (cut : Option Nat) (st : Array (List Nat)) (n : Node) : List Nat :=
  if cut == some st.size then [] else
    (sourceSlots n ++ n.args.flatMap (fun i => st[i]?.getD [])).eraseDups

def rowSlots (cut : Option Nat) (ns : List Node) : Array (List Nat) :=
  ns.foldl (fun st n => st.push (rowReads cut st n)) #[]

def cutRow (i : Nat) (one sink : Bool) : Option Nat :=
  if one && !sink then some i else none

/-- A nonempty piece concatenated along a particular axis. The encoder binds these
    indices to Cat, and the padding indices to moves inserting negative infinity. -/
structure Windows where
  masked : Array Bool
  pieces : List (Nat × Nat × Nat)
  pads : Array Bool

def finiteAt (st : Array Fact) (i : Nat) :=
  (atNode st i).safe && (atNode st i).range.finite

/-- A whole finite window, or a joined window with a finite nonempty piece.
    An arbitrary predicate, even over unmasked inputs, proves neither. -/
def windowSafe (w : Windows) (p : Program) (scores axis data : Nat) : Bool :=
  let ns := p.nodes.toArray
  let st := facts { precision := .exact, zeros := [] } p.nodes
  let clear := ((rowSlots none p.nodes)[scores]?.getD []).all fun j =>
    j == p.arity || !w.masked[j]?.getD true
  let joined := match ns[scores]? with
    | some ⟨.cat, args⟩ =>
      (args.all fun j => finiteAt st j || (w.pads[j]?.getD false && match ns[j]? with
        | some ⟨.unsupported, [a]⟩ => finiteAt st a
        | _ => false)) &&
      w.pieces.any fun (c,k,a) => c == scores && k == axis && finiteAt st a
    | _ => false
  clear && (atNode st data).safe && (finiteAt st scores || joined)

/-- A reduction of pointwise weighted values. Do not treat the inner quotient
    as the output or give the mixture the range of its weights. -/
def window? (p : Program) : Option (Nat × Nat × Nat) := do
  let ns := p.nodes.toArray
  let ⟨.red "sum" [k] _ _ 1 true, [i]⟩ ← ns.back? | none
  let ⟨.co "mul", [a,b]⟩ ← ns[i]? | none
  let reads := readNodes ns p.labels
  let (data,scores,axis) ← match rowAt ns reads a, rowAt ns reads b with
    | some (s,l,false), none => some (b,s,l)
    | none, some (s,l,false) => some (a,s,l)
    | _, _ => none
  guard (axis == k)
  return (scores, axis, data)

def windowGuard (w : Windows) (p : Program) : Option Bool :=
  (window? p).map fun (s,k,d) => windowSafe w p s k d

end TensorEngine.Core.Scalar
