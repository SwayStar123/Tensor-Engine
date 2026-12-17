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

/-- External evidence: derivative zero at each recorded execution point, including its dtype. -/
def flatImage (points : List Bool) : Bool := !points.isEmpty && points.all id

end TensorEngine.Core.Scalar
