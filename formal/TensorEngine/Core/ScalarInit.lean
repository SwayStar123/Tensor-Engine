/- An op's value at init from its term's scalar program: exactly zero (the jet's `now`) or an exact copy of one input,
   and the slots its tangent reads (the jet's `live`), all under the divisor guard (`analyze`'s `safe`, the jet's kernel
   premise on division). -/
import TensorEngine.Core.ScalarJet
import TensorEngine.Core.ScalarKeys

namespace TensorEngine.Core.Scalar

/-- The operands node `n` returns unchanged where its labels are the node's, each with the operands that must be zero:
    a sum or difference with a zero operand, an identity, alias or stop. A move, selection or reduction returns none. -/
def copyRule (n : Node) : List (Nat × List Nat) :=
  match n.op, n.args with
  | .co "add", [a, b] => [(a, [b]), (b, [a])]
  | .co "sub", [a, b] => [(a, [b])]
  | .co "identity", [a] | .alias, [a] | .stop, [a] => [(a, [])]
  | _, _ => []

/-- The input node `st.size` equals at init: an input, or a `copyRule` operand that is a copy (`zero`: each node's
    zero at init). -/
def copyOf (labels : Array (List Nat)) (zero : Nat → Bool) (st : Array (Option Nat)) (n : Node) : Option Nat :=
  match n.op with
  | .input i _ => some i
  | _ => (copyRule n).findSome? fun (a, zs) =>
    if zs.all zero && labels[a]? == labels[st.size]? then st[a]?.getD none else none

def copies (labels : Array (List Nat)) (zero : Nat → Bool) (ns : List Node) : Array (Option Nat) :=
  ns.foldl (fun st n => st.push (copyOf labels zero st n)) #[]

/-- Node `k`'s zero at init on a jet tape. -/
def Tape.zeroAt (tape : Tape) (k : Nat) : Bool := (tape[k]?.map (·.2.now)).getD false

structure AtInit where
  zero : Bool
  passes : Option Nat

/-- `start`: per input, then the parameter's slot, whether it is exactly zero at init. A recurrence copies nothing. -/
def atInit (p : Program) (start : List Bool) (masked empty : Bool) : AtInit :=
  let guard := (analyze p { precision := .exact, zeros := start.take p.arity } masked empty).value.safe
  let s : Step := ⟨start, start, start.map fun _ => false⟩
  let copy := (copies p.labels (sweep s p.nodes nilJet).zeroAt p.nodes).back?.join
  { zero := guard && (jet s p.nodes).now,
    passes := if guard && (p.nodes.filterMap nextState).isEmpty then copy else none }

/-- Per slot (`slots` of them: its inputs, then its parameter's), whether the output's tangent may read it, no slot
    assumed zero and none moved: the jet's `live`, every slot where the divisor guard fails. -/
def liveSlots (p : Program) (slots : Nat) (masked empty : Bool) : List Bool :=
  let start := List.replicate slots false
  let guard := (analyze p { precision := .exact, zeros := start.take p.arity } masked empty).value.safe
  let live := (jet ⟨start, start, start⟩ p.nodes).live
  (List.range slots).map fun i => !guard || live.contains i

end TensorEngine.Core.Scalar
