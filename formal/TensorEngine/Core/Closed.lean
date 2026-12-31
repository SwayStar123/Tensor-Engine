/- Exact closed scalars on the chart wire. An opaque site (including any labelled value)
   has no symbolic value, even if the same site occurs twice. -/
import TensorEngine.Core.Chart

namespace TensorEngine.Core.Closed

inductive Value where
  | rat (q : Rat)
  | exponential (x : Value)
  | logarithm (q : Rat) (positive : 0 < q)

def exp : Value → Value
  | .rat q => if q = 0 then .rat 1 else .exponential (.rat q)
  | .logarithm q _ => .rat q
  | x => .exponential x

def log : Value → Option Value
  | .rat q =>
    if q = 1 then some (.rat 0)
    else if h : 0 < q then some (.logarithm q h) else none
  | .exponential x => some x
  | .logarithm .. => none

structure Algebra (α : Type) where
  const : Rat → α
  exp : α → α
  log : α → Option α
  unknown : Nat → Option α

def step {α} (a : Algebra α) (s : Array (Option α)) : Scalar.Node → Option α
  | ⟨.const q, []⟩ => some (a.const q)
  | ⟨.co "exp", [i]⟩ => s[i]?.join.map a.exp
  | ⟨.co "log", [i]⟩ => s[i]?.join.bind a.log
  | _ => a.unknown s.size

def eval {α} (a : Algebra α) (ns : List Scalar.Node) :=
  ns.foldl (fun s n => s.push (step a s n)) #[]

def exactValues : Algebra Value := ⟨Value.rat, exp, log, fun _ => none⟩

def publish : Option Value → Option Rat
  | some (.rat q) => if 0 < q then some q else none
  | _ => none

def literals (ns : List Scalar.Node) := (eval exactValues ns).map publish

open Protocol

def run : Parser String := do
  let ns ← repeatP Chart.readNode (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return " ".intercalate ((literals ns).toList.map fun r =>
    r.elim "_" fun q => s!"{q.num}/{q.den}")

end TensorEngine.Core.Closed
