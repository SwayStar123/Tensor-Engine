/- A stream step on the valued Defn DAG. Cut the carried state by node identity, not input number.
   A coefficient acts on the scale of a value, not its capture law. See Proofs/Core/Fold. -/
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.Fold

open Term

inductive Expr where
  | state
  | input (i : Nat)
  | factor
  | param
  | add (x y : Expr)
  | sub (x y : Expr)
  | mul (x y : Expr)
  | mix (x y : Expr)
  | append (x y : Expr)
  | project (x : Expr)
  | other
  deriving Inhabited

/-- Only the numerator times the inverse root of its own mean square plus a constant. -/
def radial (t : Valued) (x inv : Nat) : Bool := Id.run do
  let .co _ "rsqrt" [den] := t.nd inv | return false
  let .co _ "add" [stat, eps] := t.nd den | return false
  let .lit _ := t.val eps | return false
  let .red _ _ sq _ := t.nd stat | return false
  let .how .mean := t.val stat | return false
  let .co _ "sq" [a] := t.nd sq | return false
  return a == x

/-- Expose the step's arithmetic. Broadcasts (including insertion of a singleton history
    axis) and dropping singleton axes do not change the source port. -/
def expr (t : Valued) (state : Nat) : Nat → Nat → Expr
  | 0, _ => .other
  | fuel + 1, n =>
    if n == state then .state else
    let at_ := expr t state fuel
    match t.nd n with
    | .input i _ => .input i
    | .leaf _ => match t.val n with
      | .factor => .factor
      | .param => .param
      | _ => .other
    | .co _ "add" [a, b] => .add (at_ a) (at_ b)
    | .co _ "sub" [a, b] => .sub (at_ a) (at_ b)
    | .co _ "mul" [a, b] =>
      if radial t a b then .project (at_ a) else .mul (at_ a) (at_ b)
    | .ein ls [a, b] =>
      match t.summed ls [a, b] with
      | [l] => if (t.labelsOf a).contains l && (t.labelsOf b).contains l then .mix (at_ a) (at_ b) else .other
      | _ => .other
    | .move _ [(a, _, .copy)] | .move _ [(a, _, .pick 0)] =>
      match at_ a with
      | .input i => .input i
      | .param => .param
      | _ => .other
    | .move _ [(a, _, .part axis 0 _), (b, _, .part _ 1 _)] =>
      if (labelOf t.term axis).sort == .entries then .append (at_ a) (at_ b) else .other
    | _ => .other

inductive Write where
  | replace (value : Nat)
  | push (value : Nat)
  | sum (value : Nat)
  | interpolate (value : Nat)
  | transport (matrix weight value : Nat)

def read : Expr → Option Write
  | .input b => some (.replace b)
  | .append .state (.input b) => some (.push b)
  | .add .state (.mul (.input b) .factor) => some (.sum b)
  | .project (.add .state (.mul (.mul .factor .param) (.sub (.input b) .state))) =>
    some (.interpolate b)
  | .add (.mix .state (.input m)) (.mul .factor (.mul (.input c) (.input b))) =>
    some (.transport m c b)
  | _ => none

/-- The law subjects of the new value (state port 0); the imposed scale is on the
    incoming branch, not the state subtracted from it. -/
def Write.subjects : Write → List Nat
  | .replace b | .push b | .sum b | .transport _ _ b => [b]
  | .interpolate b => [0, b]

def Write.coefficients : Write → List Nat
  | .transport _ c _ => [c]
  | _ => []

def Write.deferred : Write → List Nat
  | .transport m _ _ => [m]
  | _ => []

def Write.scaled : Write → List Nat
  | .interpolate b => [b]
  | _ => []

def Write.mode : Write → String
  | .replace _ => "replace"
  | .push _ => "append"
  | _ => "add"

/-- Every role gets its own port, even when two ports are bound to the same graph tensor. -/
def Write.ports : Write → List Nat
  | .replace b | .push b | .sum b | .interpolate b => [0, b]
  | .transport m c b => [0, m, c, b]

def decide (t : Valued) : Option Write := do
  let .fold _ step state ← some (t.nd t.term.root) | none
  let fuel := t.term.nodes.size
  let .input 0 ← some (expr t fuel fuel state) | none
  let w ← read (expr t state fuel step)
  if w.ports.Nodup then some w else none

def list (xs : List Nat) : String :=
  if xs.isEmpty then "_" else ",".intercalate (xs.map toString)

def reply : Protocol.Parser String := do
  let some w := decide (← Valued.parse) | return "_"
  return s!"{w.mode} {list w.subjects} {list w.coefficients} {list w.deferred} {list w.scaled}"

/-- A history direction: a softmax over entries, scoring projections of the very
    same values, against one broadcast parameter. -/
def scores (t : Valued) (axis weights values : Nat) : Bool := Id.run do
  let .co _ "div" [num, den] := t.nd weights | return false
  let .red _ [d] total true := t.nd den | return false
  let .how .sum := t.val den | return false
  let .co _ "exp" [arg] := t.nd num | return false
  let .co _ "sub" [logits, shift] := t.nd arg | return false
  let .stop _ mx := t.nd shift | return false
  let .red _ [m] source _ := t.nd mx | return false
  let .how .max := t.val mx | return false
  let .ein ls [keys, query] := t.nd logits | return false
  let .co _ "mul" [v, inv] := t.nd keys | return false
  let .param := expr t t.term.nodes.size t.term.nodes.size query | return false
  return d == axis && m == axis && total == num && source == logits && v == values &&
         ls.contains axis && !(t.labelsOf query).contains axis && radial t values inv

/-- Distinguish the stack from any extra entry. Only another occurrence of
    the start tensor (graph evidence) is removed along with the stack. -/
def history (t : Valued) : Option (Nat × List Nat) := do
  let .ein ls [weights, values] ← some (t.nd t.term.root) | none
  let [axis] ← some (t.summed ls [weights, values]) | none
  if (labelOf t.term axis).sort == .entries && scores t axis weights values then
    match expr t t.term.nodes.size t.term.nodes.size values with
    | .input s => some (s, [])
    | .append (.input s) (.input i) => some (s, [i])
    | _ => none
  else none

def direction : Protocol.Parser String := do
  let some (s, rest) := history (← Valued.parse) | return "_"
  return list (s :: rest)

end TensorEngine.Core.Fold
